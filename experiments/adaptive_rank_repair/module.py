from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from justatom.training.config import MarginMode, TrainConfig
from justatom.training.module import ContrastiveTrainingModule
from justatom.training.objective import ObjectiveInputs, ObjectiveOutput

from .repair import RepairSettings, gradient_budget, repair_loss


class TrainRivals(nn.Module):
    """Exact nearest neighbour among unique train contents, excluding all known positives."""

    def __init__(self, vectors: torch.Tensor, *, content_key_ids: Sequence[int], positives: Mapping[int, Collection[int]]):
        super().__init__()
        if vectors.ndim != 2 or not vectors.numel() or len(content_key_ids) != len(vectors):
            raise ValueError("content_key_ids must align with nonempty [contents, dim] vectors")
        if vectors.dtype != torch.float32 or not torch.allclose(vectors.detach().norm(dim=1), vectors.new_ones(len(vectors))):
            raise ValueError("train content vectors must be finite FP32 unit vectors")
        if any(type(key) is not int for key in content_key_ids):
            raise ValueError("content_key_ids must be integers")
        self._indices = {key: i for i, key in enumerate(content_key_ids)}
        if len(self._indices) != len(vectors):
            raise ValueError("content_key_ids must be unique; deduplicate training contents first")
        if not positives:
            raise ValueError("training positives are required")
        self._excluded: dict[int, frozenset[int]] = {}
        for query, contents in positives.items():
            if not contents:
                raise ValueError(f"no positive content for query_key_id={query}")
            if type(query) is not int or any(type(key) is not int for key in contents):
                raise ValueError("training query_key_id and content_key_id values must be integers")
            if any(key not in self._indices for key in contents):
                raise ValueError(f"unknown positive content_key_id for query_key_id={query}")
            excluded = frozenset(self._indices[key] for key in contents)
            if len(excluded) == len(vectors):
                raise ValueError(f"no eligible train rival for query_key_id={query}")
            self._excluded[query] = excluded
        self.register_buffer("vectors", vectors.detach().clone(), persistent=False)

    def positive_indices(self, batch: dict[str, torch.Tensor], size: int) -> list[frozenset[int]]:
        """Check pair membership before even the warmup batches enter AnchorBank."""
        for name in ("query_key_id", "content_key_id"):
            ids = batch.get(name)
            if not isinstance(ids, torch.Tensor) or ids.dtype != torch.long or ids.numel() != size:
                raise ValueError(f"expected one int64 {name} per training row")
        queries = batch["query_key_id"].reshape(-1).tolist()
        contents = batch["content_key_id"].reshape(-1).tolist()
        rows = []
        for query, content in zip(queries, contents, strict=True):
            excluded = self._excluded.get(query)
            if excluded is None or self._indices.get(content) not in excluded:
                raise ValueError(f"unknown training pair: query_key_id={query}, content_key_id={content}")
            rows.append(excluded)
        return rows

    @torch.no_grad()
    def select(self, reference: torch.Tensor, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        excluded = self.positive_indices(batch, len(reference))
        scores = reference @ self.vectors.T
        rows, columns = zip(*((i, j) for i, indices in enumerate(excluded) for j in indices))
        scores[rows, columns] = -torch.inf
        return self.vectors[scores.argmax(dim=1)]


class AdaptiveRankModule(ContrastiveTrainingModule):
    """Augment only the task gradient; AnchorBank owns the independent KL projection."""

    _target: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    @classmethod
    def build(cls, encoder: nn.Module, config: TrainConfig, *, rivals: TrainRivals, settings: RepairSettings) -> AdaptiveRankModule:
        if not config.anchor_bank.enabled or config.memory_bank.enabled or config.memory_bank.margin.mode is not MarginMode.OFF:
            raise ValueError("rank repair requires AnchorBank without memory negatives or margins")
        if config.model.lora.bias != "none":
            raise ValueError("the adapter-disabled reference must remain frozen: set model.lora.bias=none")
        objective = config.objective
        if objective.decoupled or objective.simcse_dropout_weight or objective.soft_fn_attract_weight:
            raise ValueError("rank repair requires coupled InfoNCE without auxiliary weights")
        if config.runtime.devices != 1 or config.runtime.precision != "32-true" or config.model.dtype != "float32":
            raise ValueError("set runtime.devices=1, runtime.precision=32-true and model.dtype=float32")
        if any(p.dtype != torch.float32 for p in encoder.parameters()):
            raise ValueError("rank repair requires an FP32 encoder")
        module = super().build(encoder, config)
        module.rivals = rivals
        module.settings = settings
        return module

    def on_train_start(self) -> None:
        if self.trainer.world_size != 1 or self.trainer.precision != "32-true":
            raise ValueError("rank repair requires a single-device FP32 trainer")

    def _anchor_views(self, batch: dict[str, Any], *, include_student: bool):
        views = super()._anchor_views(batch, include_student=include_student)
        _, _, reference, positives = views
        if include_student:
            reference = F.normalize(reference, dim=-1)
            self._target = (reference, F.normalize(positives, dim=-1), self.rivals.select(reference, batch))
        else:
            self.rivals.positive_indices(batch, len(reference))
        return views

    def compute_training_step(self, batch: dict[str, Any], *, step: int) -> ObjectiveOutput:
        # Scope the hook to one call: use the actual dropout sample fed to InfoNCE.
        try:
            with self.objective.register_forward_hook(self._repair_forward):
                return super().compute_training_step(batch, step=step)
        finally:
            self._target = None

    def _repair_forward(self, _objective: nn.Module, args: tuple[ObjectiveInputs], output: ObjectiveOutput) -> ObjectiveOutput:
        if self._target is None:
            return output
        queries = F.normalize(args[0].queries, dim=-1)
        repair, eligible, active = repair_loss(queries, *self._target, self.settings)
        scale, primary_norm, repair_norm = gradient_budget(output.retrieval_loss, repair, self.parameters(), self.settings)
        if not torch.isfinite(torch.stack((primary_norm, repair_norm, scale))).all():
            raise RuntimeError("Non-finite rank repair gradient probe")
        task = output.retrieval_loss + scale * repair
        metrics = {
            **output.metrics,
            "loss/repair": repair.detach(),
            "repair/scale": scale,
            "repair/primary_norm": primary_norm,
            "repair/repair_norm": repair_norm,
            "repair/eligible_rows": eligible,
            "repair/active_rows": active,
        }
        return replace(output, primary_loss=task, loss=task, metrics=metrics)
