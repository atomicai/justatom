"""Opt-in AdaptiveAnchorBank for TrainingJob with a train-only document pool.

Use module_factory=partial(AdaptiveAnchorBank.build, training_pairs=rows)
where rows are all positive pairs passed to the contrastive processor.
Use single-device FP32, coupled InfoNCE and a LoRA AnchorBank configuration.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from justatom.processing.prime import TrainWithContrastiveProcessor
from justatom.training.config import MarginMode, TrainConfig, parse_train_config
from justatom.training.module import ContrastiveTrainingModule
from justatom.training.objective import ObjectiveInputs, ObjectiveOutput


@dataclass(frozen=True)
class RankSettings:
    shortlist_size: int = 8
    encode_batch_size: int = 16
    temperature: float = 0.05
    max_norm_ratio: float = 0.05
    max_scale: float = 0.25
    eps: float = 1e-12

    def __post_init__(self) -> None:
        for name in ("shortlist_size", "encode_batch_size"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("temperature", "eps", "max_norm_ratio", "max_scale"):
            value = getattr(self, name)
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value < 0
                or (value == 0 and name in ("temperature", "eps"))
            ):
                raise ValueError(f"invalid {name}: {value}")


def gradient_budget(
    primary: Tensor, repair: Tensor, parameters: Iterable[Tensor], settings: RankSettings
) -> tuple[Tensor, Tensor, Tensor]:
    """Probe the same forward pass without writing to accumulated .grad buffers."""
    params = tuple(p for p in parameters if p.requires_grad)
    if not params or any(x.dtype != torch.float32 or x.device != primary.device for x in (primary, repair, *params)):
        raise ValueError("expected FP32 losses and trainable parameters on one device")

    def norm(loss: Tensor) -> Tensor:
        grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        norms = [torch.linalg.vector_norm(g.detach()) for g in grads if g is not None]
        return torch.linalg.vector_norm(torch.stack(norms)) if norms else loss.new_zeros(())

    g, h = norm(primary), norm(repair)
    scale = (settings.max_norm_ratio * g / (h + settings.eps)).clamp_max(settings.max_scale)
    if not torch.isfinite(torch.stack((scale, g, h))).all():
        raise ValueError("nonfinite rank correction")
    return scale, g, h


def _canonical(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("expected nonempty training query and document")
    return " ".join(text.split()).casefold()


class _TrainingPool:
    """Group aliases for exclusion, keeping the processor's raw keys for batch validation."""

    def __init__(self, pairs: Iterable[Mapping[str, Any]], processor: TrainWithContrastiveProcessor, size: int):
        key = processor._stable_key_id
        self.texts: list[str] = []
        self.documents: dict[int, tuple[int, int]] = {}
        groups: dict[str, int] = {}
        queries: dict[int, str] = {}
        positives: dict[str, set[int]] = defaultdict(set)
        fingerprint = hashlib.sha256()
        for row in pairs:
            raw = row[processor.pos_queries_field]
            query = row[processor.queries_field]
            alias = _canonical(query)
            group = groups.setdefault(_canonical(raw), len(groups))
            if group == len(self.texts):
                self.texts.append(raw)
            doc = key(raw if row.get("chunk_id") is None else row["chunk_id"])
            if self.documents.setdefault(doc, (key(raw), group)) != (key(raw), group):
                raise ValueError("conflicting training document key")
            if queries.setdefault(key(query), alias) != alias:
                raise ValueError("conflicting training query key")
            positives[alias].add(group)
            # Ordered, length-delimited records. Pool order can affect top-k ties.
            fingerprint.update(json.dumps([query, doc, raw], ensure_ascii=False).encode("utf-8") + b"\n")

        if not queries or any(len(groups) - len(ids) < size for ids in positives.values()):
            raise ValueError("too few eligible training documents after excluding positives")
        self.fingerprint = fingerprint.hexdigest()
        self.excluded = {q: positives[alias] for q, alias in queries.items()}

    def exclusions(self, batch: dict[str, Tensor], size: int) -> list[set[int]]:
        keys = []
        for field in ("query_key_id", "doc_key_id", "content_key_id"):
            ids = batch.get(field)
            if not isinstance(ids, Tensor) or ids.dtype != torch.long or ids.numel() != size:
                raise ValueError(f"expected one int64 {field} per pair")
            keys.append(ids.reshape(-1).tolist())
        result = []
        for query, doc, content in zip(*keys, strict=True):
            pair = self.documents.get(doc)
            excluded = self.excluded.get(query)
            if pair is None or pair[0] != content or excluded is None or pair[1] not in excluded:
                raise ValueError("batch pair not found in training positives")
            result.append(excluded)
        return result


class AdaptiveAnchorBank(ContrastiveTrainingModule):
    """Geometry AnchorBank with bounded, live-reranked train-only rivals."""

    settings: RankSettings
    pool: _TrainingPool
    _frozen: Tensor | None
    _shortlist: Tensor | None
    _bank_fields = ("queries", "documents", "doc_key_ids", "content_key_ids", "query_key_ids")

    @classmethod
    def build(
        cls,
        encoder: nn.Module,
        config: TrainConfig,
        *,
        training_pairs: Iterable[Mapping[str, Any]] | None = None,
        settings: RankSettings | None = None,
    ) -> AdaptiveAnchorBank:
        if not config.model.lora.enabled or not config.gradient_projection.enabled:
            raise ValueError("AdaptiveAnchorBank requires LoRA and gradient projection")
        if not config.anchor_bank.enabled or config.memory_bank.enabled or config.memory_bank.margin.mode is not MarginMode.OFF:
            raise ValueError("enable AnchorBank without a negative memory bank or margins")
        objective = config.objective
        if objective.decoupled or objective.simcse_dropout_weight or objective.soft_fn_attract_weight:
            raise ValueError("expected coupled InfoNCE without auxiliary losses")
        if config.model.lora.bias != "none":
            raise ValueError("the adapter-disabled reference must remain frozen")
        if config.runtime.devices != 1 or config.runtime.precision != "32-true" or config.model.dtype != "float32":
            raise ValueError("AdaptiveAnchorBank requires single-device FP32 training")
        if any(p.dtype != torch.float32 for p in encoder.parameters()):
            raise ValueError("expected an FP32 encoder")
        if training_pairs is None:
            raise ValueError("Supply the same training_pairs used by the training loader")
        module = cast(AdaptiveAnchorBank, super().build(encoder, config))
        module.settings = settings or RankSettings()
        module.pool = _TrainingPool(training_pairs, encoder.processor, module.settings.shortlist_size)
        module._frozen = None
        module._shortlist = None
        return module

    def experiment_metadata(self) -> dict[str, Any]:
        return {"adaptive_anchor_bank": {"settings": asdict(self.settings), "pool_sha256": self.pool.fingerprint}}

    def _research_checkpoint_fields(self) -> dict[str, Any]:
        # A v3 loader would silently drop the correction and build a plain Geometry bank.
        bank = {name: getattr(self.anchor_bank, name) for name in self._bank_fields}
        return {"schema_version": 4, **self.experiment_metadata(), "anchor_fifo": bank}

    @classmethod
    def load_research_checkpoint(
        cls,
        path: Path,
        *,
        encoder: nn.Module,
        map_location: str | torch.device = "cpu",
        training_pairs: Iterable[Mapping[str, Any]] | None = None,
    ) -> tuple[AdaptiveAnchorBank, list[dict[str, object]]]:
        payload = torch.load(path, map_location=map_location, weights_only=True)
        if payload.get("schema_version") != 4 or "adaptive_anchor_bank" not in payload:
            raise ValueError("Expected an AdaptiveAnchorBank research checkpoint")
        if training_pairs is None:
            raise ValueError("Supply the original ordered training_pairs to restore AdaptiveAnchorBank")
        metadata = payload["adaptive_anchor_bank"]
        module = cls.build(
            encoder,
            parse_train_config(payload["resolved_config"]),
            training_pairs=training_pairs,
            settings=RankSettings(**metadata["settings"]),
        )
        if module.pool.fingerprint != metadata["pool_sha256"]:
            raise ValueError("training_pairs differ from the checkpoint's training pool")
        module.load_state_dict(payload["state_dict"], strict=True)
        for name in cls._bank_fields:
            setattr(module.anchor_bank, name, payload["anchor_fifo"][name])
        return module, list(payload["optimizer_states"])

    def on_train_start(self) -> None:
        if self.trainer.world_size != 1 or self.trainer.precision != "32-true":
            raise ValueError("expected a single-device FP32 trainer")
        self._frozen = None

    def _encode(self, ids: Tensor) -> Tensor:
        proc = self.encoder.processor
        texts = [proc.do_prefix(self.pool.texts[i], proc.pos_queries_prefix) for i in ids.tolist()]
        tokens = proc.tokenizer(texts, truncation=True, max_length=proc.max_seq_len, padding="max_length", return_tensors="pt")
        inputs = {k: tokens[k].to(self.device) for k in ("input_ids", "attention_mask")}
        return F.normalize(self.encoder.encode_queries(inputs), dim=-1)

    @torch.no_grad()
    def _mine(self, reference: Tensor, excluded: list[set[int]]) -> Tensor:
        # Keep the train-only index on CPU, outside the FIFO and checkpoint state.
        if self._frozen is None:
            chunks = torch.arange(len(self.pool.texts)).split(self.settings.encode_batch_size)
            training = self.encoder.training
            self.encoder.eval()
            try:
                with self._lora_model().disable_adapter():
                    vectors = torch.cat([self._encode(ids).cpu() for ids in chunks])
            finally:
                self.encoder.train(training)
            if not torch.allclose(vectors.norm(dim=1), torch.ones(len(vectors)), atol=3e-5):
                raise ValueError("invalid frozen training vectors")
            self._frozen = vectors
        assert self._frozen is not None
        scores = F.normalize(reference, dim=-1).cpu() @ self._frozen.T
        for row, indices in zip(scores, excluded, strict=True):
            row[list(indices)] = -torch.inf
        values, shortlist = scores.topk(self.settings.shortlist_size, dim=1)
        if not values.isfinite().all():
            raise ValueError("nonfinite reference scores")
        return shortlist

    def _anchor_views(self, batch: dict[str, Any], *, include_student: bool):
        views = super()._anchor_views(batch, include_student=include_student)
        reference = views[2]
        excluded = self.pool.exclusions(batch, len(reference))
        if include_student:
            self._shortlist = self._mine(reference, excluded)
        return views

    def _winners(self, queries: Tensor, shortlist: Tensor) -> Tensor:
        training = self.encoder.training
        self.encoder.eval()
        try:
            with torch.no_grad():
                chunks = shortlist.flatten().split(self.settings.encode_batch_size)
                candidates = torch.cat([self._encode(ids) for ids in chunks]).view(*shortlist.shape, -1)
                scores = (candidates * queries[:, None]).sum(dim=-1)
                if not scores.isfinite().all():
                    raise ValueError("nonfinite current scores")
                winners = shortlist.gather(1, scores.argmax(dim=1, keepdim=True).cpu()).flatten()
            # Differentiate only the winners, with dropout still disabled.
            return torch.cat([self._encode(ids) for ids in winners.split(self.settings.encode_batch_size)])
        finally:
            self.encoder.train(training)

    def compute_training_step(self, batch: dict[str, Any], *, step: int) -> ObjectiveOutput:
        # Reuse the exact stochastic pair seen by InfoNCE. The parent still owns
        # enqueue, accumulation and the subsequent KL gradient projection.
        try:
            with self.objective.register_forward_hook(self._adjust_primary):
                return super().compute_training_step(batch, step=step)
        finally:
            self._shortlist = None

    def _adjust_primary(self, _objective: nn.Module, args: tuple[ObjectiveInputs], output: ObjectiveOutput) -> ObjectiveOutput:
        if self._shortlist is None:
            return output
        queries = F.normalize(args[0].queries, dim=-1)
        positives = F.normalize(args[0].positives, dim=-1)
        rivals = self._winners(queries, self._shortlist)
        deficit = ((rivals - positives) * queries).sum(-1).relu()
        repair = deficit.mean() / self.settings.temperature
        scale, g, h = gradient_budget(output.retrieval_loss, repair, self.parameters(), self.settings)
        primary = output.retrieval_loss + scale * repair
        metrics = {
            **output.metrics,
            "loss/repair": repair.detach(),
            "repair/scale": scale,
            "repair/primary_norm": g,
            "repair/repair_norm": h,
            "repair/active_rows": (deficit > 0).sum(),
        }
        return replace(output, primary_loss=primary, loss=primary, metrics=metrics)
