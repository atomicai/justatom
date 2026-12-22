from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class RepairSettings:
    margin: float = 0.02
    temperature: float = 0.05
    max_scale: float = 0.25
    max_norm_ratio: float = 0.30
    eps: float = 1e-12

    def __post_init__(self) -> None:
        for name in ("margin", "max_scale", "max_norm_ratio"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        for name in ("temperature", "eps"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")


def repair_loss(
    queries: torch.Tensor,
    reference: torch.Tensor,
    positives: torch.Tensor,
    rivals: torch.Tensor,
    settings: RepairSettings,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the whole-batch hinge, reference ties/errors and still-active row count."""
    rows = (queries, reference, positives, rivals)
    if queries.ndim != 2 or not queries.numel() or any(row.shape != queries.shape for row in rows):
        raise ValueError("repair embeddings must have matching, non-empty [batch, dim] shapes")
    if any(row.dtype != torch.float32 or row.device != queries.device for row in rows):
        raise ValueError("repair embeddings must be FP32 on one device")

    direction = positives.detach() - rivals.detach()
    eligible = (reference.detach() * direction).sum(dim=-1) <= 0
    margin = (queries * direction).sum(dim=-1)
    penalty = torch.relu(settings.margin - margin) * eligible
    return penalty.mean() / settings.temperature, eligible.sum(), (penalty > 0).sum()


def _gradient_norm(loss: torch.Tensor, parameters: tuple[torch.Tensor, ...]) -> torch.Tensor:
    gradients = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
    norms = [torch.linalg.vector_norm(grad.detach()) for grad in gradients if grad is not None]
    return torch.linalg.vector_norm(torch.stack(norms)) if norms else loss.new_zeros(())


def gradient_budget(
    primary: torch.Tensor,
    repair: torch.Tensor,
    parameters: Iterable[torch.Tensor],
    settings: RepairSettings,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Probe the same live graph without touching accumulated gradients; return scale, ‖g‖ and ‖h‖."""
    trainable = tuple(p for p in parameters if p.requires_grad)
    if not trainable:
        raise ValueError("the gradient budget requires trainable parameters")
    if any(t.dtype != torch.float32 or t.device != primary.device for t in (primary, repair, *trainable)):
        raise ValueError("losses and trainable parameters must be FP32 on one device")

    primary_norm = _gradient_norm(primary, trainable)
    repair_norm = _gradient_norm(repair, trainable)
    scale = settings.max_norm_ratio * primary_norm / (repair_norm + settings.eps)
    return scale.clamp_max(settings.max_scale), primary_norm, repair_norm
