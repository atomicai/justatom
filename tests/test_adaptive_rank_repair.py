from __future__ import annotations

import pytest
import torch

from experiments.adaptive_rank_repair.repair import (
    RepairSettings,
    gradient_budget,
    repair_loss,
)


def test_repair_mask():
    # Reference tie, reference error, reference win, and a repaired error exactly at the margin.
    queries = torch.tensor([[0.0, 0.0], [0.04, 0.0], [0.0, 1.0], [0.02, 0.0]], requires_grad=True)
    reference = torch.tensor([[0.5, 0.5], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], requires_grad=True)
    positives = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 0.0]], requires_grad=True)
    rivals = torch.tensor([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], requires_grad=True)

    loss, eligible, active = repair_loss(queries, reference, positives, rivals, RepairSettings())

    assert (eligible.item(), active.item()) == (3, 2)
    assert loss.item() == pytest.approx(0.4)  # (0.02 + 0.06) / (4 * 0.05)
    loss.backward()
    torch.testing.assert_close(queries.grad, torch.tensor([[-5.0, 5.0], [5.0, -5.0], [0.0, 0.0], [0.0, 0.0]]))
    assert reference.grad is positives.grad is rivals.grad is None


def test_repair_without_active_rows_has_zero_gradient():
    queries = torch.tensor([[0.5]], requires_grad=True)
    reference = torch.tensor([[-1.0]])
    loss, eligible, active = repair_loss(
        queries, reference, torch.ones_like(reference), torch.zeros_like(reference), RepairSettings()
    )

    assert (eligible.item(), active.item()) == (1, 0)
    assert loss.item() == 0.0
    loss.backward()
    torch.testing.assert_close(queries.grad, torch.zeros_like(queries))


def test_budget():
    x, y, unused = (torch.nn.Parameter(torch.tensor(v)) for v in (1.0, 2.0, 3.0))
    x.grad = torch.tensor(7.0)
    shared = x.square() / 2
    primary = 3 * shared + y.square()
    repair = 10 * shared

    scale, g_norm, h_norm = gradient_budget(primary, repair, iter([x, y, unused]), RepairSettings())

    assert (scale.item(), g_norm.item(), h_norm.item()) == pytest.approx((0.15, 5.0, 10.0))
    assert not any(t.requires_grad for t in (scale, g_norm, h_norm))
    assert x.grad.item() == 7.0
    assert y.grad is unused.grad is None
    (primary + scale * repair).backward()
    assert (x.grad.item(), y.grad.item()) == pytest.approx((11.5, 4.0))
    assert unused.grad is None


@pytest.mark.parametrize(
    ("g", "h", "expected_scale", "expected_correction"),
    [(2.0, 1.0, 0.25, 0.25), (2.0, 12.0, 0.05, 0.6), (0.0, 1.0, 0.0, 0.0), (2.0, 0.0, 0.25, 0.0), (0.0, 0.0, 0.0, 0.0)],
)
def test_budget_cap_and_zero_gradients(g, h, expected_scale, expected_correction):
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    scale, g_norm, h_norm = gradient_budget(g * parameter, h * parameter, [parameter], RepairSettings())

    assert (g_norm.item(), h_norm.item()) == pytest.approx((g, h))
    assert scale.item() == pytest.approx(expected_scale)
    assert (scale * h_norm).item() == pytest.approx(expected_correction)


def test_budget_ignores_frozen_and_disconnected_parameters():
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    frozen = torch.nn.Parameter(torch.tensor(2.0), requires_grad=False)
    other = torch.nn.Parameter(torch.tensor(3.0))
    scale, g_norm, h_norm = gradient_budget(other.square(), parameter * frozen, [parameter, frozen], RepairSettings())

    assert (scale.item(), g_norm.item(), h_norm.item()) == (0.0, 0.0, 2.0)


def test_budget_requires_fp32_parameters():
    parameter = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float16))
    with pytest.raises(ValueError):
        gradient_budget(parameter.float(), parameter.float(), [parameter], RepairSettings())


def test_settings_control_hinge_and_budget():
    settings = RepairSettings(margin=0.1, temperature=0.2, max_scale=0.1, max_norm_ratio=0.2, eps=1.0)
    query = torch.nn.Parameter(torch.tensor([[0.05]]))
    reference = torch.zeros_like(query)
    loss, _, active = repair_loss(query, reference, torch.ones_like(query), reference, settings)
    assert active.item() == 1
    assert loss.item() == pytest.approx(0.25)
    scale, _, _ = gradient_budget(query.sum(), loss, [query], settings)
    assert scale.item() == pytest.approx(0.2 / 6)
    capped, _, _ = gradient_budget(10 * query.sum(), loss, [query], settings)
    assert capped.item() == pytest.approx(0.1)


@pytest.mark.parametrize(
    "name,value",
    [("margin", -1.0), ("temperature", 0.0), ("max_scale", -0.1), ("max_norm_ratio", float("nan")), ("eps", 0.0)],
)
def test_invalid_repair_settings(name, value):
    with pytest.raises(ValueError, match=name):
        RepairSettings(**{name: value})


def test_repair_requires_aligned_fp32_rows():
    rows = torch.ones(2, 3)
    with pytest.raises(ValueError):
        repair_loss(rows, rows, rows, rows[:1], RepairSettings())
    with pytest.raises(ValueError):
        repair_loss(rows.half(), rows, rows, rows, RepairSettings())
