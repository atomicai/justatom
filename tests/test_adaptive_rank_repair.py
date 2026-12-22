from __future__ import annotations

from contextlib import contextmanager
from functools import partial
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from experiments.adaptive_rank_repair import AdaptiveRankModule, RepairSettings, TrainRivals
from experiments.adaptive_rank_repair.repair import gradient_budget, repair_loss
from justatom.training.config import parse_train_config
from justatom.training.job import TrainingJob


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


def test_rivals_exclude_every_positive_content_even_when_chunk_ids_differ():
    vectors = torch.tensor([[1.0, 0.0], [0.8, 0.6], [0.6, 0.8], [-1.0, 0.0]], requires_grad=True)
    rivals = TrainRivals(vectors, content_key_ids=[5, 6, 7, 8], positives={11: {5, 6}, 12: {7}})
    batch = {"query_key_id": torch.tensor([11, 12]), "content_key_id": torch.tensor([6, 7]), "doc_key_id": torch.tensor([7, 5])}
    reference = torch.tensor([[1.0, 0.0], [1.0, 0.0]], requires_grad=True)
    selected = rivals.select(reference, batch)
    torch.testing.assert_close(selected, torch.tensor([[0.6, 0.8], [1.0, 0.0]]))
    assert not selected.requires_grad


@pytest.mark.parametrize(
    "ids,positives,reason",
    [
        ([5], {11: {5}}, "align"),
        ([5, 5], {11: {5}}, "unique"),
        ([5.0, 6], {11: {5}}, "integer"),
        ([5, 6], {"11": {5}}, "integer"),
        ([5, 6], {11: {7}}, "unknown"),
        ([5, 6], {11: set()}, "positive"),
        ([5, 6], {11: {5, 6}}, "rival"),
    ],
)
def test_rivals_reject_invalid_training_pool(ids, positives, reason):
    with pytest.raises(ValueError, match=reason):
        TrainRivals(torch.eye(2), content_key_ids=ids, positives=positives)


@pytest.mark.parametrize("vectors", [torch.eye(2).half(), torch.eye(2) * 2, torch.eye(2) * float("nan")])
def test_rivals_require_frozen_fp32_unit_vectors(vectors):
    with pytest.raises(ValueError):
        TrainRivals(vectors, content_key_ids=[5, 6], positives={11: {5}})


@pytest.mark.parametrize("query,content", [([11], [6]), ([12], [5]), ([11], [7]), ([11, 11], [5])])
def test_rivals_require_known_current_training_pairs(query, content):
    rivals = TrainRivals(torch.eye(2), content_key_ids=[5, 6], positives={11: {5}})
    with pytest.raises(ValueError, match="query_key_id|content_key_id"):
        rivals.select(torch.tensor([[1.0, 0.0]]), {"query_key_id": torch.tensor(query), "content_key_id": torch.tensor(content)})


class _TinyEncoder(torch.nn.Module):
    output_dims = 2

    def __init__(self):
        super().__init__()
        self.shift = torch.nn.Parameter(torch.tensor([0.6, 0.1]))
        self.disabled = False
        self.calls = 0

    @contextmanager
    def disable_adapter(self):
        self.disabled = True
        try:
            yield
        finally:
            self.disabled = False

    def encode_pair(self, batch):
        self.calls += 1
        queries = torch.eye(2)
        if not self.disabled:
            # Distinct unnormalised training and deterministic student views.
            shift = self.shift + torch.tensor([0.0, 1.3]) if self.training else self.shift
            queries = 2 * (queries + shift[:, None] * queries.flip(0))
        return queries, batch["documents"]


def _job(**overrides):
    config = parse_train_config(
        {
            "method": "atomic",
            "experiment": {"role": "ablation"},
            "model": {"dtype": "float32", "lora": {"enabled": True}},
            "memory_bank": {"enabled": False},
            "anchor_bank": {"enabled": True, "size": 8, "warmup_steps": 2, "temperature": 0.5},
            "objective": {"temperature": 0.5},
            "runtime": {"accelerator": "cpu", "precision": "32-true", "devices": 1},
            **overrides,
        }
    )
    rivals = TrainRivals(
        torch.cat([-torch.eye(2), torch.eye(2).flip(0)]),
        content_key_ids=[11, 12, 21, 22],
        positives={1: {11}, 2: {12}, 3: {21}, 4: {22}},
    )
    return TrainingJob(config, module_factory=partial(AdaptiveRankModule.build, rivals=rivals, settings=RepairSettings()))


@pytest.mark.parametrize(
    "overrides",
    [
        {"anchor_bank": {"enabled": False}, "memory_bank": {"enabled": True}},
        {"memory_bank": {"enabled": True}},
        {"memory_bank": {"enabled": False, "margin": {"mode": "constant"}}},
        {"objective": {"decoupled": True}},
        {"objective": {"simcse_dropout_weight": 0.1}},
        {"objective": {"soft_fn_attract_weight": 0.1}},
        {"model": {"dtype": "float16", "lora": {"enabled": True}}},
        {"model": {"lora": {"enabled": True}}},
        {"model": {"dtype": "float32", "lora": {"enabled": True, "bias": "all"}}},
        {"runtime": {"precision": "16-mixed", "devices": 1}},
        {"runtime": {"precision": "auto", "devices": 1}},
        {"runtime": {"precision": "32-true", "devices": 2}},
        {"runtime": {"precision": "32-true", "devices": "auto"}},
    ],
)
def test_factory_rejects_non_anchor_or_mixed_training(overrides):
    job = _job(**overrides)
    with pytest.raises(ValueError):
        job.module_factory(_TinyEncoder(), job.config)


def test_factory_rejects_mixed_encoder_even_with_fp32_config():
    job = _job()
    with pytest.raises(ValueError, match="FP32"):
        job.module_factory(_TinyEncoder().half(), job.config)


@pytest.fixture
def adaptive_module(monkeypatch):
    job = _job()
    encoder = _TinyEncoder()
    module = job.module_factory(encoder, job.config)
    monkeypatch.setattr(module, "_lora_model", lambda: encoder)
    return module


@pytest.mark.parametrize("world_size, precision", [(2, "32-true"), (1, "bf16-mixed")])
def test_custom_trainer_cannot_bypass_runtime_contract(adaptive_module, world_size, precision):
    adaptive_module.trainer = SimpleNamespace(world_size=world_size, precision=precision)
    with pytest.raises(ValueError):
        adaptive_module.on_train_start()


def _warmup(module):
    warm = {"documents": -torch.eye(2), "query_key_id": torch.tensor([1, 2]), "content_key_id": torch.tensor([11, 12])}
    for step in (0, 1):
        output = module.compute_training_step(warm, step=step)
        assert output.anchor_loss is None
        torch.testing.assert_close(output.loss, output.retrieval_loss)
    assert module.anchor_bank.current_size == 4
    assert module.encoder.calls == 4


def test_current_pair_must_belong_to_training_even_in_warmup(adaptive_module):
    batch = {"documents": torch.eye(2), "query_key_id": torch.tensor([1, 2]), "content_key_id": torch.tensor([12, 11])}
    with pytest.raises(ValueError, match="content_key_id"):
        adaptive_module.compute_training_step(batch, step=0)
    assert adaptive_module.anchor_bank.current_size == 0


def test_nonfinite_primary_probe_is_rejected_even_when_scale_is_capped(adaptive_module):
    _warmup(adaptive_module)
    batch = {"documents": torch.eye(2).flip(0), "query_key_id": torch.tensor([3, 4]), "content_key_id": torch.tensor([21, 22])}
    with (
        adaptive_module.objective.kernel.log_tau.register_hook(lambda grad: torch.full_like(grad, torch.inf)),
        pytest.raises(RuntimeError, match="Non-finite"),
    ):
        adaptive_module.compute_training_step(batch, step=2)
    assert adaptive_module.anchor_bank.current_size == 4


def test_adaptive_step_projects_repaired_infonce_along_the_actual_kl_gradient(adaptive_module, monkeypatch):
    module = adaptive_module
    _warmup(module)
    batch = {"documents": torch.eye(2).flip(0), "query_key_id": torch.tensor([3, 4]), "content_key_id": torch.tensor([21, 22])}
    output = module.compute_training_step(batch, step=2)
    assert module.encoder.calls == 7  # retrieval + deterministic student + frozen base
    assert module.anchor_bank.current_size == 6
    assert output.memory_loss is None

    shift = module.encoder.shift
    log_tau = module.objective.kernel.log_tau
    queries = F.normalize(torch.tensor([[1.0, 0.0], [1.3, 1.0]]) + shift[:, None] * batch["documents"], dim=-1)
    primary = F.cross_entropy(queries @ batch["documents"].T / log_tau.exp(), torch.arange(2))
    # Both base queries are wrong, but the training query for row 2 is already repaired.
    repair = (0.02 + queries[0, 0] - queries[0, 1]) / 0.1
    g_shift, g_tau = torch.autograd.grad(primary, (shift, log_tau), retain_graph=True)
    g = torch.cat((g_shift, g_tau.view(1)))
    h = torch.cat((*torch.autograd.grad(repair, shift), torch.zeros(1)))
    scale = 0.30 * g.norm() / h.norm()
    assert 0 < scale < 0.25
    torch.testing.assert_close(output.retrieval_loss, primary)
    torch.testing.assert_close(output.primary_loss, primary + scale * repair)
    torch.testing.assert_close(output.loss, output.primary_loss)
    for name, value in {
        "loss/repair": repair,
        "repair/scale": scale,
        "repair/primary_norm": g.norm(),
        "repair/repair_norm": h.norm(),
        "repair/eligible_rows": torch.tensor(2),
        "repair/active_rows": torch.tensor(1),
    }.items():
        torch.testing.assert_close(output.metrics[name], value)
        assert not output.metrics[name].requires_grad

    # The repeated warmup anchors are -I. Reverse KL is zero (documents unchanged).
    student = F.normalize(torch.eye(2) + shift[:, None] * batch["documents"], dim=-1)
    kl = F.kl_div((-2 * student).log_softmax(-1), (-2 * torch.eye(2)).softmax(-1), reduction="batchmean") / 2
    torch.testing.assert_close(output.anchor_loss, kl)
    constraint = torch.cat((*torch.autograd.grad(kl, shift), torch.zeros(1)))
    update = g + scale * h
    assert update @ constraint < 0
    projected = update - (update @ constraint) * constraint / constraint.square().sum()

    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    monkeypatch.setattr(module, "optimizers", lambda: optimizer)
    monkeypatch.setattr(module, "manual_backward", lambda loss, **kwargs: loss.backward(**kwargs))
    before = torch.cat((shift, log_tau.view(1))).detach()
    stats = module._projected_optimization_step(output, batch_idx=0)
    assert stats["gradient_anchor/active"] == 1
    applied = (before - torch.cat((shift, log_tau.view(1))).detach()) / 0.1
    torch.testing.assert_close(applied, projected, atol=1e-6, rtol=1e-5)
