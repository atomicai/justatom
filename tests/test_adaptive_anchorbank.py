from __future__ import annotations

from contextlib import contextmanager
from functools import partial

import pytest
import pytorch_lightning as L
import torch
from experiments.adaptive_anchorbank import AdaptiveAnchorBank, RankSettings, gradient_budget
from torch.utils.data import DataLoader

from justatom.processing.prime import TrainWithContrastiveProcessor
from justatom.training.config import parse_train_config
from justatom.training.job import TrainingJob

key = TrainWithContrastiveProcessor._stable_key_id


def tokenize(texts, **kwargs):
    # The document prefix must be applied on both indexing and live scoring.
    assert all(text.startswith("doc ") for text in texts)
    ids = torch.tensor([[int(text.split()[-1])] for text in texts])
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


class Encoder(torch.nn.Module):
    output_dims = 2

    def __init__(self):
        super().__init__()
        self.processor = TrainWithContrastiveProcessor(tokenizer=tokenize, queries_field="queries", pos_queries_prefix="doc")
        self.queries = torch.nn.Parameter(torch.tensor([[1.0, 0.0], [1.0, 0.0]]))
        self.positives = torch.nn.Parameter(torch.tensor([[0.0, 1.0], [1.0, 0.0]]))
        self.documents = torch.nn.Parameter(torch.tensor([[1.0, 0.0]] * 2 + [[0.0, 1.0]] * 7 + [[0.8, 0.6], [1.0, 0.0]]))
        self.disabled = False
        self.calls = []

    @contextmanager
    def disable_adapter(self):
        self.disabled = True
        try:
            yield
        finally:
            self.disabled = False

    def encode_pair(self, batch):
        if self.disabled:
            return self.queries.detach(), torch.eye(2)
        if self.training:
            return self.queries, self.positives
        # The deterministic KL view must not replace the live retrieval inputs.
        return self.queries.flip(1), self.positives.flip(1)

    def encode_queries(self, tokens):
        ids = tokens["input_ids"].flatten()
        self.calls.append((ids.tolist(), self.disabled, self.training, torch.is_grad_enabled()))
        if self.disabled:
            return torch.stack((torch.ones_like(ids), ids * 0.375), dim=1)
        return self.documents[ids]


def pairs():
    rows = [
        {"queries": query, "content": f"Candidate {i}", "chunk_id": str(i)}
        for i, query in enumerate(["Ask", " ASK ", *map(str, range(2, 11))])
    ]
    rows.append({"queries": "another", "content": "  cANDIDATE   4 ", "chunk_id": "alias"})
    return rows


def batch(first):
    rows = pairs()[first : first + 2]
    return {
        label: torch.tensor([key(row[field]) for row in rows])
        for label, field in [("doc_key_id", "chunk_id"), ("content_key_id", "content"), ("query_key_id", "queries")]
    }


def build(settings=None, rows=None, **overrides):
    cfg = parse_train_config(
        {
            "method": "atomic",
            "experiment": {"role": "ablation"},
            "model": {"dtype": "float32", "lora": {"enabled": True}},
            "memory_bank": {"enabled": False},
            "anchor_bank": {"enabled": True, "size": 8, "warmup_steps": 1, "temperature": 0.5},
            "objective": {"temperature": 0.5},
            "runtime": {"accelerator": "cpu", "precision": "32-true", "devices": 1},
            **overrides,
        }
    )
    factory = partial(AdaptiveAnchorBank.build, training_pairs=pairs() if rows is None else rows, settings=settings)
    job = TrainingJob(cfg, module_factory=factory)
    module = job.module_factory(Encoder(), job.config)
    module._lora_model = lambda: module.encoder
    return module


def test_live_winner_gradient_and_anchor_warmup():
    module = build()
    encoder = module.encoder
    warm = module.compute_training_step(batch(2), step=0)
    assert warm.anchor_loss is None
    assert not encoder.calls
    torch.testing.assert_close(warm.primary_loss, warm.retrieval_loss)
    out = module.compute_training_step(batch(0), step=1)
    assert module.anchor_bank.current_size == 4
    # Aliased queries share both positives. Alias of candidate 4 cannot consume a shortlist slot.
    assert encoder.calls == [
        (list(range(11)), True, False, False),
        (list(range(2, 10)) * 2, False, False, False),
        ([9, 9], False, False, True),
    ]
    assert encoder.training and not encoder.disabled
    assert out.metrics["repair/active_rows"] == 1
    assert out.metrics["loss/repair"].item() == pytest.approx(8.0)
    scale = out.metrics["repair/scale"]
    assert not scale.requires_grad
    assert (scale * out.metrics["repair/repair_norm"] / out.metrics["repair/primary_norm"]).item() == pytest.approx(0.05)
    assert all(p.grad is None for p in module.parameters())
    ((out.primary_loss - out.retrieval_loss) / scale).backward()
    torch.testing.assert_close(encoder.queries.grad, torch.tensor([[0.0, -4.0], [0.0, 0.0]]))
    torch.testing.assert_close(encoder.positives.grad, torch.tensor([[-10.0, 0.0], [0.0, 0.0]]))
    expected = torch.zeros_like(encoder.documents)
    expected[9] = torch.tensor([3.6, -4.8])
    torch.testing.assert_close(encoder.documents.grad, expected)
    out.anchor_loss.backward()
    torch.testing.assert_close(encoder.documents.grad, expected)


def test_changes_in_live_order_do_not_rebuild_the_frozen_index():
    module = build(RankSettings(encode_batch_size=3))
    module.compute_training_step(batch(2), step=0)
    for step, winner in [(1, 9), (2, 2)]:
        if step == 2:
            with torch.no_grad():
                module.encoder.documents[2] = torch.tensor([0.96, 0.28])
        out = module.compute_training_step(batch(0), step=step)
        (grad,) = torch.autograd.grad(out.primary_loss, module.encoder.documents)
        assert grad.norm(dim=1).nonzero().flatten().tolist() == [winner]
    assert sum(len(ids) for ids, frozen, _, _ in module.encoder.calls if frozen) == 11
    assert all(len(ids) <= 3 for ids, *_ in module.encoder.calls)


def test_ties_and_correct_order_do_not_change_infonce():
    module = build()
    module.compute_training_step(batch(2), step=0)
    with torch.no_grad():
        module.encoder.documents[9] = torch.tensor([0.0, 1.0])
    out = module.compute_training_step(batch(0), step=1)
    assert out.metrics["repair/repair_norm"] == 0
    torch.testing.assert_close(out.primary_loss, out.retrieval_loss)


@pytest.mark.parametrize("failure", ["positive", "document", "nonfinite"])
def test_failed_step_does_not_pollute_bank_or_model_mode(failure):
    module = build()
    module.compute_training_step(batch(2), step=0)
    bad = batch(0)
    if failure == "positive":
        bad["query_key_id"][0] = key("2")
    elif failure == "document":
        bad["doc_key_id"][0] = key("2")
    else:
        with torch.no_grad():
            module.encoder.documents[9, 0] = float("nan")
    with pytest.raises(ValueError):
        module.compute_training_step(bad, step=1)
    assert module.encoder.training and not module.encoder.disabled
    assert module.anchor_bank.current_size == 2


def test_too_few_negatives_after_exclusions():
    with pytest.raises(ValueError, match="eligible"):
        build(rows=pairs()[:9])


@pytest.mark.parametrize("args", [{"shortlist_size": 0}, {"temperature": 0}, {"max_norm_ratio": float("nan")}, {"max_scale": -1}])
def test_invalid_settings(args):
    with pytest.raises(ValueError):
        RankSettings(**args)


@pytest.mark.parametrize("g,h,expected", [(2.0, 20.0, 0.005), (2.0, 0.25, 0.25), (0.0, 1.0, 0.0), (0.0, 0.0, 0.0)])
def test_budget_does_not_touch_accumulated_gradients(g, h, expected):
    x = torch.nn.Parameter(torch.tensor(1.0))
    x.grad = torch.tensor(3.0)
    scale, _, _ = gradient_budget(g * x, h * x, [x], RankSettings())
    assert scale.item() == pytest.approx(expected)
    assert x.grad.item() == 3.0


def test_only_coupled_anchor_training_is_supported():
    with pytest.raises(ValueError):
        build(objective={"decoupled": True})
    with pytest.raises(ValueError):
        build(memory_bank={"enabled": True})
    with pytest.raises(ValueError):
        build(runtime={"devices": 2, "precision": "32-true"})


def test_lightning_step_updates_live_winner_but_not_unselected_documents(tmp_path):
    module = build()
    before = module.encoder.documents.detach().clone()
    trainer = L.Trainer(
        max_epochs=1,
        accelerator="cpu",
        devices=1,
        precision="32-true",
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
        default_root_dir=tmp_path,
    )
    trainer.fit(module, train_dataloaders=DataLoader([batch(2), batch(0)], batch_size=None))
    assert trainer.global_step == 2
    assert module.anchor_bank.current_size == 4
    after = module.encoder.documents.detach()
    assert after[9, 0] < before[9, 0]
    assert after[9, 1] > before[9, 1]
    torch.testing.assert_close(after[:9], before[:9])
    torch.testing.assert_close(after[10], before[10])
