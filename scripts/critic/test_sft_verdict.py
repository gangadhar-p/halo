"""CPU tests for `scripts/critic/sft_verdict.py` (no GPU, no model download)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sft_verdict as sv  # noqa: E402

HOLD_ID = 7
FAIL_ID = 9
OTHER_ID = 3


def test_packed_multi_doc_finds_only_first_completion_verdict_tokens() -> None:
    # Packed batch with 2 docs in row 0 (HOLD at t=3, FAIL at t=8) and a decoy HOLD at t=5 inside doc 1's JSON,
    # plus a t=0 HOLD in row 1 that must be ignored safely (no logits[:, -1] wrap-around).
    labels = torch.tensor(
        [
            [-100, -100, -100, HOLD_ID, OTHER_ID, HOLD_ID, -100, -100, FAIL_ID, OTHER_ID],
            [HOLD_ID, -100, -100, OTHER_ID, FAIL_ID, -100, -100, -100, HOLD_ID, OTHER_ID],
        ],
        dtype=torch.long,
    )
    # Row 0: doc1 verdict at t=3 (HOLD), doc2 verdict at t=8 (FAIL).
    # Row 1: t=0 skipped; t=3 is OTHER_ID (not HOLD/FAIL); t=4 is FAIL_ID but prev!= -100 (not first); t=8 is HOLD.
    logits = torch.zeros(2, 10, 12, requires_grad=True)
    with torch.no_grad():
        # Correct confident predictions at t-1 = 2 (HOLD), 7 (FAIL), and row 1 t-1 = 7 (HOLD)
        logits[0, 2, HOLD_ID] = 3.0
        logits[0, 2, FAIL_ID] = 0.0
        logits[0, 7, HOLD_ID] = 0.0
        logits[0, 7, FAIL_ID] = 3.0
        logits[1, 7, HOLD_ID] = 0.0
        logits[1, 7, FAIL_ID] = 3.0  # intentionally wrong -> 2/3 accuracy
        # Poison decoy positions to make sure they are NOT included in loss
        logits[0, 4, FAIL_ID] = 50.0
        logits[1, 3, HOLD_ID] = 50.0

    ce, count, acc = sv.compute_verdict_ce(logits, labels, HOLD_ID, FAIL_ID)
    assert count == 3
    assert acc == pytest.approx(2.0 / 3.0)
    assert ce is not None
    # Exact analytical CE: mean([log(1+e^-3), log(1+e^-3), log(1+e^3)])
    expected = (math.log1p(math.exp(-3.0)) * 2 + math.log1p(math.exp(3.0))) / 3.0
    assert float(ce.item()) == pytest.approx(expected, rel=1e-5)

    # Backprop must touch ONLY logits[0,2], logits[0,7], logits[1,7] on columns [HOLD_ID, FAIL_ID].
    ce.backward()
    assert logits.grad is not None
    grad_nonzero = (logits.grad.abs() > 0).nonzero(as_tuple=False).tolist()
    assert sorted(grad_nonzero) == [
        [0, 2, HOLD_ID],
        [0, 2, FAIL_ID],
        [0, 7, HOLD_ID],
        [0, 7, FAIL_ID],
        [1, 7, HOLD_ID],
        [1, 7, FAIL_ID],
    ]


def test_empty_verdict_returns_none() -> None:
    labels = torch.tensor([[-100, -100, OTHER_ID, OTHER_ID]], dtype=torch.long)
    logits = torch.zeros(1, 4, 12)
    ce, count, acc = sv.compute_verdict_ce(logits, labels, HOLD_ID, FAIL_ID)
    assert ce is None and count == 0 and acc == 0.0


def test_verdict_trainer_subclass_scales_and_logs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HALO_VERDICT_WEIGHT", "2.0")

    class FakeTok:
        def encode(self, word: str, add_special_tokens: bool = False) -> list[int]:
            return [HOLD_ID] if word == "HOLD" else [FAIL_ID]

    class FakeModel:
        training = True

    class FakeBase:
        def __init__(self) -> None:
            self.processing_class = FakeTok()
            self.current_gradient_accumulation_steps = 4
            self.logged: list[dict[str, float]] = []

        def compute_loss(
            self,
            model: object,
            inputs: dict[str, torch.Tensor],
            return_outputs: bool = False,
            num_items_in_batch: object = None,
        ) -> object:
            base_loss = torch.tensor(1.0)
            out = type("Out", (), {"logits": inputs["logits"]})()
            return (base_loss, out) if return_outputs else base_loss

        def log(self, logs: dict[str, float]) -> None:
            self.logged.append(logs)

    cls = sv.make_verdict_trainer_cls(FakeBase)
    assert cls.LOSS_READS_LOGITS is True
    trainer = cls()
    logits = torch.zeros(1, 5, 12)
    logits[0, 1, HOLD_ID] = 2.0
    labels = torch.tensor([[-100, -100, HOLD_ID, OTHER_ID, OTHER_ID]], dtype=torch.long)
    total = trainer.compute_loss(FakeModel(), {"labels": labels, "logits": logits}, num_items_in_batch=8)
    expected_ce = math.log1p(math.exp(-2.0))
    assert float(total.item()) == pytest.approx(1.0 + 2.0 * expected_ce / 4.0, rel=1e-5)
    # When num_items_in_batch is None, HF divides the returned loss by GA itself -> do not pre-divide by GA!
    total_no_kwargs = trainer.compute_loss(FakeModel(), {"labels": labels, "logits": logits})
    assert float(total_no_kwargs.item()) == pytest.approx(1.0 + 2.0 * expected_ce, rel=1e-5)
    trainer.log({"loss": 1.0})
    assert trainer.logged[0]["verdict_acc"] == 1.0
    assert trainer.logged[0]["verdict_docs"] == 2.0
    assert trainer.logged[0]["verdict_ce"] == pytest.approx(expected_ce, abs=1e-4)


def test_halo_include_marker_unmasked_response_template_packed() -> None:
    # Matches Halo's PACKED_SPAN_POLICY (include_marker=True): `<|turn>model\n` ([10, 11, 12]) is unmasked
    # immediately before HOLD/FAIL, with a decoy HOLD inside doc 1's completion body.
    m0, m1, m2 = 10, 11, 12
    labels = torch.tensor(
        [
            [-100, -100, m0, m1, m2, HOLD_ID, OTHER_ID, HOLD_ID, -100, m0, m1, m2, FAIL_ID, OTHER_ID],
        ],
        dtype=torch.long,
    )
    logits = torch.zeros(1, 14, 15, requires_grad=True)
    with torch.no_grad():
        logits[0, 4, HOLD_ID] = 4.0  # predicts pos 5 (HOLD) right after m2 at pos 4
        logits[0, 11, FAIL_ID] = 4.0  # predicts pos 12 (FAIL) right after m2 at pos 11
        logits[0, 6, FAIL_ID] = 50.0  # decoy HOLD at pos 7 must NOT enter loss

    # Without response_token_ids, marker-prefixed spans yield 0 verdict tokens
    ce0, count0, _ = sv.compute_verdict_ce(logits, labels, HOLD_ID, FAIL_ID)
    assert ce0 is None and count0 == 0

    # With Halo's response_token_ids, both packed documents match cleanly
    ce, count, acc = sv.compute_verdict_ce(logits, labels, HOLD_ID, FAIL_ID, response_token_ids=(m0, m1, m2))
    assert count == 2
    assert acc == pytest.approx(1.0)
    assert ce is not None
    assert float(ce.item()) == pytest.approx(math.log1p(math.exp(-4.0)), rel=1e-5)

    ce.backward()
    assert logits.grad is not None
    grad_nonzero = (logits.grad.abs() > 0).nonzero(as_tuple=False).tolist()
    assert sorted(grad_nonzero) == [
        [0, 4, HOLD_ID],
        [0, 4, FAIL_ID],
        [0, 11, HOLD_ID],
        [0, 11, FAIL_ID],
    ]


def test_verdict_trainer_reads_collator_marker_and_guards_eval_and_zero_docs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HALO_VERDICT_WEIGHT", "2.0")
    m0, m1, m2 = 10, 11, 12

    class FakeTok:
        def encode(self, word: str, add_special_tokens: bool = False) -> list[int]:
            return [HOLD_ID] if word == "HOLD" else [FAIL_ID]

    class FakeCollator:
        response_token_ids = [m0, m1, m2]

    class FakeBase:
        def __init__(self) -> None:
            self.processing_class = FakeTok()
            self.data_collator = FakeCollator()
            self.current_gradient_accumulation_steps = 2
            self.logged: list[dict[str, float]] = []

        def compute_loss(
            self,
            model: object,
            inputs: dict[str, torch.Tensor],
            return_outputs: bool = False,
            num_items_in_batch: object = None,
        ) -> object:
            base_loss = torch.tensor(1.0)
            out = type("Out", (), {"logits": inputs["logits"]})()
            return (base_loss, out) if return_outputs else base_loss

        def log(self, logs: dict[str, float]) -> None:
            self.logged.append(logs)

    cls = sv.make_verdict_trainer_cls(FakeBase)
    trainer = cls()
    labels = torch.tensor([[-100, m0, m1, m2, FAIL_ID, OTHER_ID]], dtype=torch.long)
    logits = torch.zeros(1, 6, 15)
    logits[0, 3, FAIL_ID] = 3.0

    # Eval mode must NOT add verdict CE (keeps eval_loss comparable to Stage-1), while logging eval_verdict_ce/acc
    eval_model = type("M", (), {"training": False})()
    eval_loss = trainer.compute_loss(eval_model, {"labels": labels, "logits": logits})
    assert float(eval_loss.item()) == pytest.approx(1.0)
    expected_ce = math.log1p(math.exp(-3.0))
    trainer.log({"eval_loss": 1.0})
    assert trainer.logged[-1]["eval_verdict_ce"] == pytest.approx(expected_ce, abs=1e-4)
    assert trainer.logged[-1]["eval_verdict_acc"] == 1.0
    assert trainer.logged[-1]["eval_verdict_docs"] == 1.0

    # First train log with 0 verdict docs must fail fast
    with pytest.raises(RuntimeError, match="verdict_docs == 0"):
        trainer.log({"loss": 1.0})

    # Train mode reads data_collator.response_token_ids and adds scaled verdict CE
    train_model = type("M", (), {"training": True})()
    train_loss = trainer.compute_loss(train_model, {"labels": labels, "logits": logits}, num_items_in_batch=4)
    assert float(train_loss.item()) == pytest.approx(1.0 + 2.0 * expected_ce / 2.0, rel=1e-5)
    trainer.log({"loss": 1.0})
    assert trainer.logged[-1]["verdict_docs"] == 1.0
    assert trainer.logged[-1]["verdict_acc"] == 1.0


def test_verdict_only_mode_replaces_completion_loss_with_pure_classification_ce(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HALO_VERDICT_ONLY", "1")
    monkeypatch.setenv("HALO_VERDICT_WEIGHT", "1.0")
    m0, m1, m2 = 10, 11, 12

    class FakeTok:
        def encode(self, word: str, add_special_tokens: bool = False) -> list[int]:
            return [HOLD_ID] if word == "HOLD" else [FAIL_ID]

    class FakeCollator:
        response_token_ids = [m0, m1, m2]

    class FakeBase:
        def __init__(self) -> None:
            self.processing_class = FakeTok()
            self.data_collator = FakeCollator()
            self.current_gradient_accumulation_steps = 4
            self.logged: list[dict[str, float]] = []

        def compute_loss(
            self,
            model: object,
            inputs: dict[str, torch.Tensor],
            return_outputs: bool = False,
            num_items_in_batch: object = None,
        ) -> object:
            base_loss = torch.tensor(9.99)  # huge completion loss must be replaced, not added!
            out = type("Out", (), {"logits": inputs["logits"]})()
            return (base_loss, out) if return_outputs else base_loss

        def log(self, logs: dict[str, float]) -> None:
            self.logged.append(logs)

    trainer = sv.make_verdict_trainer_cls(FakeBase)()
    labels = torch.tensor([[-100, m0, m1, m2, HOLD_ID, OTHER_ID]], dtype=torch.long)
    logits = torch.zeros(1, 6, 15)
    logits[0, 3, HOLD_ID] = 2.5
    expected_ce = math.log1p(math.exp(-2.5))
    train_loss = trainer.compute_loss(
        type("M", (), {"training": True})(), {"labels": labels, "logits": logits}, num_items_in_batch=4
    )
    assert float(train_loss.item()) == pytest.approx(expected_ce / 4.0, rel=1e-5)
    trainer.log({"loss": float(train_loss.item())})
    assert trainer.logged[-1]["verdict_ce"] == pytest.approx(expected_ce, abs=1e-4)
    assert trainer.logged[-1]["verdict_acc"] == 1.0




