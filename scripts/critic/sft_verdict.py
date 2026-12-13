#!/usr/bin/env python
"""Stage-1b/Stage-2 verdict-weighted SFT wrapper around Halo's `scripts/training/sft.py`.

Adds an explicit binary cross-entropy term on the first completion token (`HOLD` vs `FAIL`) of every packed document,
so the verdict token is no longer diluted 1:200 by the trailing JSON tokens while keeping Halo's core trainer untouched.

Usage (identical to `scripts/training/sft.py`):
    HALO_VERDICT_WEIGHT=2.0 torchrun --standalone --nproc_per_node=2 scripts/critic/sft_verdict.py <config.yaml>
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812

VERDICT_WORDS: tuple[str, str] = ("HOLD", "FAIL")


def verdict_weight() -> float:
    raw = os.environ.get("HALO_VERDICT_WEIGHT", "1.0").strip()
    val = float(raw) if raw else 1.0
    if val < 0.0:
        raise ValueError(f"HALO_VERDICT_WEIGHT must be >= 0, got {val}")
    return val


def verdict_only() -> bool:
    raw = os.environ.get("HALO_VERDICT_ONLY", "").strip().lower()
    return raw in ("1", "true", "yes", "on")


def verdict_token_ids(tok: Any) -> tuple[int, int]:
    """Single-token IDs for HOLD and FAIL (same convention as `scripts/critic/eval.py:word_ids`)."""
    real_tok = getattr(tok, "tokenizer", tok)
    ids: list[int] = []
    for word in VERDICT_WORDS:
        encoded = real_tok.encode(word, add_special_tokens=False)
        if not encoded:
            raise ValueError(f"tokenizer returned no tokens for {word!r}")
        ids.append(int(encoded[0]))
    if ids[0] == ids[1]:
        raise ValueError(f"{VERDICT_WORDS[0]} and {VERDICT_WORDS[1]} share first token id {ids[0]}")
    return ids[0], ids[1]


def compute_verdict_ce(
    logits: torch.Tensor,
    labels: torch.Tensor,
    hold_id: int,
    fail_id: int,
    response_token_ids: tuple[int, ...] = (),
) -> tuple[torch.Tensor | None, int, float]:
    """Two-way HOLD-vs-FAIL cross-entropy at every packed document's first completion token.

    A position ``(b, t)`` is a document's verdict token iff:
    - ``t > 0`` (so ``logits[b, t - 1]`` predicts ``labels[b, t]``),
    - ``labels[b, t]`` is ``hold_id`` or ``fail_id``, and
    - either ``labels[b, t - 1] == -100`` (collator masks the response template), or
      ``response_token_ids`` starts a completion span at ``s = t - k`` (``labels[b, s - 1] == -100``
      and ``labels[b, s : t] == response_token_ids``, matching Halo's ``include_marker=True`` policy).

    Returns ``(ce_loss_or_None, count, accuracy)``.
    """
    if labels is None or logits is None or labels.ndim != 2 or labels.shape[1] < 2:
        return None, 0, 0.0
    prev = F.pad(labels[:, :-1], (1, 0), value=-100)
    span_start = (labels != -100) & (prev == -100)
    is_verdict = (labels == hold_id) | (labels == fail_id)
    first = span_start & is_verdict
    if response_token_ids:
        k = len(response_token_ids)
        if labels.shape[1] > k:
            marker = torch.tensor(response_token_ids, dtype=labels.dtype, device=labels.device)
            windows = labels[:, :-1].unfold(1, k, 1)
            marker_hit = span_start[:, :-k] & (windows == marker).all(dim=-1)
            after_marker = torch.zeros_like(first)
            after_marker[:, k:] = marker_hit
            first = first | (after_marker & is_verdict)
    first[:, 0] = False  # never index logits[:, -1] when t == 0
    b, t = first.nonzero(as_tuple=True)
    count = int(t.numel())
    if count == 0:
        return None, 0, 0.0
    # 2-way softmax over [HOLD, FAIL] matches `eval.py`: sigmoid(l_HOLD - l_FAIL).
    pair_logits = logits[b, t - 1][:, [hold_id, fail_id]].float()
    targets = (labels[b, t] == fail_id).long()  # 0 = HOLD, 1 = FAIL
    ce = F.cross_entropy(pair_logits, targets)
    with torch.no_grad():
        preds = pair_logits.argmax(dim=-1)
        acc = float((preds == targets).float().mean().item())
    return ce, count, acc


def make_verdict_trainer_cls(base_cls: type[Any]) -> type[Any]:
    """Return a subclass of `base_cls` that adds `HALO_VERDICT_WEIGHT * verdict_ce` on every HOLD/FAIL token."""

    class VerdictSFTTrainer(base_cls):  # type: ignore[valid-type, misc]
        LOSS_READS_LOGITS = True  # keep outputs.logits available (see halo/trainers/sft.py:126-128)

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._verdict_ids: tuple[int, int] | None = None
            self._response_token_ids: tuple[int, ...] | None = None
            self._verdict_weight: float = verdict_weight()
            self._verdict_only: bool = verdict_only()
            self._verdict_ce_sum: float = 0.0
            self._verdict_acc_sum: float = 0.0
            self._verdict_docs: int = 0
            self._eval_verdict_ce_sum: float = 0.0
            self._eval_verdict_acc_sum: float = 0.0
            self._eval_verdict_docs: int = 0
            self._verdict_seen_any: bool = False
            self._logged_loss_kwargs: bool = False

        def _pair_ids(self) -> tuple[int, int]:
            if self._verdict_ids is None:
                self._verdict_ids = verdict_token_ids(self.processing_class)
            return self._verdict_ids

        def _marker_ids(self) -> tuple[int, ...]:
            if self._response_token_ids is None:
                raw = getattr(getattr(self, "data_collator", None), "response_token_ids", None)
                self._response_token_ids = tuple(int(x) for x in raw) if raw else ()
            return self._response_token_ids

        def compute_loss(
            self,
            model: Any,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: Any = None,
        ) -> Any:
            labels = inputs.get("labels")
            loss, out = super().compute_loss(model, inputs, True, num_items_in_batch)
            if labels is not None and getattr(out, "logits", None) is not None and (
                self._verdict_weight > 0.0 or self._verdict_only or not model.training
            ):
                hold_id, fail_id = self._pair_ids()
                ce, count, acc = compute_verdict_ce(
                    out.logits, labels, hold_id, fail_id, response_token_ids=self._marker_ids()
                )
                if ce is not None and count > 0:
                    if model.training and (self._verdict_weight > 0.0 or self._verdict_only):
                        # Match HF Trainer + Halo sft.py:225-229: HF skips post-hoc `/ GA` iff `num_items_in_batch` is
                        # passed (`model_accepts_loss_kwargs=True`), so we divide verdict CE by GA in that branch only.
                        scale = (
                            max(1, int(getattr(self, "current_gradient_accumulation_steps", 1)))
                            if num_items_in_batch is not None
                            else 1
                        )
                        if not self._logged_loss_kwargs:
                            print(
                                f"[sft_verdict] model_accepts_loss_kwargs={getattr(self, 'model_accepts_loss_kwargs', None)} "
                                f"num_items_in_batch={num_items_in_batch is not None} ga_scale={scale} "
                                f"verdict_weight={self._verdict_weight} verdict_only={self._verdict_only}",
                                file=sys.stderr,
                                flush=True,
                            )
                            self._logged_loss_kwargs = True
                        if self._verdict_only:
                            w = self._verdict_weight if self._verdict_weight > 0.0 else 1.0
                            loss = (w * ce / scale).to(loss.dtype)
                        else:
                            loss = loss + (self._verdict_weight * ce / scale).to(loss.dtype)
                        self._verdict_ce_sum += float(ce.detach().item()) * count
                        self._verdict_acc_sum += acc * count
                        self._verdict_docs += count
                        self._verdict_seen_any = True
                    elif not model.training:
                        # Track held-out binary classification CE & accuracy without mutating eval_loss.
                        self._eval_verdict_ce_sum += float(ce.detach().item()) * count
                        self._eval_verdict_acc_sum += acc * count
                        self._eval_verdict_docs += count
            return (loss, out) if return_outputs else loss

        def log(self, logs: dict[str, float], *args: Any, **kwargs: Any) -> None:
            logs = dict(logs)
            if "eval_loss" in logs:
                ce_sum, acc_sum, docs = self._eval_verdict_ce_sum, self._eval_verdict_acc_sum, self._eval_verdict_docs
                self._eval_verdict_ce_sum = 0.0
                self._eval_verdict_acc_sum = 0.0
                self._eval_verdict_docs = 0
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    device = next(self.model.parameters()).device if hasattr(self, "model") else torch.device("cpu")
                    vec = torch.tensor([ce_sum, acc_sum, float(docs)], dtype=torch.float64, device=device)
                    torch.distributed.all_reduce(vec, op=torch.distributed.ReduceOp.SUM)
                    ce_sum, acc_sum, docs = float(vec[0].item()), float(vec[1].item()), int(round(vec[2].item()))
                if docs > 0:
                    logs["eval_verdict_ce"] = round(ce_sum / docs, 4)
                    logs["eval_verdict_acc"] = round(acc_sum / docs, 4)
                    logs["eval_verdict_docs"] = float(docs)
            elif self._verdict_docs > 0:
                logs["verdict_ce"] = round(self._verdict_ce_sum / self._verdict_docs, 4)
                logs["verdict_acc"] = round(self._verdict_acc_sum / self._verdict_docs, 4)
                logs["verdict_docs"] = float(self._verdict_docs)
                self._verdict_ce_sum = 0.0
                self._verdict_acc_sum = 0.0
                self._verdict_docs = 0
            elif (self._verdict_weight > 0.0 or self._verdict_only) and "loss" in logs and not self._verdict_seen_any:
                raise RuntimeError(
                    "HALO_VERDICT_WEIGHT > 0 / HALO_VERDICT_ONLY=1 but verdict_docs == 0 on the first training log step! "
                    "Check assistant_message_template and verify completions start with bare HOLD/FAIL tokens."
                )
            super().log(logs, *args, **kwargs)

    return VerdictSFTTrainer


def main() -> None:
    repo_root = str(Path(__file__).resolve().parents[2])
    training_dir = str(Path(__file__).resolve().parent.parent / "training")
    for p in (repo_root, training_dir):
        if p not in sys.path:
            sys.path.insert(0, p)

    import sft  # noqa: PLC0415

    from halo.trainers.sft import DistributedSFTTrainer  # noqa: PLC0415

    sft.DistributedSFTTrainer = make_verdict_trainer_cls(DistributedSFTTrainer)
    sft.with_distributed_teardown(sft.main)()


if __name__ == "__main__":
    main()
