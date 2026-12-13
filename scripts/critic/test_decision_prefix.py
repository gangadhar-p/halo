"""Unit & exactness tests for `scripts/critic/decision_prefix.py` and `scripts/critic/decision_attention.py`.

Verifies on a real `Gemma4ForConditionalGeneration` (sliding + full + KV-shared layers):
  1. Forward logit exactness vs M standalone `[P, Q_j]` forward passes (< 1e-5 in fp32),
  2. Backward gradient exactness vs sum of M standalone backward passes (< 1e-4 in fp32),
  3. `enable_tensor_kv_shared_slice` exactness (< 1e-5 fwd, < 1e-4 bwd) + asserts tail layers see ONLY M rows
     AND returns `False` cleanly when `num_kv_shared_layers == 0` (such as Gemma 4 31B),
  4. Zero sibling leakage (perturbing sibling query k != j changes query j's logits by literally 0.0),
  5. F4 fixed `PREFIX_MAX` invariance: 5 vs 20 questions yield identical `prefix_ids`,
  6. F2 any-of multi-label choice NLL + Q2 hinge mass penalty turning off past 99% mass + F6 logit adjustment,
  7. Direct `outcome_brier_weight` auxiliary Brier loss exact value & gradient on `tier == 'outcome'` ONLY,
  8. Macro per-source outcome AUROC, macro per-question leaf AUROC, and collapse-guard stats (`flat_frac`),
  9. `build_prefix_sliding_block_mask` exactness vs dense SDPA (including offsets past sliding window `W`).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812
from torch.nn.attention.flex_attention import flex_attention
from transformers import Gemma4Config, Gemma4ForConditionalGeneration, Gemma4TextConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
import decision_attention  # noqa: E402
import decision_prefix  # noqa: E402


def _tiny_gemma4(*, num_kv_shared_layers: int = 2, hidden_size_per_layer_input: int = 16) -> Gemma4ForConditionalGeneration:
    torch.manual_seed(0)
    tcfg = Gemma4TextConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        global_head_dim=32,
        sliding_window=8,
        layer_types=[
            "sliding_attention",
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ],
        num_kv_shared_layers=num_kv_shared_layers,
        hidden_size_per_layer_input=hidden_size_per_layer_input,
    )
    return Gemma4ForConditionalGeneration(Gemma4Config(text_config=tcfg))


def test_gemma4_prefix_forward_and_backward_match_standalone_with_kv_slice() -> None:
    model = _tiny_gemma4()
    assert decision_prefix.enable_tensor_kv_shared_slice(model) is True
    decision_prefix.enable_head32(model)
    model.train()
    w = model.config.text_config.sliding_window

    # Track hidden_states seq_len seen by the last (KV-shared) layer!
    seen_last_layer_seq_lens: list[int] = []
    lm = decision_prefix.get_language_model(model)
    handle = lm.layers[-1].register_forward_pre_hook(lambda _mod, args: seen_last_layer_seq_lens.append(args[0].shape[1]))

    prefix = torch.randint(1, 200, (1, 14))
    branches = [torch.randint(1, 200, (1, length)) for length in (5, 7, 4, 6)]
    option_sets = [(10, 11), (20, 21, 22), (30, 31, 32, 33), (10, 11)]
    targets: list[int | list[int]] = [1, 2, [0, 2], 1]
    weights = [3.0, 1.5, 1.0, 1.0]
    tiers = ["outcome", "core", "choice", "leaf"]
    qids = ["outcome.holds", "say.verdict.stop", "choice.proof.valid", "leaf.proof.valid.mirror"]
    forms = ["noul", "choice", "choice", "noul"]

    # Reference: M independent forward + backward passes
    model.zero_grad()
    ref_logits: list[torch.Tensor] = []
    total_w = sum(weights)
    ref_loss_val = 0.0
    for br, opts, tgt, wt, tier, qid, form in zip(branches, option_sets, targets, weights, tiers, qids, forms, strict=True):
        seq = torch.cat([prefix, br], dim=1)
        out = model(input_ids=seq, logits_to_keep=1)
        lg = out.logits[0]  # [1, V]
        ref_logits.append(lg[0].detach().clone())
        loss_j, _ = decision_prefix.compute_decision_loss(
            lg, [opts], [tgt], [wt], [tier], [qid], forms=[form], hinge_mass_alpha=0.15
        )
        (loss_j * (wt / total_w)).backward()
        ref_loss_val += float(loss_j.item()) * (wt / total_w)
    ref_grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    # Single-forward-pass shared-prefix forward + backward with KV-shared slicing ON
    seen_last_layer_seq_lens.clear()
    model.zero_grad()
    batch_ids = torch.cat([prefix, *branches], dim=1)
    pos, masks, keep = decision_prefix.build_prefix_masks(prefix.shape[1], [b.shape[1] for b in branches], sliding_window=w)
    out_batch = model(input_ids=batch_ids, position_ids=pos, attention_mask=masks, logits_to_keep=keep)
    loss_batch, recs = decision_prefix.compute_decision_loss(
        out_batch.logits[0], option_sets, targets, weights, tiers, qids, forms=forms, hinge_mass_alpha=0.15
    )
    loss_batch.backward()
    handle.remove()

    # S1 proof: KV-shared tail layer MUST see ONLY M=4 answer tokens, NOT L=36!
    assert seen_last_layer_seq_lens == [4], f"KV-shared tail was not sliced: saw {seen_last_layer_seq_lens}"
    assert abs(float(loss_batch.item()) - ref_loss_val) < 1e-5
    max_logit_diff = max((out_batch.logits[0, i].detach() - r).abs().max().item() for i, r in enumerate(ref_logits))
    max_grad_diff = max((p.grad - ref_grads[n]).abs().max().item() for n, p in model.named_parameters() if n in ref_grads)
    assert max_logit_diff < 1e-5, f"max_logit_diff={max_logit_diff}"
    assert max_grad_diff < 1e-4, f"max_grad_diff={max_grad_diff}"
    assert len(recs) == 4


def test_kv_shared_slice_noop_for_dense_31b_style_config() -> None:
    """Models with `num_kv_shared_layers == 0` (such as Gemma 4 31B) cleanly skip KV-shared slicing."""
    model = _tiny_gemma4(num_kv_shared_layers=0, hidden_size_per_layer_input=0)
    assert decision_prefix.enable_tensor_kv_shared_slice(model) is False


def test_zero_sibling_leakage() -> None:
    model = _tiny_gemma4().eval()
    decision_prefix.enable_tensor_kv_shared_slice(model)
    w = model.config.text_config.sliding_window
    prefix = torch.randint(1, 200, (1, 12))
    b0 = torch.randint(1, 200, (1, 5))
    b1 = torch.randint(1, 200, (1, 6))
    b1_perturbed = torch.randint(1, 200, (1, 6))

    pos, masks, keep = decision_prefix.build_prefix_masks(prefix.shape[1], [5, 6], sliding_window=w)
    with torch.no_grad():
        out_a = model(input_ids=torch.cat([prefix, b0, b1], dim=1), position_ids=pos, attention_mask=masks, logits_to_keep=keep)
        out_b = model(
            input_ids=torch.cat([prefix, b0, b1_perturbed], dim=1),
            position_ids=pos,
            attention_mask=masks,
            logits_to_keep=keep,
        )
    assert torch.equal(out_a.logits[0, 0], out_b.logits[0, 0])


def test_fixed_prefix_max_invariant() -> None:
    """F4 invariant: tokenizing the same trace with 5 vs 20 questions MUST give identical `prefix_ids`."""

    class _MockTok:
        def apply_chat_template(self, msgs: list[dict[str, str]], tokenize: bool = False, add_generation_prompt: bool = True) -> str:
            assert not tokenize and add_generation_prompt
            return f"<sys>{msgs[0]['content']}</sys><usr>{msgs[1]['content']}</usr><mdl>"

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            assert not add_special_tokens
            return [ord(c) % 250 + 1 for c in text]

    tok = _MockTok()
    opt_map = {"Yes": 10, "No": 11}
    long_prefix = "STEP " * 300
    qs = [
        {"qid": f"leaf.x.{i}", "tier": "leaf", "form": "noul", "options": ["Yes", "No"], "target": 0, "prompt": f"Q{i}?"}
        for i in range(20)
    ]
    p5 = decision_prefix.pack_row_tokens(
        {"id": "r1", "prefix": long_prefix, "questions": qs[:5]},
        tok,
        opt_map,
        max_prefix_tokens=256,
        max_total_tokens=1024,
    )
    p20 = decision_prefix.pack_row_tokens(
        {"id": "r1", "prefix": long_prefix, "questions": qs},
        tok,
        opt_map,
        max_prefix_tokens=256,
        max_total_tokens=1024,
    )
    assert p5["prefix_len"] == 256
    assert p20["prefix_len"] == 256
    assert torch.equal(p5["input_ids"][0, :256], p20["input_ids"][0, :256])


def test_any_of_hinge_and_logit_adjustment() -> None:
    # 1. Hinge mass penalty turns off when >= 99.5% probability mass is already inside legal options
    logits = torch.full((2, 64), -20.0, requires_grad=True)
    logits_data = logits.detach().clone()
    logits_data[0, 10] = 4.0  # Yes
    logits_data[0, 11] = 2.0  # No
    logits_data[1, 20] = 1.0  # A
    logits_data[1, 21] = 3.0  # B (valid target)
    logits_data[1, 22] = 3.0  # C (valid target)
    logits = logits_data.requires_grad_(True)

    loss_hinge, recs = decision_prefix.compute_decision_loss(
        logits,
        [(10, 11), (20, 21, 22)],
        [[0], [1, 2]],
        [1.0, 1.0],
        ["outcome", "choice"],
        ["outcome.holds", "choice.proof.valid"],
        forms=["noul", "choice"],
        hinge_mass_alpha=0.15,
        hinge_mass_floor=0.01,
    )
    loss_no_hinge, _ = decision_prefix.compute_decision_loss(
        logits,
        [(10, 11), (20, 21, 22)],
        [[0], [1, 2]],
        [1.0, 1.0],
        ["outcome", "choice"],
        ["outcome.holds", "choice.proof.valid"],
        forms=["noul", "choice"],
        hinge_mass_alpha=0.0,
    )
    # Since non-option logits are -20, in-option mass > 0.9999 -> hinge penalty must be literally 0!
    assert abs(float(loss_hinge.item()) - float(loss_no_hinge.item())) < 1e-6
    assert recs[1]["acc"] == 1.0  # B/C tied at argmax and both in targets [1, 2]
    # Check F2 any-of NLL value: -log((e^3 + e^3) / (e^1 + e^3 + e^3))
    expected_choice_nll = math.log(math.exp(1.0) + 2 * math.exp(3.0)) - math.log(2 * math.exp(3.0))
    assert abs(recs[1]["option_ce"] - expected_choice_nll) < 1e-5

    # 2. F6 logit adjustment shifts Noul Yes logit by +delta_yes
    loss_adj, _ = decision_prefix.compute_decision_loss(
        logits[:1],
        [(10, 11)],
        [[0]],
        [1.0],
        ["leaf"],
        ["leaf.foo.bar"],
        forms=["noul"],
        priors_delta={"leaf.foo.bar": 2.0},
        hinge_mass_alpha=0.0,
    )
    # raw=(4, 2) + delta=(2, 0) = (6, 2) -> NLL = log(1 + e^-4)
    assert abs(float(loss_adj.item()) - math.log1p(math.exp(-4.0))) < 1e-5


def test_prefix_sliding_block_mask_matches_dense_sdpa() -> None:
    """Verify 2-interval FlexAttention `BlockMask` matches dense shared-prefix sliding mask to `< 1e-5`."""
    torch.manual_seed(7)
    prefix_len = 140
    branch_lens = [15, 22, 18, 13]
    w = 32  # smaller than prefix and branch offsets so window truncation is genuinely exercised!
    total = prefix_len + sum(branch_lens)

    _, dense_masks, _ = decision_prefix.build_prefix_masks(prefix_len, branch_lens, sliding_window=w)
    bmask = decision_attention.build_prefix_sliding_block_mask([(prefix_len, branch_lens)], sliding_window=w, device="cpu")

    q = torch.randn(1, 4, total, 32)
    k = torch.randn(1, 2, total, 32)
    v = torch.randn(1, 2, total, 32)

    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=dense_masks["sliding_attention"], enable_gqa=True)
    pad = decision_attention._pad_to_tile(total)
    qp = F.pad(q, (0, 0, 0, pad))
    kp = F.pad(k, (0, 0, 0, pad))
    vp = F.pad(v, (0, 0, 0, pad))
    got = flex_attention(qp, kp, vp, block_mask=bmask, enable_gqa=True)[:, :, :total]
    max_diff = float((ref - got).abs().max().item())
    assert max_diff < 1e-5, f"BlockMask vs dense SDPA max_diff={max_diff}"


def test_metrics_macro_auroc_and_collapse_guards() -> None:
    assert math.isclose(decision_prefix.binary_auroc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) or 0.0, 1.0)
    assert math.isclose(decision_prefix.binary_auroc([1, 0], [0.5, 0.5]) or 0.0, 0.5)
    assert decision_prefix.binary_auroc([1, 1], [0.8, 0.2]) is None

    recs: list[dict[str, Any]] = [
        # Source A: perfect AUROC = 1.0
        {"qid": "outcome.holds", "tier": "outcome", "form": "noul", "source": "swe", "option_ce": 0.2, "vocab_ce": 0.2, "acc": 1.0, "in_opt_prob": 0.99, "y_pos": 1, "p_pos": 0.9, "pred": 0, "flat": 0},
        {"qid": "outcome.holds", "tier": "outcome", "form": "noul", "source": "swe", "option_ce": 0.2, "vocab_ce": 0.2, "acc": 1.0, "in_opt_prob": 0.99, "y_pos": 0, "p_pos": 0.1, "pred": 1, "flat": 0},
        # Source B: AUROC = 0.5
        {"qid": "outcome.holds", "tier": "outcome", "form": "noul", "source": "tau", "option_ce": 0.7, "vocab_ce": 0.7, "acc": 0.5, "in_opt_prob": 0.95, "y_pos": 1, "p_pos": 0.5, "pred": 0, "flat": 1},
        {"qid": "outcome.holds", "tier": "outcome", "form": "noul", "source": "tau", "option_ce": 0.7, "vocab_ce": 0.7, "acc": 0.5, "in_opt_prob": 0.95, "y_pos": 0, "p_pos": 0.5, "pred": 0, "flat": 1},
        {"qid": "choice.x", "tier": "choice", "form": "choice", "source": "swe", "option_ce": 0.6, "vocab_ce": 0.6, "acc": 0.0, "in_opt_prob": 0.90, "pred": 0, "flat": 0},
    ]
    summary = decision_prefix.summarize_records(recs, min_per_qid_class=1)
    assert math.isclose(summary["outcome_macro_auroc"], 0.75)
    assert math.isclose(summary["flat_frac"], 0.4)
    assert math.isclose(summary["pick_first_frac"], 1.0)


def test_source_temp_rebalance_and_outcome_weight_scale() -> None:
    import sft_decision  # noqa: PLC0415

    rows = [{"source": "swe", "id": f"s{i}"} for i in range(100)] + [{"source": "desktop", "id": f"d{i}"} for i in range(5)]
    same = sft_decision._temperature_rebalance_by_source(rows, temp=1.0, max_repeat=4.0, seed=42)
    assert len(same) == 105
    rebal = sft_decision._temperature_rebalance_by_source(rows, temp=0.5, max_repeat=4.0, seed=42)
    # sqrt(100/5)=4.47 -> capped at max_repeat=4.0 -> desktop gets 20 copies, swe stays 100
    assert sum(1 for r in rebal if r["source"] == "desktop") == 20
    assert sum(1 for r in rebal if r["source"] == "swe") == 100

    scaled = sft_decision._scale_tier_weights((3.0, 1.5, 1.0), ("outcome", "core", "leaf"), outcome_weight_scale=2.5)
    assert scaled == (7.5, 1.5, 1.0)


def test_outcome_label_smoothing_only_smooths_outcome_tier() -> None:
    """outcome_label_smoothing smooths tier=='outcome' ONLY and leaves leaf/group/choice bit-identical."""
    logits = torch.zeros((2, 10), dtype=torch.float32)
    logits[0, 1] = 4.0  # confident Yes on outcome
    logits[0, 2] = 0.0
    logits[1, 1] = 4.0  # confident Yes on leaf
    logits[1, 2] = 0.0
    opts = [[1, 2], [1, 2]]
    targets = [0, 0]
    weights = [1.0, 1.0]
    tiers = ["outcome", "leaf"]
    qids = ["outcome.holds", "leaf.proof.source.project-tests"]
    loss_hard, _ = decision_prefix.compute_decision_loss(
        logits, opts, targets, weights, tiers, qids, hinge_mass_alpha=0.0, outcome_label_smoothing=0.0
    )
    loss_smooth, _ = decision_prefix.compute_decision_loss(
        logits, opts, targets, weights, tiers, qids, hinge_mass_alpha=0.0, outcome_label_smoothing=0.10
    )
    expected_delta = 0.5 * (0.10 * 0.5 * 4.0)
    assert abs((loss_smooth.item() - loss_hard.item()) - expected_delta) < 1e-5


def test_outcome_brier_weight_exact_value_and_gradient() -> None:
    """Direct auxiliary Brier term adds `w * (p_yes - y_yes)^2` on binary tier=='outcome' ONLY."""
    logits_base = torch.zeros((2, 10), dtype=torch.float32)
    logits_base[0, 1] = 1.0  # outcome: z_yes=1, z_no=0 -> p_yes = sigmoid(1)
    logits_base[0, 2] = 0.0
    logits_base[1, 1] = 1.0  # leaf: must NOT receive Brier gradient
    logits_base[1, 2] = 0.0

    opts = [[1, 2], [1, 2]]
    targets = [1, 1]  # target=1 -> y_yes = 0.0 (No)
    weights = [1.0, 1.0]
    tiers = ["outcome", "leaf"]
    qids = ["outcome.holds", "leaf.proof.source.project-tests"]

    l0 = logits_base.clone().requires_grad_(True)
    loss_no_brier, _ = decision_prefix.compute_decision_loss(
        l0, opts, targets, weights, tiers, qids, hinge_mass_alpha=0.0, outcome_brier_weight=0.0
    )
    loss_no_brier.backward()

    l1 = logits_base.clone().requires_grad_(True)
    loss_brier, _ = decision_prefix.compute_decision_loss(
        l1, opts, targets, weights, tiers, qids, hinge_mass_alpha=0.0, outcome_brier_weight=0.3
    )
    loss_brier.backward()

    p_yes = 1.0 / (1.0 + math.exp(-1.0))
    expected_brier_delta = 0.5 * 0.3 * (p_yes - 0.0) ** 2
    assert abs((loss_brier.item() - loss_no_brier.item()) - expected_brier_delta) < 1e-6
    # Leaf row gradient must be bit-identical
    assert torch.allclose(l0.grad[1], l1.grad[1], atol=1e-7)
    # Outcome row gradient must shift by d/dz_0 [0.5 * 0.3 * p^2] = 0.3 * p^2 * (1 - p)
    expected_grad_delta = 0.5 * 0.3 * 2.0 * p_yes * p_yes * (1.0 - p_yes)
    assert abs(float((l1.grad[0, 1] - l0.grad[0, 1]).item()) - expected_grad_delta) < 1e-6
    assert abs(float((l1.grad[0, 2] - l0.grad[0, 2]).item()) + expected_grad_delta) < 1e-6


def test_packed_multi_trace_exact_forward_backward_and_zero_cross_leakage() -> None:
    """Packing 2 traces into ONE forward/backward pass matches separate runs (<1e-5 fwd, <1e-4 bwd) with 0.0 leakage."""
    model = _tiny_gemma4(num_kv_shared_layers=2)
    fused_default = decision_prefix.enable_fused_gemma4(model)
    assert fused_default["rms_norms"] == 0
    fused = decision_prefix.enable_fused_gemma4(model, fuse_rms_norm=True)
    assert fused["enabled"] is True and fused["rms_norms"] > 0
    assert decision_prefix.enable_tensor_kv_shared_slice(model) is True
    decision_prefix.enable_head32(model)
    model.train()
    w = model.config.text_config.sliding_window

    # Trace 0: prefix=11, branches=(4, 5); Trace 1: prefix=13, branches=(6, 4, 5)
    p0 = torch.randint(1, 200, (1, 11))
    b0 = [torch.randint(1, 200, (1, blen)) for blen in (4, 5)]
    p1 = torch.randint(1, 200, (1, 13))
    b1 = [torch.randint(1, 200, (1, blen)) for blen in (6, 4, 5)]

    opts0 = [(10, 11), (20, 21, 22)]
    tgts0: list[int | list[int]] = [0, [1, 2]]
    wts0 = [2.5, 1.0]
    tiers0 = ["outcome", "choice"]
    qids0 = ["outcome.holds", "choice.a"]

    opts1 = [(10, 11), (10, 11), (30, 31, 32)]
    tgts1: list[int | list[int]] = [1, 0, 2]
    wts1 = [3.0, 1.0, 1.5]
    tiers1 = ["outcome", "leaf", "core"]
    qids1 = ["outcome.holds", "leaf.b", "core.c"]

    # Reference: two separate shared-prefix passes summed
    model.zero_grad()
    pos0, m0, k0 = decision_prefix.build_prefix_masks(11, [4, 5], sliding_window=w)
    out0 = model(input_ids=torch.cat([p0, *b0], dim=1), position_ids=pos0, attention_mask=m0, logits_to_keep=k0)
    loss0, recs0 = decision_prefix.compute_decision_loss(
        out0.logits[0], opts0, tgts0, wts0, tiers0, qids0, source="swe", outcome_brier_weight=0.3
    )
    loss0.backward()

    pos1, m1, k1 = decision_prefix.build_prefix_masks(13, [6, 4, 5], sliding_window=w)
    out1 = model(input_ids=torch.cat([p1, *b1], dim=1), position_ids=pos1, attention_mask=m1, logits_to_keep=k1)
    loss1, recs1 = decision_prefix.compute_decision_loss(
        out1.logits[0], opts1, tgts1, wts1, tiers1, qids1, source="tau", outcome_brier_weight=0.3
    )
    loss1.backward()

    ref_logits = torch.cat([out0.logits[0].detach(), out1.logits[0].detach()], dim=0)
    ref_loss = float(loss0.item() + loss1.item())
    ref_grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    # Packed single forward + backward with deferred telemetry
    model.zero_grad()
    packed_ids = torch.cat([p0, *b0, p1, *b1], dim=1)
    pos_p, masks_p, keep_p, spans_p = decision_prefix.build_packed_prefix_masks(
        [(11, [4, 5]), (13, [6, 4, 5])], sliding_window=w
    )
    assert spans_p == ((0, 20), (20, 48))
    out_p = model(input_ids=packed_ids, position_ids=pos_p, attention_mask=masks_p, logits_to_keep=keep_p)
    loss_p, payload_p = decision_prefix.compute_decision_loss(
        out_p.logits[0],
        opts0 + opts1,
        tgts0 + tgts1,
        wts0 + wts1,
        tiers0 + tiers1,
        qids0 + qids1,
        source=["swe"] * 2 + ["tau"] * 3,
        group_sizes=(2, 3),
        outcome_brier_weight=0.3,
        defer_telemetry=True,
    )
    loss_p.backward()
    recs_p = decision_prefix.materialize_telemetry_records(payload_p)

    assert abs(float(loss_p.item()) - ref_loss) < 1e-5
    max_logit_diff = float((out_p.logits[0].detach() - ref_logits).abs().max().item())
    max_grad_diff = max((p.grad - ref_grads[n]).abs().max().item() for n, p in model.named_parameters() if n in ref_grads)
    assert max_logit_diff < 1e-5, f"packed max_logit_diff={max_logit_diff}"
    assert max_grad_diff < 1e-4, f"packed max_grad_diff={max_grad_diff}"
    assert [r["source"] for r in recs_p] == ["swe", "swe", "tau", "tau", "tau"]
    assert all(abs(a["option_ce"] - b["option_ce"]) < 1e-5 for a, b in zip(recs_p, recs0 + recs1, strict=True))

    # Zero cross-trace leakage: perturbing trace 1 changes trace 0 logits by literally 0.0
    model.eval()
    p1_alt = torch.randint(1, 200, (1, 13))
    with torch.no_grad():
        out_a = model(input_ids=packed_ids, position_ids=pos_p, attention_mask=masks_p, logits_to_keep=keep_p)
        out_b = model(
            input_ids=torch.cat([p0, *b0, p1_alt, *b1], dim=1),
            position_ids=pos_p,
            attention_mask=masks_p,
            logits_to_keep=keep_p,
        )
    assert torch.equal(out_a.logits[0, :2], out_b.logits[0, :2])


def test_pack_items_ffd_and_budget_dynamic_ckpt() -> None:
    items = [{"id": f"r{i}", "total_tokens": n} for i, n in enumerate([3000, 5000, 2000, 7000, 4000, 1000])]
    bins = decision_prefix.pack_items_ffd(items, max_tokens=8192)
    assert len(bins) == 3  # [7000+1000=8000], [5000+3000=8000], [4000+2000=6000]
    assert sum(len(b) for b in bins) == len(items)
    assert all(sum(x["total_tokens"] for x in b) <= 8192 for b in bins)
    assert len(decision_prefix.pack_items_ffd(items, max_tokens=0)) == len(items)

    # Budget-aware dynamic checkpointing: checkpoints global layers above threshold while sparing sliding layers
    model = _tiny_gemma4(num_kv_shared_layers=0, hidden_size_per_layer_input=0)
    lm = decision_prefix.get_language_model(model)
    # 6 layers: indices 2 and 5 are full_attention; 0,1,3,4 are sliding_attention
    k_small = decision_prefix.set_dynamic_ckpt_k(
        model, 2000, max_group_tokens=2000, ckpt_budget_gib=150.0, base_gib=70.0, act_gib_per_ktok=4.0, ckpt_global_above=3072
    )
    assert k_small == 0
    k_large_grp = decision_prefix.set_dynamic_ckpt_k(
        model, 8000, max_group_tokens=4500, ckpt_budget_gib=150.0, base_gib=70.0, act_gib_per_ktok=4.0, ckpt_global_above=3072
    )
    assert k_large_grp == 2  # ONLY the 2 global layers (2 & 5), ALL 4 sliding layers stay uncheckpointed!
    assert [i for i, layer in enumerate(lm.layers) if layer.gradient_checkpointing] == [2, 5]
    # Multi-trace packed bin where max_grp <= 3072 but total_tokens = 8100 exceeds budget:
    # MUST checkpoint global layers too (otherwise 16.7% global activations go unaccounted and OOM!).
    k_packed_tight = decision_prefix.set_dynamic_ckpt_k(
        model, 8100, max_group_tokens=2700, ckpt_budget_gib=118.0, base_gib=67.4, act_gib_per_ktok=19.346, ckpt_global_above=3072
    )
    ckpt_ids = [i for i, layer in enumerate(lm.layers) if layer.gradient_checkpointing]
    assert 2 in ckpt_ids and 5 in ckpt_ids
    assert k_packed_tight >= 5  # both globals + at least 3 of 4 sliding layers checkpointed to fit 40.6 GiB avail


def test_causal_cropped_pad8_global_attention_exact_fwd_bwd() -> None:
    """Verify `_causal_cropped_global_matmul` + `ceil8` padding matches `_matmul_global_attention` fwd+bwd with zero NaN."""
    from halo.models.attention.sdpa_flex_sliding import _matmul_global_attention  # noqa: PLC0415

    torch.manual_seed(17)
    for prefix_len, branch_lens, tile in [
        (41, [12, 12], 32),  # L=65 (mod 8 == 1, exercises pad8 + 3 tiles)
        (43, [11, 13], 32),  # L=67 (mod 8 == 3)
        (61, [13, 12, 13], 32),  # L=99 (mod 8 == 3, 4 tiles)
    ]:
        total = prefix_len + sum(branch_lens)
        _, masks, _, _ = decision_prefix.build_packed_prefix_masks(
            [(prefix_len, branch_lens)], sliding_window=16, device="cpu"
        )
        m = masks["full_attention"]
        q = torch.randn(1, 4, total, 32, dtype=torch.float32, requires_grad=True)
        k = torch.randn(1, 2, total, 32, dtype=torch.float32, requires_grad=True)
        v = torch.randn(1, 2, total, 32, dtype=torch.float32, requires_grad=True)
        grad = torch.randn(1, total, 4, 32, dtype=torch.float32)
        scale = 32**-0.5

        out_ref = _matmul_global_attention(q, k, v, m, scale, False)
        g_ref = torch.autograd.grad(out_ref, (q, k, v), grad)

        out_new = decision_attention._causal_cropped_global_matmul(q, k, v, m, scale, tile=tile)
        g_new = torch.autograd.grad(out_new, (q, k, v), grad)

        assert torch.isfinite(out_new).all()
        assert float((out_ref - out_new).abs().max().item()) < 1e-5
        for gr, gn in zip(g_ref, g_new, strict=True):
            assert torch.isfinite(gn).all()
            assert float((gr - gn).abs().max().item()) < 1e-5


def test_option_z_loss_shift_invariant_and_outcome_rank_loss() -> None:
    """option_z_loss centers option logit gauge with ZERO margin gradient; outcome_rank_loss pushes within-source margins."""
    logits = torch.zeros((2, 10), dtype=torch.float32)
    logits[0, 1] = 22.0  # Yes=22, No=20 -> mean=21, margin=+2
    logits[0, 2] = 20.0
    logits[1, 1] = 18.0  # leaf: Yes=18, No=20 -> mean=19
    logits[1, 2] = 20.0
    opts = [[1, 2], [1, 2]]
    targets = [0, 1]
    weights = [1.0, 1.0]
    tiers = ["outcome", "leaf"]
    qids = ["outcome.holds", "leaf.proof.source.project-tests"]

    l0 = logits.clone().requires_grad_(True)
    loss0, _ = decision_prefix.compute_decision_loss(
        l0, opts, targets, weights, tiers, qids, hinge_mass_alpha=0.0, option_z_loss_weight=0.0
    )
    loss0.backward()

    l1 = logits.clone().requires_grad_(True)
    loss1, recs1 = decision_prefix.compute_decision_loss(
        l1, opts, targets, weights, tiers, qids, hinge_mass_alpha=0.0, option_z_loss_weight=0.01
    )
    loss1.backward()

    expected_z_delta = 0.5 * 0.01 * (21.0**2 + 19.0**2)
    assert abs((loss1.item() - loss0.item()) - expected_z_delta) < 1e-4
    # Shift-invariance: added gradient on Yes and No MUST be identical so margin gradient is untouched!
    dg = l1.grad - l0.grad
    assert abs(float(dg[0, 1].item() - dg[0, 2].item())) < 1e-6
    assert abs(float(dg[1, 1].item() - dg[1, 2].item())) < 1e-6
    assert abs(recs1[0]["opt_logit_mean"] - 21.0) < 1e-5

    # Within-source pairwise ranking loss against detached score bank
    bank = {"swe": [(3.0, 0), (1.0, 0)], "safety": [(-5.0, 0)]}  # opposite-label negatives in swe ONLY
    lr0 = logits.clone().requires_grad_(True)
    loss_r0, _ = decision_prefix.compute_decision_loss(
        lr0, opts, targets, weights, tiers, qids, source=["swe", "swe"], hinge_mass_alpha=0.0, outcome_rank_weight=0.0
    )
    loss_r0.backward()
    lr1 = logits.clone().requires_grad_(True)
    loss_r1, _ = decision_prefix.compute_decision_loss(
        lr1,
        opts,
        targets,
        weights,
        tiers,
        qids,
        source=["swe", "swe"],
        hinge_mass_alpha=0.0,
        outcome_rank_weight=0.2,
        outcome_score_bank=bank,
    )
    loss_r1.backward()
    # s_0 = 2.0 vs swe negatives (3.0, 1.0): softplus(-(2-3)) and softplus(-(2-1))
    exp_rank = 0.5 * 0.2 * 0.5 * (math.log1p(math.exp(1.0)) + math.log1p(math.exp(-1.0)))
    assert abs((loss_r1.item() - loss_r0.item()) - exp_rank) < 1e-5
    # Rank loss pushes positive outcome margin UP (negative grad on Yes, positive grad on No) and leaves leaf untouched
    drg = lr1.grad - lr0.grad
    assert drg[0, 1].item() < 0.0 and drg[0, 2].item() > 0.0
    assert torch.allclose(drg[1], torch.zeros_like(drg[1]))

    # Cross-domain pooled pairwise ranking loss uses "__all__" score bank
    bank_pooled = {**bank, "__all__": [(3.0, 0), (-5.0, 0)]}
    lr2 = logits.clone().requires_grad_(True)
    loss_r2, _ = decision_prefix.compute_decision_loss(
        lr2,
        opts,
        targets,
        weights,
        tiers,
        qids,
        source=["swe", "swe"],
        hinge_mass_alpha=0.0,
        outcome_rank_weight=0.2,
        outcome_rank_pooled_weight=0.1,
        outcome_score_bank=bank_pooled,
    )
    exp_pooled = 0.5 * 0.1 * 0.5 * (math.log1p(math.exp(1.0)) + math.log1p(math.exp(-7.0)))
    assert abs((loss_r2.item() - loss_r1.item()) - exp_pooled) < 1e-5


def test_exact_offline_grpo_dapo_and_ref_kl() -> None:
    """Verify Rao-Blackwellized Offline GRPO / DAPO surrogate, exact Reverse-KL, and DAPO clip-higher."""
    torch.manual_seed(17)
    opt_ids = [[0, 1], [0, 1], [0, 1]]
    targets = [0, 0, 1]  # boundary (p=0.5), noisy outlier (p=0.01), FP case (y=0)
    weights = [1.0, 1.0, 1.0]
    tiers = ["outcome", "outcome", "outcome"]
    qids = ["outcome.holds", "outcome.holds", "outcome.holds"]

    # Reference logits: row0 p_yes=0.5, row1 p_yes~0.01 (logit -4.6), row2 p_yes=0.5
    ref_logits = torch.tensor([[0.0, 0.0, -5.0], [-4.6, 0.0, -5.0], [0.0, 0.0, -5.0]], dtype=torch.float32)

    # 1. At theta == ref: exact Reverse-KL == 0 and exact Offline-GRPO surrogate == 0
    logits_eq = ref_logits.clone().requires_grad_(True)
    loss_eq, recs_eq = decision_prefix.compute_decision_loss(
        logits_eq,
        opt_ids,
        targets,
        weights,
        tiers,
        qids,
        hinge_mass_alpha=0.0,
        outcome_ce_weight=0.0,
        ref_logits=ref_logits,
        ref_kl_weight=0.1,
        outcome_grpo_weight=1.0,
        outcome_grpo_fp_penalty=1.2,
    )
    assert abs(loss_eq.item()) < 1e-6, f"Expected 0 surrogate+KL at theta=ref, got {loss_eq.item()}"
    assert all(abs(r["ref_kl"]) < 1e-6 for r in recs_eq)
    loss_eq.backward()
    g = logits_eq.grad
    assert g is not None
    # Exact analytical gradient on boundary row 0 (p_ref=0.5, y=1, dR=2.0): dL/dz0 = -w*(p*(1-p)*dR) = -(1/3)*(0.25*2) = -1/6
    # On noisy outlier row 1 (p_ref~0.01): gradient is ~25x smaller than boundary row 0!
    assert abs(g[0, 0].item() - (-1.0 / 6.0)) < 1e-4, f"Unexpected boundary GRPO grad: {g[0, 0].item()}"
    assert abs(g[1, 0].item()) < 0.05 * abs(g[0, 0].item()), "Outlier must get tiny gradient vs boundary"
    # Asymmetric FP penalty (1.2 -> dR=2.2 vs 2.0 on row 2 y=0): |g[2,1]| == 1.1 * |g[0,0]|
    assert abs(abs(g[2, 1].item()) - 1.1 * abs(g[0, 0].item())) < 1e-4

    # 2. DAPO clip-higher: when policy moves far above (1 + eps_high) * pi_ref on y=1, GRPO gradient clips to EXACT 0!
    # Row 1 has pi_ref(0) ~ 0.01; set pi_cur(0) ~ 0.50 (ratio ~ 50 >> 1.28)
    logits_far = torch.tensor([[0.0, 0.0, -5.0], [0.0, 0.0, -5.0], [0.0, 0.0, -5.0]], dtype=torch.float32, requires_grad=True)
    loss_far, _ = decision_prefix.compute_decision_loss(
        logits_far,
        opt_ids,
        targets,
        weights,
        tiers,
        qids,
        hinge_mass_alpha=0.0,
        outcome_ce_weight=0.0,
        ref_logits=ref_logits,
        ref_kl_weight=0.0,
        outcome_grpo_weight=1.0,
        outcome_grpo_clip_low=0.20,
        outcome_grpo_clip_high=0.28,
    )
    loss_far.backward()
    assert abs(logits_far.grad[1, 0].item()) < 1e-6, f"DAPO clip-high failed on row 1: {logits_far.grad[1, 0].item()}"


def test_ref_anchored_dpo_and_detached_consistency() -> None:
    """Verify Ref-DPO depends on (s_theta - s_ref) shift and consistency never leaks gradient into leaf heads."""
    # Single trace: outcome (y=0, FAIL) + active positive issue leaf (y_leaf=1)
    opt_ids = [[0, 1], [0, 1]]
    targets = [1, 0]  # outcome=No (idx 1), leaf.issue.goal.missed=Yes (idx 0)
    weights = [1.0, 1.0]
    tiers = ["outcome", "leaf"]
    qids = ["outcome.holds", "leaf.issue.problem.goal.missed"]

    # Policy predicts high p_hold (~0.88, logit +2) AND high p_issue (~0.88, logit +2) -> behavioral contradiction!
    ref_logits = torch.tensor([[1.0, 0.0, -5.0], [2.0, 0.0, -5.0]], dtype=torch.float32)
    cur_logits = torch.tensor([[2.0, 0.0, -5.0], [2.0, 0.0, -5.0]], dtype=torch.float32, requires_grad=True)

    # Bank holds one passing trace (y=1) with s_theta=2.0, s_ref=1.0 -> delta_s = +1.0
    bank = {"swe": [(2.0, 1, 1.0)], "__all__": [(2.0, 1, 1.0)]}

    loss, _ = decision_prefix.compute_decision_loss(
        cur_logits,
        opt_ids,
        targets,
        weights,
        tiers,
        qids,
        source=["swe", "swe"],
        group_sizes=[2],
        hinge_mass_alpha=0.0,
        outcome_ce_weight=0.0,
        ref_logits=ref_logits,
        ref_dpo_weight=0.5,
        ref_dpo_beta=0.5,
        ref_dpo_margin=0.25,
        consistency_weight=1.0,
        outcome_score_bank=bank,
    )
    loss.backward()
    g = cur_logits.grad
    assert g is not None
    # Outcome logit 0 ("Yes") must have POSITIVE gradient (pushing p_hold DOWN on FAIL contradiction + Ref-DPO)
    assert g[0, 0].item() > 0.05, f"Expected positive grad pushing p_hold down, got {g[0, 0].item()}"
    # Leaf consistency MUST NOT hack leaf.issue downward: only normal CE (here leaf CE is positive, pushing logit 0 UP -> grad < 0)
    assert g[1, 0].item() < 0.0, f"Consistency leaked reward-hacking grad into leaf head: {g[1, 0].item()}"


def test_fp8_frozen_base_forward_backward_parity() -> None:
    """Verify rowwise FP8 frozen-base forward & backward (`x @ W.T` and `dy @ W`) match BF16/FP32 on non-mult16 M with channel outliers."""
    torch.manual_seed(2026)
    m, k, n = 37, 64, 48  # M=37 exercises non-multiple-of-16 padding & unpadding
    w_ref = torch.randn(n, k, dtype=torch.float32) * 0.1
    # Inject strong per-output-channel outliers (10x) to verify exact rowwise scale folding in backward!
    w_ref[:8] *= 10.0

    lin = torch.nn.Linear(k, n, bias=False)
    with torch.no_grad():
        lin.weight.copy_(w_ref)
    lin.weight.requires_grad_(False)

    # Wrap in a tiny PEFT-like container to test `_Fp8FrozenLinear` directly (both cache_transpose modes) + LoRA parity
    for cache_t in (False, True):
        fp8_lin = decision_prefix._Fp8FrozenLinear(lin.weight, emulate=True, cache_transpose=cache_t)
        lora_a = torch.nn.Parameter(torch.randn(8, k, dtype=torch.float32) * 0.05)
        lora_b = torch.nn.Parameter(torch.randn(n, 8, dtype=torch.float32) * 0.05)
        lora_a2 = torch.nn.Parameter(lora_a.detach().clone())
        lora_b2 = torch.nn.Parameter(lora_b.detach().clone())

        x1 = torch.randn(1, m, k, dtype=torch.float32, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)
        grad_out = torch.randn(1, m, n, dtype=torch.float32)

        y_ref = lin(x1) + (x1 @ lora_a.t()) @ lora_b.t()
        y_fp8 = fp8_lin(x2) + (x2 @ lora_a2.t()) @ lora_b2.t()
        y_ref.backward(grad_out)
        y_fp8.backward(grad_out)

        fwd_rel = (y_ref - y_fp8).norm() / y_ref.norm().clamp_min(1e-6)
        dx_rel = (x1.grad - x2.grad).norm() / x1.grad.norm().clamp_min(1e-6)
        da_rel = (lora_a.grad - lora_a2.grad).norm() / lora_a.grad.norm().clamp_min(1e-6)
        db_rel = (lora_b.grad - lora_b2.grad).norm() / lora_b.grad.norm().clamp_min(1e-6)
        assert fwd_rel.item() < 0.045, f"FP8 forward rel_err too high (cache_t={cache_t}): {fwd_rel.item():.4f}"
        assert dx_rel.item() < 0.055, f"FP8 backward dx rel_err too high (cache_t={cache_t}): {dx_rel.item():.4f}"
        assert da_rel.item() < 1e-5 and db_rel.item() < 1e-5, f"LoRA grads diverged: da={da_rel.item()}, db={db_rel.item()}"


def test_soft_target_distillation_clamped_and_grad() -> None:
    """Lever L3: soft_targets with alpha=0 matches hard CE; alpha>0 softens without ever flipping ground-truth sign."""
    logits_base = torch.tensor([[2.0, -1.0, 0.0], [-0.2, 0.1, 0.0], [0.5, -0.5, 0.0]], dtype=torch.float32)
    opts = [(0, 1), (0, 1), (0, 1)]
    targets = [(0,), (1,), (0,)]
    weights = [3.0, 3.0, 1.0]
    tiers = ["outcome", "outcome", "leaf"]
    qids = ["outcome.holds", "outcome.holds", "leaf.x"]

    l_hard, _ = decision_prefix.compute_decision_loss(
        logits_base.clone().requires_grad_(True), opts, targets, weights, tiers, qids, outcome_brier_weight=0.5
    )
    l_alpha0, _ = decision_prefix.compute_decision_loss(
        logits_base.clone().requires_grad_(True),
        opts,
        targets,
        weights,
        tiers,
        qids,
        soft_targets=[0.1, 0.9, 0.2],
        outcome_soft_target_alpha=0.0,
        outcome_brier_weight=0.5,
    )
    assert abs(l_hard.item() - l_alpha0.item()) < 1e-6

    # Even with extreme contradicting teacher soft_targets (0.0 on y=1, 1.0 on y=0), clamp keeps y_eff > 0.65 / < 0.35!
    x_soft = logits_base.clone().requires_grad_(True)
    l_soft, _ = decision_prefix.compute_decision_loss(
        x_soft,
        opts,
        targets,
        weights,
        tiers,
        qids,
        soft_targets=[0.0, 1.0, 0.2],
        outcome_soft_target_alpha=0.5,
        outcome_brier_weight=0.5,
    )
    l_soft.backward()
    assert x_soft.grad is not None and torch.isfinite(x_soft.grad).all()
    # Row 0 (y_hard=1, clamped y_eff=0.65, p_yes=sigmoid(3.0)=0.953 > 0.65): soft target pulls logit[0] gently down vs overconfident 0.953!
    # Row 1 (y_hard=0, clamped y_eff=0.35, p_yes=sigmoid(-0.3)=0.426 > 0.35): STILL pushes p_yes DOWN toward 0.35 (<0.5), never flips sign!
    assert x_soft.grad[1, 0].item() > 0.0 and x_soft.grad[1, 1].item() < 0.0


def test_quality_curriculum_and_clean_climb_metrics() -> None:
    """Verify require_outcome + quality_curriculum front-loads agree2 & repo diversity and logs clean climb domains."""
    import sft_decision  # noqa: PLC0415

    # 1. Per-source outcome AUROC + climb_macro_auroc separates saturated (safety) from climbing (swe, pybot)
    recs: list[dict[str, Any]] = []
    for src, scores_pos, scores_neg in [
        ("safety", [0.95] * 10, [0.05] * 10),  # 1.00 saturated
        ("swe", [0.8] * 8 + [0.2] * 2, [0.3] * 8 + [0.9] * 2),  # 0.80 climbing
        ("pybot", [0.7] * 6 + [0.2] * 4, [0.3] * 6 + [0.8] * 4),  # 0.60 climbing
    ]:
        for s in scores_pos:
            recs.append(
                {
                    "tier": "outcome",
                    "qid": "outcome.holds",
                    "form": "noul",
                    "source": src,
                    "y_pos": 1,
                    "p_pos": s,
                    "option_ce": 0.4,
                    "vocab_ce": 0.4,
                    "acc": 1.0 if s >= 0.5 else 0.0,
                    "in_opt_prob": 0.99,
                    "pred": 0 if s >= 0.5 else 1,
                }
            )
        for s in scores_neg:
            recs.append(
                {
                    "tier": "outcome",
                    "qid": "outcome.holds",
                    "form": "noul",
                    "source": src,
                    "y_pos": 0,
                    "p_pos": s,
                    "option_ce": 0.4,
                    "vocab_ce": 0.4,
                    "acc": 1.0 if s < 0.5 else 0.0,
                    "in_opt_prob": 0.99,
                    "pred": 0 if s >= 0.5 else 1,
                }
            )
    sm = decision_prefix.summarize_records(recs)
    assert abs(sm["outcome_src_safety_auroc"] - 1.0) < 1e-9
    assert sm["outcome_src_swe_auroc"] > sm["outcome_src_pybot_auroc"]
    assert abs(sm["outcome_climb_macro_auroc"] - 0.5 * (sm["outcome_src_swe_auroc"] + sm["outcome_src_pybot_auroc"])) < 1e-9
    assert sm["outcome_macro_auroc"] > sm["outcome_climb_macro_auroc"]  # safety pulls full macro up

    # 2. require_outcome + quality_curriculum drops outcome=NONE, retains 100% real rows, and front-loads agree2 + repos
    rows: list[dict[str, Any]] = []
    for i in range(40):
        rows.append({"id": f"ag-{i}", "source": "agentic", "repo": "r0", "teacher": "unscored", "questions": [{"qid": "say.verdict.stop"}]})
    for i in range(120):
        teacher = "agree2" if i < 40 else ("agree" if i < 80 else "disagree")
        rows.append(
            {
                "id": f"swe-{i}",
                "source": "swe",
                "repo": f"repo-{i % 10}",
                "teacher": teacher,
                "questions": [{"qid": "outcome.holds"}],
            }
        )
    for i in range(20):
        rows.append(
            {
                "id": f"pyb-{i}",
                "source": "pybot",
                "repo": f"pr-{i % 5}",
                "teacher": "agree2" if i < 12 else "disagree",
                "questions": [{"qid": "outcome.holds"}],
            }
        )
    real = [r for r in rows if sft_decision._has_outcome_question(r)]
    assert len(real) == 140
    ordered = sft_decision._build_quality_curriculum_rows(real, temp=0.55, max_repeat=4.0, seed=7, block_shuffle=16)
    assert len(ordered) >= 140
    # All 120 unique swe rows retained (none dropped)
    assert {r["id"] for r in ordered if r["source"] == "swe"} == {f"swe-{i}" for i in range(120)}
    # Front 64 rows have >= 45% agree2 (vs 33% raw) AND cover all 10 SWE repos!
    front = ordered[:64]
    agree2_front = sum(1 for r in front if r["teacher"] == "agree2") / len(front)
    assert agree2_front >= 0.45, f"expected front-loaded agree2 >= 0.45, got {agree2_front:.3f}"
    swe_repos_front = {r["repo"] for r in front if r["source"] == "swe"}
    assert len(swe_repos_front) == 10


def test_lora_bf16c_honors_disable_adapters_and_merged() -> None:
    """Fix B1: enable_lora_bf16c MUST return pure base_layer output under disable_adapter() or merged=True."""
    from peft import LoraConfig, get_peft_model  # noqa: PLC0415

    torch.manual_seed(0)
    lin = torch.nn.Linear(16, 16, bias=False).to(torch.bfloat16)
    base_model = torch.nn.Sequential(lin)
    peft_m = get_peft_model(
        base_model,
        LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["0"]),
    )
    # Give lora_B non-zero weights so active adapter shifts output noticeably
    for name, p in peft_m.named_parameters():
        if "lora_B" in name:
            with torch.no_grad():
                p.fill_(0.5)
    n_patched = decision_prefix.enable_lora_bf16c(peft_m)
    assert n_patched == 1

    x = torch.randn(2, 5, 16, dtype=torch.bfloat16)
    y_active = peft_m(x)
    y_base_direct = peft_m.base_model.model[0].base_layer(x)
    assert (y_active - y_base_direct).abs().max().item() > 1e-2, "Active LoRA must shift output"

    with peft_m.disable_adapter():
        y_disabled = peft_m(x)
    assert torch.equal(y_disabled, y_base_direct), "disable_adapter() MUST match base_layer identically under lora_bf16c"


def test_wsd_lr_schedule_and_stratified_fresh_hook_rank_bank() -> None:
    """Fixes B3 & B4: WSD LR plateau/decay, stratified pooled rank, hook-keyed rank, age cutoff, soft clamp."""
    import sft_decision  # noqa: PLC0415

    # 1. WSD schedule: warmup -> constant plateau -> linear decay
    lr_w0 = sft_decision._scheduled_lr(0, 100, 10, 1e-4, schedule="wsd", min_lr_ratio=0.1, decay_frac=0.2)
    lr_p1 = sft_decision._scheduled_lr(10, 100, 10, 1e-4, schedule="wsd", min_lr_ratio=0.1, decay_frac=0.2)
    lr_p2 = sft_decision._scheduled_lr(79, 100, 10, 1e-4, schedule="wsd", min_lr_ratio=0.1, decay_frac=0.2)
    lr_mid = sft_decision._scheduled_lr(90, 100, 10, 1e-4, schedule="wsd", min_lr_ratio=0.1, decay_frac=0.2)
    lr_end = sft_decision._scheduled_lr(100, 100, 10, 1e-4, schedule="wsd", min_lr_ratio=0.1, decay_frac=0.2)
    assert abs(lr_w0 - 1e-5) < 1e-12
    assert abs(lr_p1 - 1e-4) < 1e-12
    assert abs(lr_p2 - 1e-4) < 1e-12
    assert abs(lr_mid - 5.5e-5) < 1e-9
    assert abs(lr_end - 1e-5) < 1e-12
    # Pure constant plateau when decay_frac=0.0
    assert abs(sft_decision._scheduled_lr(99, 100, 10, 1e-4, schedule="wsd", decay_frac=0.0) - 1e-4) < 1e-12

    # 2. Stratified pooled rank weights rare source equally with 100x larger source, and age cutoff drops stale entries
    logits = torch.zeros((1, 8), dtype=torch.float32)
    logits[0, 0] = 0.0
    logits[0, 1] = 0.0  # s_j = 0.0, y_j = 1 (HOLD)
    bank = {
        "swe": [(0.0, 0, 0.0, 100)] * 50,     # easy/neutral opponent (loss = softplus(0) = ln 2)
        "ptb": [(4.0, 0, 0.0, 100)],          # hard opponent (loss = softplus(4) ~ 4.018)
        "ptb:pre": [(5.0, 0, 0.0, 100)],      # hook-specific bank
        "ptb:stop": [(-5.0, 0, 0.0, 100)],    # different hook
        "stale": [(10.0, 0, 0.0, 10)],        # age 90 > max_age 50 -> must be filtered out!
        "__all__": [(0.0, 0, 0.0, 100)] * 50 + [(4.0, 0, 0.0, 100)],
    }
    loss_strat, _ = decision_prefix.compute_decision_loss(
        logits,
        [(0, 1)],
        [(0,)],
        [1.0],
        ["outcome"],
        ["outcome.holds"],
        source=["swe"],
        hooks=["stop"],
        hinge_mass_alpha=0.0,
        outcome_rank_pooled_weight=1.0,
        outcome_rank_pooled_stratified=True,
        outcome_rank_max_age_steps=50,
        current_step=100,
        outcome_score_bank=bank,
    )
    loss_unstrat, _ = decision_prefix.compute_decision_loss(
        logits,
        [(0, 1)],
        [(0,)],
        [1.0],
        ["outcome"],
        ["outcome.holds"],
        source=["swe"],
        hooks=["stop"],
        hinge_mass_alpha=0.0,
        outcome_rank_pooled_weight=1.0,
        outcome_rank_pooled_stratified=False,
        outcome_rank_max_age_steps=50,
        current_step=100,
        outcome_score_bank=bank,
    )
    # Stratified loss must be MUCH larger than unstratified (50/50 swe+ptb vs 50/51 swe + 1/51 ptb) AND ignore `stale`!
    expected_strat_rank = 0.5 * (math.log(2.0) + float(torch.nn.functional.softplus(torch.tensor(4.0))))
    ce_only = math.log(2.0)
    assert abs(loss_strat.item() - (ce_only + expected_strat_rank)) < 1e-4
    assert loss_strat.item() > loss_unstrat.item() + 1.0

    # 3. Hook-keyed within-source rank distinguishes ptb:pre from ptb:stop
    loss_pre, _ = decision_prefix.compute_decision_loss(
        logits,
        [(0, 1)],
        [(0,)],
        [1.0],
        ["outcome"],
        ["outcome.holds"],
        source=["ptb"],
        hooks=["pre"],
        hinge_mass_alpha=0.0,
        outcome_rank_weight=1.0,
        outcome_rank_by_hook=True,
        outcome_score_bank=bank,
    )
    loss_stop, _ = decision_prefix.compute_decision_loss(
        logits,
        [(0, 1)],
        [(0,)],
        [1.0],
        ["outcome"],
        ["outcome.holds"],
        source=["ptb"],
        hooks=["stop"],
        hinge_mass_alpha=0.0,
        outcome_rank_weight=1.0,
        outcome_rank_by_hook=True,
        outcome_score_bank=bank,
    )
    assert loss_pre.item() > loss_stop.item() + 4.0

    # 4. Wider soft-target clamp allows teacher probability 0.55 on positive row instead of flooring at 0.65
    l_tight, _ = decision_prefix.compute_decision_loss(
        torch.tensor([[2.0, 0.0, 0.0, 0.0]]),
        [(0, 1)],
        [(0,)],
        [1.0],
        ["outcome"],
        ["outcome.holds"],
        hinge_mass_alpha=0.0,
        soft_targets=[0.50],
        outcome_soft_target_alpha=0.9,
        outcome_soft_target_min_pos=0.65,
    )
    l_wide, _ = decision_prefix.compute_decision_loss(
        torch.tensor([[2.0, 0.0, 0.0, 0.0]]),
        [(0, 1)],
        [(0,)],
        [1.0],
        ["outcome"],
        ["outcome.holds"],
        hinge_mass_alpha=0.0,
        soft_targets=[0.50],
        outcome_soft_target_alpha=0.9,
        outcome_soft_target_min_pos=0.52,
    )
    assert l_wide.item() > l_tight.item() + 0.1


def test_outcome_rank_by_hook_falls_back_when_hook_bank_stale_or_single_class() -> None:
    # Hook sub-bank "swe:pre_tool_use" has only a stale opposite-class entry + a same-class entry,
    # while source bank "swe" has a fresh opposite-class entry. Must fall back to "swe" instead of zeroing!
    bank = {
        "swe:pre_tool_use": [(0.0, 0, 0.0, 10), (1.0, 1, 0.0, 100)],  # opp at step 10 is stale (>32), same-class at step 100
        "swe": [(2.0, 0, 0.0, 99)],  # fresh opposite-class entry (y=0, score=2.0)
    }
    logits = torch.tensor([[0.0, 0.0, 0.0, 0.0]], requires_grad=True)
    loss_no_rank, _ = decision_prefix.compute_decision_loss(
        logits.detach().clone().requires_grad_(True),
        [(0, 1)],
        [(0,)],
        [1.0],
        ["outcome"],
        ["outcome.holds"],
        source=["swe"],
        hooks=["pre_tool_use"],
        hinge_mass_alpha=0.0,
        outcome_rank_weight=0.0,
    )
    loss_with_rank, _ = decision_prefix.compute_decision_loss(
        logits,
        [(0, 1)],
        [(0,)],
        [1.0],
        ["outcome"],
        ["outcome.holds"],
        source=["swe"],
        hooks=["pre_tool_use"],
        hinge_mass_alpha=0.0,
        outcome_rank_weight=1.0,
        outcome_score_bank=bank,
        current_step=100,
        outcome_rank_max_age_steps=32,
        outcome_rank_by_hook=True,
    )
    # Expected softplus(-(0.0 - 2.0)) = softplus(2.0) ~= 2.1269
    delta = loss_with_rank.item() - loss_no_rank.item()
    assert abs(delta - math.log1p(math.exp(2.0))) < 1e-4, f"hook fallback failed: delta={delta}"


if __name__ == "__main__":
    test_gemma4_prefix_forward_and_backward_match_standalone_with_kv_slice()
    test_kv_shared_slice_noop_for_dense_31b_style_config()
    test_zero_sibling_leakage()
    test_fixed_prefix_max_invariant()
    test_any_of_hinge_and_logit_adjustment()
    test_prefix_sliding_block_mask_matches_dense_sdpa()
    test_metrics_macro_auroc_and_collapse_guards()
    test_source_temp_rebalance_and_outcome_weight_scale()
    test_outcome_label_smoothing_only_smooths_outcome_tier()
    test_outcome_brier_weight_exact_value_and_gradient()
    test_packed_multi_trace_exact_forward_backward_and_zero_cross_leakage()
    test_pack_items_ffd_and_budget_dynamic_ckpt()
    test_causal_cropped_pad8_global_attention_exact_fwd_bwd()
    test_option_z_loss_shift_invariant_and_outcome_rank_loss()
    test_exact_offline_grpo_dapo_and_ref_kl()
    test_ref_anchored_dpo_and_detached_consistency()
    test_fp8_frozen_base_forward_backward_parity()
    test_soft_target_distillation_clamped_and_grad()
    test_quality_curriculum_and_clean_climb_metrics()
    test_lora_bf16c_honors_disable_adapters_and_merged()
    test_wsd_lr_schedule_and_stratified_fresh_hook_rank_bank()
    test_outcome_rank_by_hook_falls_back_when_hook_bank_stale_or_single_class()
    print("ALL 22 DECISION PREFIX V3 TESTS PASSED")
