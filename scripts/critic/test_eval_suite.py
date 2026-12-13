"""CPU integration tests for eval_suite.py and calibrate.py <-> eval.py contract parity."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calibrate as cal  # noqa: E402
import eval as ev  # noqa: E402
import eval_suite as suite  # noqa: E402


def _make_tiny_model(root: Path) -> tuple[Path, Path]:
    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2, "HOLD": 3, "FAIL": 4, "good": 5, "bad": 6, "step": 7}
    tok_raw = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_raw,
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="</s>",
        chat_template="{% for m in messages %}{{ m['content'] }} {% endfor %}",
    )
    model_dir = root / "model"
    tok.save_pretrained(model_dir)
    cfg = LlamaConfig(
        vocab_size=len(vocab),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    base = LlamaForCausalLM(cfg)
    base.save_pretrained(model_dir)
    adapter_dir = root / "adapter"
    peft = get_peft_model(base, LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"]))
    peft.save_pretrained(adapter_dir)
    return model_dir, adapter_dir


def _write_items(path: Path, n: int, prefix: str = "item", sets: tuple[str, ...] = ("swe:swe-s01", "terminal:harbor-tb2")) -> None:
    rows = []
    for i in range(n):
        held = i % 2 == 0
        rows.append(
            {
                "id": f"{prefix}-{i}",
                "set": sets[i % len(sets)],
                "repo": f"org/{prefix}-repo-{i}",
                "task": f"{prefix}-task-{i // 2}",
                "rules": ["proof.fresh.pass"] if held else ["issue.claim.unproven"],
                "messages": [{"role": "user", "content": f"step {'good' if held else 'bad'}"}],
                "outcome": "HOLD" if held else "FAIL",
            }
        )
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_auroc_argument_order_in_error_slices_and_paired_ci() -> None:
    """Regression guard against swapped `ev.auroc(y, p)` — fails immediately if args are reversed."""
    import numpy as np  # noqa: PLC0415

    items = [
        {
            "id": f"it-{i}",
            "set": "swe:r2egym-verifier" if i < 20 else "terminal:harbor-tb2",
            "messages": [{"role": "user", "content": ("middle trace characters trimmed " if i % 4 < 2 else "") + "x" * 100}],
            "y": i % 2,
        }
        for i in range(40)
    ]
    y = np.array([it["y"] for it in items], dtype=np.float64)
    p_perfect = np.where(y == 1.0, 0.9, 0.1)
    p_inverted = 1.0 - p_perfect
    p_flat = np.full_like(y, 0.5)

    slices_good = suite._compute_error_slices(items, p_perfect, split_name="test_multidomain")
    assert sorted(slices_good["by_domain"]) == ["swe", "terminal"]
    for group in ("by_domain", "by_trimmed", "by_length"):
        for bucket, stats in slices_good[group].items():
            assert stats["auroc"] == pytest.approx(1.0), f"{group}.{bucket} expected 1.0, got {stats['auroc']}"

    slices_bad = suite._compute_error_slices(items, p_inverted, split_name="test_multidomain")
    assert slices_bad["by_domain"]["swe"]["auroc"] == pytest.approx(0.0)
    assert slices_bad["by_domain"]["terminal"]["auroc"] == pytest.approx(0.0)

    diff, lo, hi = suite.paired_auroc_diff_ci(y, p_perfect, p_flat, boot=200, seed=1)
    assert diff == pytest.approx(0.5)
    assert lo is not None and hi is not None and lo > 0.35 and hi <= 0.55
    diff_inv, lo_inv, hi_inv = suite.paired_auroc_diff_ci(y, p_inverted, p_perfect, boot=200, seed=1)
    assert diff_inv == pytest.approx(-1.0)
    assert hi_inv is not None and hi_inv < -0.9


def test_unsaturated_float64_z_breaks_exact_one_ties_across_auroc_bok_slices_and_g1() -> None:
    """When z > 37 causes float64 sigmoid to saturate at exact 1.0, passing raw `logits` preserves rank order."""
    import numpy as np  # noqa: PLC0415

    items = [
        {
            "id": f"sat-{i}",
            "set": "swe:swe-s01",
            "repo": f"org/repo-{i}",
            "task": f"task-{i // 2}",
            "rules": [],
            "messages": [{"role": "user", "content": "step good"}],
            "y": 1 if i % 2 == 0 else 0,
        }
        for i in range(20)
    ]
    # All probabilities saturate to exact 1.0 in float64 (z >= 40), yet raw z strictly separates HOLD (50) > FAIL (40)!
    z = np.array([50.0 + (i * 0.1) if it["y"] == 1 else 40.0 + (i * 0.1) for i, it in enumerate(items)], dtype=np.float64)
    p_sat = np.array([ev._sigmoid_f64(v) for v in z], dtype=np.float64)
    assert np.all(p_sat == 1.0)

    # Without logits, saturated p collapses to 0.5 AUROC and 0.5 Critic@1:
    rows_sat = ev.rows_of("ours", p_sat, items, seed=1, boot=20)
    pooled_sat = next(r for r in rows_sat if r["scope"] == "pooled")
    assert pooled_sat["auroc"] == pytest.approx(0.5)
    assert pooled_sat["best_of_k"]["critic_at_1"] == pytest.approx(0.5)

    # With raw float64 logits, AUROC=1.0, Critic@1=1.0, error slices=1.0, and G1 paired CI > 0.35!
    rows_z = ev.rows_of("ours", p_sat, items, seed=1, boot=20, logits=z)
    pooled_z = next(r for r in rows_z if r["scope"] == "pooled")
    assert pooled_z["auroc"] == pytest.approx(1.0)
    assert pooled_z["best_of_k"]["critic_at_1"] == pytest.approx(1.0)

    slices_z = suite._compute_error_slices(items, p_sat, split_name="test_multidomain", logits=z)
    assert slices_z["by_domain"]["swe"]["auroc"] == pytest.approx(1.0)

    seed_idx = {1: list(range(len(items)))}
    doc = suite.summarize_split(
        "test_multidomain",
        items,
        {"ours": p_sat},
        seed_idx,
        list(range(len(items))),
        [1],
        boot=50,
        target_far=0.10,
        model_logits={"ours": z},
    )
    assert doc["summary"]["ours"]["pooled_auroc"] == pytest.approx(1.0)
    assert doc["summary"]["ours"]["best_of_k"]["critic_at_1"] == pytest.approx(1.0)
    assert "ours" in doc["z"]
    # Override BoW to flat 0.5 so G1 paired CI strictly proves raw z is used instead of saturated p!
    doc["p"]["bag of words"] = {it["id"]: 0.5 for it in items}
    doc["summary"]["bag of words"]["pooled_auroc"] = 0.5
    doc["summary"]["bag of words"]["within_auroc"] = 0.5
    g1 = suite.evaluate_g1_gate({"test_multidomain": doc}, boot=100)
    assert g1["pass"] is True
    assert g1["splits"]["test_multidomain"]["pooled_diff_ci_lo"] > 0.35


def test_eval_json_feeds_calibrate_directly_and_eval_suite_runs_end_to_end(tmp_path: Path) -> None:
    model_dir, adapter_dir = _make_tiny_model(tmp_path)
    val_p = tmp_path / "val.jsonl"
    fresh_p = tmp_path / "fresh.jsonl"
    _write_items(val_p, 12, prefix="val", sets=("swe:swe-s01", "terminal:harbor-tb2"))
    # Fresh SWE uses Open-SWE-Traces folder paths — canonical domain_of must still map 100% to `swe`!
    _write_items(fresh_p, 12, prefix="fresh", sets=("claudecode/qwen38_27b/swe-rebench-v2", "swe-s18"))

    # 1. Verify eval.py --out JSON feeds calibrate.py directly without schema mismatch!
    val_eval_out = tmp_path / "val_eval.json"
    assert (
        ev.main(
            [
                "--items",
                str(val_p),
                "--model",
                str(model_dir),
                "--adapter",
                str(adapter_dir),
                "--no-base",
                "--seed",
                "1",
                "--boot",
                "10",
                "--max-tokens",
                "32",
                "--device",
                "cpu",
                "--out",
                str(val_eval_out),
            ]
        )
        == 0
    )
    cal_out = tmp_path / "cal.json"
    assert cal.main(["--val-eval", str(val_eval_out), "--reader", "ours", "--out", str(cal_out)]) == 0
    cal_doc = json.loads(cal_out.read_text(encoding="utf-8"))
    assert cal_doc["n"] == 12 and cal_doc["temperature"] > 0.0

    # 2. Verify val<->test overlap guard refuses calibration leakage cleanly.
    with pytest.raises(SystemExit, match="Calibration leak refused"):
        suite.main(
            [
                "--model",
                str(model_dir),
                "--adapter",
                str(adapter_dir),
                "--val-items",
                str(fresh_p),
                "--fresh-items",
                str(fresh_p),
                "--seed",
                "1",
                "--boot",
                "10",
                "--max-tokens",
                "32",
                "--device",
                "cpu",
                "--skip-general",
                "--out-dir",
                str(tmp_path / "leak_out"),
            ]
        )

    # 3. Verify merge_adapter.py merges in float32 and saves bfloat16 + tokenizer, and eval_suite --ours-model works!
    import merge_adapter as ma  # noqa: PLC0415

    merged_dir = tmp_path / "merged"
    assert ma.main(["--base", str(model_dir), "--adapter", str(adapter_dir), "--out", str(merged_dir)]) == 0
    assert (merged_dir / "config.json").is_file()

    out_dir = tmp_path / "suite_out"
    assert (
        suite.main(
            [
                "--model",
                str(model_dir),
                "--ours-model",
                str(merged_dir),
                "--val-items",
                str(val_p),
                "--fresh-items",
                str(fresh_p),
                "--seed",
                "1,2",
                "--boot",
                "20",
                "--max-tokens",
                "32",
                "--device",
                "cpu",
                "--skip-general",
                "--out-dir",
                str(out_dir),
            ]
        )
        == 0
    )
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    md = (out_dir / "summary.md").read_text(encoding="utf-8")
    assert summary["ours_model"] == str(merged_dir)
    assert summary["calibration"]["n"] == 12
    assert summary["domain_calibration"]["n"] == 12
    assert sorted(summary["domain_calibration"]["domain_offsets"]) == ["swe", "terminal"]
    assert summary["splits"]["fresh_swe"]["domain_coverage"] == pytest.approx(1.0)
    assert sorted(summary["splits"]["fresh_swe"]["error_slices"]["ours"]["by_domain"]) == ["swe"]
    assert "ours_cal" in summary["splits"]["fresh_swe"]["summary"]
    assert "ours_domcal" in summary["splits"]["fresh_swe"]["summary"]
    assert "by_trimmed" in summary["splits"]["fresh_swe"]["error_slices"]["ours"]
    assert "by_truth" in summary["splits"]["fresh_swe"]["error_slices"]["ours"]
    assert "best_of_k" in summary["splits"]["fresh_swe"]["summary"]["ours"]
    assert "pooled_diff_ci_lo" in summary["g1_gate"]["splits"]["fresh_swe"]
    assert "Best-of-k Task Selection" in md and "Validation temperature" in md and "Per-domain shrunk calibration" in md
    assert (out_dir / "fresh_swe.json").is_file()
    assert pytest.approx(summary["splits"]["fresh_swe"]["summary"]["ours"]["best_of_k"]["tasks"]) == 6.0

    # 4. Verify exact float32 weight-space LoRA model soup (0.3 * W1 + 0.7 * W2, zero bilinear cross-terms!).
    import torch  # noqa: PLC0415
    from peft import LoraConfig, get_peft_model  # noqa: PLC0415
    from transformers import AutoModelForCausalLM  # noqa: PLC0415

    base_for_a2 = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=torch.float32)
    peft_a2 = get_peft_model(base_for_a2, LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"]))
    with torch.no_grad():
        for name, param in peft_a2.named_parameters():
            if "lora_A" in name:
                param.fill_(0.25)
            elif "lora_B" in name:
                param.fill_(-0.15)
    adapter2_dir = tmp_path / "adapter2"
    peft_a2.save_pretrained(adapter2_dir)

    m1_dir, m2_dir, soup_dir = tmp_path / "m1", tmp_path / "m2", tmp_path / "soup"
    assert ma.main(["--base", str(model_dir), "--adapter", str(adapter_dir), "--dtype", "float32", "--out", str(m1_dir)]) == 0
    assert ma.main(["--base", str(model_dir), "--adapter", str(adapter2_dir), "--dtype", "float32", "--out", str(m2_dir)]) == 0
    assert (
        ma.main(
            [
                "--base",
                str(model_dir),
                "--adapter",
                str(adapter_dir),
                str(adapter2_dir),
                "--weights",
                "0.3",
                "0.7",
                "--dtype",
                "float32",
                "--out",
                str(soup_dir),
            ]
        )
        == 0
    )
    w1 = AutoModelForCausalLM.from_pretrained(str(m1_dir), dtype=torch.float32).state_dict()
    w2 = AutoModelForCausalLM.from_pretrained(str(m2_dir), dtype=torch.float32).state_dict()
    ws = AutoModelForCausalLM.from_pretrained(str(soup_dir), dtype=torch.float32).state_dict()
    for key in w1:
        torch.testing.assert_close(ws[key], 0.3 * w1[key] + 0.7 * w2[key], atol=1e-5, rtol=1e-5)

    # 5. Verify --chain composes W_0 + ΔW_1 + ΔW_2 without weight normalization, and soup refuses mixed base_model!
    chain_dir = tmp_path / "chain"
    assert (
        ma.main(
            [
                "--base",
                str(model_dir),
                "--adapter",
                str(adapter_dir),
                str(adapter2_dir),
                "--chain",
                "--dtype",
                "float32",
                "--out",
                str(chain_dir),
            ]
        )
        == 0
    )
    w0 = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=torch.float32).state_dict()
    wc = AutoModelForCausalLM.from_pretrained(str(chain_dir), dtype=torch.float32).state_dict()
    for key in w0:
        torch.testing.assert_close(wc[key], w1[key] + w2[key] - w0[key], atol=1e-5, rtol=1e-5)

    cfg2_path = adapter2_dir / "adapter_config.json"
    cfg2 = json.loads(cfg2_path.read_text(encoding="utf-8"))
    cfg2["base_model_name_or_path"] = "/different/stage1/merged"
    cfg2_path.write_text(json.dumps(cfg2), encoding="utf-8")
    with pytest.raises(ValueError, match="Refusing model soup"):
        ma.merge(str(model_dir), [str(adapter_dir), str(adapter2_dir)], tmp_path / "bad_soup")

    # 6. Verify single-adapter base mismatch is refused, local HF snapshot ref matches, --chain --scale != 1 refused,
    #    --scale 0.5 yields exact W_0 + 0.5*(W_2 - W_0), and --export-combined-adapter yields exact S1 + 0.75*S2!
    with pytest.raises(ValueError, match="Refusing adapter merge"):
        ma.merge(str(model_dir), [str(adapter2_dir)], tmp_path / "bad_single")
    assert ma._bases_match("google/gemma-4-E4B-it", "/data/models/google--gemma-4-E4B-it@ee0ef602")
    assert not ma._bases_match("google/gemma-4-E4B-it", "/data/models/gemma4-e4b-critic-stage1-merged")

    # Restore adapter2 base to model_dir for valid single-adapter --scale & --export-combined-adapter tests:
    cfg2["base_model_name_or_path"] = str(model_dir)
    cfg2_path.write_text(json.dumps(cfg2), encoding="utf-8")
    with pytest.raises(ValueError, match="--chain with >1 adapters"):
        ma.merge(str(model_dir), [str(adapter_dir), str(adapter2_dir)], tmp_path / "bad_chain_scale", chain=True, scale=0.5)

    scaled_dir = tmp_path / "scaled_half"
    assert (
        ma.main(
            [
                "--base",
                str(model_dir),
                "--adapter",
                str(adapter2_dir),
                "--scale",
                "0.5",
                "--dtype",
                "float32",
                "--out",
                str(scaled_dir),
            ]
        )
        == 0
    )
    w_half = AutoModelForCausalLM.from_pretrained(str(scaled_dir), dtype=torch.float32).state_dict()
    for key in w0:
        torch.testing.assert_close(w_half[key], 0.5 * w0[key] + 0.5 * w2[key], atol=1e-5, rtol=1e-5)

    # 7. Exact rank-(r1+r2) single PEFT adapter export reproduces S1 + 0.75*ΔS2 directly on raw W_0!
    comb_dir = tmp_path / "combined_adapter"
    assert (
        ma.main(
            [
                "--export-combined-adapter",
                "--adapter",
                str(adapter_dir),
                str(adapter2_dir),
                "--scale2",
                "0.75",
                "--base-model-id",
                str(model_dir),
                "--dtype",
                "float32",
                "--out",
                str(comb_dir),
            ]
        )
        == 0
    )
    comb_cfg = json.loads((comb_dir / "adapter_config.json").read_text(encoding="utf-8"))
    assert comb_cfg["r"] == 4 and comb_cfg["lora_alpha"] == 4
    from peft import PeftModel  # noqa: PLC0415

    base_for_comb = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=torch.float32)
    w_comb = PeftModel.from_pretrained(base_for_comb, str(comb_dir)).merge_and_unload().state_dict()
    for key in w0:
        expected = w1[key] + 0.75 * (w2[key] - w0[key])
        torch.testing.assert_close(w_comb[key], expected, atol=1e-5, rtol=1e-5)

    # 8. Standalone eval.py supports --ours-model --no-base and emits top-level z + saturation diagnostics!
    ours_only_out = tmp_path / "ours_only.json"
    assert (
        ev.main(
            [
                "--items",
                str(val_p),
                "--ours-model",
                str(merged_dir),
                "--no-base",
                "--seed",
                "1",
                "--boot",
                "10",
                "--max-tokens",
                "32",
                "--device",
                "cpu",
                "--out",
                str(ours_only_out),
            ]
        )
        == 0
    )
    ours_doc = json.loads(ours_only_out.read_text(encoding="utf-8"))
    assert "ours" in ours_doc["z"] and len(ours_doc["z"]["ours"]) == 12
    assert "exact_one_count" in ours_doc["runs"]["ours"]
    assert "unique_z_ratio" in ours_doc["runs"]["ours"]

    assert summary["runs"]["ours:fresh_swe"]["mean_verdict_mass"] is not None
    assert "z" not in summary["runs"]["ours:fresh_swe"]

