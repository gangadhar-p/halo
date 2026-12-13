"""Unit tests for scripts/critic/soup_lora.py exact rank-concatenated LoRA souping."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import soup_lora


def _make_fake_adapter(
    d: Path,
    *,
    r: int,
    alpha: int,
    seed: int,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    d.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(r, 32, generator=g, dtype=torch.float32).to(dtype)
    b = torch.randn(48, r, generator=g, dtype=torch.float32).to(dtype)
    cfg = {
        "peft_type": "LORA",
        "base_model_name_or_path": "google/gemma-4-26B-A4B-it",
        "r": r,
        "lora_alpha": alpha,
        "lora_dropout": 0.0,
        "target_modules": ["q_proj"],
    }
    (d / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    save_file(
        {
            "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": a,
            "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": b,
        },
        str(d / "adapter_model.safetensors"),
    )
    return a, b


def test_exact_rank_concatenation_matches_weighted_delta_w(tmp_path: Path) -> None:
    a1, b1 = _make_fake_adapter(tmp_path / "c1", r=4, alpha=8, seed=1)
    a2, b2 = _make_fake_adapter(tmp_path / "c2", r=8, alpha=16, seed=2)
    a3, b3 = _make_fake_adapter(tmp_path / "c3", r=4, alpha=12, seed=3)

    out = tmp_path / "soup"
    meta = soup_lora.concat_lora_adapters(
        [tmp_path / "c1", tmp_path / "c2", tmp_path / "c3"],
        out,
        weights=[0.2, 0.5, 0.3],
    )
    assert meta["r_out"] == 16
    assert meta["lora_alpha_out"] == 32
    assert meta["verify_max_rel_err"] < 1e-6

    cfg = json.loads((out / "adapter_config.json").read_text(encoding="utf-8"))
    assert cfg["r"] == 16
    assert cfg["lora_alpha"] == 32

    sd = load_file(str(out / "adapter_model.safetensors"))
    a_cat = sd["base_model.model.layers.0.self_attn.q_proj.lora_A.weight"]
    b_cat = sd["base_model.model.layers.0.self_attn.q_proj.lora_B.weight"]
    assert a_cat.shape == (16, 32)
    assert b_cat.shape == (48, 16)

    dw_cat = (cfg["lora_alpha"] / cfg["r"]) * (b_cat @ a_cat)
    dw_ref = (
        0.2 * (8 / 4) * (b1 @ a1)
        + 0.5 * (16 / 8) * (b2 @ a2)
        + 0.3 * (12 / 4) * (b3 @ a3)
    )
    assert torch.allclose(dw_cat, dw_ref, atol=1e-5, rtol=1e-5)


def test_bf16_exact_rank_concatenation(tmp_path: Path) -> None:
    _make_fake_adapter(tmp_path / "c1", r=64, alpha=128, seed=10, dtype=torch.bfloat16)
    _make_fake_adapter(tmp_path / "c2", r=64, alpha=128, seed=20, dtype=torch.bfloat16)
    meta = soup_lora.concat_lora_adapters([tmp_path / "c1", tmp_path / "c2"], tmp_path / "soup")
    assert meta["r_out"] == 128
    assert meta["lora_alpha_out"] == 256
    assert meta["verify_max_rel_err"] < 0.01


def test_mismatched_base_model_rejected(tmp_path: Path) -> None:
    _make_fake_adapter(tmp_path / "c1", r=4, alpha=8, seed=1)
    _make_fake_adapter(tmp_path / "c2", r=4, alpha=8, seed=2)
    cfg2 = json.loads((tmp_path / "c2" / "adapter_config.json").read_text(encoding="utf-8"))
    cfg2["base_model_name_or_path"] = "google/gemma-4-31B-it"
    (tmp_path / "c2" / "adapter_config.json").write_text(json.dumps(cfg2), encoding="utf-8")
    with pytest.raises(ValueError, match="Base model mismatch"):
        soup_lora.concat_lora_adapters([tmp_path / "c1", tmp_path / "c2"], tmp_path / "soup")


def test_svd_delta_compression_exact_and_low_rank(tmp_path: Path) -> None:
    # Build two r=8 adapters whose true combined ΔW has rank <= 6 (shared subspace) -> SVD to r=6 is exact!
    g = torch.Generator().manual_seed(99)
    u_true = torch.randn(48, 6, generator=g)
    v_true = torch.randn(6, 32, generator=g)
    # Express both adapters inside span(u_true) x span(v_true) with different random bases
    m1 = torch.randn(8, 6, generator=g)
    n1 = torch.randn(6, 8, generator=g)
    m2 = torch.randn(8, 6, generator=g)
    n2 = torch.randn(6, 8, generator=g)
    a1, b1 = m1 @ v_true, u_true @ n1
    a2, b2 = m2 @ v_true, u_true @ n2
    for name, a, b in (("c1", a1, b1), ("c2", a2, b2)):
        d = tmp_path / name
        d.mkdir()
        (d / "adapter_config.json").write_text(
            json.dumps(
                {
                    "peft_type": "LORA",
                    "base_model_name_or_path": "google/gemma-4-26B-A4B-it",
                    "r": 8,
                    "lora_alpha": 16,
                    "lora_dropout": 0.0,
                    "target_modules": ["q_proj"],
                }
            ),
            encoding="utf-8",
        )
        save_file(
            {
                "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": a,
                "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": b,
            },
            str(d / "adapter_model.safetensors"),
        )

    out = tmp_path / "soup_svd6"
    meta = soup_lora.concat_lora_adapters([tmp_path / "c1", tmp_path / "c2"], out, weights=[0.4, 0.6], svd_rank=6)
    assert meta["method"] == "svd_delta_compression"
    assert meta["r_out"] == 6
    assert meta["lora_alpha_out"] == 12
    assert meta["svd_energy_min"] > 0.99999
    assert meta["verify_max_rel_err"] < 1e-5

    sd = load_file(str(out / "adapter_model.safetensors"))
    a_svd = sd["base_model.model.layers.0.self_attn.q_proj.lora_A.weight"]
    b_svd = sd["base_model.model.layers.0.self_attn.q_proj.lora_B.weight"]
    assert a_svd.shape == (6, 32)
    assert b_svd.shape == (48, 6)
    dw_svd = 2.0 * (b_svd @ a_svd)
    dw_ref = 0.4 * 2.0 * (b1 @ a1) + 0.6 * 2.0 * (b2 @ a2)
    assert torch.allclose(dw_svd, dw_ref, atol=1e-4, rtol=1e-4)

