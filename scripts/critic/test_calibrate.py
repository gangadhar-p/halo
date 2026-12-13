"""CPU tests for `scripts/critic/calibrate.py`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calibrate as cal  # noqa: E402


def test_fit_temperature_recovers_planted_overconfidence() -> None:
    rng = np.random.default_rng(7)
    true_z = rng.normal(0.0, 1.5, size=4000)
    true_p = 1.0 / (1.0 + np.exp(-true_z))
    y = (rng.random(len(true_p)) < true_p).astype(np.float64)
    # Plant a 2.5x overconfident critic: logits are 2.5 * true_z
    overconf_p = 1.0 / (1.0 + np.exp(-(2.5 * true_z)))

    res = cal.fit_temperature(overconf_p, y)
    assert 2.1 < res["temperature"] < 2.9
    assert res["nll_after"] < res["nll_before"]
    assert res["brier_after"] < res["brier_before"]


def test_cli_reads_eval_json_and_writes_output(tmp_path: Path) -> None:
    val_doc = {
        "p": {
            "ours": [
                {"id": "1", "p": 0.99, "y": 1},
                {"id": "2", "p": 0.95, "y": 1},
                {"id": "3", "p": 0.90, "y": 0},
                {"id": "4", "p": 0.05, "y": 0},
                {"id": "5", "p": 0.01, "y": 0},
                {"id": "6", "p": 0.10, "y": 1},
            ]
        }
    }
    in_path = tmp_path / "val.json"
    out_path = tmp_path / "cal.json"
    in_path.write_text(json.dumps(val_doc), encoding="utf-8")
    assert cal.main(["--val-eval", str(in_path), "--reader", "ours", "--out", str(out_path)]) == 0
    got = json.loads(out_path.read_text(encoding="utf-8"))
    assert got["temperature"] > 1.0
    assert got["nll_after"] <= got["nll_before"]
    assert got["n"] == 6


def test_single_class_raises() -> None:
    with pytest.raises(ValueError, match="both HOLD"):
        cal.fit_temperature(np.array([0.8, 0.7]), np.array([1.0, 1.0]))


def test_fit_domain_calibration_recovers_domain_shifts_and_shrinks_small_domains() -> None:
    rng = np.random.default_rng(13)
    # Two large domains with opposite planted logit shifts (+1.5 and -1.5) plus one tiny domain (n=20)
    z_a = rng.normal(0.0, 1.2, size=1000)
    y_a = (rng.random(1000) < 1.0 / (1.0 + np.exp(-(z_a + 1.5)))).astype(np.float64)
    z_b = rng.normal(0.0, 1.2, size=1000)
    y_b = (rng.random(1000) < 1.0 / (1.0 + np.exp(-(z_b - 1.5)))).astype(np.float64)
    z_small = rng.normal(0.0, 1.2, size=20)
    y_small = (rng.random(20) < 1.0 / (1.0 + np.exp(-(z_small + 1.5)))).astype(np.float64)

    z = np.concatenate([z_a, z_b, z_small])
    p = 1.0 / (1.0 + np.exp(-z))
    y = np.concatenate([y_a, y_b, y_small])
    domains = ["dom_a"] * 1000 + ["dom_b"] * 1000 + ["dom_small"] * 20

    res = cal.fit_domain_calibration(p, y, domains, min_n_shrink=200.0)
    assert res["domain_offsets"]["dom_a"] > 0.8
    assert res["domain_offsets"]["dom_b"] < -0.8
    # Small domain (n=20) is heavily shrunk (20/220 < 0.10x raw offset)
    assert abs(res["domain_offsets"]["dom_small"]) < 0.45
    assert res["nll_after"] < res["nll_global_cal"] < res["nll_before"] + 0.01
    assert res["brier_after"] < res["brier_global_cal"]


def test_domain_of_maps_all_four_eval_split_schemas_to_seven_domains() -> None:
    cases = {
        "swe:swe-s01": "swe",
        "swe:r2egym-verifier": "swe",
        "swe:coderforge-swe-blind": "swe",
        "swe-s18": "swe",
        "claudecode/qwen38_27b/swe-rebench-v2": "swe",
        "claudecode/qwen38_flash_next/scale-swe/thinking-low": "swe",
        "ptb:ptb-p12": "ptb",
        "ptb:pretrainbench-run-blind": "ptb",
        "ptb-p03": "ptb",
        "pybot:pybot-review-v2": "pybot",
        "pybot-w14": "pybot",
        "safety:atbench-blind": "safety",
        "atbench-blind": "safety",
        "browser:agentrewardbench-blind": "browser",
        "desktop:osworld-judge": "desktop",
        "terminal:harbor-tb2": "terminal",
        "terminal:apexagents-tb21-blind": "terminal",
        "cli-failure-eval": "terminal",
    }
    for raw, expected in cases.items():
        assert cal.domain_of(raw) == expected, f"{raw} -> {cal.domain_of(raw)} != {expected}"
    assert cal.domain_of("custom-unseen-folder", split_name="fresh_swe") == "swe"


def test_raw_float64_logits_preserve_ordering_above_float32_sigmoid_saturation() -> None:
    # Float32 sigmoid saturates p=1.0 around z=16.6, and clip(1e-7) flattens z>16.1; passing raw z preserves order!
    z = np.array([18.0, 22.0, 26.0, 30.0], dtype=np.float64)
    p_sat = np.ones_like(z)
    p_from_p = cal.apply_temperature(p_sat, temperature=3.0)
    p_from_z = cal.apply_temperature(p_sat, temperature=3.0, z=z)
    assert np.allclose(p_from_p, p_from_p[0])  # clipped p loses all rank order
    assert np.all(np.diff(p_from_z) > 0.0)  # raw z keeps strict monotonic rank order!


def test_cli_uses_raw_z_even_when_probs_are_saturated_or_prescaled(tmp_path: Path) -> None:
    rng = np.random.default_rng(19)
    true_z = rng.normal(0.0, 1.5, size=1000)
    y = (rng.random(len(true_z)) < 1.0 / (1.0 + np.exp(-true_z))).astype(int)
    # Plant extreme 12x overconfidence so many p saturate to 1.0 / 0.0; raw z keeps full dynamic range!
    raw_z = 12.0 * true_z
    p_sat = np.array([1.0 if zv > 36.0 else (0.0 if zv < -36.0 else 1.0 / (1.0 + np.exp(-zv))) for zv in raw_z])
    ids = [f"it-{i}" for i in range(len(raw_z))]
    val_doc = {
        "p": {"ours": dict(zip(ids, map(float, p_sat), strict=True))},
        "z": {"ours": dict(zip(ids, map(float, raw_z), strict=True))},
        "y": dict(zip(ids, map(int, y), strict=True)),
    }
    in_path = tmp_path / "val_sat.json"
    out_path = tmp_path / "cal_sat.json"
    in_path.write_text(json.dumps(val_doc), encoding="utf-8")
    assert cal.main(["--val-eval", str(in_path), "--reader", "ours", "--out", str(out_path)]) == 0
    got = json.loads(out_path.read_text(encoding="utf-8"))
    assert got["used_raw_logits"] is True
    # Clipped p would underestimate T badly; raw z recovers ~12.0 cleanly!
    assert 9.5 < got["temperature"] < 14.5


