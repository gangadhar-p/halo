"""Unit tests for scripts/critic/compare_oof.py paired bootstrap comparator."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_oof


def test_paired_compare_detects_clear_improvement() -> None:
    rows_a = {}
    rows_b = {}
    for i in range(80):
        src = "swe" if i < 40 else "safety"
        y = i % 2
        # Model A is near-random; Model B strongly separates positives and negatives
        pa = 0.52 if y == 1 else 0.48
        pb = 0.85 if y == 1 else 0.15
        rows_a[f"id-{i}"] = {"id": f"id-{i}", "source": src, "y": y, "p": pa, "margin": 0.08 if y else -0.08}
        rows_b[f"id-{i}"] = {"id": f"id-{i}", "source": src, "y": y, "p": pb, "margin": 1.73 if y else -1.73}

    res = compare_oof.compare_oof(rows_a, rows_b, n_boot=300, seed=7)
    assert res["n_matched"] == 80
    assert res["brier"]["delta"] < -0.15
    assert res["brier"]["ci95"][1] < 0.0
    assert res["brier"]["p_two_sided"] < 0.01


def test_identical_dumps_zero_parity_diff() -> None:
    rows = {
        f"id-{i}": {"id": f"id-{i}", "source": "swe", "y": i % 2, "p": 0.7 if i % 2 else 0.2, "margin": 0.85 if i % 2 else -1.38}
        for i in range(20)
    }
    res = compare_oof.compare_oof(rows, rows, n_boot=100, seed=1)
    assert res["macro_auroc"]["delta"] == 0.0
    assert res["parity"]["max_abs_dp"] == 0.0
    assert res["parity"]["max_abs_dmargin"] == 0.0


def test_label_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="Label mismatch"):
        compare_oof.compare_oof(
            {"x": {"id": "x", "source": "swe", "y": 1, "p": 0.5, "margin": 0.0}},
            {"x": {"id": "x", "source": "swe", "y": 0, "p": 0.5, "margin": 0.0}},
            n_boot=10,
        )
