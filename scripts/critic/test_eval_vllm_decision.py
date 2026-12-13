"""Unit tests for stock vLLM Decision Model evaluator helpers (GPU-free)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import eval_vllm_decision as ev  # noqa: E402


def test_parse_adapter_specs_and_duplicate_rejection() -> None:
    assert ev.parse_adapter_specs([]) == [("base", None)]
    assert ev.parse_adapter_specs(["base", "m2=/tmp/a", "/tmp/soup_r128"]) == [
        ("base", None),
        ("m2", "/tmp/a"),
        ("soup_r128", "/tmp/soup_r128"),
    ]
    with pytest.raises(ValueError, match="Duplicate"):
        ev.parse_adapter_specs(["a=/tmp/1", "a=/tmp/2"])


def test_infer_max_lora_rank_rounds_up_to_power_of_two(tmp_path: Path) -> None:
    a64 = tmp_path / "a64"
    a192 = tmp_path / "a192"
    a64.mkdir()
    a192.mkdir()
    (a64 / "adapter_config.json").write_text(json.dumps({"r": 64}), encoding="utf-8")
    (a192 / "adapter_config.json").write_text(json.dumps({"r": 192}), encoding="utf-8")
    assert ev.infer_max_lora_rank([str(a64)]) == 64
    assert ev.infer_max_lora_rank([str(a64), str(a192)]) == 256


def test_extract_pair_margin_and_2q_blend() -> None:
    lp = {10: SimpleNamespace(logprob=-0.2), 20: SimpleNamespace(logprob=-1.7)}
    ly, ln, m, both = ev.extract_pair_margin(lp, 10, 20)
    assert both is True
    assert math.isclose(ly, -0.2)
    assert math.isclose(ln, -1.7)
    assert math.isclose(m, 1.5)

    # Missing negative token falls back to min - 5.0
    lp_miss = {10: SimpleNamespace(logprob=-0.1)}
    _, ln2, m2, both2 = ev.extract_pair_margin(lp_miss, 10, 20, fallback_delta=5.0)
    assert both2 is False
    assert math.isclose(ln2, -5.1)
    assert math.isclose(m2, 5.0)

    assert math.isclose(ev.blend_margins(2.0, -2.0, 0.25), 1.0)


def test_summarize_predictions_raw_and_2q() -> None:
    records = [
        {"id": "1", "source": "swe", "y": 1, "p": 0.9, "p_2q": 0.95, "both_top20": True},
        {"id": "2", "source": "swe", "y": 0, "p": 0.2, "p_2q": 0.10, "both_top20": True},
        {"id": "3", "source": "safety", "y": 1, "p": 0.4, "p_2q": 0.80, "both_top20": True},
        {"id": "4", "source": "safety", "y": 0, "p": 0.6, "p_2q": 0.20, "both_top20": False},
    ]
    res = ev.summarize_predictions(records, verdict_alpha=0.25)
    assert res["n"] == 4
    assert res["both_top20"] == 3
    assert res["per_source"]["swe"]["auroc"] == 1.0
    assert res["per_source"]["safety"]["auroc"] == 0.0
    assert res["macro_auroc"] == 0.5
    # 2Q ensemble flips safety from 0.0 -> 1.0!
    assert res["ensemble_2q"]["macro_auroc"] == 1.0
    assert res["ensemble_2q"]["brier"] < res["brier"]


def test_load_rows_stratified_splits_strictly_on_newline_and_filters_hook(tmp_path: Path) -> None:
    p = tmp_path / "data.jsonl"
    rows = [
        {"id": f"swe-{i}", "source": "swe", "hook": "stop" if i < 2 else "post", "text": "line\u2028inside"} for i in range(4)
    ] + [
        {"id": f"saf-{i}", "source": "safety", "hook": "stop", "text": "ok"} for i in range(4)
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    picked = ev.load_rows_stratified(p, max_traces=4, hook="stop", seed=42)
    assert len(picked) == 4
    assert all(r["hook"] == "stop" for r in picked)
    assert sum(1 for r in picked if r["source"] == "swe") == 2
    assert sum(1 for r in picked if r["source"] == "safety") == 2


def test_parse_split_specs() -> None:
    specs = ev.parse_split_specs(
        [
            "val512=/tmp/v.jsonl:512",
            "test1024=/tmp/t.jsonl:1024:stop",
            "fresh=/tmp/f.jsonl",
            "hfsplit=hf://org/ds/eval/test512_v3.jsonl:512:stop",
        ],
        dataset=None,
        max_traces=0,
        hook="",
    )
    assert specs == [
        ("val512", Path("/tmp/v.jsonl"), 512, ""),
        ("test1024", Path("/tmp/t.jsonl"), 1024, "stop"),
        ("fresh", Path("/tmp/f.jsonl"), 0, ""),
        ("hfsplit", "hf://org/ds/eval/test512_v3.jsonl", 512, "stop"),
    ]


def test_multihead_extractors_and_oof_combiner() -> None:
    import fit_multihead_combiner as fmc  # noqa: PLC0415

    # First-vs-rest log-odds: A=-0.1 vs B=-2.0, C=-3.0 -> A - log(exp(-2)+exp(-3))
    lp = {
        1: SimpleNamespace(logprob=-0.1),
        2: SimpleNamespace(logprob=-2.0),
        3: SimpleNamespace(logprob=-3.0),
    }
    m = ev.extract_choice_first_vs_rest_margin(lp, (1, 2, 3))
    expected = -0.1 - math.log(math.exp(-2.0) + math.exp(-3.0))
    assert math.isclose(m, expected, rel_tol=1e-6)

    # Verdict ordinal score: A=accept dominant -> close to +1.0; B=reject dominant -> close to -1.0
    lp_a = {1: SimpleNamespace(logprob=0.0), 2: SimpleNamespace(logprob=-10.0), 3: SimpleNamespace(logprob=-10.0), 4: SimpleNamespace(logprob=-10.0)}
    assert ev.extract_verdict_ordinal_score(lp_a, (1, 2, 3, 4)) > 0.99
    lp_b = {1: SimpleNamespace(logprob=-10.0), 2: SimpleNamespace(logprob=0.0), 3: SimpleNamespace(logprob=-10.0), 4: SimpleNamespace(logprob=-10.0)}
    assert ev.extract_verdict_ordinal_score(lp_b, (1, 2, 3, 4)) < -0.99

    # Synthetic OOF combiner beats noisy single-head outcome when cause/advice carry complementary signal
    def _make(seed_off: int, n: int) -> list[dict]:
        rows = []
        for i in range(n):
            y = 1 if i % 2 == 0 else 0
            sig = 1.0 if y == 1 else -1.0
            noise = 0.8 if ((i + seed_off) % 3 == 0) else -0.8
            m_out = 0.4 * sig + noise
            m_cause = 1.6 * sig - 0.2 * noise
            m_adv = 1.4 * sig
            heads = {
                "outcome.holds": m_out,
                "say.verdict.ab": 1.2 * sig,
                "say.verdict.ord": 0.7 * sig,
                "say.cause.stop": m_cause,
                "say.advice.stop": m_adv,
                "group.issue.problem.goal": -1.0 * sig,
                "group.issue.solution.code": -1.1 * sig,
                "group.issue.solution.approach": -0.9 * sig,
                "group.issue.process.check": -0.8 * sig,
                "group.issue.process.claim": -0.7 * sig,
                "group.issue.process.end": -0.6 * sig,
                "group.issue.environment.safety": -0.2 * sig,
                "group.good.solution": 1.0 * sig,
            }
            m4 = ev.blend_core_4q(m_out, heads["say.verdict.ab"], m_cause, m_adv)
            rows.append(
                {
                    "id": f"r-{seed_off}-{i}",
                    "source": "swe",
                    "y": y,
                    "p": ev.sigmoid(m_out),
                    "p_2q": ev.sigmoid(ev.blend_margins(m_out, heads["say.verdict.ab"], 0.25)),
                    "p_4q": ev.sigmoid(m4),
                    "heads": heads,
                }
            )
        return rows

    rep = fmc.evaluate_all_variants(_make(0, 80), {"heldout": _make(100, 80)})
    assert rep["splits"]["heldout"]["oof_4core"]["pooled_auroc"] > rep["splits"]["heldout"]["raw_1q"]["pooled_auroc"]
    assert rep["splits"]["heldout"]["oof_12head"]["pooled_auroc"] > rep["splits"]["heldout"]["raw_1q"]["pooled_auroc"]
    assert rep["splits"]["heldout"]["zero_fit_4q"]["pooled_auroc"] > rep["splits"]["heldout"]["raw_1q"]["pooled_auroc"]


def test_load_rows_stratified_filters_outcome_before_sampling(tmp_path: Path) -> None:
    p = tmp_path / "mix.jsonl"
    rows = [
        {"id": f"no-out-{i}", "source": "agentic", "hook": "stop", "questions": [{"qid": "say.verdict.stop"}]}
        for i in range(6)
    ] + [
        {"id": f"yes-out-{i}", "source": "swe", "hook": "stop", "questions": [{"qid": "outcome.holds"}]}
        for i in range(4)
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    loaded = ev.load_rows_stratified(p, max_traces=4, hook="stop", seed=42, require_outcome=True)
    assert len(loaded) == 4
    assert all(r["id"].startswith("yes-out-") for r in loaded)


def test_supports_kwarg_handles_msgspec_struct() -> None:
    class FakeMsgspecSamplingParams:
        __struct_fields__ = ("max_tokens", "logprobs", "logprob_token_ids")

        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

    assert ev._supports_kwarg(FakeMsgspecSamplingParams, "logprob_token_ids") is True
    assert ev._supports_kwarg(FakeMsgspecSamplingParams, "nonexistent_field") is False

    kw = ev._build_sampling_params_kwargs(FakeMsgspecSamplingParams, [20, 10, 10], strict_logprobs=True)
    assert kw["logprob_token_ids"] == [10, 20]
    assert kw["logprobs"] == 2
