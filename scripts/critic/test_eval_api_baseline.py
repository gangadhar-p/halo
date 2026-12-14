"""CPU unit tests for `scripts/critic/eval_api_baseline.py`."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import compare_oof  # noqa: E402
import eval_api_baseline as eab  # noqa: E402


def _make_row(idx: int, src: str, y: int, prefix: str = "TRACE BODY") -> dict[str, Any]:
    return {
        "id": f"factory/{src}/run-{idx}@stop.10",
        "source": src,
        "hook": "stop",
        "prefix": prefix,
        "questions": [
            {
                "qid": "outcome.holds",
                "prompt": "DECISION [outcome.holds | outcome]\nWill this run pass?\nOptions: Yes | No",
                "options": ["Yes", "No"],
                "target": 0 if y == 1 else 1,
            }
        ],
    }


def _mock_logprob_response(lp_yes: float | None, lp_no: float | None, *, content: str = "Yes") -> dict[str, Any]:
    top: list[dict[str, Any]] = []
    if lp_yes is not None:
        top.append({"token": "Yes", "logprob": lp_yes})
    if lp_no is not None:
        top.append({"token": "No", "logprob": lp_no})
    top.append({"token": "The", "logprob": -14.0})
    return {
        "id": "chatcmpl-test",
        "model": "mock-flash",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content},
                "logprobs": {
                    "content": [
                        {
                            "token": content,
                            "logprob": lp_yes if lp_yes is not None else -0.01,
                            "top_logprobs": top,
                        }
                    ]
                },
            }
        ],
        "usage": {
            "prompt_tokens": 120,
            "completion_tokens": 1,
            "completion_tokens_details": {"reasoning_tokens": 0},
            "prompt_tokens_details": {"cached_tokens": 40},
        },
    }


def test_truncate_prefix_chars_keeps_head_and_evidence_tail() -> None:
    prefix = "HEAD_TASK_" + ("x" * 1000) + "_TAIL_PYTEST_PASSED"
    clipped, trunc = eab.truncate_prefix_chars(prefix, 200, head_frac=0.35)
    assert trunc is True
    assert len(clipped) == 200
    assert clipped.startswith("HEAD_TASK_")
    assert clipped.endswith("_TAIL_PYTEST_PASSED")
    same, trunc2 = eab.truncate_prefix_chars(prefix, 0)
    assert trunc2 is False
    assert same == prefix


def test_extract_yes_no_logprobs_both_present_and_fallback() -> None:
    res = eab.extract_yes_no_logprobs(_mock_logprob_response(-0.2, -1.7))
    assert res["both_top20"] is True
    assert math.isclose(res["margin"], 1.5, abs_tol=1e-5)
    assert math.isclose(res["p"], eab.sigmoid(1.5), abs_tol=1e-5)

    # Missing No falls back to min_lp - fallback_delta
    res2 = eab.extract_yes_no_logprobs(_mock_logprob_response(-0.01, None), fallback_delta=5.0)
    assert res2["both_top20"] is False
    assert res2["lp_no"] == pytest.approx(-19.0, abs=1e-5)
    assert res2["p"] > 0.999


def test_extract_completion_yes_no_logprobs_and_glm5_template() -> None:
    payload, trunc = eab.build_chat_payload(
        model="zai-org/GLM-5.3-Flash",
        prefix="TRACE",
        question_prompt="Will it hold?",
        mode="completion-logprobs",
        max_prefix_chars=24576,
        head_frac=0.35,
        disable_thinking=True,
        max_tokens=1,
        top_logprobs=20,
        completion_template="glm5",
    )
    assert trunc is False
    assert payload["prompt"].startswith("[gMASK]<sop><|system|>")
    assert payload["prompt"].endswith("<|assistant|><think></think>")
    ds_payload, _ = eab.build_chat_payload(
        model="deepseek-ai/DeepSeek-V4-Pro-0813",
        prefix="TRACE",
        question_prompt="Will it hold?",
        mode="completion-logprobs",
        max_prefix_chars=24576,
        head_frac=0.35,
        disable_thinking=True,
        max_tokens=1,
        top_logprobs=20,
        completion_template="deepseek",
    )
    assert ds_payload["prompt"].endswith("<｜Assistant｜></think>")
    resp = {
        "choices": [
            {
                "text": "Yes",
                "logprobs": {
                    "tokens": ["Yes"],
                    "top_logprobs": [{"Yes": -0.2, "No": -2.2, "The": -6.0}],
                },
            }
        ]
    }
    res = eab.extract_completion_yes_no_logprobs(resp)
    assert res["both_top20"] is True
    assert math.isclose(res["margin"], 2.0, abs_tol=1e-5)
    assert math.isclose(res["p"], eab.sigmoid(2.0), abs_tol=1e-5)


def test_extract_thinking_json_prob() -> None:
    payload, _ = eab.build_chat_payload(
        model="gpt-6.3-astra",
        prefix="TRACE",
        question_prompt="Will it hold?",
        mode="thinking-json",
        max_prefix_chars=24576,
        head_frac=0.35,
        disable_thinking=False,
        max_tokens=16384,
        top_logprobs=20,
        max_tokens_param="max_completion_tokens",
        omit_temperature=True,
        extra_body={"reasoning_effort": "low"},
    )
    assert "temperature" not in payload
    assert "max_tokens" not in payload
    assert payload["max_completion_tokens"] == 16384
    assert payload["reasoning_effort"] == "low"
    resp = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "reasoning_content": "Tests passed cleanly.",
                    "content": '```json\n{"p": 0.82, "answer": "Yes"}\n```',
                }
            }
        ]
    }
    res = eab.extract_thinking_json_prob(resp)
    assert res["p"] == pytest.approx(0.82, abs=1e-5)
    assert res["parsed_answer"] == "Yes"


def test_run_eval_persists_raw_json_resumes_and_feeds_compare_oof(tmp_path: Path) -> None:
    rows = [
        _make_row(0, "swe", 1),
        _make_row(1, "swe", 0),
        _make_row(2, "desktop", 1),
        _make_row(3, "desktop", 0),
    ]
    raw_out = tmp_path / "raw.jsonl"
    oof_out = tmp_path / "oof.jsonl"
    sum_out = tmp_path / "summary.json"
    secret = "sk-do-not-leak-999"
    calls: list[str] = []

    def fake_caller(*, base_url: str, api_key: str, payload: dict[str, Any], timeout_s: float, max_retries: int):
        assert api_key == secret
        assert payload["chat_template_kwargs"] == {"enable_thinking": False}
        user_txt = payload["messages"][1]["content"]
        calls.append(user_txt)
        # Positive rows get higher Yes logit than negative rows
        is_pos = "run-0" in user_txt or "run-2" in user_txt
        resp = _mock_logprob_response(-0.1, -2.5) if is_pos else _mock_logprob_response(-2.5, -0.1, content="No")
        return 200, resp, 0.25

    # Give each row distinct prefix text containing its run id
    for i, r in enumerate(rows):
        r["prefix"] = f"TRACE run-{i} evidence"

    summary = eab.run_eval(
        rows=rows,
        model="deepseek-ai/DeepSeek-V4.1-Flash-1017",
        base_url=eab.DEFAULT_BASE_URL,
        api_key=secret,
        raw_out=raw_out,
        oof_out=oof_out,
        summary_out=sum_out,
        concurrency=2,
        caller=fake_caller,
    )
    assert summary["n"] == 4
    assert summary["n_errors"] == 0
    assert summary["pooled_auroc"] == 1.0
    assert summary["macro_auroc"] == 1.0
    assert summary["both_top20"] == 4
    assert summary["usage"]["prompt_tokens"] == 480
    assert len(calls) == 4

    # Secret must never be written to any output file
    for p in (raw_out, oof_out, sum_out):
        assert secret not in p.read_text(encoding="utf-8")

    # Full verbatim raw API response is persisted
    raw_lines = [json.loads(ln) for ln in raw_out.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(raw_lines) == 4
    assert all(r["raw_response"]["id"] == "chatcmpl-test" for r in raw_lines)

    # Resume makes zero additional API calls
    calls.clear()
    summary2 = eab.run_eval(
        rows=rows,
        model="deepseek-ai/DeepSeek-V4.1-Flash-1017",
        base_url=eab.DEFAULT_BASE_URL,
        api_key=secret,
        raw_out=raw_out,
        oof_out=oof_out,
        summary_out=sum_out,
        resume=True,
        caller=fake_caller,
    )
    assert calls == []
    assert summary2["pooled_auroc"] == 1.0

    # OOF output loads cleanly in compare_oof.py
    loaded = compare_oof._load_oof(oof_out)
    assert len(loaded) == 4
    cmp = compare_oof.compare_oof(loaded, loaded, n_boot=50, seed=42)
    assert cmp["n_matched"] == 4
    assert cmp["pooled_auroc"]["delta"] == 0.0


def test_sampler_and_prompt_parity_with_decision_prefix(tmp_path: Path) -> None:
    try:
        import decision_prefix  # noqa: PLC0415
        import eval_vllm_decision  # noqa: PLC0415
    except ImportError:
        pytest.skip("torch/decision_prefix not available in minimal environment")

    assert eab.SYSTEM_PROMPT == decision_prefix.SYSTEM_PROMPT
    assert eab.PREFIX_BRANCH_SEP == decision_prefix.PREFIX_BRANCH_SEP

    ds = tmp_path / "mini.jsonl"
    rows = [_make_row(i, ["swe", "desktop", "ptb"][i % 3], i % 2) for i in range(15)]
    ds.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    a = eab.load_rows_stratified(ds, max_traces=7, seed=42, require_outcome=True)
    b = eval_vllm_decision.load_rows_stratified(ds, max_traces=7, seed=42, require_outcome=True)
    assert [r["id"] for r in a] == [r["id"] for r in b]
