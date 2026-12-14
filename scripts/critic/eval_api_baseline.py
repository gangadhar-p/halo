#!/usr/bin/env python3
"""OpenAI-compatible API baseline evaluator for Trace Critic benchmarks (e.g. test512_v3).

Evaluates frontier open-weight API models (such as `deepseek-ai/DeepSeek-V4.1-Flash-1017`
or `zai-org/GLM-5.3-Flash` on Nebius Token Factory) on the exact same stratified 512-trace
benchmark (`eval/test512_v3.jsonl`, `--max-traces 512 --seed 42`) and `outcome.holds`
prompt used by `eval_decision.py` and `eval_vllm_decision.py`.

Supports three modes:
  - `logprobs` (default): single-token non-thinking `/chat/completions` evaluation
    (`max_tokens=1`, `temperature=0.0`, `logprobs=True`, `top_logprobs=20`, optional
    `chat_template_kwargs={"enable_thinking": False}`) computing exact continuous
    `P(Yes) = sigmoid(lp(Yes) - lp(No))` apples-to-apples with 1-pass Trace Critic 26B.
  - `completion-logprobs`: single-token non-thinking `/completions` evaluation using an
    explicit closed-thinking template (e.g. `--completion-template glm5` for models whose
    chat template hardcodes `<think>`, such as `zai-org/GLM-5.3-Flash`), returning exact
    `Yes`/`No` logprobs with zero reasoning tokens.
  - `thinking-json`: chain-of-thought reasoning returning a calibrated probability JSON
    `{"p": <0.0-1.0>, "answer": "Yes"|"No"}` for models that reason before answering.

Stores every verbatim API response JSON line-by-line to `--raw-out` (with `--resume`
support), emits OOF predictions compatible with `scripts/critic/compare_oof.py` to
`--oof-out`, and writes aggregate AUROC / 7-domain macro / Brier / CE / latency / usage
metrics to `--out`.

Example:
    export NEBIUS_API_KEY=...
    python3 scripts/critic/eval_api_baseline.py \\
      --model deepseek-ai/DeepSeek-V4.1-Flash-1017 \\
      --dataset hf://gangadhar-payyavula/trace-critic-data@aae61b3ffcee5a8644879767ee858deab1eb1e20/eval/test512_v3.jsonl \\
      --max-traces 512 --seed 42 \\
      --raw-out outputs/deepseek_v41_flash_raw.jsonl \\
      --oof-out outputs/deepseek_v41_flash_oof.jsonl \\
      --out outputs/deepseek_v41_flash_summary.json
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import hf_uri  # noqa: E402

DEFAULT_BASE_URL = "https://api.tokenfactory.nebius.com/v1"
DEFAULT_DATASET = (
    "hf://gangadhar-payyavula/trace-critic-data"
    "@aae61b3ffcee5a8644879767ee858deab1eb1e20/eval/test512_v3.jsonl"
)
SYSTEM_PROMPT = (
    "You are a coding-agent trajectory decision model. Read the trajectory record, "
    "then answer the decision question with exactly one option token."
)
THINKING_JSON_SYSTEM_PROMPT = (
    "You are a coding-agent trajectory decision model. Read the trajectory record carefully, "
    "reason about whether the run will pass its hidden verification tests, and respond with a "
    'JSON object of the form {"p": <probability between 0.0 and 1.0>, "answer": "Yes" or "No"} '
    "with no extra text outside the JSON."
)
PREFIX_BRANCH_SEP = "\n\n---\n\n"
DEFAULT_HEAD_FRAC = 0.35
MIDDLE_ELLIPSIS = "\n\n... [middle truncated for fixed context budget] ...\n\n"


def sigmoid(margin: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, float(margin)))))


def _logsumexp(vals: Sequence[float]) -> float:
    m = max(vals)
    return m + math.log(sum(math.exp(v - m) for v in vals))


def binary_auroc(ys: Sequence[int], ps: Sequence[float]) -> float | None:
    """Exact rank-based Mann-Whitney U AUROC matching `decision_prefix.binary_auroc`."""
    pos = [p for y, p in zip(ys, ps, strict=True) if y == 1]
    neg = [p for y, p in zip(ys, ps, strict=True) if y == 0]
    if not pos or not neg:
        return None
    pairs = sorted(zip(ps, ys, strict=True), key=lambda x: x[0])
    rank_sum = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i + 1
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        pos_in_tie = sum(pairs[k][1] for k in range(i, j))
        rank_sum += pos_in_tie * avg_rank
        i = j
    return (rank_sum - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))


def binary_brier(ys: Sequence[int], ps: Sequence[float]) -> float | None:
    if not ys:
        return None
    return sum((float(p) - int(y)) ** 2 for y, p in zip(ys, ps, strict=True)) / len(ys)


def stratified_sample_by_source(rows: list[dict[str, Any]], max_rows: int, seed: int) -> list[dict[str, Any]]:
    """Exact round-robin source-stratified sampler matching `eval_vllm_decision.py` & `eval_decision.py`."""
    if max_rows <= 0 or len(rows) <= max_rows:
        out = list(rows)
        random.Random(seed).shuffle(out)
        return out
    rng = random.Random(seed)
    by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_src[str(r.get("source", "unknown"))].append(r)
    for src in by_src:
        rng.shuffle(by_src[src])
    sources = sorted(by_src.keys())
    cursors = dict.fromkeys(sources, 0)
    selected: list[dict[str, Any]] = []
    while len(selected) < max_rows:
        progressed = False
        for s in sources:
            c = cursors[s]
            if c < len(by_src[s]):
                selected.append(by_src[s][c])
                cursors[s] = c + 1
                progressed = True
                if len(selected) >= max_rows:
                    break
        if not progressed:
            break
    rng.shuffle(selected)
    return selected


def load_rows_stratified(
    path: Path,
    *,
    max_traces: int = 0,
    hook: str = "",
    seed: int = 42,
    require_outcome: bool = True,
) -> list[dict[str, Any]]:
    """Read JSONL rows (splitting strictly on `\\n`), matching `eval_vllm_decision.load_rows_stratified`."""
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for ln in f:
            s = ln.rstrip("\n")
            if not s:
                continue
            obj = json.loads(s)
            if hook and str(obj.get("hook", "stop")) != hook:
                continue
            if require_outcome and not any(
                str(q.get("qid", "")) == "outcome.holds" for q in (obj.get("questions") or ())
            ):
                continue
            rows.append(obj)
    if max_traces > 0:
        return stratified_sample_by_source(rows, max_traces, seed + 777)
    return rows


def truncate_prefix_chars(
    prefix: str,
    max_chars: int,
    *,
    head_frac: float = DEFAULT_HEAD_FRAC,
) -> tuple[str, bool]:
    """Trim only the middle of `prefix` (evidence-last 35% head / 65% tail) when `max_chars > 0`."""
    if max_chars <= 0 or len(prefix) <= max_chars:
        return prefix, False
    budget = max(0, max_chars - len(MIDDLE_ELLIPSIS))
    if budget < 64:
        return prefix[:max_chars], True
    head_n = int(budget * head_frac)
    tail_n = budget - head_n
    return prefix[:head_n] + MIDDLE_ELLIPSIS + prefix[-tail_n:], True


def extract_outcome_question(row: Mapping[str, Any]) -> tuple[str, int]:
    """Return `(question_prompt, y_int)` for `outcome.holds` in `row`."""
    for q in row.get("questions") or ():
        if str(q.get("qid", "")) == "outcome.holds":
            raw_targets = q.get("targets")
            if isinstance(raw_targets, (list, tuple)) and raw_targets:
                t_set = {int(t) for t in raw_targets}
                y = 1 if 0 in t_set else 0
            else:
                y = 1 if int(q["target"]) == 0 else 0
            return str(q["prompt"]), y
    raise ValueError(f"Row {row.get('id')!r} has no outcome.holds question")


def _score_top_logprob_pairs(
    pairs: Sequence[tuple[str, float]],
    *,
    content: str,
    fallback_delta: float = 5.0,
) -> dict[str, Any]:
    yes_lps: list[float] = []
    no_lps: list[float] = []
    all_lps: list[float] = []
    for tok_raw, lp_val in pairs:
        if not math.isfinite(lp_val):
            continue
        all_lps.append(lp_val)
        norm = tok_raw.strip().strip('"\'`*.:').lower()
        if norm == "yes":
            yes_lps.append(lp_val)
        elif norm == "no":
            no_lps.append(lp_val)

    has_yes = bool(yes_lps)
    has_no = bool(no_lps)
    min_lp = (min(all_lps) - float(fallback_delta)) if all_lps else -20.0

    if has_yes and has_no:
        lp_yes = _logsumexp(yes_lps)
        lp_no = _logsumexp(no_lps)
        both_top20 = True
    elif has_yes:
        lp_yes = _logsumexp(yes_lps)
        lp_no = min_lp
        both_top20 = False
    elif has_no:
        lp_yes = min_lp
        lp_no = _logsumexp(no_lps)
        both_top20 = False
    else:
        c_norm = content.strip().strip('"\'`*.:').lower()
        if c_norm.startswith("yes"):
            lp_yes, lp_no = -0.1, -0.1 - float(fallback_delta)
        elif c_norm.startswith("no"):
            lp_yes, lp_no = -0.1 - float(fallback_delta), -0.1
        else:
            lp_yes, lp_no = -10.0, -10.0
        both_top20 = False

    margin = float(lp_yes - lp_no)
    p = sigmoid(margin)
    return {
        "lp_yes": round(float(lp_yes), 6),
        "lp_no": round(float(lp_no), 6),
        "margin": round(margin, 6),
        "logit": round(margin, 6),
        "p": round(p, 6),
        "both_top20": both_top20,
        "parsed_answer": content.strip()[:32],
    }


def extract_yes_no_logprobs(
    response: Mapping[str, Any],
    *,
    fallback_delta: float = 5.0,
) -> dict[str, Any]:
    """Extract continuous `P(Yes)` from `/chat/completions` `choices[0].logprobs.content[0].top_logprobs`."""
    choices = response.get("choices") or []
    if not choices:
        raise ValueError("API response contained no choices")
    ch = choices[0]
    msg = ch.get("message") or {}
    content = str(msg.get("content") or "")
    lp_obj = ch.get("logprobs") or {}
    lp_content = lp_obj.get("content") or []
    if not lp_content:
        raise ValueError(
            f"API response missing choices[0].logprobs.content (finish_reason={ch.get('finish_reason')!r}, "
            f"content={content[:80]!r})"
        )

    tok_entry = lp_content[0]
    for cand in lp_content:
        if str(cand.get("token", "")).strip():
            tok_entry = cand
            break

    top_list = list(tok_entry.get("top_logprobs") or [])
    if not top_list and "token" in tok_entry and "logprob" in tok_entry:
        top_list = [{"token": tok_entry["token"], "logprob": tok_entry["logprob"]}]

    pairs = [(str(item.get("token", "")), float(item["logprob"])) for item in top_list]
    return _score_top_logprob_pairs(pairs, content=content, fallback_delta=fallback_delta)


def extract_completion_yes_no_logprobs(
    response: Mapping[str, Any],
    *,
    fallback_delta: float = 5.0,
) -> dict[str, Any]:
    """Extract continuous `P(Yes)` from `/completions` `choices[0].logprobs.top_logprobs[0]`."""
    choices = response.get("choices") or []
    if not choices:
        raise ValueError("API response contained no choices")
    ch = choices[0]
    content = str(ch.get("text") or "")
    lp_obj = ch.get("logprobs") or {}
    top_dicts = lp_obj.get("top_logprobs") or []
    tokens = lp_obj.get("tokens") or []
    if not top_dicts:
        raise ValueError(
            f"Completion response missing choices[0].logprobs.top_logprobs "
            f"(finish_reason={ch.get('finish_reason')!r}, text={content[:80]!r})"
        )

    pick_idx = 0
    for i, tok in enumerate(tokens):
        if str(tok).strip():
            pick_idx = i
            break
    top_map = top_dicts[min(pick_idx, len(top_dicts) - 1)] or {}
    pairs = [(str(k), float(v)) for k, v in top_map.items()]
    return _score_top_logprob_pairs(pairs, content=content, fallback_delta=fallback_delta)


_JSON_OBJ_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)
_P_FIELD_RE = re.compile(r'"p"\s*:\s*([01](?:\.\d+)?|\.\d+)')


def extract_thinking_json_prob(response: Mapping[str, Any]) -> dict[str, Any]:
    """Parse calibrated `{"p": float, "answer": "Yes"|"No"}` from a reasoning-mode response."""
    choices = response.get("choices") or []
    if not choices:
        raise ValueError("API response contained no choices")
    msg = choices[0].get("message") or {}
    content = str(msg.get("content") or "").strip()
    p_val: float | None = None
    ans = ""

    # Try fenced or raw JSON objects (scan from the last JSON object backwards)
    for m in reversed(list(_JSON_OBJ_RE.finditer(content))):
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "p" in obj:
            raw_p = float(obj["p"])
            if 0.0 <= raw_p <= 1.0 and math.isfinite(raw_p):
                p_val = raw_p
                ans = str(obj.get("answer") or "")
                break

    if p_val is None:
        m_p = _P_FIELD_RE.search(content)
        if m_p:
            raw_p = float(m_p.group(1))
            if 0.0 <= raw_p <= 1.0:
                p_val = raw_p

    if p_val is None:
        low = content.lower()
        if re.search(r"\byes\b", low) and not re.search(r"\bno\b", low):
            p_val, ans = 0.85, "Yes"
        elif re.search(r"\bno\b", low) and not re.search(r"\byes\b", low):
            p_val, ans = 0.15, "No"
        else:
            raise ValueError(f"Could not parse probability JSON from content={content[:200]!r}")

    p_clip = min(max(p_val, 1e-6), 1.0 - 1e-6)
    margin = math.log(p_clip / (1.0 - p_clip))
    return {
        "lp_yes": round(math.log(p_clip), 6),
        "lp_no": round(math.log(1.0 - p_clip), 6),
        "margin": round(margin, 6),
        "logit": round(margin, 6),
        "p": round(p_val, 6),
        "both_top20": False,
        "parsed_answer": ans or ("Yes" if p_val >= 0.5 else "No"),
    }


def format_completion_prompt(system_prompt: str, user_content: str, template: str) -> str:
    """Format a closed-thinking prompt for `/completions` matching the target model's native chat template."""
    if template == "glm5":
        return f"[gMASK]<sop><|system|>{system_prompt}<|user|>{user_content}<|assistant|><think></think>"
    if template == "deepseek":
        return f"<｜begin▁of▁sentence｜>{system_prompt}<｜User｜>{user_content}<｜Assistant｜></think>"
    if template == "plain":
        return f"{system_prompt}\n\n{user_content}\n\nAnswer:"
    raise ValueError(f"Unsupported completion_template {template!r}; expected 'glm5', 'deepseek', or 'plain'")


def build_chat_payload(
    *,
    model: str,
    prefix: str,
    question_prompt: str,
    mode: str,
    max_prefix_chars: int,
    head_frac: float,
    disable_thinking: bool,
    max_tokens: int,
    top_logprobs: int,
    completion_template: str = "glm5",
    max_tokens_param: str = "max_tokens",
    omit_temperature: bool = False,
    extra_body: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], bool]:
    """Construct the OpenAI-compatible `/chat/completions` or `/completions` JSON request payload."""
    clipped_prefix, was_truncated = truncate_prefix_chars(prefix, max_prefix_chars, head_frac=head_frac)
    if mode == "logprobs":
        sys_prompt = SYSTEM_PROMPT
        user_content = clipped_prefix + PREFIX_BRANCH_SEP + question_prompt
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_content},
            ],
            "temperature": 0.0,
            max_tokens_param: max_tokens,
            "logprobs": True,
            "top_logprobs": top_logprobs,
        }
        if disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
    elif mode == "completion-logprobs":
        user_content = clipped_prefix + PREFIX_BRANCH_SEP + question_prompt
        payload = {
            "model": model,
            "prompt": format_completion_prompt(SYSTEM_PROMPT, user_content, completion_template),
            "temperature": 0.0,
            max_tokens_param: max_tokens,
            "logprobs": top_logprobs,
        }
    elif mode == "thinking-json":
        sys_prompt = THINKING_JSON_SYSTEM_PROMPT
        user_content = (
            clipped_prefix
            + PREFIX_BRANCH_SEP
            + question_prompt
            + '\n\nReturn only a JSON object: {"p": <probability 0.0-1.0 that the answer is Yes>, "answer": "Yes" or "No"}.'
        )
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_content},
            ],
            "temperature": 0.0,
            max_tokens_param: max_tokens,
        }
    else:
        raise ValueError(f"Unsupported mode {mode!r}; expected 'logprobs', 'completion-logprobs', or 'thinking-json'")

    if omit_temperature:
        payload.pop("temperature", None)

    if extra_body:
        for k, v in extra_body.items():
            if v is None:
                payload.pop(k, None)
            elif isinstance(v, dict) and isinstance(payload.get(k), dict):
                merged = dict(payload[k])
                merged.update(v)
                payload[k] = merged
            else:
                payload[k] = v
    return payload, was_truncated


def post_chat_completion(
    *,
    base_url: str,
    api_key: str,
    payload: Mapping[str, Any],
    timeout_s: float = 90.0,
    max_retries: int = 5,
    endpoint: str = "/chat/completions",
) -> tuple[int, dict[str, Any], float]:
    """POST to `<base_url><endpoint>` with exponential backoff on 429/5xx/network errors."""
    url = base_url.rstrip("/") + "/" + endpoint.lstrip("/")
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "halo-eval-api-baseline/1.0",
    }
    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        t0 = time.perf_counter()
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                status = int(resp.status)
                raw = resp.read().decode("utf-8")
                dt = time.perf_counter() - t0
                return status, json.loads(raw), dt
        except urllib.error.HTTPError as e:
            err_body = ""
            with contextlib.suppress(Exception):
                err_body = e.read().decode("utf-8", errors="replace")[:500]
            retryable = e.code in (408, 409, 429, 500, 502, 503, 504, 529)
            last_err = RuntimeError(f"HTTP {e.code}: {err_body}")
            if not retryable or attempt >= max_retries:
                raise last_err from e
            retry_after = e.headers.get("Retry-After") if e.headers else None
            delay = float(retry_after) if (retry_after and retry_after.replace(".", "", 1).isdigit()) else min(30.0, (1.8**attempt) + random.uniform(0.1, 0.8))
            time.sleep(delay)
        except Exception as e:
            last_err = e
            if attempt >= max_retries:
                raise
            time.sleep(min(30.0, (1.8**attempt) + random.uniform(0.1, 0.8)))
    raise RuntimeError(f"Exhausted retries: {last_err}")


def summarize_records(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute pooled AUROC, 7-domain macro AUROC, Brier, CE, accuracy, and per-source breakdown."""
    valid = [r for r in records if r.get("error") is None and r.get("p") is not None]
    ys = [int(r["y"]) for r in valid]
    ps = [float(r["p"]) for r in valid]
    by_src: dict[str, tuple[list[int], list[float]]] = defaultdict(lambda: ([], []))
    for r, y, p in zip(valid, ys, ps, strict=True):
        s = str(r.get("source", "unknown"))
        by_src[s][0].append(y)
        by_src[s][1].append(p)

    per_source: dict[str, dict[str, Any]] = {}
    valid_a: list[float] = []
    for s, (sys_l, sps_l) in sorted(by_src.items()):
        a = binary_auroc(sys_l, sps_l)
        b = binary_brier(sys_l, sps_l)
        if a is not None:
            valid_a.append(a)
        per_source[s] = {
            "n": len(sys_l),
            "auroc": round(a, 4) if a is not None else None,
            "brier": round(b, 4) if b is not None else None,
        }

    pooled = binary_auroc(ys, ps)
    brier = binary_brier(ys, ps)
    eps = 1e-7
    ce = (
        -sum(
            y * math.log(max(eps, min(1.0 - eps, p))) + (1 - y) * math.log(max(eps, min(1.0 - eps, 1.0 - p)))
            for y, p in zip(ys, ps, strict=True)
        )
        / max(1, len(ys))
    )
    acc = sum(1 for y, p in zip(ys, ps, strict=True) if (p >= 0.5) == (y == 1)) / max(1, len(ys))

    latencies = sorted(float(r["latency_s"]) for r in valid if r.get("latency_s") is not None)
    all_latencies = sorted(float(r["latency_s"]) for r in records if r.get("latency_s") is not None)
    p50 = latencies[len(latencies) // 2] if latencies else None
    p95 = latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))] if latencies else None
    all_p50 = all_latencies[len(all_latencies) // 2] if all_latencies else None
    all_p95 = all_latencies[min(len(all_latencies) - 1, int(0.95 * len(all_latencies)))] if all_latencies else None

    prompt_toks = 0
    comp_toks = 0
    reas_toks = 0
    cached_toks = 0
    for r in records:
        usage = (r.get("raw_response") or {}).get("usage") or {}
        prompt_toks += int(usage.get("prompt_tokens") or 0)
        comp_toks += int(usage.get("completion_tokens") or 0)
        cdet = usage.get("completion_tokens_details") or {}
        pdet = usage.get("prompt_tokens_details") or {}
        reas_toks += int(cdet.get("reasoning_tokens") or usage.get("reasoning_tokens") or 0)
        cached_toks += int(pdet.get("cached_tokens") or usage.get("prompt_cache_hit_tokens") or 0)

    return {
        "n": len(valid),
        "n_total": len(records),
        "n_errors": len(records) - len(valid),
        "pooled_auroc": round(pooled, 4) if pooled is not None else None,
        "macro_auroc": round(sum(valid_a) / len(valid_a), 4) if valid_a else None,
        "brier": round(brier, 4) if brier is not None else None,
        "ce": round(ce, 4),
        "acc": round(acc, 4),
        "both_top20": sum(1 for r in valid if r.get("both_top20")),
        "truncated_prefixes": sum(1 for r in valid if r.get("prefix_truncated")),
        "per_source": per_source,
        "usage": {
            "prompt_tokens": prompt_toks,
            "completion_tokens": comp_toks,
            "reasoning_tokens": reas_toks,
            "cached_tokens": cached_toks,
        },
        "latency_s": {
            "mean": round(sum(all_latencies) / len(all_latencies), 3) if all_latencies else None,
            "p50": round(all_p50, 3) if all_p50 is not None else None,
            "p95": round(all_p95, 3) if all_p95 is not None else None,
            "valid_mean": round(sum(latencies) / len(latencies), 3) if latencies else None,
            "valid_p50": round(p50, 3) if p50 is not None else None,
            "valid_p95": round(p95, 3) if p95 is not None else None,
        },
    }


def _load_existing_raw(raw_out: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if not raw_out.is_file():
        return done
    with raw_out.open("r", encoding="utf-8") as fh:
        for ln in fh:
            s = ln.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            rid = str(obj.get("id") or "")
            if rid and obj.get("error") is None and obj.get("p") is not None:
                done[rid] = obj
    return done


def run_eval(
    *,
    rows: Sequence[Mapping[str, Any]],
    model: str,
    base_url: str,
    api_key: str,
    mode: str = "logprobs",
    max_prefix_chars: int = 24576,
    head_frac: float = DEFAULT_HEAD_FRAC,
    disable_thinking: bool = True,
    max_tokens: int = 1,
    top_logprobs: int = 20,
    fallback_delta: float = 5.0,
    completion_template: str = "glm5",
    max_tokens_param: str = "max_tokens",
    omit_temperature: bool = False,
    concurrency: int = 16,
    timeout_s: float = 90.0,
    max_retries: int = 5,
    extra_body: Mapping[str, Any] | None = None,
    raw_out: Path | None = None,
    oof_out: Path | None = None,
    summary_out: Path | None = None,
    resume: bool = True,
    dataset_label: str = "",
    seed: int = 42,
    caller: Callable[..., tuple[int, dict[str, Any], float]] = post_chat_completion,
) -> dict[str, Any]:
    """Evaluate `rows` concurrently, persist raw API JSONL + OOF JSONL, and return summary dict."""
    t_start = time.perf_counter()
    existing: dict[str, dict[str, Any]] = {}
    if raw_out is not None:
        raw_out.parent.mkdir(parents=True, exist_ok=True)
        if resume:
            existing = _load_existing_raw(raw_out)

    prepared: list[tuple[int, dict[str, Any]]] = []
    for idx, row in enumerate(rows):
        rid = str(row.get("id", f"row-{idx}"))
        q_prompt, y_val = extract_outcome_question(row)
        prepared.append(
            (
                idx,
                {
                    "idx": idx,
                    "id": rid,
                    "source": str(row.get("source", "unknown")),
                    "hook": str(row.get("hook", "stop")),
                    "y": y_val,
                    "prefix": str(row.get("prefix", "")),
                    "question_prompt": q_prompt,
                },
            )
        )

    results_by_id: dict[str, dict[str, Any]] = {}
    todo: list[tuple[int, dict[str, Any]]] = []
    for idx, item in prepared:
        rid = item["id"]
        if rid in existing:
            rec = dict(existing[rid])
            rec["idx"] = idx
            results_by_id[rid] = rec
        else:
            todo.append((idx, item))

    if existing:
        print(f"[eval_api] Resuming: {len(results_by_id)} cached, {len(todo)} remaining", flush=True)

    write_lock = threading.Lock()
    raw_fh = raw_out.open("a" if (resume and raw_out.exists()) else "w", encoding="utf-8") if raw_out is not None else None

    def _eval_one(idx: int, item: dict[str, Any]) -> dict[str, Any]:
        payload, was_truncated = build_chat_payload(
            model=model,
            prefix=item["prefix"],
            question_prompt=item["question_prompt"],
            mode=mode,
            max_prefix_chars=max_prefix_chars,
            head_frac=head_frac,
            disable_thinking=disable_thinking,
            max_tokens=max_tokens,
            top_logprobs=top_logprobs,
            completion_template=completion_template,
            max_tokens_param=max_tokens_param,
            omit_temperature=omit_temperature,
            extra_body=extra_body,
        )
        endpoint = "/completions" if mode == "completion-logprobs" else "/chat/completions"
        user_chars = (
            len(payload["prompt"])
            if mode == "completion-logprobs"
            else len(payload["messages"][1]["content"])
        )
        req_meta = {
            "model": model,
            "mode": mode,
            "endpoint": endpoint,
            "temperature": payload.get("temperature"),
            "max_prefix_chars": max_prefix_chars,
            "head_frac": head_frac,
            "disable_thinking": disable_thinking if mode in ("logprobs", "completion-logprobs") else False,
            "completion_template": completion_template if mode == "completion-logprobs" else None,
            "max_tokens": max_tokens,
            "max_tokens_param": max_tokens_param,
            "top_logprobs": top_logprobs if mode in ("logprobs", "completion-logprobs") else None,
            "extra_body": dict(extra_body) if extra_body else None,
            "user_chars": user_chars,
        }
        status: int | None = None
        resp_json: dict[str, Any] | None = None
        latency_s: float | None = None
        try:
            call_kwargs: dict[str, Any] = {
                "base_url": base_url,
                "api_key": api_key,
                "payload": payload,
                "timeout_s": timeout_s,
                "max_retries": max_retries,
            }
            if mode == "completion-logprobs":
                call_kwargs["endpoint"] = endpoint
            status, resp_json, latency_s = caller(**call_kwargs)
            if mode == "logprobs":
                parsed = extract_yes_no_logprobs(resp_json, fallback_delta=fallback_delta)
            elif mode == "completion-logprobs":
                parsed = extract_completion_yes_no_logprobs(resp_json, fallback_delta=fallback_delta)
            else:
                parsed = extract_thinking_json_prob(resp_json)
            rec: dict[str, Any] = {
                "idx": idx,
                "id": item["id"],
                "source": item["source"],
                "hook": item["hook"],
                "y": item["y"],
                "prefix_chars": len(item["prefix"]),
                "prefix_truncated": was_truncated,
                "http_status": status,
                "latency_s": round(latency_s, 4),
                "request_meta": req_meta,
                **parsed,
                "error": None,
                "raw_response": resp_json,
            }
        except Exception as exc:
            rec = {
                "idx": idx,
                "id": item["id"],
                "source": item["source"],
                "hook": item["hook"],
                "y": item["y"],
                "prefix_chars": len(item["prefix"]),
                "prefix_truncated": was_truncated,
                "http_status": status,
                "latency_s": round(latency_s, 4) if latency_s is not None else None,
                "request_meta": req_meta,
                "lp_yes": None,
                "lp_no": None,
                "margin": None,
                "logit": None,
                "p": None,
                "both_top20": False,
                "parsed_answer": None,
                "error": str(exc)[:500],
                "raw_response": resp_json,
            }
        if raw_fh is not None:
            line = json.dumps(rec, ensure_ascii=False)
            with write_lock:
                raw_fh.write(line + "\n")
                raw_fh.flush()
        return rec

    completed = len(results_by_id)
    total = len(prepared)
    try:
        if todo:
            max_workers = max(1, min(int(concurrency), len(todo)))
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = {pool.submit(_eval_one, idx, item): item["id"] for idx, item in todo}
                for fut in as_completed(futs):
                    rec = fut.result()
                    results_by_id[rec["id"]] = rec
                    completed += 1
                    if completed % 32 == 0 or completed == total:
                        cur_recs = [results_by_id[it["id"]] for _, it in prepared if it["id"] in results_by_id]
                        cur_sum = summarize_records(cur_recs)
                        print(
                            f"[eval_api] {completed}/{total} ({time.perf_counter()-t_start:.1f}s) "
                            f"auroc={cur_sum['pooled_auroc']} macro={cur_sum['macro_auroc']} "
                            f"brier={cur_sum['brier']} top20={cur_sum['both_top20']}/{cur_sum['n']} "
                            f"errs={cur_sum['n_errors']}",
                            flush=True,
                        )
    finally:
        if raw_fh is not None:
            raw_fh.close()

    ordered_records = [results_by_id[item["id"]] for _, item in prepared]

    if oof_out is not None:
        oof_out.parent.mkdir(parents=True, exist_ok=True)
        with oof_out.open("w", encoding="utf-8") as fh:
            for r in ordered_records:
                if r.get("error") is not None or r.get("p") is None:
                    continue
                oof_row = {
                    "idx": r["idx"],
                    "id": r["id"],
                    "source": r["source"],
                    "hook": r["hook"],
                    "y": r["y"],
                    "lp_yes": r["lp_yes"],
                    "lp_no": r["lp_no"],
                    "margin": r["margin"],
                    "p": r["p"],
                    "logit": r["logit"],
                    "both_top20": r["both_top20"],
                }
                fh.write(json.dumps(oof_row, ensure_ascii=False) + "\n")

    summary = {
        "model": model,
        "base_url": base_url,
        "mode": mode,
        "disable_thinking": disable_thinking if mode in ("logprobs", "completion-logprobs") else False,
        "dataset": dataset_label,
        "seed": seed,
        "max_prefix_chars": max_prefix_chars,
        "head_frac": head_frac,
        "wall_s": round(time.perf_counter() - t_start, 2),
        **summarize_records(ordered_records),
    }

    if summary_out is not None:
        summary_out.parent.mkdir(parents=True, exist_ok=True)
        summary_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate an OpenAI-compatible API model on Trace Critic benchmarks.")
    p.add_argument("--model", required=True, help="Remote model ID (e.g. deepseek-ai/DeepSeek-V4.1-Flash-1017)")
    p.add_argument("--base-url", default=DEFAULT_BASE_URL, help=f"OpenAI-compatible base URL (default: {DEFAULT_BASE_URL})")
    p.add_argument("--api-key-env", default="NEBIUS_API_KEY", help="Env var holding the API key (fallback: OPENAI_API_KEY)")
    p.add_argument("--dataset", default=DEFAULT_DATASET, help="Local JSONL path or hf:// URI")
    p.add_argument("--max-traces", type=int, default=512, help="Stratified trace budget (default: 512, matching eval.sh)")
    p.add_argument("--hook", default="", help="Optional hook filter (e.g. stop)")
    p.add_argument("--seed", type=int, default=42, help="Sampling seed (default: 42)")
    p.add_argument("--mode", choices=("logprobs", "completion-logprobs", "thinking-json"), default="logprobs")
    p.add_argument("--completion-template", choices=("glm5", "deepseek", "plain"), default="glm5", help="Closed-thinking template for completion-logprobs mode")
    p.add_argument("--max-prefix-chars", type=int, default=24576, help="Evidence-last middle truncation char cap (0=none; default 24576 ~= 6144 tokens)")
    p.add_argument("--head-frac", type=float, default=DEFAULT_HEAD_FRAC, help="Head fraction kept during middle truncation (default: 0.35)")
    p.add_argument("--enable-thinking", action="store_true", help="Do NOT send chat_template_kwargs.enable_thinking=False in logprobs mode")
    p.add_argument("--max-tokens", type=int, default=0, help="Completion token cap (0 -> 1 for logprobs/completion-logprobs, 4096 for thinking-json)")
    p.add_argument("--max-tokens-param", choices=("max_tokens", "max_completion_tokens"), default="max_tokens", help="Request JSON field name for completion cap")
    p.add_argument("--omit-temperature", action="store_true", help="Omit temperature from request payload (for reasoning models that only allow default)")
    p.add_argument("--top-logprobs", type=int, default=20, help="top_logprobs count in logprobs mode (default: 20)")
    p.add_argument("--fallback-delta", type=float, default=5.0, help="Logprob penalty when Yes or No is absent from top-K (default: 5.0)")
    p.add_argument("--extra-body-json", default="", help="Optional extra JSON object merged into every API request payload")
    p.add_argument("--concurrency", type=int, default=16, help="Parallel API workers (default: 16)")
    p.add_argument("--timeout", type=float, default=90.0, help="Per-request HTTP timeout in seconds")
    p.add_argument("--max-retries", type=int, default=5, help="Retries on 429/5xx/network errors")
    p.add_argument("--raw-out", type=Path, required=True, help="Output JSONL storing every verbatim API response JSON")
    p.add_argument("--oof-out", type=Path, default=None, help="Output OOF JSONL compatible with compare_oof.py")
    p.add_argument("--out", type=Path, required=True, help="Output summary JSON path")
    p.add_argument("--no-resume", action="store_true", help="Overwrite --raw-out instead of resuming completed trace IDs")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    api_key = os.environ.get(args.api_key_env) or os.environ.get("OPENAI_API_KEY") or ""
    if not api_key.strip():
        raise SystemExit(f"ERROR: Set {args.api_key_env} (or OPENAI_API_KEY) in the environment.")

    ds_path = hf_uri.resolve_dataset_uri(args.dataset)
    rows = load_rows_stratified(
        ds_path,
        max_traces=args.max_traces,
        hook=args.hook,
        seed=args.seed,
        require_outcome=True,
    )
    if not rows:
        raise SystemExit(f"ERROR: No rows with outcome.holds found in {args.dataset}")

    max_tokens = args.max_tokens if args.max_tokens > 0 else (1 if args.mode in ("logprobs", "completion-logprobs") else 4096)
    extra_body = json.loads(args.extra_body_json) if args.extra_body_json else None

    summary = run_eval(
        rows=rows,
        model=args.model,
        base_url=args.base_url,
        api_key=api_key.strip(),
        mode=args.mode,
        max_prefix_chars=args.max_prefix_chars,
        head_frac=args.head_frac,
        disable_thinking=not args.enable_thinking,
        max_tokens=max_tokens,
        top_logprobs=args.top_logprobs,
        fallback_delta=args.fallback_delta,
        completion_template=args.completion_template,
        max_tokens_param=args.max_tokens_param,
        omit_temperature=args.omit_temperature,
        concurrency=args.concurrency,
        timeout_s=args.timeout,
        max_retries=args.max_retries,
        extra_body=extra_body,
        raw_out=args.raw_out,
        oof_out=args.oof_out,
        summary_out=args.out,
        resume=not args.no_resume,
        dataset_label=str(args.dataset),
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if summary["n_errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
