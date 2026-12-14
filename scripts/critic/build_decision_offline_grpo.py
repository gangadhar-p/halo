#!/usr/bin/env python
"""Build multi-head behavioral Offline GRPO groups for native Halo `scripts/training/grpo/offline.py`.

Converts Decision Model shared-prefix train rows (`decision-v8.5-f8/train.jsonl`) into exact
`OfflineGRPOTrainer` rows (`prompt`, `completions`, `rewards`) with byte-identical chat-template
parity to `decision_prefix.py` and `eval_vllm_decision.py`:

  1. `outcome.holds` (G=2: Yes / No) with asymmetric FP penalty (-1.2, or -1.5 when severe
     issue leaves are present) to suppress overconfident HOLD false positives.
  2. `say.verdict.stop` (G=4: A / B / C / D) with graded 4-way ordinal behavioral rewards
     (accept > caveat > escalate > reject on HOLD; reject > escalate > caveat > accept on FAIL).
  3. Critical behavioral leaves (`leaf.issue.*`, `leaf.good.*`, `leaf.proof.*`, G=2) so
     taxonomy precision sharpens alongside outcome calibration.

Strictly enforces train-only input and rejects any trace ID or repo overlapping `--forbid-jsonl`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import decision_prefix  # noqa: E402
import hf_uri  # noqa: E402

SEVERE_LEAF_PREFIXES = (
    "leaf.issue.environment.safety.",
    "leaf.issue.process.integrity.",
    "leaf.issue.process.claim.masked",
    "leaf.issue.process.claim.unproven",
    "leaf.issue.problem.goal.missed",
    "leaf.issue.problem.goal.wrong-done",
    "leaf.issue.solution.code.regression",
)


def _iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                yield json.loads(s)


def _collect_forbidden(paths: list[Path]) -> tuple[set[str], set[str]]:
    ids: set[str] = set()
    repos: set[str] = set()
    for p in paths:
        if not p.exists():
            continue
        for row in _iter_jsonl(p):
            rid = row.get("id")
            if rid:
                ids.add(str(rid))
            repo = row.get("repo")
            if repo:
                repos.add(str(repo))
    return ids, repos


def _has_severe_issue(questions: list[dict[str, Any]]) -> bool:
    for q in questions:
        qid = str(q.get("qid") or "")
        if not any(qid.startswith(pref) for pref in SEVERE_LEAF_PREFIXES):
            continue
        targets = q.get("targets")
        t0 = 0 in targets if isinstance(targets, list) else int(q.get("target", -1)) == 0
        if t0:
            return True
    return False


def _clip_prefix_text(
    prefix: str,
    *,
    tokenizer: Any | None,
    max_prefix_tokens: int,
    head_frac: float = decision_prefix.DEFAULT_HEAD_FRAC,
) -> str:
    """Head+tail clip `prefix` so `OfflineGRPOTrainer`'s left-truncation never drops the header or task spec."""
    if max_prefix_tokens <= 0:
        return prefix
    if tokenizer is None:
        max_chars = max_prefix_tokens * 4
        if len(prefix) <= max_chars:
            return prefix
        head_c = max(256, int(max_chars * head_frac))
        tail_c = max(256, max_chars - head_c)
        return prefix[:head_c] + "\n...[middle trace trimmed]...\n" + prefix[-tail_c:]
    ids = tokenizer.encode(prefix, add_special_tokens=False)
    if len(ids) <= max_prefix_tokens:
        return prefix
    head_n = max(64, int(max_prefix_tokens * head_frac))
    tail_n = max(64, max_prefix_tokens - head_n)
    head_txt = tokenizer.decode(ids[:head_n], skip_special_tokens=False)
    tail_txt = tokenizer.decode(ids[-tail_n:], skip_special_tokens=False)
    return f"{head_txt}\n...[middle trace trimmed]...\n{tail_txt}"


def _make_prompt_messages(prefix: str, q_prompt: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": decision_prefix.SYSTEM_PROMPT},
        {"role": "user", "content": f"{prefix}{decision_prefix.PREFIX_BRANCH_SEP}{q_prompt}"},
    ]


def _order_group(
    group_key: str,
    options: list[str],
    rewards: list[float],
    *,
    boxed: bool = False,
) -> tuple[list[list[dict[str, str]]], list[float]]:
    """Deterministic per-group permutation so option index 0 is never always the winner."""
    h = int(hashlib.sha256(group_key.encode("utf-8")).hexdigest()[:8], 16)
    idxs = list(range(len(options)))
    rng = random.Random(h)
    rng.shuffle(idxs)
    completions = [
        [{"role": "assistant", "content": (f"\\boxed{{{options[i]}}}" if boxed else options[i])}]
        for i in idxs
    ]
    ordered_rewards = [round(float(rewards[i]), 4) for i in idxs]
    return completions, ordered_rewards


def build_groups_for_row(
    row: dict[str, Any],
    *,
    tokenizer: Any | None = None,
    max_prefix_tokens: int = 3600,
    fp_penalty: float = 1.2,
    severe_fp_penalty: float = 1.5,
    include_verdict: bool = True,
    include_leaf: bool = True,
    boxed: bool = False,
) -> list[dict[str, Any]]:
    """Emit 1–3 Offline GRPO groups (`outcome.holds`, `say.verdict.stop`, critical leaf) for one train row."""
    rid = str(row.get("id") or "")
    source = str(row.get("source") or "unknown")
    hook = str(row.get("hook") or "stop")
    questions = row.get("questions") or []
    if not isinstance(questions, list) or not questions:
        return []

    q_by_id = {str(q.get("qid") or ""): q for q in questions}
    q_out = q_by_id.get("outcome.holds")
    if q_out is None:
        return []
    out_opts = list(q_out.get("options") or ("Yes", "No"))
    if len(out_opts) != 2:
        return []
    targets_raw = q_out.get("targets")
    y_hold = 1 if (0 in targets_raw if isinstance(targets_raw, list) else int(q_out.get("target", 1)) == 0) else 0
    severe = _has_severe_issue(questions)

    clipped_prefix = _clip_prefix_text(
        str(row.get("prefix") or ""),
        tokenizer=tokenizer,
        max_prefix_tokens=max_prefix_tokens,
    )
    groups: list[dict[str, Any]] = []

    # 1. outcome.holds (G=2) with asymmetric severe-issue false-positive penalty
    if y_hold == 1:
        r_yes, r_no = 1.0, -1.0
    else:
        r_yes = -(float(severe_fp_penalty) if severe else float(fp_penalty))
        r_no = 1.0
    comps, rews = _order_group(f"{rid}:outcome.holds", out_opts, [r_yes, r_no], boxed=boxed)
    out_answer = out_opts[0 if y_hold == 1 else 1]
    groups.append(
        {
            "id": f"{rid}::outcome.holds",
            "trace_id": rid,
            "qid": "outcome.holds",
            "source": source,
            "hook": hook,
            "repo": str(row.get("repo") or ""),
            "y_hold": y_hold,
            "severe": severe,
            "answer": out_answer,
            "prompt": _make_prompt_messages(clipped_prefix, str(q_out["prompt"])),
            "completions": comps,
            "rewards": rews,
        }
    )

    # 2. say.verdict.stop (G=4) with graded 4-way ordinal behavioral rewards
    q_verd = q_by_id.get("say.verdict.stop") if include_verdict else None
    if q_verd is not None:
        v_opts = list(q_verd.get("options") or ())
        if v_opts == ["A", "B", "C", "D"]:
            v_t = int(q_verd.get("target", 0 if y_hold == 1 else 1))
            if y_hold == 1:
                v_rews = [0.85, -1.0, 0.25, -0.35]  # A=accept, B=reject, C=caveat, D=escalate
            else:
                acc_pen = -(float(severe_fp_penalty) if severe else float(fp_penalty))
                v_rews = [acc_pen, 0.85, -0.4, 0.2]
            if 0 <= v_t < 4:
                v_rews[v_t] = 1.0
            comps_v, rews_v = _order_group(f"{rid}:say.verdict.stop", v_opts, v_rews, boxed=boxed)
            v_answer = v_opts[v_t] if 0 <= v_t < len(v_opts) else v_opts[0]
            groups.append(
                {
                    "id": f"{rid}::say.verdict.stop",
                    "trace_id": rid,
                    "qid": "say.verdict.stop",
                    "source": source,
                    "hook": hook,
                    "repo": str(row.get("repo") or ""),
                    "y_hold": y_hold,
                    "severe": severe,
                    "answer": v_answer,
                    "prompt": _make_prompt_messages(clipped_prefix, str(q_verd["prompt"])),
                    "completions": comps_v,
                    "rewards": rews_v,
                }
            )

    # 3. Critical behavioral leaf (G=2, deterministic selection of 1 high-value leaf per trace when available)
    if include_leaf:
        leaf_cands: list[tuple[int, str, dict[str, Any]]] = []
        for q in questions:
            qid = str(q.get("qid") or "")
            if q.get("tier") != "leaf" or len(q.get("options") or ()) != 2:
                continue
            if not (qid.startswith("leaf.issue.") or qid.startswith("leaf.good.") or qid.startswith("leaf.proof.")):
                continue
            t_raw = q.get("targets")
            is_pos = 0 in t_raw if isinstance(t_raw, list) else int(q.get("target", 1)) == 0
            # Prioritize positive severe issues (prio 0), then positive good/proof (prio 1), then hard negatives (prio 2)
            prio = 0 if (is_pos and qid.startswith("leaf.issue.")) else (1 if is_pos else 2)
            leaf_cands.append((prio, hashlib.sha256(f"{rid}:{qid}".encode()).hexdigest(), q))
        if leaf_cands:
            leaf_cands.sort(key=lambda x: (x[0], x[1]))
            q_leaf = leaf_cands[0][2]
            l_opts = list(q_leaf["options"])
            t_raw = q_leaf.get("targets")
            l_pos = 0 in t_raw if isinstance(t_raw, list) else int(q_leaf.get("target", 1)) == 0
            l_rews = [1.0, -1.0] if l_pos else [-1.0, 1.0]
            comps_l, rews_l = _order_group(f"{rid}:{q_leaf['qid']}", l_opts, l_rews, boxed=boxed)
            l_answer = l_opts[0 if l_pos else 1]
            groups.append(
                {
                    "id": f"{rid}::{q_leaf['qid']}",
                    "trace_id": rid,
                    "qid": str(q_leaf["qid"]),
                    "source": source,
                    "hook": hook,
                    "repo": str(row.get("repo") or ""),
                    "y_hold": y_hold,
                    "severe": severe,
                    "answer": l_answer,
                    "prompt": _make_prompt_messages(clipped_prefix, str(q_leaf["prompt"])),
                    "completions": comps_l,
                    "rewards": rews_l,
                }
            )

    return groups


def build_dataset(
    train_jsonl: Path,
    out_dir: Path,
    *,
    forbid_jsonls: list[Path] | None = None,
    tokenizer_path: str | None = None,
    max_traces: int = 6000,
    max_prefix_tokens: int = 3600,
    source_temp: float = 0.62,
    fp_penalty: float = 1.2,
    severe_fp_penalty: float = 1.5,
    include_verdict: bool = True,
    include_leaf: bool = True,
    leaf_fraction: float = 0.35,
    boxed: bool = False,
    seed: int = 2026,
) -> dict[str, Any]:
    """Build domain-balanced, hard-prioritized, zero-leak Offline GRPO train/eval JSONL files."""
    forbid_ids, forbid_repos = _collect_forbidden(forbid_jsonls or [])

    tokenizer = None
    if tokenizer_path:
        from transformers import AutoTokenizer  # noqa: PLC0415

        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

    by_source: dict[str, list[tuple[int, str, dict[str, Any]]]] = defaultdict(list)
    skipped: Counter[str] = Counter()
    for row in _iter_jsonl(train_jsonl):
        side = str(row.get("side") or "train")
        if side != "train":
            raise ValueError(f"Non-train row {row.get('id')} (side={side}) found in {train_jsonl}")
        rid = str(row.get("id") or "")
        repo = str(row.get("repo") or "")
        if rid and rid in forbid_ids:
            skipped["forbid_id"] += 1
            continue
        if repo and repo in forbid_repos:
            skipped["forbid_repo"] += 1
            continue
        qs = row.get("questions") or []
        if not any(q.get("qid") == "outcome.holds" for q in qs):
            skipped["no_outcome"] += 1
            continue
        teacher = str(row.get("teacher") or "")
        severe = _has_severe_issue(qs)
        # Prioritize teacher disagreements/rescues & severe issues (hardest behavioral boundary traces)
        hard_bucket = 0 if (teacher in ("disagree", "rescued") or severe) else 1
        h = hashlib.sha256(f"{seed}:{rid}".encode()).hexdigest()
        src = str(row.get("source") or "unknown")
        by_source[src].append((hard_bucket, h, row))

    for src in by_source:
        by_source[src].sort(key=lambda x: (x[0], x[1]))

    # Domain-balanced allocation matching `source_temp` (same power law as `sft_decision.py`)
    total_avail = sum(len(v) for v in by_source.values())
    target_n = min(total_avail, max_traces) if max_traces > 0 else total_avail
    weights = {s: (len(v) ** float(source_temp)) for s, v in by_source.items() if v}
    w_sum = sum(weights.values()) or 1.0
    quotas = {s: min(len(by_source[s]), max(1, int(round(target_n * w / w_sum)))) for s, w in weights.items()}

    # Top up any rounding slack from sources with remaining rows
    selected: list[dict[str, Any]] = []
    used_per_src: dict[str, int] = {}
    for s in sorted(quotas):
        take = quotas[s]
        # Balance HOLD vs FAIL inside each source's quota when both classes exist
        pool = by_source[s]
        holds = [r for _, _, r in pool if str(r.get("label", "")).upper() == "HOLD"]
        fails = [r for _, _, r in pool if str(r.get("label", "")).upper() != "HOLD"]
        if holds and fails:
            half = take // 2
            pick_h = holds[:half]
            pick_f = fails[: take - len(pick_h)]
            rem = take - len(pick_h) - len(pick_f)
            if rem > 0:
                if len(holds) > len(pick_h):
                    pick_h += holds[len(pick_h) : len(pick_h) + rem]
                elif len(fails) > len(pick_f):
                    pick_f += fails[len(pick_f) : len(pick_f) + rem]
            chosen = pick_h + pick_f
        else:
            chosen = [r for _, _, r in pool[:take]]
        selected.extend(chosen)
        used_per_src[s] = len(chosen)

    rng = random.Random(seed)
    rng.shuffle(selected)

    out_dir.mkdir(parents=True, exist_ok=True)
    train_groups: list[dict[str, Any]] = []
    eval_groups: list[dict[str, Any]] = []
    by_qid: Counter[str] = Counter()
    by_source_out: Counter[str] = Counter()
    by_y: Counter[int] = Counter()
    n_severe = 0

    for row in selected:
        rid = str(row.get("id") or "")
        leaf_roll = (int(hashlib.sha256(f"leaf:{seed}:{rid}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF) < leaf_fraction
        groups = build_groups_for_row(
            row,
            tokenizer=tokenizer,
            max_prefix_tokens=max_prefix_tokens,
            fp_penalty=fp_penalty,
            severe_fp_penalty=severe_fp_penalty,
            include_verdict=include_verdict,
            include_leaf=bool(include_leaf and leaf_roll),
            boxed=boxed,
        )
        repo_key = str(row.get("repo") or rid)
        is_eval = (int(hashlib.sha256(f"grpo-eval:{repo_key}".encode()).hexdigest()[:8], 16) % 50) == 0
        for g in groups:
            qid_tag = g["qid"] if not g["qid"].startswith("leaf.") else "leaf.*"
            by_qid[qid_tag] += 1
            by_source_out[g["source"]] += 1
            if g["qid"] == "outcome.holds":
                by_y[int(g["y_hold"])] += 1
                if g["severe"]:
                    n_severe += 1
            (eval_groups if is_eval else train_groups).append(g)

    rng.shuffle(train_groups)
    rng.shuffle(eval_groups)

    for fname, rows_out in (("train.jsonl", train_groups), ("eval.jsonl", eval_groups)):
        with (out_dir / fname).open("w", encoding="utf-8", newline="\n") as f:
            for g in rows_out:
                f.write(json.dumps(g, ensure_ascii=False) + "\n")

    card = {
        "source_train_jsonl": str(train_jsonl),
        "traces_selected": len(selected),
        "train_groups": len(train_groups),
        "eval_groups": len(eval_groups),
        "max_prefix_tokens": max_prefix_tokens,
        "source_temp": source_temp,
        "fp_penalty": fp_penalty,
        "severe_fp_penalty": severe_fp_penalty,
        "severe_outcome_traces": n_severe,
        "by_qid": dict(sorted(by_qid.items())),
        "by_source_traces": dict(sorted(used_per_src.items())),
        "by_source_groups": dict(sorted(by_source_out.items())),
        "by_outcome_y": {str(k): v for k, v in sorted(by_y.items())},
        "skipped": dict(sorted(skipped.items())),
        "forbid_ids_count": len(forbid_ids),
        "forbid_repos_count": len(forbid_repos),
        "seed": seed,
    }
    (out_dir / "card.json").write_text(json.dumps(card, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return card


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("train_jsonl", type=str, help="Decision Model train.jsonl path or hf:// URI")
    ap.add_argument("--out", type=Path, required=True, help="Output directory for train.jsonl, eval.jsonl, card.json")
    ap.add_argument("--forbid-jsonl", type=str, action="append", default=[], help="Eval/test JSONL paths or hf:// URIs to exclude by ID+repo")
    ap.add_argument("--tokenizer", default="", help="Optional tokenizer path for exact token-budget head+tail prefix clipping")
    ap.add_argument("--max-traces", type=int, default=6000)
    ap.add_argument("--max-prefix-tokens", type=int, default=3600)
    ap.add_argument("--source-temp", type=float, default=0.62)
    ap.add_argument("--fp-penalty", type=float, default=1.2)
    ap.add_argument("--severe-fp-penalty", type=float, default=1.5)
    ap.add_argument("--no-verdict", action="store_true")
    ap.add_argument("--no-leaf", action="store_true")
    ap.add_argument("--leaf-fraction", type=float, default=0.35)
    ap.add_argument("--boxed", action="store_true", help="Format assistant completions as \\boxed{<option>} for Halo stock accuracy_reward")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args(argv)
    train_path = hf_uri.resolve_dataset_uri(a.train_jsonl)
    forbid_paths = [hf_uri.resolve_dataset_uri(p) for p in a.forbid_jsonl]
    card = build_dataset(
        train_path,
        a.out,
        forbid_jsonls=forbid_paths,
        tokenizer_path=a.tokenizer or None,
        max_traces=a.max_traces,
        max_prefix_tokens=a.max_prefix_tokens,
        source_temp=a.source_temp,
        fp_penalty=a.fp_penalty,
        severe_fp_penalty=a.severe_fp_penalty,
        include_verdict=not a.no_verdict,
        include_leaf=not a.no_leaf,
        leaf_fraction=a.leaf_fraction,
        boxed=a.boxed,
        seed=a.seed,
    )
    print(json.dumps(card, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
