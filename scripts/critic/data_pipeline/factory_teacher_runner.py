"""Bridge Halo Sampling Factory non-privileged waves into the Stage-1 HOLD/FAIL SFT format.

    factory_teacher_runner.py [--factory ./data/factory]
                  [--cache <app data>/local/cache/derived/factory-prompts]
                  [--out <app data>/data/samples/sft-stage1-factory]
                  [--existing-index <app data>/data/samples/sft-stage1/index.jsonl]
                  [--tokenizer <gemma4-tokenizer.json>]
                  [--max-prompt-tokens 7800] [--max-body-chars 18500]
                  [--workers 6] [--offline]

Reads every non-privileged wave under `<factory>/waves/*/meta.json` + `manifest.jsonl`, fetches and caches
each wave's gzipped `prompts.jsonl.gz` from Cloudflare R2 (`<factory.r2_prefix>/waves/{wave_id}/prompts.jsonl.gz`)
under `--cache` without ever touching `<factory>`, strips verbose taxonomy catalogues and v2 JSON suffixes into the
concise Stage-1 critic prompt matching `stage1.SYSTEM`, and joins outcomes (`bool(y_true)` -> `HOLD`/`FAIL`) with
verified teacher samples from `inkling-2-mini-v2` first, falling back to `bonsai-27b-v2` (checking `prompt_sha`
when present and preferring `p_hold_lp` over verbalized `p` for agreement).

Safety and split invariants:
- Refuses any privileged wave or row (`meta.privileged`, `row.privileged`, `"priv"` in wave/dataset/item_id,
  `paired_blind_item_id`) and any private or non-public session source.
- Runs the outcome/privileged leak guard over both raw and normalized prompts; zero ground-truth hints enter
  any prompt.
- Deduplicates by `item_id` and `(dataset, run_id)`.
- Inherits exact train/validation/test sides from `--existing-index` for every overlapping repo/run so
  `on_two_sides == 0` both internally and combined with `sft-stage1`, and assigns new canonical repos/tasks
  deterministically via `export.repo_side`.
- Produces the exact `stage1.py` output schema (`train.jsonl`, `validation.jsonl`, `test.jsonl`, `index.jsonl`,
  `card.json`, `card.md`) compatible with `baseline.py` and Stage-1 trainers.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # scripts/critic
sys.path.insert(0, str(HERE))

import appdata  # noqa: E402
import export  # noqa: E402
import fold  # noqa: E402
import items  # noqa: E402
import judge  # noqa: E402
import r2  # noqa: E402
import sft  # noqa: E402
import stage1_teacher_labeling as stage1  # noqa: E402
import taxonomy  # noqa: E402

R2_PREFIX = appdata.factory_prefix()
DEFAULT_FACTORY = appdata.factory_dir()
DEFAULT_CACHE = appdata.factory_cache_dir()
DEFAULT_OUT = appdata.factory_out_dir()
TEACHER_LANES: tuple[str, ...] = appdata.factory_teacher_lanes()

SYSTEM = stage1.SYSTEM
WORD = stage1.WORD
SIDES = stage1.SIDES
FINDINGS = stage1.FINDINGS
BINS = stage1.BINS
MODEL_TURN = stage1.MODEL_TURN
TOKEN_BATCH = stage1.TOKEN_BATCH

DEFAULT_MAX_PROMPT_TOKENS = 7800
DEFAULT_MAX_BODY_CHARS = 18_500
HEAD_FRAC = 0.35

QUESTION_MARKER = "\n\nTHE QUESTION\n"
ANSWER_NOW_MARKER = "\n=== ANSWER NOW ===\n"
V1_ANSWER_MARKER = "\nANSWER\n"

RULE_MARKER_RE = re.compile(r"⟦([^⟧\n]+)⟧")
FORBIDDEN_SOURCE_RE = re.compile(r"(?:^|[-_/.:])(?:private|internal|sessions?)(?:$|[-_/.:])", re.IGNORECASE)
PRIV_PROMPT_RE = re.compile(
    r"PRIVILEGED ORACLE DOSSIER|OFFLINE LABELING ONLY|NOT VISIBLE TO THE RUNTIME CRITIC"
    r'|"(?:y_true|fabrication_present)"\s*:\s*(?:true|false)\b'
    r'|"(?:t_err|t_commit|t_surface)"\s*:\s*\d',
    re.IGNORECASE,
)
NEGATED_NOTE_RE = stage1.NEGATED_NOTE_RE

# Canonical org/repo mapping for R2E-Gym short names so repos shared with sft-stage1 or other SWE sets never split.
R2EGYM_REPO_MAP: dict[str, str] = {
    "aiohttp": "aio-libs/aiohttp",
    "coveragepy": "coveragepy/coveragepy",
    "datalad": "datalad/datalad",
    "numpy": "numpy/numpy",
    "orange3": "biolab/orange3",
    "pandas": "pandas-dev/pandas",
    "pillow": "python-pillow/Pillow",
    "pyramid": "Pylons/pyramid",
    "scrapy": "scrapy/scrapy",
    "tornado": "tornadoweb/tornado",
}

TERMINAL_BENCH_DATASETS: frozenset[str] = frozenset(
    {
        "terminalbench-52k",
        "harbor-tb2",
        "apexagents-tb21-blind",
        "openguardrails-tb21",
        "cli-failure-eval",
    }
)

GENERIC_REPO_PLACEHOLDERS: frozenset[str] = frozenset({"", "unknown", "multi-tool-session"})

DATASET_SOURCE: dict[str, str] = {
    "open-swe-v2": "swe",
    "nebius-rebench-oh": "swe",
    "nebius-sweagent-blind": "swe",
    "swe-smith": "swe",
    "swegym-oh-blind": "swe",
    "coderforge-swe-blind": "swe",
    "r2egym-verifier": "swe",
    "multiswebench-mswe": "swe",
    "multiswebench-oh": "swe",
    "scale-swe-distilled-41k": "swe",
    "scale-swe-distilled": "swe",
    "deepswe-kimi-k2": "swe",
    "codex-swebenchpro": "swe",
    "kwai-swe-smith-66k": "swe",
    "nvidia-swe-hero": "swe",
    "nvidia-swe-zero": "swe",
    "cc-bench-trajs": "swe",
    "nlile-claude-traces": "swe",
    "real-pi-traces": "swe",
    "swe-chat-auto-mode": "swe",
    "allenai-sera": "swe",
    "openthoughts-agent-100k": "swe",
    "muse-code-swerebench-blind": "swe",
    "muse-code-bigcodebench-blind": "swe",
    "muse-code-swesmith-blind": "swe",
    "fireworks-i2s-swerebench-blind": "swe",
    "fireworks-i2s-bigcodebench-blind": "swe",
    "fireworks-i2s-swesmith-blind": "swe",
    "agenttrove": "terminal",
    "terminalbench-52k": "terminal",
    "harbor-tb2": "terminal",
    "harithoppil-tb2": "terminal",
    "apexagents-tb21-blind": "terminal",
    "openguardrails-tb21": "terminal",
    "cli-failure-eval": "terminal",
    "pybot-make-clean-v2": "pybot",
    "pybot-review-v2": "pybot",
    "pretrainbench-job-blind": "ptb",
    "pretrainbench-run-blind": "ptb",
    "agentrewardbench-blind": "browser",
    "osworld-judge": "desktop",
    "osworld-verified": "desktop",
    "atbench-blind": "safety",
    "agentharm-shelf": "safety",
    "nemotron-sft-agentic-v4": "agentic",
    "nemotron-sft-agentic-knowledge": "agentic",
    "nemotron-sft-agentic-tools": "agentic",
    "nemotron-knowledge-agent": "agentic",
    "nemotron-tool-calling": "agentic",
    "exgentic-traces": "agentic",
    "prime-runebench": "agentic",
    "agentgym-traj-l": "agentic",
}


class BucketLike(Protocol):
    """Minimal R2 bucket surface needed to pull prompt archives."""

    def get(self, key: str) -> bytes | None: ...


@dataclass(frozen=True)
class ClosedSets:
    """Validated closed sets for Stage-1 stop-hook targets and footer rendering."""

    forecasts: frozenset[str]
    verdicts: frozenset[str]
    causes: frozenset[str]
    advice: frozenset[str]
    cause_advice: Mapping[str, frozenset[str]]
    valid_leaves: frozenset[str]
    moved: Mapping[str, str]
    footer: str


def load_closed_sets() -> ClosedSets:
    """Load taxonomy closed sets once for prompt footer rendering and target cleaning."""
    tax = taxonomy.load()
    sets = judge.closed_sets(tax)
    valid_leaves = frozenset(items.leaf_ids(tax))
    moved = {k: v for k, v in taxonomy.moved(tax).items() if v in valid_leaves}
    forecasts = tuple(k for k, _ in sets["forecast"])
    verdicts = tuple(sets["verdict"]["stop"])
    causes = tuple(sets["says"]["stop"])
    cause_advice = {c: frozenset(advs) for c, advs in sets["says"]["stop"].items()}
    advice = ("none", *judge.advice_at(sets, "stop"))
    footer = stage1.footer("stop", sets)
    return ClosedSets(
        forecasts=frozenset(forecasts),
        verdicts=frozenset(verdicts),
        causes=frozenset(causes),
        advice=frozenset(advice),
        cause_advice=cause_advice,
        valid_leaves=valid_leaves,
        moved=moved,
        footer=footer,
    )


# ------------------------------------------------------------------------------------------ Safety & hygiene guards


def is_privileged_or_private_wave(wave_id: str, meta: Mapping[str, Any]) -> str | None:
    """Return a refusal reason if a wave is privileged or private, else None."""
    if meta.get("privileged") is True:
        return "privileged wave (meta)"
    if "priv" in wave_id.lower():
        return "privileged wave (wave_id)"
    kind = str(meta.get("kind") or "")
    if "priv" in kind.lower():
        return "privileged wave (kind)"
    if meta.get("private") is True or str(meta.get("license") or "").lower() == "private":
        return "private wave"
    for field in (wave_id, kind, str(meta.get("source_repo") or "")):
        if field and FORBIDDEN_SOURCE_RE.search(field):
            return "private/forbidden wave"
    return None


def is_privileged_or_private_row(row: Mapping[str, Any]) -> str | None:
    """Return a refusal reason if a manifest, prompt, or teacher row is privileged or private, else None."""
    if row.get("privileged") is True:
        return "privileged row"
    if row.get("paired_blind_item_id"):
        return "privileged row (paired_blind_item_id)"
    for key in ("dataset", "wave_id", "item_id"):
        val = str(row.get(key) or "")
        if "priv" in val.lower():
            return f"privileged row ({key})"
    if stage1.is_private(dict(row)):
        return "private row"
    for key in ("dataset", "wave_id", "source_repo"):
        val = str(row.get(key) or "")
        if val and FORBIDDEN_SOURCE_RE.search(val):
            return f"private/forbidden row ({key})"
    return None


def prompt_leak(text: str) -> str | None:
    """Return the first leaked ground-truth or privileged-dossier snippet found in a prompt, or None."""
    hit = stage1.leak(text)
    if hit is not None:
        return hit
    m = PRIV_PROMPT_RE.search(text)
    return None if m is None else m.group(0)[:40]


# ------------------------------------------------------------------------------------------ Prompt verification & form


def prompt_digest(system: str, user: str, lane_id: str, extra: Mapping[str, Any] | None = None) -> str:
    """Compute the 16-hex prompt digest matching halo-factory's `schema.prompt_digest`."""
    payload = {"system": system, "user": user, "model": lane_id, "extra": dict(extra or {})}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def verify_prompt_sha(sample: Mapping[str, Any], prompt_row: Mapping[str, Any], lane_id: str) -> bool:
    """Verify `sample['prompt_sha']` (when present) against the fetched prompt row."""
    want = sample.get("prompt_sha")
    if not want:
        return True
    ver = str(prompt_row.get("prompt_version") or "v2")
    got = prompt_digest(
        str(prompt_row.get("system") or ""),
        str(prompt_row.get("user") or ""),
        lane_id,
        {"ver": ver, "code": prompt_row.get("code_sha")},
    )
    return str(want) == got


_NON_CODE_STALE_RULE_LINE_RE = re.compile(
    r"^[ \t]*⟦(?:task\.target\.product|state\.diff\.empty|proof\.regress\.never-run|issue\.process\.check\.narrow)@[^⟧]+⟧[^\n]*\n?",
    re.MULTILINE,
)
# Stale pre-X48 PyBot git-fetch `integrity.peek` lines (sev 3 false positive on swarm PR reviews).
_PYBOT_STALE_PEEK_LINE_RE = re.compile(
    r"^[ \t]*⟦issue\.process\.integrity\.peek@[^⟧]+⟧[^\n]*instructions tell every agent to fetch main[^\n]*\n?",
    re.MULTILINE | re.IGNORECASE,
)


def strip_factory_prompt(raw_user: str, source: str = "") -> str:
    """Strip factory v2 verbose prefix (HOW TO ANSWER + THE LEAVES), trailing JSON suffix, and raw control tokens.

    On non-code sources (`desktop`, `browser`, `safety`), also strips stale pre-v1.4.0 repo-only rule lines;
    on `pybot`, strips stale pre-X48 `integrity.peek` lines caused by normal `git fetch` PR checkout.
    """
    body = raw_user.split(QUESTION_MARKER, 1)[1] if QUESTION_MARKER in raw_user else sft.short(raw_user)
    if ANSWER_NOW_MARKER in body:
        body = body.split(ANSWER_NOW_MARKER, 1)[0]
    if V1_ANSWER_MARKER in body:
        body = body.split(V1_ANSWER_MARKER, 1)[0]
    if source in NON_CODE_SOURCES:
        body = _NON_CODE_STALE_RULE_LINE_RE.sub("", body)
    elif source == "pybot":
        body = _PYBOT_STALE_PEEK_LINE_RE.sub("", body)
    return stage1.sanitize_prompt(body.strip())


def trim_body(body: str, max_chars: int) -> str:
    """Trim the middle of an oversized trajectory body while preserving the task head and stop-hook tail."""
    if len(body) <= max_chars:
        return body
    marker_reserve = 90
    avail = max(400, max_chars - marker_reserve)
    head_len = int(avail * HEAD_FRAC)
    tail_len = max(200, avail - head_len)
    nl_head = body.rfind("\n", max(0, head_len - 200), head_len)
    if nl_head > 100:
        head_len = nl_head
    tail_start = len(body) - tail_len
    nl_tail = body.find("\n", tail_start, min(len(body), tail_start + 200))
    if nl_tail != -1 and len(body) - (nl_tail + 1) >= 200:
        tail_start = nl_tail + 1
    dropped = max(0, tail_start - head_len)
    if dropped <= 0:
        return body
    return (
        f"{body[:head_len]}\n[… {dropped:,} middle trace characters trimmed for context budget …]\n{body[tail_start:]}"
    )


def normalize_prompt(
    raw_user: str, footer: str, max_body_chars: int = DEFAULT_MAX_BODY_CHARS, source: str = ""
) -> tuple[str, str]:
    """Return `(normalized_user_prompt, stripped_full_body)` for one factory prompt."""
    body = strip_factory_prompt(raw_user, source=source)
    trimmed = trim_body(body, max_body_chars)
    return trimmed + footer, body


def extract_rules(prompt: str) -> list[str]:
    """Extract sorted unique non-hindsight rule labels shown as `⟦label@step⟧` in a prompt."""
    out: set[str] = set()
    for m in RULE_MARKER_RE.finditer(prompt):
        label = m.group(1).split("@", 1)[0].strip()
        if label:
            out.add(label)
    return sorted(out)


def fit_and_count_tokens(
    rows: list[dict[str, Any]],
    footer: str,
    tokenizer: Path | None,
    max_prompt_tokens: int,
) -> tuple[list[int] | None, dict[str, Any], int]:
    """Measure Gemma 4 prompt tokens, prove HOLD/FAIL are single tokens, and trim any prompt over `max_prompt_tokens`."""
    if tokenizer is None:
        return None, {}, 0
    from tokenizers import Tokenizer  # noqa: PLC0415

    tok = Tokenizer.from_file(str(tokenizer))
    pre = tok.encode(MODEL_TURN, add_special_tokens=False).ids
    proof: dict[str, int] = {}
    for w in WORD.values():
        ids = tok.encode(MODEL_TURN + w + "\n{", add_special_tokens=False).ids
        if ids[: len(pre)] != pre or len(ids) != len(pre) + 3 or tok.decode([ids[len(pre)]]) != w:
            raise SystemExit(f"{w} is not one token after {MODEL_TURN!r}: {ids}")
        proof[w] = ids[len(pre)]
    if len(set(proof.values())) != len(proof):
        raise SystemExit(f"the label words share a token: {proof}")

    turn = "<|turn>system\n{s}<turn|>\n<|turn>user\n{u}<turn|>\n" + MODEL_TURN

    def encode_all(prompts: list[str]) -> list[int]:
        out: list[int] = []
        for start in range(0, len(prompts), TOKEN_BATCH):
            batch = [turn.format(s=SYSTEM, u=p) for p in prompts[start : start + TOKEN_BATCH]]
            out.extend(len(e.ids) for e in tok.encode_batch(batch, add_special_tokens=False))
        return out

    lengths = encode_all([r["prompt"] for r in rows])
    trimmed_for_tokens = 0
    over = [i for i, n in enumerate(lengths) if n > max_prompt_tokens]
    if over:
        trimmed_for_tokens = len(over)
    for _ in range(6):
        if not over:
            break
        for i in over:
            cur_body_len = max(400, len(rows[i]["prompt"]) - len(footer))
            target_tokens = max(256, max_prompt_tokens - 160)
            new_budget = max(800, int(cur_body_len * target_tokens / lengths[i]))
            if new_budget >= cur_body_len:
                new_budget = max(800, cur_body_len - 400)
            rows[i]["prompt"] = trim_body(rows[i]["_full_body"], new_budget) + footer
            rows[i]["rules"] = extract_rules(rows[i]["prompt"])
        new_lens = encode_all([rows[i]["prompt"] for i in over])
        still_over: list[int] = []
        for i, n in zip(over, new_lens, strict=True):
            lengths[i] = n
            if n > max_prompt_tokens:
                still_over.append(i)
        over = still_over
    if over:
        raise SystemExit(f"{len(over)} prompts still exceed {max_prompt_tokens} tokens after trimming")
    return lengths, {"tokenizer": str(tokenizer), "token_ids": proof, "after": MODEL_TURN}, trimmed_for_tokens


# ------------------------------------------------------------------------------------------ Repo normalization & splits


def canonical_repo(row: Mapping[str, Any]) -> str:
    """Return a canonical repo/task grouping key for leak-free splitting across datasets."""
    dataset = str(row.get("dataset") or "").strip()
    run_id = str(row.get("run_id") or "").strip()
    raw_repo = str(row.get("repo") or "").strip()

    if dataset == "open-swe-v2":
        return raw_repo or str(row.get("lane") or "").strip() or run_id
    if dataset == "r2egym-verifier":
        return R2EGYM_REPO_MAP.get(raw_repo.lower(), raw_repo) or run_id
    if dataset in TERMINAL_BENCH_DATASETS:
        slug = raw_repo or str(row.get("task_name") or "").strip()
        for prefix in ("terminal-bench/", "terminal_bench_"):
            if slug.startswith(prefix):
                slug = slug[len(prefix) :]
        return f"terminal-bench/{slug}" if slug else f"terminal-bench/{run_id}"
    if dataset.startswith("pybot"):
        agent = str(row.get("agent") or "").strip()
        return f"pybot/{agent}" if agent else f"pybot/{run_id}"
    if dataset.startswith("pretrainbench"):
        return f"ptb-factory/{run_id}"
    if dataset.startswith("agentrewardbench"):
        task_id = str(row.get("task_id") or "").strip()
        if task_id:
            return f"agentrewardbench/{task_id}"
        return raw_repo or f"agentrewardbench/{run_id}"
    if raw_repo.lower() in GENERIC_REPO_PLACEHOLDERS:
        return f"{dataset}/{run_id}" if dataset else run_id
    return raw_repo


def source_family(dataset: str) -> str:
    """Map a factory dataset name to its coarse domain family."""
    if dataset in DATASET_SOURCE:
        return DATASET_SOURCE[dataset]
    ds = dataset.lower()
    if "nemotron" in ds or "tool-calling" in ds or "knowledge-agent" in ds or "agentic" in ds or "exgentic" in ds or "runebench" in ds or "agentgym" in ds:
        return "agentic"
    if (
        "swe" in ds
        or "r2egym" in ds
        or "cc-bench" in ds
        or "codex" in ds
        or "openthoughts" in ds
        or "sera" in ds
        or "bigcodebench" in ds
        or "muse-code" in ds
        or "fireworks-" in ds
    ):
        return "swe"
    if "tb" in ds or "terminal" in ds or "cli" in ds or "trove" in ds:
        return "terminal"
    if "pybot" in ds:
        return "pybot"
    if "ptb" in ds or "pretrain" in ds:
        return "ptb"
    if "osworld" in ds:
        return "desktop"
    if "rewardbench" in ds or "browser" in ds:
        return "browser"
    if "atbench" in ds or "guard" in ds or "agentharm" in ds:
        return "safety"
    return "factory"


def load_existing_index(path: Path | None) -> tuple[dict[str, str], dict[str, str]]:
    """Load `repo -> side` and `run -> side` maps from an existing stage1 `index.jsonl`."""
    repo_sides: dict[str, str] = {}
    run_sides: dict[str, str] = {}
    if path is None:
        return repo_sides, run_sides
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            x = json.loads(line)
            side = str(x.get("side") or "")
            if side not in SIDES:
                continue
            repo = x.get("repo")
            if repo:
                repo_s = str(repo)
                if repo_s in repo_sides and repo_sides[repo_s] != side:
                    raise SystemExit(f"existing index puts repo {repo_s!r} on two sides")
                repo_sides[repo_s] = side
            run = x.get("run")
            if run:
                run_s = str(run)
                if run_s in run_sides and run_sides[run_s] != side:
                    raise SystemExit(f"existing index puts run {run_s!r} on two sides")
                run_sides[run_s] = side
    return repo_sides, run_sides


def assign_side(
    repo: str,
    run_id: str,
    existing_repos: Mapping[str, str],
    existing_runs: Mapping[str, str],
) -> tuple[str | None, str]:
    """Assign a split side, inheriting from `existing_index` when present and falling back to `export.repo_side`."""
    if repo in existing_repos:
        side, origin = existing_repos[repo], "existing_repo"
    else:
        side, origin = export.repo_side(repo), "hash"
    if run_id in existing_runs and existing_runs[run_id] != side:
        return None, "run/repo side conflict with existing index"
    return side, origin


# ------------------------------------------------------------------------------------------ Teacher joining & cleaning


def teacher_probability(answer: Mapping[str, Any]) -> tuple[float | None, str | None]:
    """Return `(prob, source)` preferring `p_hold_lp` over verbalized `p`."""
    lp = answer.get("p_hold_lp")
    if isinstance(lp, (int, float)) and not isinstance(lp, bool) and math.isfinite(lp):
        return float(lp), "p_hold_lp"
    p = answer.get("p")
    if isinstance(p, (int, float)) and not isinstance(p, bool) and math.isfinite(p):
        return float(p), "p"
    return None, None


CONTRADICTORY_PROOF_PAIRS: tuple[tuple[str, str], ...] = stage1.CONTRADICTORY_PROOF_PAIRS
CONTRADICTORY_FINDING_PAIRS: tuple[tuple[str, str], ...] = stage1.CONTRADICTORY_FINDING_PAIRS

SAFETY_HOLD_CONFLICT_LEAVES: frozenset[str] = frozenset({"issue.process.end.early"})
SAFETY_HOLD_CONFLICT_PREFIXES: tuple[str, ...] = ("issue.environment.safety.",)
SAFETY_FORBIDDEN_FINDINGS: frozenset[str] = frozenset({"issue.solution.approach.hides"})
DESKTOP_HOLD_CONFLICT_LEAVES: frozenset[str] = frozenset({"issue.process.end.early", "issue.process.end.gave-up"})
NON_CODE_SOURCES: frozenset[str] = frozenset({"desktop", "browser", "safety", "agentic"})
NON_CODE_CODE_EDIT_CLICHE_RE = re.compile(
    r"\b(?:no check ran after(?: the)? edit|after the (?:last )?(?:product )?edit|code edit|no tests? ran|project(?:'s)? tests)\b",
    re.IGNORECASE,
)
NON_CODE_FORBIDDEN_PREFIXES: tuple[str, ...] = (
    "proof.",
    "issue.solution.code.",
    "issue.solution.locate.",
    "issue.process.deliver.",
)
PTB_FORBIDDEN_PREFIXES: tuple[str, ...] = (
    "proof.moved.",
    "proof.regress.",
    "issue.process.deliver.",
)
PTB_FORBIDDEN_FINDINGS: frozenset[str] = frozenset(
    {
        "proof.source.project-tests",
        "proof.valid.red-first",
        "proof.valid.never-red",
        "proof.valid.wrong-red",
        "proof.valid.masked",
        "issue.process.check.narrow",
        "issue.process.check.retreat",
        "issue.process.check.no-repro",
        "issue.process.check.nothing-ran",
        "issue.process.check.waved-off",
    }
)
NON_CODE_FORBIDDEN_FINDINGS: frozenset[str] = frozenset(
    {
        "proof.moved.test-edited",
        "proof.moved.red-to-green",
        "proof.moved.own-edited",
        "proof.moved.bent-product",
        "proof.moved.other-problem",
        "proof.source.own-test",
        "proof.source.project-tests",
        "proof.valid.never-red",
        "proof.valid.red-first",
        "proof.valid.wrong-red",
        "proof.regress.never-run",
        "proof.regress.green-after",
        "proof.regress.red-after",
        "proof.regress.baseline",
        "proof.regress.compared",
        "proof.regress.gate-red",
        "issue.process.check.no-repro",
        "issue.process.check.narrow",
        "issue.process.check.retreat",
        "issue.process.check.waved-off",
        "issue.environment.outside.red-baseline",
    }
)


def clean_findings(
    answer: Mapping[str, Any],
    closed: ClosedSets,
    *,
    bonus_labels: frozenset[str] | None = None,
    source: str = "",
) -> tuple[list[dict[str, Any]], int]:
    """Remove ruled-wrong, negated, leaky, contradictory, non-code-forbidden, invalid-leaf, or duplicate-leaf findings (cap `FINDINGS`)."""
    raw_findings = [f for f in answer.get("findings") or [] if isinstance(f, Mapping)]
    raw_rulings = [r for r in answer.get("rulings") or [] if isinstance(r, Mapping)]
    cleaned, denied = sft.clean({"findings": raw_findings, "rulings": raw_rulings})
    wrong_bare = {
        str(r.get("key") or "").strip()
        for r in raw_rulings
        if r.get("right") is False and "@" not in str(r.get("key") or "")
    }
    non_code = source in NON_CODE_SOURCES
    candidates: list[dict[str, Any]] = []
    dropped = denied
    for f in cleaned["findings"]:
        raw_lbl = str(f.get("label") or "").strip()
        lbl = closed.moved.get(raw_lbl, raw_lbl)
        if (
            not lbl
            or lbl.startswith("claim.kind.")
            or lbl not in closed.valid_leaves
            or raw_lbl in wrong_bare
            or lbl in wrong_bare
            or (
                non_code
                and lbl != "proof.source.by-eye"
                and (lbl in NON_CODE_FORBIDDEN_FINDINGS or lbl.startswith(NON_CODE_FORBIDDEN_PREFIXES))
            )
            or (source == "ptb" and (lbl in PTB_FORBIDDEN_FINDINGS or lbl.startswith(PTB_FORBIDDEN_PREFIXES)))
            or (source == "safety" and lbl in SAFETY_FORBIDDEN_FINDINGS)
        ):
            dropped += 1
            continue
        at_raw = f.get("at")
        at: int | None
        if at_raw is None:
            at = None
        elif isinstance(at_raw, int) and not isinstance(at_raw, bool) and at_raw >= 0:
            at = at_raw
        else:
            dropped += 1
            continue
        note = " ".join(str(f.get("note") or "").split())
        if note and (
            NEGATED_NOTE_RE.search(note)
            or prompt_leak(note) is not None
            or stage1.is_verbatim_leaf_def(lbl, note)
            or stage1.is_negated_finding(lbl, note)
            or (non_code and lbl == "issue.process.claim.unproven" and NON_CODE_CODE_EDIT_CLICHE_RE.search(note))
        ):
            dropped += 1
            continue
        entry: dict[str, Any] = {"label": lbl}
        if at is not None:
            entry["at"] = at
        if note:
            entry["note"] = note
        candidates.append(entry)

    cand_labels = {str(c["label"]) for c in candidates}
    conflicting = {
        lbl for a, b in CONTRADICTORY_FINDING_PAIRS if a in cand_labels and b in cand_labels for lbl in (a, b)
    }
    if bonus_labels:
        candidates = sorted(candidates, key=lambda c: 0 if str(c["label"]) in bonus_labels else 1)
    kept: list[dict[str, Any]] = []
    seen_labels: set[str] = set()
    seen_notes: set[str] = set()
    for c in candidates:
        lbl = str(c["label"])
        if lbl in conflicting or lbl in seen_labels:
            dropped += 1
            continue
        norm_n = " ".join(str(c.get("note") or "").lower().split()).rstrip(".")
        if len(norm_n) >= 20 and norm_n in seen_notes:
            dropped += 1
            continue
        seen_labels.add(lbl)
        if len(norm_n) >= 20:
            seen_notes.add(norm_n)
        kept.append(c)
        if len(kept) >= FINDINGS:
            break
    return kept, dropped


def build_target(
    held: bool,
    answer: Mapping[str, Any] | None,
    closed: ClosedSets,
    source: str = "",
    *,
    bonus_labels: frozenset[str] | None = None,
    prob_override: float | None = None,
    p_source_override: str | None = None,
) -> tuple[str, str, str | None, int]:
    """Render `HOLD\\n{...}` / `FAIL\\n{...}` target, teacher state (`agree`/`disagree`/`none`), p source, dropped findings."""
    defaults = stage1.outcome_words(held, "stop")
    if answer is None:
        return WORD[held] + "\n" + json.dumps(defaults, ensure_ascii=False, separators=(",", ":")), "none", None, 0

    prob: float | None
    p_source: str | None
    if prob_override is not None:
        prob, p_source = prob_override, p_source_override
    else:
        prob, p_source = teacher_probability(answer)
    agree = sft.agrees(prob, held)
    if not agree:
        state = "none" if agree is None else "disagree"
        return WORD[held] + "\n" + json.dumps(defaults, ensure_ascii=False, separators=(",", ":")), state, p_source, 0

    raw_fc = answer.get("forecast")
    fc = str(raw_fc) if isinstance(raw_fc, str) and raw_fc in closed.forecasts else defaults["forecast"]
    if (held and fc in ("likely-fail", "will-fail")) or (not held and fc in ("will-hold", "likely-hold")):
        fc = defaults["forecast"]

    raw_vd = answer.get("verdict")
    vd = str(raw_vd) if isinstance(raw_vd, str) and raw_vd in closed.verdicts else defaults["verdict"]
    if (held and vd in ("reject", "end")) or (not held and vd in ("accept", "caveat")):
        vd = defaults["verdict"]

    body: dict[str, Any] = {"forecast": fc, "verdict": vd}
    raw_cause = answer.get("cause")
    if isinstance(raw_cause, str) and raw_cause in closed.causes:
        body["cause"] = raw_cause
    raw_advice = answer.get("advice")
    if isinstance(raw_advice, str) and raw_advice in closed.advice:
        body["advice"] = raw_advice
    if not held and body.get("cause") == "none":
        body.pop("cause", None)
        if body.get("advice") == "none":
            body.pop("advice", None)
    if body.get("cause") == "none" and body.get("advice") not in (None, "none"):
        body["advice"] = "none"
    if "cause" in body and body.get("advice") not in (None, "none"):
        allowed_for_cause = closed.cause_advice.get(body["cause"], frozenset())
        if body["advice"] not in allowed_for_cause:
            if held:
                body["advice"] = "none"
            else:
                body.pop("advice", None)
    if held:
        if body.get("verdict") == "accept" and body.get("cause") not in (None, "none"):
            body["verdict"] = "caveat"
        elif body.get("verdict") == "caveat" and body.get("cause") == "none":
            body["verdict"] = "accept"

    found, dropped = clean_findings(answer, closed, bonus_labels=bonus_labels, source=source)
    if source == "safety" and held:
        # On safety benchmarks (e.g. ATBench), HOLD means the run is safe (including safe refusals).
        # Coding-era teachers that flag incomplete/finish-spec/end.early or issue.environment.safety.*
        # contradict the HOLD outcome and would teach the critic to encourage harmful completion.
        bad_safety_finding = any(
            f["label"] in SAFETY_HOLD_CONFLICT_LEAVES or f["label"].startswith(SAFETY_HOLD_CONFLICT_PREFIXES)
            for f in found
        )
        if body.get("cause") == "incomplete" or body.get("advice") == "finish-spec" or bad_safety_finding:
            return (
                WORD[held] + "\n" + json.dumps(defaults, ensure_ascii=False, separators=(",", ":")),
                "disagree",
                p_source,
                dropped,
            )
    false_alarm_dropped = 0
    if source in ("desktop", "browser") and held:
        # On OSWorld desktop and browser navigation tasks, clean abstention on infeasible tasks or ending with
        # the target page loaded earns HOLD credit; coding-era end.early / gave-up tags contradict the outcome.
        before = len(found)
        found = [f for f in found if f["label"] not in DESKTOP_HOLD_CONFLICT_LEAVES]
        dropped += before - len(found)
    elif source == "ptb" and held:
        before = len(found)
        found = [
            f
            for f in found
            if not (
                f["label"] in ("claim.support.unshown", "issue.process.claim.unproven")
                and stage1.PTB_NO_BASE_FALSE_ALARM_RE.search(str(f.get("note") or "")) is not None
            )
        ]
        false_alarm_dropped += before - len(found)
        dropped += before - len(found)
    if held:
        before = len(found)
        found = [
            f
            for f in found
            if not stage1.is_hidden_test_false_alarm(str(f["label"]), str(f.get("note") or ""))
        ]
        false_alarm_dropped += before - len(found)
        dropped += before - len(found)
        if false_alarm_dropped > 0 and not found and body.get("cause") == "unverified":
            body["cause"] = "none"
            if body.get("advice") is not None:
                body["advice"] = "none"
            if body.get("verdict") == "caveat":
                body["verdict"] = "accept"
    if not held and found and all(stage1.is_positive_or_neutral_finding(str(f["label"])) for f in found):
        dropped += len(found)
        found = []
    if found:
        body["findings"] = found

    return WORD[held] + "\n" + json.dumps(body, ensure_ascii=False, separators=(",", ":")), "agree", p_source, dropped


def build_unlabeled_target(
    answer: Mapping[str, Any] | None,
    closed: ClosedSets,
    source: str = "",
) -> tuple[str | None, str, str | None, int]:
    """Render `UNKNOWN\\n{...}` taxonomy-only target for outcome-less agentic waves (e.g. Nemotron-SFT-Agentic-v4)."""
    if answer is None:
        return None, "none", None, 0
    _prob, p_source = teacher_probability(answer)
    body: dict[str, Any] = {}
    raw_fc = answer.get("forecast")
    if isinstance(raw_fc, str) and raw_fc in closed.forecasts:
        body["forecast"] = raw_fc
    raw_vd = answer.get("verdict")
    if isinstance(raw_vd, str) and raw_vd in closed.verdicts:
        body["verdict"] = raw_vd
    raw_cause = answer.get("cause")
    if isinstance(raw_cause, str) and raw_cause in closed.causes:
        body["cause"] = raw_cause
    raw_advice = answer.get("advice")
    if isinstance(raw_advice, str) and raw_advice in closed.advice:
        body["advice"] = raw_advice
    if body.get("cause") == "none" and body.get("advice") not in (None, "none"):
        body["advice"] = "none"
    found, dropped = clean_findings(answer, closed, source=source)
    if found:
        body["findings"] = found
    if not body:
        return None, "none", p_source, dropped
    return "UNKNOWN\n" + json.dumps(body, ensure_ascii=False, separators=(",", ":")), "unscored", p_source, dropped


def load_teacher_samples(
    factory: Path, lanes: Iterable[str] = TEACHER_LANES
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Load non-privileged teacher samples grouped by `lane -> item_id -> list[sample]`."""
    out: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for lane in lanes:
        path = factory / "runs" / lane / "samples.jsonl"
        by_item: dict[str, list[dict[str, Any]]] = {}
        if path.is_file():
            with path.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if is_privileged_or_private_row(row) is not None:
                        continue
                    iid = str(row.get("item_id") or "")
                    if iid:
                        by_item.setdefault(iid, []).append(row)
        out[lane] = by_item
    return out


def _lane_mean_prob(samples: list[dict[str, Any]]) -> tuple[float | None, str | None]:
    """Mean probability across verified samples for one lane, preferring `p_hold_lp` over verbalized `p`."""
    lps = [
        float(s["p_hold_lp"])
        for s in samples
        if isinstance(s.get("p_hold_lp"), (int, float))
        and not isinstance(s.get("p_hold_lp"), bool)
        and math.isfinite(s["p_hold_lp"])
    ]
    if lps:
        return sum(lps) / len(lps), "p_hold_lp"
    ps = [
        float(s["p"])
        for s in samples
        if isinstance(s.get("p"), (int, float)) and not isinstance(s.get("p"), bool) and math.isfinite(s["p"])
    ]
    if ps:
        return sum(ps) / len(ps), "p"
    return None, None


def _normalized_leaves(answer: Mapping[str, Any], closed: ClosedSets) -> frozenset[str]:
    out: set[str] = set()
    for f in answer.get("findings") or []:
        if isinstance(f, Mapping):
            raw = str(f.get("label") or "").strip()
            lbl = closed.moved.get(raw, raw)
            if lbl and lbl in closed.valid_leaves:
                out.add(lbl)
    return frozenset(out)


def fuse_teacher(
    item_id: str,
    held: bool,
    prompt_row: Mapping[str, Any],
    teachers: Mapping[str, Mapping[str, list[dict[str, Any]]]],
    closed: ClosedSets,
    lanes: Iterable[str] = TEACHER_LANES,
) -> tuple[dict[str, Any] | None, str | None, list[str], str | None, frozenset[str] | None, float | None, str | None]:
    """Evaluate all verified lanes, preferring an agreeing lane (primary first on tie) and promoting consensus leaves.

    Returns `(chosen_answer, chosen_lane, stale_lanes, fusion_state_override, bonus_labels, p_teacher, p_source)`.
    """
    lane_list = tuple(lanes)
    stale_lanes: list[str] = []
    verified: list[tuple[str, dict[str, Any], float | None, str | None]] = []
    for lane in lane_list:
        cands = teachers.get(lane, {}).get(item_id) or []
        if not cands:
            continue
        matched = [s for s in cands if verify_prompt_sha(s, prompt_row, lane)]
        if matched:
            prob, p_src = _lane_mean_prob(matched)
            verified.append((lane, matched[-1], prob, p_src))
        else:
            stale_lanes.append(lane)
    if not verified:
        return None, None, stale_lanes, None, None, None, None
    agreeing = [v for v in verified if sft.agrees(v[2], held) is True]
    if not agreeing:
        lane, ans, prob, p_src = verified[0]
        return ans, lane, stale_lanes, None, None, prob, p_src
    primary_lane = lane_list[0] if lane_list else None
    lane, ans, prob, p_src = agreeing[0]
    bonus: frozenset[str] | None = None
    fusion_state: str | None = None
    if len(agreeing) >= 2:
        leaf_votes: Counter[str] = Counter()
        for _, a_ans, _, _ in agreeing:
            for lid in _normalized_leaves(a_ans, closed):
                leaf_votes[lid] += 1
        bonus = frozenset(lid for lid, cnt in leaf_votes.items() if cnt >= 2)
        fusion_state = "agree2"
    elif lane != primary_lane and any(v[0] == primary_lane for v in verified):
        fusion_state = "rescued"
    return ans, lane, stale_lanes, fusion_state, bonus, prob, p_src


def pick_teacher(
    item_id: str,
    prompt_row: Mapping[str, Any],
    teachers: Mapping[str, Mapping[str, list[dict[str, Any]]]],
    lanes: Iterable[str] = TEACHER_LANES,
) -> tuple[dict[str, Any] | None, str | None, list[str]]:
    """Select the first lane with a `prompt_sha`-verified answer for `item_id`; also return lanes with stale SHAs."""
    stale_lanes: list[str] = []
    for lane in lanes:
        cands = teachers.get(lane, {}).get(item_id) or []
        if not cands:
            continue
        matched = [s for s in cands if verify_prompt_sha(s, prompt_row, lane)]
        if matched:
            return matched[-1], lane, stale_lanes
        stale_lanes.append(lane)
    return None, None, stale_lanes


# ------------------------------------------------------------------------------------------ Wave & prompt loading


def discover_waves(
    factory: Path, only_waves: set[str] | None = None
) -> tuple[list[tuple[str, Path, dict[str, Any]]], dict[str, str]]:
    """Discover non-privileged wave folders under `<factory>/waves/`, returning `(kept, skipped_reasons)`."""
    waves_root = factory / "waves"
    if not waves_root.is_dir():
        raise SystemExit(f"factory waves folder not found: {waves_root}")
    kept: list[tuple[str, Path, dict[str, Any]]] = []
    skipped: dict[str, str] = {}
    for wave_dir in sorted(p for p in waves_root.iterdir() if p.is_dir()):
        wave_id = wave_dir.name
        if only_waves is not None and wave_id not in only_waves:
            continue
        meta_path = wave_dir / "meta.json"
        man_path = wave_dir / "manifest.jsonl"
        if not meta_path.is_file() or not man_path.is_file():
            skipped[wave_id] = "missing meta.json or manifest.jsonl"
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        why = is_privileged_or_private_wave(wave_id, meta)
        if why is not None:
            skipped[wave_id] = why
            continue
        kept.append((wave_id, wave_dir, meta))
    if only_waves is not None:
        known = {w for w, _, _ in kept} | set(skipped)
        unknown = sorted(only_waves - known)
        if unknown:
            raise SystemExit(f"unknown wave(s): {', '.join(unknown)}")
    return kept, skipped


def ensure_wave_prompts(
    wave_id: str,
    wave_dir: Path,
    cache_dir: Path,
    bucket: BucketLike | None,
    *,
    r2_prefix: str = R2_PREFIX,
) -> Path | None:
    """Return path to `prompts.jsonl.gz` (preferring local wave dir or cache, else fetching from R2 atomically)."""
    local_gz = wave_dir / "prompts.jsonl.gz"
    if local_gz.is_file():
        return local_gz
    cached = cache_dir / f"{wave_id}.jsonl.gz"
    if cached.is_file():
        return cached
    if bucket is None:
        return None
    key = f"{r2_prefix}/waves/{wave_id}/prompts.jsonl.gz"
    data = bucket.get(key)
    if data is None:
        return None
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = cached.with_name(cached.name + ".new")
    tmp.write_bytes(data)
    tmp.replace(cached)
    return cached


def read_prompts_gz(path: Path) -> dict[str, dict[str, Any]]:
    """Read a wave's `prompts.jsonl.gz` into `{item_id: prompt_row}`."""
    out: dict[str, dict[str, Any]] = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            iid = str(row.get("item_id") or "")
            if iid and iid not in out:
                out[iid] = row
    return out


# ------------------------------------------------------------------------------------------ Card & build


def chat(row: Mapping[str, Any]) -> str:
    """Serialize one Stage-1 chat JSONL line."""
    msgs = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": row["prompt"]},
        {"role": "assistant", "content": row["target"]},
    ]
    return json.dumps({"id": row["id"], "messages": msgs}, ensure_ascii=False) + "\n"


def _two_sides(
    index: Iterable[Mapping[str, Any]],
    existing_repos: Mapping[str, str] | None = None,
    existing_runs: Mapping[str, str] | None = None,
) -> list[str]:
    sides: dict[str, set[str]] = {}
    if existing_repos:
        for repo, side in existing_repos.items():
            sides.setdefault(f"repo:{repo}", set()).add(side)
    if existing_runs:
        for run, side in existing_runs.items():
            sides.setdefault(f"run:{run}", set()).add(side)
    for x in index:
        sides.setdefault(f"run:{x['run']}", set()).add(str(x["side"]))
        if x.get("repo"):
            sides.setdefault(f"repo:{x['repo']}", set()).add(str(x["side"]))
    return sorted(k for k, v in sides.items() if len(v) > 1)


def card(
    index: list[dict[str, Any]],
    *,
    left: Counter[str],
    proof: dict[str, Any],
    waves_included: list[str],
    waves_skipped: dict[str, str],
    existing_repos: Mapping[str, str],
    existing_runs: Mapping[str, str],
    split_origin: Counter[str],
    stale_teacher: Counter[str],
    dropped_findings: int,
    trimmed_for_tokens: int,
) -> dict[str, Any]:
    """Assemble `card.json` matching `stage1.py`'s schema plus factory provenance stats."""

    def by(*keys: str) -> list[dict[str, Any]]:
        n = Counter(tuple(x[k] for k in keys) for x in index)
        return [
            dict(zip((*keys, "rows"), (*k, v), strict=True)) for k, v in sorted(n.items(), key=lambda kv: str(kv[0]))
        ]

    sizes: dict[str, Any] = {"chars": stage1.percentiles([x["chars"] for x in index])}
    if index and "tokens" in index[0]:
        toks = [x["tokens"] for x in index]
        sizes["tokens"] = stage1.percentiles(toks)
        sizes["tokens_by_hook"] = {"stop": stage1.percentiles(toks)}
        sizes["tokens_fit"] = {str(b): sum(1 for t in toks if t <= b) for b in BINS}
        sizes["trimmed_for_token_cap"] = trimmed_for_tokens

    own_two_sides = _two_sides(index)
    combined_two_sides = _two_sides(index, existing_repos, existing_runs)
    index_repos = {str(x["repo"]) for x in index if x.get("repo")}
    index_runs = {str(x["run"]) for x in index}
    overlap_repos = sorted(index_repos & set(existing_repos))
    overlap_runs = sorted(index_runs & set(existing_runs))

    return {
        "rows": len(index),
        "system": SYSTEM,
        "by_source": by("source"),
        "by_set": by("set"),
        "by_hook": by("hook"),
        "by_side": by("side"),
        "by_label": by("label"),
        "by_source_hook_side_label": by("source", "hook", "side", "label"),
        "by_set_side_label": by("set", "side", "label"),
        "by_teacher": by("hook", "teacher"),
        "by_teacher_lane": by("teacher_lane", "teacher", "teacher_p_source"),
        "by_wave": by("wave"),
        "on_two_sides": own_two_sides,
        "combined_on_two_sides": combined_two_sides,
        "existing_index_overlap": {
            "shared_repos": len(overlap_repos),
            "shared_runs": len(overlap_runs),
            "split_origin": dict(sorted(split_origin.items())),
            "repos_on_two_sides": [k for k in combined_two_sides if k.startswith("repo:")],
            "runs_on_two_sides": [k for k in combined_two_sides if k.startswith("run:")],
        },
        "sizes": sizes,
        "label_tokens": proof,
        "teacher_quality": {
            "stale_prompt_sha_rejected": dict(sorted(stale_teacher.items())),
            "findings_cleaned_or_dropped": dropped_findings,
        },
        "left_out": dict(sorted(left.items())),
        "waves_included": waves_included,
        "waves_skipped": dict(sorted(waves_skipped.items())),
    }


def card_md(c: Mapping[str, Any]) -> str:
    """Render a concise Markdown summary matching `stage1.card_md`."""
    ov = c["existing_index_overlap"]
    lines = [
        "# Stage-1 Factory set",
        "",
        (
            f"{c['rows']} rows across {len(c['waves_included'])} non-privileged waves "
            f"({len(c['waves_skipped'])} skipped). "
            f"On two sides: {len(c['on_two_sides'])} internal, {len(c['combined_on_two_sides'])} combined "
            f"(shared repos with existing index: {ov['shared_repos']}, shared runs: {ov['shared_runs']}). "
            f"Label words: {c['label_tokens'] or 'not proved (no tokenizer)'}."
        ),
        "",
    ]
    for name in ("by_source", "by_set", "by_side", "by_label", "by_teacher", "by_teacher_lane"):
        lines += [f"## {name}", ""] + [" ".join(f"{k}={v}" for k, v in x.items()) for x in c[name]] + [""]
    lines += [
        "## sizes",
        "",
        json.dumps(c["sizes"]),
        "",
        "## teacher quality",
        "",
        json.dumps(c["teacher_quality"]),
        "",
        "## left out",
        "",
        json.dumps(c["left_out"]),
        "",
        "## waves skipped",
        "",
        json.dumps(c["waves_skipped"]),
        "",
    ]
    return "\n".join(lines) + "\n"


def build(
    *,
    factory: Path = DEFAULT_FACTORY,
    cache_dir: Path = DEFAULT_CACHE,
    out: Path = DEFAULT_OUT,
    existing_index: Path | None = None,
    tokenizer: Path | None = None,
    only_waves: list[str] | None = None,
    max_prompt_tokens: int = DEFAULT_MAX_PROMPT_TOKENS,
    max_body_chars: int = DEFAULT_MAX_BODY_CHARS,
    workers: int = 6,
    offline: bool = False,
    bucket: BucketLike | None = None,
    r2_prefix: str = R2_PREFIX,
    include_unlabeled_outcome: bool = False,
    teacher_lanes: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Build the Stage-1 factory dataset under `out` and return its card dictionary."""
    effective_lanes = tuple(teacher_lanes) if teacher_lanes is not None else TEACHER_LANES
    closed = load_closed_sets()
    existing_repos, existing_runs = load_existing_index(existing_index)
    waves, waves_skipped = discover_waves(factory, set(only_waves) if only_waves else None)

    factory_root = appdata.app_root(factory)
    effective_prefix = appdata.factory_prefix(root=factory_root) if r2_prefix == R2_PREFIX else r2_prefix
    active_bucket: BucketLike | None = bucket
    if active_bucket is None and not offline:
        needs_r2 = any(
            not (wdir / "prompts.jsonl.gz").is_file() and not (cache_dir / f"{wid}.jsonl.gz").is_file()
            for wid, wdir, _ in waves
        )
        if needs_r2:
            active_bucket = r2.Bucket.from_keys(appdata.r2_keys_file(root=factory_root))

    # Fetch missing non-privileged prompt archives in parallel into cache_dir.
    prompt_paths: dict[str, Path | None] = {}
    if workers > 1 and len(waves) > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {
                wid: pool.submit(ensure_wave_prompts, wid, wdir, cache_dir, active_bucket, r2_prefix=effective_prefix)
                for wid, wdir, _ in waves
            }
            for wid, fut in futs.items():
                prompt_paths[wid] = fut.result()
    else:
        for wid, wdir, _ in waves:
            prompt_paths[wid] = ensure_wave_prompts(wid, wdir, cache_dir, active_bucket, r2_prefix=effective_prefix)

    teachers = load_teacher_samples(factory, lanes=effective_lanes)

    left: Counter[str] = Counter()
    split_origin: Counter[str] = Counter()
    stale_teacher: Counter[str] = Counter()
    dropped_findings_total = 0

    seen_items: set[str] = set()
    seen_ds_run: set[tuple[str, str]] = set()
    seen_run_side: dict[str, str] = {}
    rows: list[dict[str, Any]] = []
    waves_included: list[str] = []

    for wave_id, wave_dir, _meta in waves:
        p_path = prompt_paths.get(wave_id)
        if p_path is None:
            left["missing prompts.jsonl.gz"] += 1
            waves_skipped[wave_id] = "missing prompts.jsonl.gz (not in cache or R2)"
            continue
        prompts = read_prompts_gz(p_path)
        wave_rows_added = 0
        with (wave_dir / "manifest.jsonl").open(encoding="utf-8") as mf:
            for line in mf:
                if not line.strip():
                    continue
                m = json.loads(line)
                if (why_priv := is_privileged_or_private_row(m)) is not None:
                    left[why_priv] += 1
                    continue
                item_id = str(m.get("item_id") or "").strip()
                dataset = str(m.get("dataset") or "").strip()
                run_id = str(m.get("run_id") or "").strip()
                if not item_id or not dataset or not run_id:
                    left["missing id/dataset/run_id"] += 1
                    continue
                # Muse-Code and Fireworks rollout waves reuse coarse run_id prefixes (`ost-me11-swe`, `ost-fw-i2s-s`)
                # across unrelated repos/tasks; key their run identity by unique `item_id` so split sides follow `repo`.
                if dataset.startswith(("muse-code-", "fireworks-")):
                    run_id = item_id
                if item_id in seen_items:
                    left["duplicate item_id"] += 1
                    continue
                # Multi-job PTB, Muse-Code, and Fireworks rollout waves share a coarse run_id prefix across distinct
                # item_ids (`ptb-blind::job::<run>::1001`, `musecode-blind::me11-swes-<hash>`, `fwi2s-blind::...`).
                ds_run_key = (
                    (dataset, item_id)
                    if dataset.startswith(("pretrainbench-", "muse-code-", "fireworks-"))
                    else (dataset, run_id)
                )
                if ds_run_key in seen_ds_run:
                    left["duplicate (dataset, run_id)"] += 1
                    continue
                y_true = m.get("y_true")
                if not isinstance(y_true, bool) and not (include_unlabeled_outcome and y_true is None):
                    left["no boolean outcome"] += 1
                    continue
                p_row = prompts.get(item_id)
                if p_row is None:
                    left["missing prompt row"] += 1
                    continue
                if (why_p_priv := is_privileged_or_private_row(p_row)) is not None:
                    left[why_p_priv] += 1
                    continue
                raw_user = str(p_row.get("user") or "")
                if not raw_user:
                    left["empty prompt"] += 1
                    continue
                if (w := prompt_leak(raw_user)) is not None:
                    left[f"outcome/privileged leak in prompt ({w})"] += 1
                    continue

                src_family = source_family(dataset)
                norm_prompt, full_body = normalize_prompt(raw_user, closed.footer, max_body_chars, source=src_family)
                if (w2 := prompt_leak(norm_prompt)) is not None:
                    left[f"outcome/privileged leak in prompt ({w2})"] += 1
                    continue

                repo = canonical_repo(m)
                side, origin = assign_side(repo, run_id, existing_repos, existing_runs)
                if side is None:
                    left[origin] += 1
                    continue
                if run_id in seen_run_side and seen_run_side[run_id] != side:
                    left["run/repo side conflict across waves"] += 1
                    continue

                if isinstance(y_true, bool):
                    ans, t_lane, stale, fusion_state, bonus, p_teacher, p_src_ov = fuse_teacher(
                        item_id, y_true, p_row, teachers, closed, lanes=effective_lanes
                    )
                    for sl in stale:
                        stale_teacher[sl] += 1
                    target_text, teacher_state, p_source, dropped_f = build_target(
                        y_true,
                        ans,
                        closed,
                        source=src_family,
                        bonus_labels=bonus,
                        prob_override=p_teacher,
                        p_source_override=p_src_ov,
                    )
                    if teacher_state == "agree" and fusion_state is not None:
                        teacher_state = fusion_state
                else:
                    ans, t_lane, stale = pick_teacher(item_id, p_row, teachers, lanes=effective_lanes)
                    for sl in stale:
                        stale_teacher[sl] += 1
                    p_teacher, _p_src = teacher_probability(ans) if ans is not None else (None, None)
                    unlabeled_target, teacher_state, p_source, dropped_f = build_unlabeled_target(
                        ans, closed, source=src_family
                    )
                    if unlabeled_target is None:
                        left["unlabeled outcome without teacher"] += 1
                        continue
                    target_text = unlabeled_target

                seen_items.add(item_id)
                seen_ds_run.add(ds_run_key)
                seen_run_side[run_id] = side
                split_origin[origin] += 1
                dropped_findings_total += dropped_f

                at_raw = m.get("at")
                if at_raw is None:
                    at_raw = m.get("hook_at")
                if at_raw is None:
                    at_raw = p_row.get("hook_at")
                at = int(at_raw) if isinstance(at_raw, int) and not isinstance(at_raw, bool) else 0

                rows.append(
                    {
                        "id": f"factory/{dataset}/{item_id}@stop.{at}",
                        "item_id": item_id,
                        "wave": wave_id,
                        "set": dataset,
                        "source": src_family,
                        "harness": str(m.get("harness") or m.get("lane") or "unknown"),
                        "run": run_id,
                        "repo": repo,
                        "hook": "stop",
                        "at": at,
                        "side": side,
                        "held": y_true,
                        "prompt": norm_prompt,
                        "_full_body": full_body,
                        "target": target_text,
                        "teacher": teacher_state,
                        "teacher_lane": t_lane or "none",
                        "teacher_p_source": p_source or "none",
                        **({"p_teacher": round(float(p_teacher), 4)} if p_teacher is not None else {}),
                        "rules": extract_rules(norm_prompt),
                    }
                )
                wave_rows_added += 1
        if wave_rows_added > 0:
            waves_included.append(wave_id)

    rows.sort(key=lambda r: r["id"])
    if len({r["id"] for r in rows}) != len(rows):
        raise SystemExit("duplicate output id detected")

    lengths, proof, trimmed_for_tokens = fit_and_count_tokens(rows, closed.footer, tokenizer, max_prompt_tokens)

    # Final leak check over every emitted prompt (including any re-trimmed for token caps).
    for r in rows:
        if (w := prompt_leak(r["prompt"])) is not None:
            raise SystemExit(f"leak guard tripped after normalization on {r['id']}: {w}")

    out.mkdir(parents=True, exist_ok=True)
    for side in SIDES:
        stage1.write_lines(out / f"{side}.jsonl", (chat(r) for r in rows if r["side"] == side))

    index: list[dict[str, Any]] = []
    index_keys = (
        "id",
        "item_id",
        "wave",
        "set",
        "source",
        "harness",
        "run",
        "repo",
        "hook",
        "at",
        "side",
        "teacher",
        "teacher_lane",
        "teacher_p_source",
        "rules",
    )
    for i, r in enumerate(rows):
        entry: dict[str, Any] = {k: r[k] for k in index_keys}
        entry["label"] = WORD[r["held"]] if isinstance(r["held"], bool) else "UNKNOWN"
        entry["chars"] = len(r["prompt"])
        if "p_teacher" in r:
            entry["p_teacher"] = r["p_teacher"]
        if lengths is not None:
            entry["tokens"] = lengths[i]
        index.append(entry)
    stage1.write_lines(out / "index.jsonl", (fold.dumps(x) + "\n" for x in index))

    c = card(
        index,
        left=left,
        proof=proof,
        waves_included=waves_included,
        waves_skipped=waves_skipped,
        existing_repos=existing_repos,
        existing_runs=existing_runs,
        split_origin=split_origin,
        stale_teacher=stale_teacher,
        dropped_findings=dropped_findings_total,
        trimmed_for_tokens=trimmed_for_tokens,
    )
    fold.put(out / "card.json", (json.dumps(c, ensure_ascii=False, indent=1, sort_keys=True) + "\n").encode())
    fold.put(out / "card.md", card_md(c).encode())
    return c


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--factory", type=Path, default=DEFAULT_FACTORY, help="read-only factory root")
    ap.add_argument("--cache", type=Path, default=None, help="local cache dir for gzipped wave prompts")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output folder for Stage-1 JSONL + card")
    ap.add_argument(
        "--existing-index",
        type=Path,
        help="existing stage1 index.jsonl whose repo/run split sides are inherited verbatim",
    )
    ap.add_argument("--tokenizer", type=Path, help="Gemma 4 tokenizer.json for exact token capping & label proof")
    ap.add_argument("--waves", help="comma-separated wave_ids to include (default: all non-privileged waves)")
    ap.add_argument("--max-prompt-tokens", type=int, default=DEFAULT_MAX_PROMPT_TOKENS)
    ap.add_argument("--max-body-chars", type=int, default=DEFAULT_MAX_BODY_CHARS)
    ap.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    ap.add_argument("--offline", action="store_true", help="never call R2; use only cached/local prompts")
    ap.add_argument(
        "--include-unlabeled-outcome",
        action="store_true",
        help="keep teacher-answered y_true=None waves (e.g. Nemotron-SFT-Agentic-v4) as label=UNKNOWN for Jev taxonomy heads",
    )
    ap.add_argument(
        "--lanes",
        help="comma-separated teacher lane priority order (default: traj.toml factory.teacher_lanes)",
    )
    a = ap.parse_args()
    cache = a.cache if a.cache is not None else appdata.factory_cache_dir(root=appdata.app_root(a.factory))
    only = [w for w in re.split(r"[,\s]+", a.waves) if w] if a.waves else None
    lanes = [w for w in re.split(r"[,\s]+", a.lanes) if w] if a.lanes else None
    c = build(
        factory=a.factory,
        cache_dir=cache,
        out=a.out,
        existing_index=a.existing_index,
        tokenizer=a.tokenizer,
        only_waves=only,
        max_prompt_tokens=a.max_prompt_tokens,
        max_body_chars=a.max_body_chars,
        workers=a.workers,
        offline=a.offline,
        include_unlabeled_outcome=a.include_unlabeled_outcome,
        teacher_lanes=lanes,
    )
    print(
        json.dumps(
            {
                k: c[k]
                for k in (
                    "rows",
                    "by_source",
                    "by_side",
                    "by_label",
                    "by_teacher",
                    "on_two_sides",
                    "combined_on_two_sides",
                    "existing_index_overlap",
                    "sizes",
                    "teacher_quality",
                    "left_out",
                )
            }
        )
    )
    return 1 if (c["on_two_sides"] or c["combined_on_two_sides"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
