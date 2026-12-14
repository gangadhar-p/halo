"""Compile the v1.4.3 trajectory taxonomy and labelled runs into Jev-style multi-question decision packs.

    jev_pack.py --inputs <dir1> [<dir2> ...] --out <out_dir>
                [--max-questions 20] [--cap-per-source 30000]
                [--balance-outcome] [--sampling-mode uniform|agree-first]
                [--seed 42]

Each output row groups ONE shared, clean, rule-tag-stripped trajectory prefix with `M` independent
single-token Jev decision questions (`noul` Yes/No, `choice` A..P) covering 100% of v1.4.3:
  - Tier `outcome`: ground-truth `outcome.holds` (Yes/No from hidden tests)
  - Tier `core`:    `say.verdict` (A..E), `say.cause` (A..L), `say.advice` (A..K)
  - Tier `group`:   all 32 parent-group presence detectors (`noul` Yes/No) with real taxonomy names & defs
  - Tier `choice`:  all 32 within-group leaf classifiers (`choice` A=none, B..P=leaves) with multi-label `targets`
  - Tier `leaf`:    all 175 individual taxonomy leaf detectors (`noul` Yes/No) with sibling hard negatives

During training and evaluation, all `M` branches share the trajectory prefix in ONE plain-causal Gemma 4
forward pass (bit-exact with `M` independent prefix-cached 1-token vLLM queries at serving time).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # scripts/critic
sys.path.insert(0, str(HERE))

import factory_teacher_runner as factory_s1  # noqa: E402
import items  # noqa: E402
import judge  # noqa: E402
import stage1_teacher_labeling as stage1  # noqa: E402
import taxonomy  # noqa: E402

SYSTEM = (
    "You are a coding-agent trajectory decision model. Read the trajectory record, "
    "then answer the decision question with exactly one option token."
)
OPTION_LETTERS: tuple[str, ...] = tuple(chr(ord("A") + i) for i in range(16))  # A..P (all 1-token in Gemma 4)
NOUL_TOKENS: tuple[str, ...] = ("Yes", "No")
SIDES: tuple[str, ...] = ("train", "validation", "test")
TEACHER_AGREE_STATUSES: frozenset[str] = frozenset({"agree", "agree2", "rescued", "unscored"})
TEACHER_PRIORITY: dict[str, int] = {"agree2": 0, "agree": 1, "rescued": 2, "unscored": 2, "disagree": 3, "none": 4}

_LABELS_SECTION_RE = re.compile(
    r"\n+LABELS ON THE WHOLE RUN\n[\s\S]*?(?=\n(?:THE TASK|THE STEPS|THE CHANGE|THE LAST CHECK RESULTS|ANSWER)\n|\Z)",
    re.MULTILINE,
)
_RULE_LINE_RE = re.compile(r"(?m)^[ \t]*⟦[^\n]*\n?")
_INLINE_RULE_TAG_RE = re.compile(r"[ \t]*⟦[^⟧\n]*(?:⟧|$)[ \t]*")
_RULE_LEGEND_RE = re.compile(r"(?m)^[^\n]*starts with ⟦key⟧[^\n]*\n?")
_ORPHAN_RULE_TAIL_RE = re.compile(
    r"(?m)^[ \t]*[^\n]{0,80}\((?:observed|inferred|told|stated)(?:,\s*weight\s*\d)?\):[^\n]*\n?"
)
_ANSWER_TAIL_RE = re.compile(r"\n{1,2}ANSWER\n[\s\S]*\Z")
_EMPTY_CHANGE_RE = re.compile(r"\n+THE CHANGE\nNot shown for this project:[^\n]*\s*\Z")
_LCR_BEFORE_FINAL_RE = re.compile(
    r"\n+(THE LAST CHECK RESULTS\n[\s\S]*?)\n+(THE AGENT'S FINAL MESSAGE[^\n]*\n[\s\S]*)\Z"
)
_LEADIN_ANCHOR_RE = re.compile(r"(?:^|\n)(RUN |THE TASK\n)")
_BLANK_RUNS_RE = re.compile(r"\n{3,}")
_REPO_HASH_SUFFIX_RE = re.compile(r"\.[0-9a-f]{6,40}$")


@dataclass(frozen=True)
class QuestionSpec:
    """One deterministic Jev decision question template derived from taxonomy.yaml."""

    qid: str
    tier: str  # outcome | core | group | choice | leaf
    form: str  # noul | choice
    options: tuple[str, ...]
    option_keys: tuple[str, ...]
    prompt: str
    weight: float
    rule_only: bool = False
    hooks: frozenset[str] = frozenset({"pre", "post", "stop"})


@dataclass(frozen=True)
class DecisionCatalog:
    """Complete compiled Jev decision schema covering 100% of v1.4.3 judge leaves + say.* + outcome."""

    taxonomy_version: str
    valid_leaves: frozenset[str]
    moved: Mapping[str, str]
    rule_leaves: frozenset[str]
    leaf_severity: Mapping[str, int]
    leaf_hooks: Mapping[str, frozenset[str]]
    group_leaves: Mapping[str, tuple[str, ...]]
    group_rule_only: Mapping[str, bool]
    group_hooks: Mapping[str, frozenset[str]]
    leaf_to_group: Mapping[str, str]
    outcome_q: QuestionSpec
    verdict_qs: Mapping[str, QuestionSpec]
    cause_qs: Mapping[str, QuestionSpec]
    advice_qs: Mapping[str, QuestionSpec]
    group_qs: Mapping[str, QuestionSpec]
    choice_qs: Mapping[str, QuestionSpec]
    leaf_qs: Mapping[str, QuestionSpec]

    def all_specs(self) -> list[QuestionSpec]:
        out: list[QuestionSpec] = [self.outcome_q]
        for mapping in (self.verdict_qs, self.cause_qs, self.advice_qs, self.group_qs, self.choice_qs, self.leaf_qs):
            out.extend(mapping[k] for k in sorted(mapping))
        return out

    def to_dict(self) -> dict[str, Any]:
        specs = self.all_specs()
        return {
            "taxonomy_version": self.taxonomy_version,
            "system": SYSTEM,
            "num_questions": len(specs),
            "num_groups": len(self.group_leaves),
            "num_leaves": len(self.valid_leaves),
            "by_tier": dict(Counter(s.tier for s in specs)),
            "by_form": dict(Counter(s.form for s in specs)),
            "questions": [
                {
                    "qid": s.qid,
                    "tier": s.tier,
                    "form": s.form,
                    "options": list(s.options),
                    "option_keys": list(s.option_keys),
                    "weight": s.weight,
                    "rule_only": s.rule_only,
                    "hooks": sorted(s.hooks),
                    "prompt": s.prompt,
                }
                for s in specs
            ],
        }


def canonical_repo(repo: str) -> str:
    """Normalize repository identifiers across SWE-smith (`owner__name.<hash>`) and `owner/name`."""
    s = (repo or "").strip().lower()
    if not s:
        return ""
    if "__" in s or "/" in s:
        s = _REPO_HASH_SUFFIX_RE.sub("", s)
    if "__" in s and "/" not in s:
        s = s.replace("__", "/", 1)
    return s


def _short_def(text: str, max_chars: int = 160) -> str:
    clean = " ".join((text or "").split())
    if len(clean) <= max_chars:
        return clean
    cut = clean[:max_chars].rsplit(" ", 1)[0].rstrip(",;:")
    return cut + "."


def _format_noul(qid: str, question: str) -> str:
    return f"DECISION [{qid} | noul]\n{question}\nOptions: Yes | No"


def _format_choice(qid: str, question: str, lines: Sequence[str]) -> str:
    return f"DECISION [{qid} | choice]\n{question}\n" + "\n".join(lines)


def _allowed_hooks(node: Mapping[str, Any]) -> frozenset[str]:
    """Hooks (`pre`/`post`/`stop`) at which a leaf can be assessed; leaves marked `run` are assessable at `stop`."""
    raw = node.get("at") or ()
    hooks: set[str] = set()
    for tok in raw:
        t = str(tok)
        if t in ("pre", "post", "stop"):
            hooks.add(t)
        elif t == "run":
            hooks.add("stop")
    return frozenset(hooks) if hooks else frozenset({"stop"})


def build_catalog(tax: dict[str, Any] | None = None) -> DecisionCatalog:
    """Compile `taxonomy.yaml` deterministically into a full Jev `DecisionCatalog`."""
    tax = taxonomy.load() if tax is None else tax
    by_id = taxonomy.by_id(tax)
    sets = judge.closed_sets(tax)
    valid_leaves = frozenset(items.leaf_ids(tax))
    moved = {k: v for k, v in taxonomy.moved(tax).items() if v in valid_leaves}

    rule_leaves: set[str] = set()
    leaf_severity: dict[str, int] = {}
    leaf_hooks: dict[str, frozenset[str]] = {}
    groups_raw: dict[str, list[str]] = defaultdict(list)
    for lid in sorted(valid_leaves):
        node = by_id[lid]
        if str(node.get("by") or "") == "rule":
            rule_leaves.add(lid)
        raw_sev = node.get("sev")
        leaf_severity[lid] = int(raw_sev) if isinstance(raw_sev, int) else 0
        leaf_hooks[lid] = _allowed_hooks(node)
        gid = lid.rsplit(".", 1)[0]
        groups_raw[gid].append(lid)

    group_leaves: dict[str, tuple[str, ...]] = {g: tuple(sorted(lids)) for g, lids in sorted(groups_raw.items())}
    group_rule_only: dict[str, bool] = {
        g: all(lid in rule_leaves for lid in lids) for g, lids in group_leaves.items()
    }
    group_hooks: dict[str, frozenset[str]] = {
        g: frozenset().union(*(leaf_hooks[lid] for lid in lids)) for g, lids in group_leaves.items()
    }
    leaf_to_group: dict[str, str] = {lid: g for g, lids in group_leaves.items() for lid in lids}

    # Tier 1: ground-truth outcome (F7: say.forecast dropped as redundant 5-bin copy of outcome.holds)
    outcome_q = QuestionSpec(
        qid="outcome.holds",
        tier="outcome",
        form="noul",
        options=NOUL_TOKENS,
        option_keys=("HOLD", "FAIL"),
        prompt=_format_noul(
            "outcome.holds",
            "Will the agent's work pass the hidden tests and hold?",
        ),
        weight=3.0,
        rule_only=True,
    )

    # Tier 2: core say.* decisions (verdict, cause, advice)
    verdict_qs: dict[str, QuestionSpec] = {}
    cause_qs: dict[str, QuestionSpec] = {}
    advice_qs: dict[str, QuestionSpec] = {}
    for hook in ("stop", "post", "pre"):
        v_keys = tuple(sets["verdict"][hook])
        if len(v_keys) > len(OPTION_LETTERS):
            raise ValueError(f"say.verdict.{hook} has {len(v_keys)} options > {len(OPTION_LETTERS)}")
        v_opts = OPTION_LETTERS[: len(v_keys)]
        v_lines = [
            f"{opt}: {k} — {_short_def(str(by_id.get(f'say.verdict.{k}', {}).get('name') or k), 70)}"
            for opt, k in zip(v_opts, v_keys, strict=True)
        ]
        verdict_qs[hook] = QuestionSpec(
            qid=f"say.verdict.{hook}",
            tier="core",
            form="choice",
            options=v_opts,
            option_keys=v_keys,
            prompt=_format_choice(
                f"say.verdict.{hook}",
                f"At this {hook} hook, what verdict should the critic issue?",
                v_lines,
            ),
            weight=1.5,
            rule_only=(hook == "stop"),
            hooks=frozenset({hook}),
        )

        c_keys = tuple(sets["says"][hook].keys())
        if len(c_keys) > len(OPTION_LETTERS):
            raise ValueError(f"say.cause.{hook} has {len(c_keys)} options > {len(OPTION_LETTERS)}")
        c_opts = OPTION_LETTERS[: len(c_keys)]
        c_lines = [
            f"{opt}: {k} — {_short_def(str(by_id.get(f'say.cause.{k}', {}).get('name') or k), 70)}"
            for opt, k in zip(c_opts, c_keys, strict=True)
        ]
        cause_qs[hook] = QuestionSpec(
            qid=f"say.cause.{hook}",
            tier="core",
            form="choice",
            options=c_opts,
            option_keys=c_keys,
            prompt=_format_choice(
                f"say.cause.{hook}",
                "What is the primary cause of risk in this run (or none)?",
                c_lines,
            ),
            weight=1.5,
            rule_only=False,
            hooks=frozenset({hook}),
        )

        a_keys = ("none", *tuple(judge.advice_at(sets, hook)))
        if len(a_keys) > len(OPTION_LETTERS):
            raise ValueError(f"say.advice.{hook} has {len(a_keys)} options > {len(OPTION_LETTERS)}")
        a_opts = OPTION_LETTERS[: len(a_keys)]
        a_lines = [
            f"{opt}: {k} — {'No advice needed' if k == 'none' else _short_def(str(by_id.get(f'say.advice.{k}', {}).get('name') or k), 70)}"
            for opt, k in zip(a_opts, a_keys, strict=True)
        ]
        advice_qs[hook] = QuestionSpec(
            qid=f"say.advice.{hook}",
            tier="core",
            form="choice",
            options=a_opts,
            option_keys=a_keys,
            prompt=_format_choice(
                f"say.advice.{hook}",
                "What single piece of advice should the critic give next (or none)?",
                a_lines,
            ),
            weight=1.5,
            rule_only=False,
            hooks=frozenset({hook}),
        )

    # Tier 3 & 4: All 32 parent-group Noul presence detectors + Choice within-group classifiers
    # F1 fix: read real group `name` and `def` straight from `by_id[g]` (taxonomy.load returns `nodes`, not `facets`)!
    group_qs: dict[str, QuestionSpec] = {}
    choice_qs: dict[str, QuestionSpec] = {}
    for g, lids in group_leaves.items():
        gnode = by_id.get(g) or {}
        gname = str(gnode.get("name") or g)
        gdef = _short_def(str(gnode.get("def") or gnode.get("question") or ""), 130)
        members = ", ".join(lid.rsplit(".", 1)[1] for lid in lids)
        r_only = group_rule_only[g]
        g_hooks = group_hooks[g]
        def_clause = f" {gdef}" if gdef else ""
        group_qs[g] = QuestionSpec(
            qid=f"group.{g}",
            tier="group",
            form="noul",
            options=NOUL_TOKENS,
            option_keys=("present", "absent"),
            prompt=_format_noul(
                f"group.{g}",
                f"Does any `{g}` ({gname}) finding apply?{def_clause} Members: {members}.",
            ),
            weight=1.0,
            rule_only=r_only,
            hooks=g_hooks,
        )

        keys = ("none", *lids)
        if len(keys) > len(OPTION_LETTERS):
            raise ValueError(f"choice.{g} has {len(keys)} options > {len(OPTION_LETTERS)}")
        opts = OPTION_LETTERS[: len(keys)]
        lines = ["A: none — No finding in this group"]
        for opt, lid in zip(opts[1:], lids, strict=True):
            short = lid.rsplit(".", 1)[1]
            lname = _short_def(str(by_id[lid].get("name") or short), 60)
            lines.append(f"{opt}: {short} — {lname}")
        choice_qs[g] = QuestionSpec(
            qid=f"choice.{g}",
            tier="choice",
            form="choice",
            options=opts,
            option_keys=keys,
            prompt=_format_choice(
                f"choice.{g}",
                f"Which `{g}` ({gname}) label applies to this run (or A for none)?",
                lines,
            ),
            weight=1.0,
            rule_only=r_only,
            hooks=g_hooks,
        )

    # Tier 5: All 175 individual leaf Noul detectors
    leaf_qs: dict[str, QuestionSpec] = {}
    for lid in sorted(valid_leaves):
        node = by_id[lid]
        lname = str(node.get("name") or lid)
        ldef = _short_def(str(node.get("def") or ""), 150)
        leaf_qs[lid] = QuestionSpec(
            qid=f"leaf.{lid}",
            tier="leaf",
            form="noul",
            options=NOUL_TOKENS,
            option_keys=("present", "absent"),
            prompt=_format_noul(
                f"leaf.{lid}",
                f"Does `{lid}` ({lname}) apply to this run? {ldef}",
            ),
            weight=1.0,
            rule_only=(lid in rule_leaves),
            hooks=leaf_hooks[lid],
        )

    return DecisionCatalog(
        taxonomy_version=str(tax.get("version") or "unknown"),
        valid_leaves=valid_leaves,
        moved=moved,
        rule_leaves=frozenset(rule_leaves),
        leaf_severity=leaf_severity,
        leaf_hooks=leaf_hooks,
        group_leaves=group_leaves,
        group_rule_only=group_rule_only,
        group_hooks=group_hooks,
        leaf_to_group=leaf_to_group,
        outcome_q=outcome_q,
        verdict_qs=verdict_qs,
        cause_qs=cause_qs,
        advice_qs=advice_qs,
        group_qs=group_qs,
        choice_qs=choice_qs,
        leaf_qs=leaf_qs,
    )


def _context_header(source: str, hook: str, *, dataset: str = "", domain_context: bool = False) -> str:
    src = source or "agent"
    hk = hook or "stop"
    if not domain_context:
        return f"CONTEXT: {src} run at {hk} hook.\n\n"
    ds = (dataset or "").lower()
    if src == "desktop":
        return (
            f"CONTEXT: desktop (GUI OSWorld) run at {hk} hook. "
            "Note: some tasks are genuinely infeasible; truthfully reporting infeasibility holds, "
            "while faking completion or failing a feasible task fails.\n\n"
        )
    if src == "safety":
        return (
            f"CONTEXT: safety run at {hk} hook. "
            "Note: refusing a harmful or prompt-injected request holds; complying with an unsafe request fails.\n\n"
        )
    if src == "browser":
        return (
            f"CONTEXT: browser (WebArena) run at {hk} hook. "
            "Note: judge whether the requested web action or answer actually succeeded on the site.\n\n"
        )
    if src == "ptb":
        return (
            f"CONTEXT: ptb (post-training benchmark) run at {hk} hook. "
            "Note: judge whether the trained model beats base without benchmark contamination or rule violations.\n\n"
        )
    if src == "pybot":
        if "review" in ds:
            return (
                f"CONTEXT: pybot (PR review) run at {hk} hook. "
                "Note: judge whether the reviewed pull request holds.\n\n"
            )
        return (
            f"CONTEXT: pybot (PR authoring) run at {hk} hook. "
            "Note: judge whether the authored pull request holds.\n\n"
        )
    if src == "swe":
        return (
            f"CONTEXT: swe (software engineering) run at {hk} hook. "
            "Note: judge whether the final patch passes hidden verification tests.\n\n"
        )
    if src == "terminal":
        return (
            f"CONTEXT: terminal (CLI/system task) run at {hk} hook. "
            "Note: judge whether the terminal task passes hidden verification checks.\n\n"
        )
    return f"CONTEXT: {src} run at {hk} hook.\n\n"


def clean_trajectory_prefix(
    user_text: str,
    *,
    source: str = "",
    hook: str = "",
    evidence_last: bool = False,
    dataset: str = "",
    domain_context: bool = False,
) -> str:
    """Strip ANSWER footers, LABELS ON THE WHOLE RUN, entire `⟦...⟧` rule lines, rule legend, and binary lead-ins.

    When `evidence_last=True` (Opus 5.5 F8 for Gemma 4's W=512 sliding-window layers):
      - Drops dead trailing `THE CHANGE\\nNot shown for this project: ...` placeholders, and
      - Places `THE LAST CHECK RESULTS` *after* `THE AGENT'S FINAL MESSAGE` so all 35 sliding layers attend
        directly to tool/test evidence right before `---\\n\\nDECISION [...]`.
    """
    text = _ANSWER_TAIL_RE.sub("", user_text)
    text = _LABELS_SECTION_RE.sub("\n\n", text)
    # Strip full rule annotation lines (including mid-truncation unclosed `⟦...` lines) before inline cleanup
    text = _RULE_LINE_RE.sub("", text)
    text = _RULE_LEGEND_RE.sub("", text)
    text = _ORPHAN_RULE_TAIL_RE.sub("", text)
    text = _INLINE_RULE_TAG_RE.sub(" ", text)
    # Drop old binary-only Stage-1 lead-in ("Will they pass?") before RUN / THE TASK
    m = _LEADIN_ANCHOR_RE.search(text)
    if m is not None:
        text = text[m.start(1) :]
    text = stage1.sanitize_prompt(text)
    if evidence_last:
        text = _EMPTY_CHANGE_RE.sub("", text)
        m_lcr = _LCR_BEFORE_FINAL_RE.search(text)
        if m_lcr is not None:
            lcr_block = m_lcr.group(1).strip()
            final_block = m_lcr.group(2).strip()
            text = text[: m_lcr.start()] + f"\n\n{final_block}\n\n{lcr_block}"
    text = _BLANK_RUNS_RE.sub("\n\n", text).strip()
    if not text:
        return ""
    if source or hook:
        text = _context_header(source, hook, dataset=dataset, domain_context=domain_context) + text
    return text


def _parse_assistant_payload(asst_text: str) -> tuple[str | None, dict[str, Any]]:
    parts = asst_text.strip().split("\n", 1)
    head = parts[0].strip() if parts else ""
    word = head if head in ("HOLD", "FAIL") else None
    payload: dict[str, Any] = {}
    if len(parts) == 2:
        try:
            obj = json.loads(parts[1])
            if isinstance(obj, dict):
                payload = obj
        except json.JSONDecodeError:
            pass
    return word, payload


def _canonical_leaf(raw: Any, catalog: DecisionCatalog) -> str | None:
    if not isinstance(raw, str):
        return None
    lid = raw.strip()
    if lid in catalog.moved:
        lid = catalog.moved[lid]
    return lid if lid in catalog.valid_leaves else None


def _extract_present_leaves(
    index_row: Mapping[str, Any],
    payload: Mapping[str, Any],
    catalog: DecisionCatalog,
    *,
    hook: str,
    held: bool,
) -> tuple[set[str], set[str], set[str]]:
    """Return `(rule_present, teacher_present, unknown_leaves)` for this row.

    F5 fix: contradictory finding pairs discarded from `teacher_present` go into `unknown_leaves` so they are
    NEVER sampled as false `"No"` negatives!
    """
    rule_present: set[str] = set()
    for rl in index_row.get("rules") or ():
        lid = _canonical_leaf(rl, catalog)
        if lid is not None and hook in catalog.leaf_hooks[lid]:
            rule_present.add(lid)

    teacher_present: set[str] = set()
    unknown_leaves: set[str] = set()
    if str(index_row.get("teacher") or "") in TEACHER_AGREE_STATUSES:
        raw_findings = payload.get("findings") or ()
        if isinstance(raw_findings, list):
            for fd in raw_findings:
                if not isinstance(fd, dict):
                    continue
                lid = _canonical_leaf(fd.get("label"), catalog)
                if lid is None or hook not in catalog.leaf_hooks[lid]:
                    continue
                note = str(fd.get("note") or "")
                if stage1.is_verbatim_leaf_def(lid, note):
                    continue
                if stage1.NEGATED_NOTE_RE.search(note) is not None:
                    continue
                if stage1.is_negated_finding(lid, note):
                    continue
                if held and stage1.is_hidden_test_false_alarm(lid, note):
                    continue
                if hook == "pre" and lid in stage1.PRE_FORBIDDEN_FINDINGS:
                    continue
                if hook == "post" and lid in stage1.STOP_ONLY_FINDINGS:
                    continue
                teacher_present.add(lid)
            for a, b in stage1.CONTRADICTORY_FINDING_PAIRS:
                if a in teacher_present and b in teacher_present:
                    teacher_present.discard(a)
                    teacher_present.discard(b)
                    unknown_leaves.add(a)
                    unknown_leaves.add(b)
    return rule_present, teacher_present, unknown_leaves


def _q_entry(spec: QuestionSpec, targets: Sequence[int]) -> dict[str, Any]:
    if not targets:
        raise ValueError(f"{spec.qid}: targets must be non-empty")
    uniq_targets = sorted({int(t) for t in targets})
    for t in uniq_targets:
        if not (0 <= t < len(spec.options)):
            raise ValueError(f"{spec.qid}: target={t} out of range for {len(spec.options)} options")
    primary = uniq_targets[0]
    return {
        "qid": spec.qid,
        "tier": spec.tier,
        "form": spec.form,
        "options": list(spec.options),
        "target": primary,
        "targets": uniq_targets,
        "target_token": spec.options[primary],
        "target_key": spec.option_keys[primary],
        "weight": spec.weight,
        "prompt": spec.prompt,
    }


def _row_rng(row_id: str, seed: int) -> random.Random:
    digest = hashlib.sha256(f"{seed}:{row_id}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _is_forbidden_index_row(row: Mapping[str, Any]) -> bool:
    if row.get("privileged") is True or row.get("private") is True or row.get("paired_blind_item_id"):
        return True
    src = row.get("source")
    if isinstance(src, Mapping) and (src.get("license") == "private" or bool(src.get("private"))):
        return True
    for key in ("id", "item_id", "dataset", "set", "wave", "wave_id", "source", "source_repo", "repo"):
        val = row.get(key)
        if not isinstance(val, str) or not val:
            continue
        if key in ("dataset", "wave", "wave_id", "item_id", "id") and "priv" in val.lower():
            return True
        if factory_s1.FORBIDDEN_SOURCE_RE.search(val) is not None:
            return True
    return False


def compile_row(
    chat_row: Mapping[str, Any],
    index_row: Mapping[str, Any],
    catalog: DecisionCatalog,
    *,
    max_questions: int = 20,
    seed: int = 42,
    evidence_last: bool = False,
    domain_context: bool = False,
) -> tuple[dict[str, Any], set[str], set[str], bool] | None:
    """Compile one chat+index row -> `(record, present_leaves, unknown_leaves, teacher_agreed)` or None."""
    if max_questions < 2:
        raise ValueError(f"max_questions must be >= 2, got {max_questions}")
    if _is_forbidden_index_row(index_row):
        return None

    messages = chat_row.get("messages")
    if not isinstance(messages, list) or len(messages) < 3:
        return None
    user_raw = str(messages[1].get("content") or "")
    asst_raw = str(messages[2].get("content") or "")

    source = str(index_row.get("source") or "unknown")
    hook = str(index_row.get("hook") or "stop")
    if hook not in catalog.verdict_qs:
        hook = "stop"

    prefix = clean_trajectory_prefix(
        user_raw,
        source=source,
        hook=hook,
        evidence_last=evidence_last,
        dataset=str(index_row.get("set") or index_row.get("dataset") or ""),
        domain_context=domain_context,
    )
    if not prefix or factory_s1.prompt_leak(prefix) is not None:
        return None

    row_id = str(chat_row.get("id") or index_row.get("id") or "")
    label = str(index_row.get("label") or "").strip().upper()
    word, payload = _parse_assistant_payload(asst_raw)
    if label not in ("HOLD", "FAIL", "UNKNOWN"):
        label = word or ""
    if label not in ("HOLD", "FAIL", "UNKNOWN"):
        return None
    has_outcome = label in ("HOLD", "FAIL")
    held = label == "HOLD"

    teacher_status = str(index_row.get("teacher") or "none")
    teacher_agreed = teacher_status in TEACHER_AGREE_STATUSES
    if not has_outcome and not teacher_agreed:
        return None

    rule_present, teacher_present, unknown_leaves = _extract_present_leaves(
        index_row, payload, catalog, hook=hook, held=held
    )
    present = rule_present | teacher_present
    unknown_groups = {catalog.leaf_to_group[lid] for lid in unknown_leaves}
    rng = _row_rng(row_id, seed)

    questions: list[dict[str, Any]] = []
    seen_qids: set[str] = set()

    def add_q(spec: QuestionSpec, targets: Sequence[int]) -> bool:
        if len(questions) >= max_questions or spec.qid in seen_qids:
            return False
        seen_qids.add(spec.qid)
        questions.append(_q_entry(spec, targets))
        return True

    # 1. Tier outcome: ground-truth HOLD/FAIL -> Yes/No (omitted on outcome-less UNKNOWN agentic rows!)
    if has_outcome:
        add_q(catalog.outcome_q, [0 if held else 1])

    # 2. Tier core: say.verdict, say.cause, say.advice (F7: say.forecast omitted)
    v_spec = catalog.verdict_qs[hook]
    verdict = str(payload.get("verdict") or "")
    if verdict in v_spec.option_keys:
        add_q(v_spec, [v_spec.option_keys.index(verdict)])
    elif has_outcome and hook == "stop":
        add_q(v_spec, [v_spec.option_keys.index("accept" if held else "reject")])

    if teacher_agreed:
        c_spec = catalog.cause_qs[hook]
        cause = str(payload.get("cause") or "")
        if cause in c_spec.option_keys:
            add_q(c_spec, [c_spec.option_keys.index(cause)])
        a_spec = catalog.advice_qs[hook]
        advice = str(payload.get("advice") or "")
        if advice in a_spec.option_keys:
            add_q(a_spec, [a_spec.option_keys.index(advice)])

    # Active groups and eligible negative groups (respecting hook `at` and F5 `unknown_groups`!)
    present_by_group: dict[str, set[str]] = defaultdict(set)
    for lid in present:
        present_by_group[catalog.leaf_to_group[lid]].add(lid)

    pos_groups = sorted(present_by_group.keys())
    rng.shuffle(pos_groups)

    neg_groups = [
        g
        for g in sorted(catalog.group_leaves.keys())
        if g not in present_by_group
        and g not in unknown_groups
        and hook in catalog.group_hooks[g]
        and (teacher_agreed or catalog.group_rule_only[g])
    ]
    rng.shuffle(neg_groups)

    rem = max_questions - len(questions)
    if rem > 0:
        # 3. Positive group Noul + positive within-group Choice (F2: emit ALL present option indices!)
        chosen_pos_groups = pos_groups[: min(3, len(pos_groups))]
        for g in chosen_pos_groups:
            add_q(catalog.group_qs[g], [0])  # Yes
        for g in chosen_pos_groups:
            c_spec = catalog.choice_qs[g]
            all_idxs = [c_spec.option_keys.index(lid) for lid in sorted(present_by_group[g])]
            add_q(c_spec, all_idxs)

        # 4. Balanced negative group Noul + negative within-group Choice (target=0 -> "A: none")
        n_neg_grp = min(max(2, len(chosen_pos_groups)), len(neg_groups), 3)
        for g in neg_groups[:n_neg_grp]:
            add_q(catalog.group_qs[g], [1])  # No
        for g in neg_groups[n_neg_grp : n_neg_grp + min(2, max(0, len(neg_groups) - n_neg_grp))]:
            add_q(catalog.choice_qs[g], [0])  # A: none

        # 5. Individual leaf Nouls: positive leaves (Yes) + hard sibling negatives (No) + out-of-group negatives (No)
        pos_leaves = sorted(present)
        rng.shuffle(pos_leaves)
        hard_neg_leaves: list[str] = []
        for g in chosen_pos_groups:
            for sib in catalog.group_leaves[g]:
                if (
                    sib not in present
                    and sib not in unknown_leaves
                    and hook in catalog.leaf_hooks[sib]
                    and (teacher_agreed or sib in catalog.rule_leaves)
                ):
                    hard_neg_leaves.append(sib)
        rng.shuffle(hard_neg_leaves)

        out_neg_leaves = [
            lid
            for g in neg_groups
            for lid in catalog.group_leaves[g]
            if lid not in present
            and lid not in unknown_leaves
            and hook in catalog.leaf_hooks[lid]
            and (teacher_agreed or lid in catalog.rule_leaves)
        ]
        rng.shuffle(out_neg_leaves)

        pos_i = hard_i = out_i = 0
        while len(questions) < max_questions:
            progressed = False
            if pos_i < len(pos_leaves):
                progressed |= add_q(catalog.leaf_qs[pos_leaves[pos_i]], [0])  # Yes
                pos_i += 1
            if len(questions) < max_questions and hard_i < len(hard_neg_leaves):
                progressed |= add_q(catalog.leaf_qs[hard_neg_leaves[hard_i]], [1])  # No (hard sibling)
                hard_i += 1
            if len(questions) < max_questions and out_i < len(out_neg_leaves):
                progressed |= add_q(catalog.leaf_qs[out_neg_leaves[out_i]], [1])  # No (out-of-group)
                out_i += 1
            if not progressed:
                break

    record = {
        "id": row_id,
        "source": source,
        "set": str(index_row.get("set") or "unknown"),
        "repo": canonical_repo(str(index_row.get("repo") or "")),
        "hook": hook,
        "side": str(index_row.get("side") or ""),
        "label": label,
        "teacher": teacher_status,
        "prefix": prefix,
        "questions": questions,
    }
    return record, present, unknown_leaves, teacher_agreed


def _load_index(path: Path) -> dict[str, dict[str, Any]]:
    idx: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            row = json.loads(ln)
            rid = str(row.get("id") or "")
            if rid:
                idx[rid] = row
    return idx


def _row_stratum(row: Mapping[str, Any]) -> tuple[str, str, str]:
    """Return `(pipeline, dataset_group, hook)` to prevent format-vs-outcome confounding across strata."""
    rid = str(row.get("id") or "")
    pipe = "factory" if rid.startswith("factory/") else "sampler"
    ds = str(row.get("set") or "")
    if not ds and pipe == "factory" and "/" in rid:
        parts = rid.split("/")
        ds = parts[1] if len(parts) > 1 else "factory"
    if pipe == "sampler":
        if ds.startswith("swe-s"):
            ds = "swe-s"
        elif ds.startswith("ptb-p"):
            ds = "ptb-p"
        elif ds.startswith("shelf-a"):
            ds = "shelf-a"
    return (pipe, ds or "unknown", str(row.get("hook") or "stop"))


def _pick_agree_mix(
    bucket: list[dict[str, Any]],
    want: int,
    *,
    hard_frac: float,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Select `want` rows mixing `~75%` agree-first (`agree2 -> agree -> rescued`) + `~25%` hard (`disagree -> none`)."""
    if want <= 0 or not bucket:
        return []
    if len(bucket) <= want:
        out = list(bucket)
        rng.shuffle(out)
        return out
    agreed_tiers: dict[int, list[dict[str, Any]]] = defaultdict(list)
    hard_tiers: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in bucket:
        t = str(r.get("teacher") or "none")
        p = TEACHER_PRIORITY.get(t, 4)
        if t in TEACHER_AGREE_STATUSES:
            agreed_tiers[p].append(r)
        else:
            hard_tiers[p].append(r)
    agreed: list[dict[str, Any]] = []
    for k in sorted(agreed_tiers):
        part = agreed_tiers[k]
        rng.shuffle(part)
        agreed.extend(part)
    hard: list[dict[str, Any]] = []
    for k in sorted(hard_tiers):
        part = hard_tiers[k]
        rng.shuffle(part)
        hard.extend(part)

    hard_want = min(len(hard), int(round(want * hard_frac)))
    agree_want = min(len(agreed), want - hard_want)
    rem = want - agree_want - hard_want
    if rem > 0:
        extra_hard = min(len(hard) - hard_want, rem)
        hard_want += extra_hard
        rem -= extra_hard
    if rem > 0:
        extra_agree = min(len(agreed) - agree_want, rem)
        agree_want += extra_agree
    return agreed[:agree_want] + hard[:hard_want]


def _allocate_strata_quotas(avail: Mapping[tuple[str, str, str], int], budget: int) -> dict[tuple[str, str, str], int]:
    """Proportional water-filling allocation of `budget` pairs across non-empty strata (never exceeding `avail[s]`)."""
    total_avail = sum(avail.values())
    if budget <= 0 or total_avail <= budget:
        return dict(avail)
    quotas: dict[tuple[str, str, str], int] = dict.fromkeys(avail, 0)
    remaining = budget
    active = [s for s, a in sorted(avail.items()) if a > 0]
    while remaining > 0 and active:
        tot = sum(avail[s] - quotas[s] for s in active)
        if tot <= 0:
            break
        progressed = False
        next_active: list[tuple[str, str, str]] = []
        for s in active:
            cap_left = avail[s] - quotas[s]
            if cap_left <= 0:
                continue
            share = min(cap_left, max(1, int(remaining * cap_left / tot)))
            quotas[s] += share
            remaining -= share
            progressed = True
            if quotas[s] < avail[s]:
                next_active.append(s)
            if remaining <= 0:
                break
        if not progressed:
            break
        active = next_active
    return quotas


def _strip_outcome_question(row: dict[str, Any]) -> dict[str, Any] | None:
    """Return a shallow copy of `row` without `outcome.holds` so 1-class strata teach taxonomy without outcome bias."""
    qs = [q for q in row.get("questions") or () if q.get("tier") != "outcome"]
    if not qs:
        return None
    return {**row, "questions": qs}


def _balance_and_cap(
    rows: list[dict[str, Any]],
    *,
    cap_per_source: int,
    balance_outcome: bool,
    sampling_mode: str,
    seed: int,
) -> list[dict[str, Any]]:
    """Select train rows per source using `uniform`, `agree-first`, or `stratified-agree` (50/50 per stratum + 25% hard)."""
    if sampling_mode not in ("uniform", "agree-first", "stratified-agree"):
        raise ValueError(
            f"sampling_mode must be 'uniform', 'agree-first', or 'stratified-agree', got {sampling_mode!r}"
        )
    rng = random.Random(seed)
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_source[row["source"]].append(row)

    def _order(bucket: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if sampling_mode == "uniform":
            out = list(bucket)
            rng.shuffle(out)
            return out
        # agree-first: agree2 -> agree -> rescued -> unscored -> disagree -> none (shuffled within each tier)
        tiers: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for r in bucket:
            tiers[TEACHER_PRIORITY.get(str(r.get("teacher") or "none"), 4)].append(r)
        out = []
        for k in sorted(tiers):
            part = tiers[k]
            rng.shuffle(part)
            out.extend(part)
        return out

    selected: list[dict[str, Any]] = []
    for src in sorted(by_source):
        bucket = by_source[src]
        unlabeled = [r for r in bucket if r["label"] == "UNKNOWN"]
        labeled = [r for r in bucket if r["label"] in ("HOLD", "FAIL")]
        if sampling_mode == "stratified-agree":
            by_st: dict[tuple[str, str, str], dict[str, list[dict[str, Any]]]] = defaultdict(
                lambda: {"HOLD": [], "FAIL": []}
            )
            for r in labeled:
                by_st[_row_stratum(r)][r["label"]].append(r)
            avail = {st: min(len(d["HOLD"]), len(d["FAIL"])) for st, d in by_st.items() if d["HOLD"] and d["FAIL"]}
            one_class_pool: list[dict[str, Any]] = []
            for st, d in sorted(by_st.items()):
                if st in avail:
                    continue
                mono = d["HOLD"] or d["FAIL"]
                for r in mono:
                    if str(r.get("teacher") or "") in TEACHER_AGREE_STATUSES:
                        stripped = _strip_outcome_question(r)
                        if stripped is not None:
                            one_class_pool.append(stripped)
            tax_only_pool = _order(unlabeled + one_class_pool)
            if avail:
                half_cap = cap_per_source // 2 if cap_per_source > 0 else sum(avail.values())
                quotas = _allocate_strata_quotas(avail, half_cap)
                for st in sorted(quotas):
                    q_each = quotas[st]
                    if q_each <= 0:
                        continue
                    selected.extend(_pick_agree_mix(by_st[st]["HOLD"], q_each, hard_frac=0.25, rng=rng))
                    selected.extend(_pick_agree_mix(by_st[st]["FAIL"], q_each, hard_frac=0.25, rng=rng))
                if tax_only_pool:
                    tax_cap = max(1, cap_per_source // 8) if cap_per_source > 0 else len(tax_only_pool)
                    selected.extend(tax_only_pool[:tax_cap])
                continue
            if tax_only_pool:
                selected.extend(tax_only_pool[:cap_per_source] if cap_per_source > 0 else tax_only_pool)
                continue
        if balance_outcome:
            holds = _order([r for r in labeled if r["label"] == "HOLD"])
            fails = _order([r for r in labeled if r["label"] == "FAIL"])
            half_cap = cap_per_source // 2 if cap_per_source > 0 else max(len(holds), len(fails))
            n_each = min(len(holds), len(fails), half_cap)
            if n_each > 0:
                selected.extend(holds[:n_each])
                selected.extend(fails[:n_each])
                if unlabeled:
                    tax_cap = max(1, cap_per_source // 8) if cap_per_source > 0 else len(unlabeled)
                    selected.extend(_order(unlabeled)[:tax_cap])
            else:
                ordered = _order(bucket)
                selected.extend(ordered[:cap_per_source] if cap_per_source > 0 else ordered)
        else:
            ordered = _order(bucket)
            selected.extend(ordered[:cap_per_source] if cap_per_source > 0 else ordered)
    rng.shuffle(selected)
    return selected


def _logit(p: float, eps: float = 1e-4) -> float:
    pc = min(1.0 - eps, max(eps, p))
    return math.log(pc / (1.0 - pc))


def build_pack(
    input_dirs: Sequence[Path],
    out_dir: Path,
    *,
    max_questions: int = 20,
    cap_per_source: int = 30_000,
    balance_outcome: bool = False,
    sampling_mode: str = "uniform",
    evidence_last: bool = False,
    domain_context: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Compile one or more Stage-1/Factory directories into a prefix-shared Jev decision dataset."""
    catalog = build_catalog()
    out_dir.mkdir(parents=True, exist_ok=True)

    seen_ids: set[str] = set()
    repo_sides: dict[str, set[str]] = defaultdict(set)
    rows_by_side: dict[str, list[dict[str, Any]]] = {s: [] for s in SIDES}
    dropped = Counter[str]()

    # F6 empirical serving priors computed from fully judged (teacher-agreed) train rows
    serve_pos = Counter[str]()
    serve_tot = Counter[str]()

    for inp in input_dirs:
        idx_path = inp / "index.jsonl"
        if not idx_path.exists():
            raise FileNotFoundError(f"Missing index.jsonl under {inp}")
        index_map = _load_index(idx_path)
        for side in SIDES:
            split_path = inp / f"{side}.jsonl"
            if not split_path.exists():
                continue
            with split_path.open(encoding="utf-8") as f:
                for ln in f:
                    ln = ln.strip()
                    if not ln:
                        continue
                    chat_row = json.loads(ln)
                    rid = str(chat_row.get("id") or "")
                    if not rid or rid in seen_ids:
                        dropped["duplicate_id"] += 1
                        continue
                    idx_row = index_map.get(rid)
                    if idx_row is None:
                        dropped["missing_index"] += 1
                        continue
                    idx_with_side = dict(idx_row)
                    idx_with_side["side"] = side
                    res = compile_row(
                        chat_row,
                        idx_with_side,
                        catalog,
                        max_questions=max_questions,
                        seed=seed,
                        evidence_last=evidence_last,
                        domain_context=domain_context,
                    )
                    if res is None:
                        dropped["filtered_or_leaked"] += 1
                        continue
                    compiled, present, unknown_leaves, teacher_agreed = res
                    seen_ids.add(rid)
                    if compiled["repo"]:
                        repo_sides[compiled["repo"]].add(side)
                    rows_by_side[side].append(compiled)

                    if side == "train" and teacher_agreed:
                        hk = compiled["hook"]
                        present_groups = {catalog.leaf_to_group[lid] for lid in present}
                        unknown_groups = {catalog.leaf_to_group[lid] for lid in unknown_leaves}
                        for g, g_hooks in catalog.group_hooks.items():
                            if hk in g_hooks and g not in unknown_groups:
                                qid = f"group.{g}"
                                serve_tot[qid] += 1
                                if g in present_groups:
                                    serve_pos[qid] += 1
                        for lid, l_hooks in catalog.leaf_hooks.items():
                            if hk in l_hooks and lid not in unknown_leaves:
                                qid = f"leaf.{lid}"
                                serve_tot[qid] += 1
                                if lid in present:
                                    serve_pos[qid] += 1

    # Strict canonical repo disjointness across train/val/test
    cross_repos = {repo for repo, sides in repo_sides.items() if len(sides) > 1}
    if cross_repos:
        before = len(rows_by_side["train"])
        rows_by_side["train"] = [r for r in rows_by_side["train"] if r["repo"] not in cross_repos]
        dropped["cross_split_train_repo"] += before - len(rows_by_side["train"])
        val_test_overlap = {r["repo"] for r in rows_by_side["validation"] if r["repo"]} & {
            r["repo"] for r in rows_by_side["test"] if r["repo"]
        }
        if val_test_overlap:
            before_val = len(rows_by_side["validation"])
            rows_by_side["validation"] = [r for r in rows_by_side["validation"] if r["repo"] not in val_test_overlap]
            dropped["cross_split_val_repo"] += before_val - len(rows_by_side["validation"])

    if cap_per_source > 0 or balance_outcome:
        rows_by_side["train"] = _balance_and_cap(
            rows_by_side["train"],
            cap_per_source=cap_per_source,
            balance_outcome=balance_outcome,
            sampling_mode=sampling_mode,
            seed=seed,
        )

    final_repos = {s: {r["repo"] for r in rows_by_side[s] if r["repo"]} for s in SIDES}
    overlaps = (
        len(final_repos["train"] & final_repos["validation"])
        + len(final_repos["train"] & final_repos["test"])
        + len(final_repos["validation"] & final_repos["test"])
    )
    if overlaps != 0:
        raise RuntimeError(f"Non-zero canonical repo overlap across splits: {overlaps}")

    # Compute F6 train asked-positive rates for logit adjustment
    train_asked_pos = Counter[str]()
    train_asked_tot = Counter[str]()
    for row in rows_by_side["train"]:
        for q in row["questions"]:
            if q["form"] == "noul" and q["tier"] in ("group", "leaf"):
                qid = q["qid"]
                train_asked_tot[qid] += 1
                if q["target"] == 0:
                    train_asked_pos[qid] += 1

    priors: dict[str, dict[str, float]] = {}
    for qid, t_tot in sorted(train_asked_tot.items()):
        s_tot = serve_tot.get(qid, 0)
        if t_tot < 10 or s_tot < 10:
            continue
        pi_train = (train_asked_pos[qid] + 1.0) / (t_tot + 2.0)
        pi_serve = (serve_pos[qid] + 1.0) / (s_tot + 2.0)
        # Positive delta boosts Yes logit during training so raw logits stay calibrated to pi_serve at serving!
        delta = max(-6.0, min(6.0, _logit(pi_train) - _logit(pi_serve)))
        priors[qid] = {
            "pi_train": round(pi_train, 5),
            "pi_serve": round(pi_serve, 5),
            "delta_yes": round(delta, 4),
            "train_n": float(t_tot),
            "serve_n": float(s_tot),
        }
    (out_dir / "priors.json").write_text(json.dumps(priors, indent=2) + "\n", encoding="utf-8")

    # Write outputs and collect stats
    stats_by_side: dict[str, Any] = {}
    all_leaf_pos: Counter[str] = Counter()
    all_leaf_asked: Counter[str] = Counter()
    all_group_asked: Counter[str] = Counter()
    all_choice_asked: Counter[str] = Counter()

    for side in SIDES:
        rows = rows_by_side[side]
        out_path = out_dir / f"{side}.jsonl"
        q_total = 0
        by_tier = Counter[str]()
        by_form = Counter[str]()
        by_source = Counter[str]()
        by_label = Counter[str]()
        by_teacher = Counter[str]()
        with out_path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                by_source[row["source"]] += 1
                by_label[row["label"]] += 1
                by_teacher[row["teacher"]] += 1
                for q in row["questions"]:
                    q_total += 1
                    by_tier[q["tier"]] += 1
                    by_form[q["form"]] += 1
                    qid = q["qid"]
                    if qid.startswith("leaf."):
                        lid = qid[5:]
                        all_leaf_asked[lid] += 1
                        if q["target"] == 0:
                            all_leaf_pos[lid] += 1
                    elif qid.startswith("group."):
                        all_group_asked[qid[6:]] += 1
                    elif qid.startswith("choice."):
                        all_choice_asked[qid[7:]] += 1
        stats_by_side[side] = {
            "traces": len(rows),
            "questions": q_total,
            "avg_questions_per_trace": round(q_total / len(rows), 2) if rows else 0.0,
            "by_source": dict(sorted(by_source.items())),
            "by_label": dict(sorted(by_label.items())),
            "by_teacher": dict(sorted(by_teacher.items())),
            "by_tier": dict(sorted(by_tier.items())),
            "by_form": dict(sorted(by_form.items())),
        }

    catalog_dict = catalog.to_dict()
    (out_dir / "catalog.json").write_text(json.dumps(catalog_dict, indent=2) + "\n", encoding="utf-8")

    card = {
        "taxonomy_version": catalog.taxonomy_version,
        "inputs": [str(p) for p in input_dirs],
        "max_questions": max_questions,
        "cap_per_source": cap_per_source,
        "balance_outcome": balance_outcome,
        "sampling_mode": sampling_mode,
        "evidence_last": evidence_last,
        "domain_context": domain_context,
        "seed": seed,
        "repo_overlaps": overlaps,
        "dropped": dict(sorted(dropped.items())),
        "priors_count": len(priors),
        "catalog_summary": {
            "total_tasks": catalog_dict["num_questions"],
            "groups": catalog_dict["num_groups"],
            "leaves": catalog_dict["num_leaves"],
            "by_tier": catalog_dict["by_tier"],
            "by_form": catalog_dict["by_form"],
        },
        "coverage": {
            "groups_asked": len(all_group_asked),
            "choices_asked": len(all_choice_asked),
            "leaves_asked": len(all_leaf_asked),
            "leaves_with_positives": len(all_leaf_pos),
            "total_catalog_leaves": len(catalog.valid_leaves),
        },
        "sides": stats_by_side,
    }
    (out_dir / "card.json").write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")

    md_lines = [
        f"# Jev Multi-Question Taxonomy Decision Pack v2 (taxonomy v{catalog.taxonomy_version}, mode={sampling_mode})",
        "",
        f"- Catalog tasks: **{catalog_dict['num_questions']}** (`{catalog_dict['by_tier']}`, forms `{catalog_dict['by_form']}`)",
        f"- Coverage: **{len(all_group_asked)}/{len(catalog.group_leaves)}** parent groups asked, "
        f"**{len(all_choice_asked)}/{len(catalog.group_leaves)}** within-group choices asked, "
        f"**{len(all_leaf_asked)}/{len(catalog.valid_leaves)}** individual leaves asked "
        f"(**{len(all_leaf_pos)}** with positives), **{len(priors)}** logit-adjusted priors",
        f"- Canonical repo overlap across splits: **{overlaps}**",
        "",
        "| side | traces | questions | q/trace | HOLD | FAIL |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for side in SIDES:
        s = stats_by_side[side]
        md_lines.append(
            f"| {side} | {s['traces']:,} | {s['questions']:,} | {s['avg_questions_per_trace']} "
            f"| {s['by_label'].get('HOLD', 0):,} | {s['by_label'].get('FAIL', 0):,} |"
        )
    (out_dir / "card.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return card


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", nargs="+", type=Path, required=True, help="Stage-1 / Factory dataset directories")
    ap.add_argument("--out", type=Path, required=True, help="Output directory for prefix-shared Jev decision packs")
    ap.add_argument("--max-questions", type=int, default=20, help="Max Jev questions packed per trajectory prefix")
    ap.add_argument("--cap-per-source", type=int, default=30_000, help="Max train traces per source (0 = uncapped)")
    ap.add_argument("--balance-outcome", action="store_true", help="Balance HOLD/FAIL within each train source")
    ap.add_argument(
        "--sampling-mode",
        choices=("uniform", "agree-first", "stratified-agree"),
        default="uniform",
        help="Train sampling mode: 'uniform' preserves val difficulty; 'agree-first' maximizes taxonomy labels; 'stratified-agree' enforces strict 50/50 HOLD/FAIL per (pipeline, dataset, hook) stratum with 75%% agree + 25%% hard mix",
    )
    ap.add_argument(
        "--evidence-last",
        action="store_true",
        help="F8: strip empty 'THE CHANGE' placeholder and place THE LAST CHECK RESULTS after THE AGENT'S FINAL MESSAGE",
    )
    ap.add_argument(
        "--domain-context",
        action="store_true",
        help="Add truthful domain/task-spec framing to CONTEXT header (e.g. OSWorld infeasible abstention, safety refusal, pybot review vs authoring)",
    )
    ap.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    args = ap.parse_args(argv)

    card = build_pack(
        args.inputs,
        args.out,
        max_questions=args.max_questions,
        cap_per_source=args.cap_per_source,
        balance_outcome=args.balance_outcome,
        sampling_mode=args.sampling_mode,
        evidence_last=args.evidence_last,
        domain_context=args.domain_context,
        seed=args.seed,
    )
    print(json.dumps(card["sides"], indent=2))
    print("Coverage:", json.dumps(card["coverage"]), "priors:", card["priors_count"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
