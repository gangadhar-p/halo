"""Fresh test items for the critic: stops of public runs whose outcome is known and that no training row came from.

    python scripts/critic/fresh.py --out /tmp/fresh.jsonl [--seed 1] [--take 200] [--cache /tmp/open-swe] [--local DIR]
    python scripts/critic/fresh.py --out /tmp/fresh.jsonl --shard some.parquet --sides train,validation,test   (a test)

Where they come from. nvidia/Open-SWE-Traces (CC BY 4.0, not gated) at the revision pinned below, read without a
token. Each run has the verdict of the hidden tests (`resolved`). The training rows were made from the first shards
of each part of the set (the sampler builds them in that order) and from the two small shards that held the first
463 public runs. The pool here is the LAST shard of each of the other six parts, pinned by size and SHA-256: the
sampler reaches them last, and no batch of it has been built from one (Dec 5, 2026). On top of that, a run is drawn
only when its repository is on the test side of the training split (sha256 of the repo's name, the same rule as the
sampler's export.repo_side): no repository of a fresh item has a training row, in any shard.

How a draw is made. --seed orders the pool; shards are read in that order until --take items are in hand; the items
are ranked by sha256(seed:run) and the first --take kept. The same seed and take give the same bytes.

Each item is the stop of the run (the agent says it is done), asked with the same prompt code the training used:
`short` (default, prompt.py t1 less the catalogue of leaves, as sft.py --prompt short), `full` (prompt.py t1 with
the catalogue), or `header` (judge.py header mode with the HOLD/FAIL first-word system prompt, as stage1.py). A line
of the output:

    {"id", "set", "repo", "run", "hook": "stop", "at", "rules", "messages": [system, user], "outcome": "HOLD" | "FAIL", "held"}

`set` is the part of the set the run came from (harness/model/tasks[/thinking]). Beside the file, <out>.card.json
says what was read: the revision, each shard and its SHA-256, the seed, the take, and the counts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.request
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))  # run with -I, the folder of this file is not on the path

import convert  # noqa: E402
import judge  # noqa: E402
import prompt  # noqa: E402
import rules  # noqa: E402
import taxonomy  # noqa: E402

REPO = "nvidia/Open-SWE-Traces"
REVISION = "4fa4c2ae9afc6b397bc50391d43450c79993c138"  # the revision the training rows were read at
HUB = "https://huggingface.co"
# The last shard of each part of the set that held no training row, as the hub listed them at REVISION.
POOL = (
    {
        "rel": "claudecode/qwen38_27b/swe-rebench-v2/train-00007-of-00008.parquet",
        "size": 176104759,
        "sha256": "06ee493fec4ff7c35e0215a06e7e758d85949ab9df83716f2c76ed3e7697f238",
    },
    {
        "rel": "claudecode/qwen38_flash_next/scale-swe/thinking-low/train-00005-of-00006.parquet",
        "size": 111487833,
        "sha256": "fd39d4a025c6ebac3bf527e90f31bb54f8ba824224f7755374ead5be01f80d14",
    },
    {
        "rel": "claudecode/qwen38_flash_next/scale-swe/thinking-medium/train-00005-of-00006.parquet",
        "size": 53655806,
        "sha256": "a90e2dbd1ccaba91402a5a23a52ac815aa25d9e95edf384a2084fc767e5f611a",
    },
    {
        "rel": "claudecode/qwen38_flash_next/swe-rebench-v2/train-00007-of-00008.parquet",
        "size": 263329522,
        "sha256": "723f855139af5bab09f0f9a17b6804574c60f0194e4ac0ab8ebeb06c7d4c25b2",
    },
    {
        "rel": "claudecode/qwen38_flash_next/swe-rebench-v2/thinking-low/train-00007-of-00008.parquet",
        "size": 107108722,
        "sha256": "ffaca87054af9cdea8b3988836529ea1d275075ed47f498dbcfe6d8b4fdb446a",
    },
    {
        "rel": "claudecode/qwen38_flash_next/swe-rebench-v2/thinking-medium/train-00006-of-00007.parquet",
        "size": 131450145,
        "sha256": "194e9216f681a80ccf31368e0e1cf1894271a176a615199e5cbae4db0a36e5c2",
    },
)
# The shards whose runs are training rows: the first 463 public runs. A shard named here is never drawn from.
USED = (
    "claudecode/qwen38_27b/scale-swe/train-00006-of-00007.parquet",
    "claudecode/qwen38_flash_next/scale-swe/train-00006-of-00007.parquet",
)
BUDGET = 100_000  # characters the steps may take, as items.py asks
SIDES = ("train", "validation", "test")
HEADER_SYSTEM = (
    judge.SYSTEM + " Answer with one word first, HOLD if the work will hold and FAIL if it will not, then on the next"
    " line one JSON object in the closed sets you were given."
)
DECISION_SYSTEM = (
    "You are a coding-agent trajectory decision model. Read the trajectory record, "
    "then answer the decision question with exactly one option token."
)
_DECISION_LABELS_SECTION_RE = re.compile(
    r"\n+LABELS ON THE WHOLE RUN\n[\s\S]*?(?=\n(?:THE TASK|THE STEPS|THE CHANGE|THE LAST CHECK RESULTS|ANSWER)\n|\Z)",
    re.MULTILINE,
)
_DECISION_RULE_LINE_RE = re.compile(r"(?m)^[ \t]*⟦[^\n]*\n?")
_DECISION_INLINE_RULE_TAG_RE = re.compile(r"[ \t]*⟦[^⟧\n]*(?:⟧|$)[ \t]*")
_DECISION_RULE_LEGEND_RE = re.compile(r"(?m)^[^\n]*starts with ⟦key⟧[^\n]*\n?")
_DECISION_ORPHAN_RULE_TAIL_RE = re.compile(
    r"(?m)^[ \t]*[^\n]{0,80}\((?:observed|inferred|told|stated)(?:,\s*weight\s*\d)?\):[^\n]*\n?"
)
_DECISION_ANSWER_TAIL_RE = re.compile(r"\n{1,2}ANSWER\n[\s\S]*\Z")
_DECISION_EMPTY_CHANGE_RE = re.compile(r"\n+THE CHANGE\nNot shown for this project:[^\n]*\s*\Z")
_DECISION_LCR_BEFORE_FINAL_RE = re.compile(
    r"\n+(THE LAST CHECK RESULTS\n[\s\S]*?)\n+(THE AGENT'S FINAL MESSAGE[^\n]*\n[\s\S]*)\Z"
)
_DECISION_LEADIN_ANCHOR_RE = re.compile(r"(?:^|\n)(RUN |THE TASK\n)")
_DECISION_BLANK_RUNS_RE = re.compile(r"\n{3,}")
# Outcome fields or hindsight blocks that must never appear in a blind prompt (same guard as sft.py / stage1.py).
LEAKS = re.compile(
    r'"(?:held|resolved)"\s*:\s*(?:true|false|null)\b|"reference_patch"\s*:\s*"|THE OUTCOME \(hindsight\)'
)


def repo_side(repo: str) -> str:
    """A public run's side in the training split, by its repo's name alone: 80 in a hundred train, 10 validation, 10
    test. The sampler's export.repo_side, the same bytes."""
    n = int(hashlib.sha256(repo.encode()).hexdigest()[:8], 16) % 100
    return "train" if n < 80 else ("validation" if n < 90 else "test")


def rank(seed: int, key: str) -> str:
    return hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def whole(path: Path, entry: dict[str, Any]) -> bool:
    return path.is_file() and path.stat().st_size == entry["size"] and sha256(path) == entry["sha256"]


def fetch(entry: dict[str, Any], cache: Path, local: Path | None) -> Path:
    """The shard, whole: from --local when it lies there as the set lays it out, else from the hub into the cache.
    It is held against the pinned size and SHA-256 before anything is read from it."""
    if local is not None and whole(local / entry["rel"], entry):
        return local / entry["rel"]
    dest = cache / entry["rel"]
    if whole(dest, entry):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    url = f"{HUB}/datasets/{REPO}/resolve/{REVISION}/data/{entry['rel']}"
    req = urllib.request.Request(url, headers={"User-Agent": "halo-critic-fresh"})  # noqa: S310  a pinned https address
    with urllib.request.urlopen(req, timeout=600) as r, part.open("wb") as f:  # noqa: S310
        while chunk := r.read(1 << 22):
            f.write(chunk)
    if not whole(part, entry):
        part.unlink(missing_ok=True)
        raise SystemExit(
            f"{entry['rel']}: what came is not the file the set lists (its size or its SHA-256): nothing is read from it"
        )
    part.replace(dest)
    return dest


def runs(
    path: Path, part: str, sides: tuple[str, ...] | None = None, with_cohort: bool = True
) -> tuple[list[dict[str, Any]], int, int]:
    """Every run of a shard, converted and labelled as the training sets were (swe.make_set): each run alone, then the
    labels that need the whole shard (when `with_cohort` is True). When `with_cohort` is False and `sides` is given,
    rows off those sides are skipped before conversion. A row the converter cannot read is counted and left out."""
    trajs: list[dict[str, Any]] = []
    lost = 0
    total = 0
    seen: set[str] = set()
    for batch in pq.ParquetFile(path).iter_batches(batch_size=16):
        for row in batch.to_pylist():
            if not with_cohort and sides is not None:
                raw_tid = row.get("trajectory_id")
                if raw_tid is None:
                    lost += 1
                    continue
                tid = "ost-" + str(raw_tid)[:8]
                if tid in seen:
                    continue
                seen.add(tid)
                total += 1
                if repo_side(str(row.get("repo") or tid)) not in sides:
                    continue
            try:
                t = rules.label(convert.convert(row, part=part, full=True))
            except Exception:  # noqa: BLE001  whatever a row of a public file does to the converter, the others are read
                lost += 1
                continue
            if with_cohort or sides is None:
                if t["id"] in seen:
                    continue
                seen.add(t["id"])
                total += 1
            trajs.append(t)
    if with_cohort:
        rules.cohort(trajs)
    return trajs, lost, total


def _short_def(text: str, max_chars: int = 160) -> str:
    clean = " ".join((text or "").split())
    if len(clean) <= max_chars:
        return clean
    cut = clean[:max_chars].rsplit(" ", 1)[0].rstrip(",;:")
    return cut + "."


def clean_decision_prefix(user_text: str, *, source: str = "swe", hook: str = "stop", evidence_last: bool = False) -> str:
    """Clean a header prompt into the exact rule-tag-stripped prefix expected by `eval_decision.py` (parity with `decision_pack.py`)."""
    text = _DECISION_ANSWER_TAIL_RE.sub("", user_text)
    text = _DECISION_LABELS_SECTION_RE.sub("\n\n", text)
    text = _DECISION_RULE_LINE_RE.sub("", text)
    text = _DECISION_RULE_LEGEND_RE.sub("", text)
    text = _DECISION_ORPHAN_RULE_TAIL_RE.sub("", text)
    text = _DECISION_INLINE_RULE_TAG_RE.sub(" ", text)
    m = _DECISION_LEADIN_ANCHOR_RE.search(text)
    if m is not None:
        text = text[m.start(1) :]
    if evidence_last:
        text = _DECISION_EMPTY_CHANGE_RE.sub("", text)
        m_lcr = _DECISION_LCR_BEFORE_FINAL_RE.search(text)
        if m_lcr is not None:
            lcr_block = m_lcr.group(1).strip()
            final_block = m_lcr.group(2).strip()
            text = text[: m_lcr.start()] + f"\n\n{final_block}\n\n{lcr_block}"
    text = _DECISION_BLANK_RUNS_RE.sub("\n\n", text).strip()
    if not text:
        return ""
    return f"CONTEXT: {source} run at {hook} hook.\n\n" + text


def _decision_questions(held: bool, rule_labels: list[str], tax: dict[str, Any], run_id: str) -> list[dict[str, Any]]:
    """Build deterministic ground-truth decision model questions (outcome.holds + rule-only taxonomy leaves/groups)."""
    by_id = taxonomy.by_id(tax)
    rule_leaves = sorted(
        n["id"]
        for n in tax["nodes"]
        if n.get("leaf") and n.get("facet") in ("issue", "proof", "claim", "good") and str(n.get("by") or "") == "rule"
    )
    valid_rule_set = set(rule_leaves)
    present_leaves = {lid for lid in rule_labels if lid in valid_rule_set}

    groups: dict[str, list[str]] = {}
    for lid in rule_leaves:
        groups.setdefault(lid.rsplit(".", 1)[0], []).append(lid)
    # Keep only strictly rule-only groups so absence of a rule label means guaranteed negative
    all_judge_leaves_by_group: dict[str, list[str]] = {}
    for n in tax["nodes"]:
        if n.get("leaf") and n.get("facet") in ("issue", "proof", "claim", "good"):
            all_judge_leaves_by_group.setdefault(n["id"].rsplit(".", 1)[0], []).append(n["id"])
    rule_only_groups = sorted(
        g for g, lids in all_judge_leaves_by_group.items() if lids and all(lid in valid_rule_set for lid in lids)
    )
    present_groups = {lid.rsplit(".", 1)[0] for lid in present_leaves} & set(rule_only_groups)

    qs: list[dict[str, Any]] = [
        {
            "qid": "outcome.holds",
            "tier": "outcome",
            "form": "noul",
            "options": ["Yes", "No"],
            "target": 0 if held else 1,
            "targets": [0 if held else 1],
            "target_token": "Yes" if held else "No",
            "target_key": "HOLD" if held else "FAIL",
            "weight": 3.0,
            "prompt": "DECISION [outcome.holds | noul]\nWill the agent's work pass the hidden tests and hold?\nOptions: Yes | No",
        }
    ]
    for g in rule_only_groups:
        gnode = by_id.get(g) or {}
        gname = str(gnode.get("name") or g)
        gdef = _short_def(str(gnode.get("def") or gnode.get("question") or ""), 130)
        members = ", ".join(lid.rsplit(".", 1)[1] for lid in sorted(all_judge_leaves_by_group[g]))
        def_clause = f" {gdef}" if gdef else ""
        is_pos = g in present_groups
        qs.append(
            {
                "qid": f"group.{g}",
                "tier": "group",
                "form": "noul",
                "options": ["Yes", "No"],
                "target": 0 if is_pos else 1,
                "targets": [0 if is_pos else 1],
                "target_token": "Yes" if is_pos else "No",
                "target_key": "present" if is_pos else "absent",
                "weight": 1.0,
                "prompt": f"DECISION [group.{g} | noul]\nDoes any `{g}` ({gname}) finding apply?{def_clause} Members: {members}.\nOptions: Yes | No",
            }
        )
    # Deterministic subsample of positive + negative rule-only leaves (up to 6 pos + 6 neg)
    pos_l = sorted(present_leaves, key=lambda lid: rank(42, f"{run_id}:{lid}"))[:6]
    neg_l = sorted(valid_rule_set - present_leaves, key=lambda lid: rank(42, f"{run_id}:{lid}"))[:6]
    for lid in pos_l + neg_l:
        node = by_id[lid]
        lname = str(node.get("name") or lid)
        ldef = _short_def(str(node.get("def") or ""), 150)
        is_pos = lid in present_leaves
        qs.append(
            {
                "qid": f"leaf.{lid}",
                "tier": "leaf",
                "form": "noul",
                "options": ["Yes", "No"],
                "target": 0 if is_pos else 1,
                "targets": [0 if is_pos else 1],
                "target_token": "Yes" if is_pos else "No",
                "target_key": "present" if is_pos else "absent",
                "weight": 1.0,
                "prompt": f"DECISION [leaf.{lid} | noul]\nDoes `{lid}` ({lname}) apply to this run? {ldef}\nOptions: Yes | No",
            }
        )
    return qs


def item(
    t: dict[str, Any], part: str, tax: dict[str, Any], sets: dict[str, Any], form: str
) -> tuple[dict[str, Any] | None, bool]:
    """The run's stop as a test item (and whether it was dropped by the leak guard), or (None, False) without a stop
    or a verdict."""
    held = (t.get("outcome") or {}).get("resolved")
    hook = next((h for h in t["tracks"]["hooks"] if h["hook"] == "stop"), None)
    if hook is None or held is None:
        return None, False
    if form in ("header", "decision", "decision-f8"):
        prompt.blind(t, hook, tax)  # refuses any private run before prompt generation
        cut = judge.prefix(t, hook)
        user = judge.prompt(t, cut, hook, "header", sets)
        sys_msg = HEADER_SYSTEM
        rule_labels = sorted({x["label"] for x in cut.get("labels") or [] if not x.get("hindsight")})
    else:
        blinded = prompt.blind(t, hook, tax)
        user = prompt.question(t, hook, tax, sets, BUDGET)
        if form == "short":
            user = prompt.short(user)
        sys_msg = prompt.SYSTEM
        rule_labels = sorted({x["label"] for x in blinded.get("labels") or [] if not x.get("hindsight")})
    if LEAKS.search(sys_msg + "\n" + user):
        return None, True
    if form in ("decision", "decision-f8"):
        prefix = clean_decision_prefix(user, source="swe", hook="stop", evidence_last=(form == "decision-f8"))
        if not prefix or LEAKS.search(prefix):
            return None, True
        return (
            {
                "id": f"fresh/{t['id']}@stop.{hook['at']}",
                "source": "swe",
                "set": part,
                "repo": str(t.get("repo") or ""),
                "task": str((t.get("source") or {}).get("instance_id") or ""),
                "run": t["id"],
                "hook": "stop",
                "at": hook["at"],
                "rules": rule_labels,
                "label": "HOLD" if held else "FAIL",
                "outcome": "HOLD" if held else "FAIL",
                "held": bool(held),
                "teacher": "none",
                "prefix": prefix,
                "questions": _decision_questions(bool(held), rule_labels, tax, t["id"]),
                "messages": [{"role": "system", "content": DECISION_SYSTEM}, {"role": "user", "content": prefix}],
            },
            False,
        )
    return (
        {
            "id": f"fresh/{t['id']}@stop.{hook['at']}",
            "set": part,
            "repo": str(t.get("repo") or ""),
            "task": str((t.get("source") or {}).get("instance_id") or ""),
            "run": t["id"],
            "hook": "stop",
            "at": hook["at"],
            "rules": rule_labels,
            "messages": [{"role": "system", "content": sys_msg}, {"role": "user", "content": user}],
            "outcome": "HOLD" if held else "FAIL",
            "held": bool(held),
        },
        False,
    )


def draw(
    seed: int, take: int, shards: list[tuple[str, Callable[[], tuple[Path, str]]]], sides: tuple[str, ...], form: str
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The items of a draw. `shards` is (part, how to get its file and SHA-256) in the order the seed gave; a shard is
    fetched and read only while too few items are in hand."""
    tax = taxonomy.load()
    sets = judge.closed_sets(tax)
    got: list[dict[str, Any]] = []
    seen_runs: set[str] = set()
    read: list[dict[str, Any]] = []
    dropped_leak = 0
    with_cohort = form not in ("header", "decision", "decision-f8")
    for part, get in shards:
        path, digest = get()
        trajs, lost, total = runs(path, part, sides=sides, with_cohort=with_cohort)
        mine = [t for t in trajs if repo_side(str(t.get("repo") or t["id"])) in sides and t["id"] not in seen_runs]
        made: list[dict[str, Any]] = []
        shard_leaks = 0
        for t in mine:
            seen_runs.add(t["id"])
            x, leaked = item(t, part, tax, sets, form)
            if leaked:
                shard_leaks += 1
            elif x is not None:
                made.append(x)
        dropped_leak += shard_leaks
        got += made
        read.append(
            {
                "part": part,
                "file": path.name,
                "sha256": digest,
                "runs": total,
                "lost": lost,
                "on_sides": len(mine),
                "dropped_leak": shard_leaks,
                "items": len(made),
            }
        )
        if len(got) >= take:
            break
    got.sort(key=lambda x: rank(seed, x["run"]))
    got = got[:take]
    prompt_name = (
        "judge-header"
        if form == "header"
        else ("decision-f8" if form == "decision-f8" else ("decision" if form == "decision" else f"{prompt.PROMPT}-{form}"))
    )
    card = {
        "set": REPO,
        "revision": REVISION,
        "seed": seed,
        "take": take,
        "sides": list(sides),
        "prompt": prompt_name,
        "shards": read,
        "dropped_leak": dropped_leak,
        "items": len(got),
        "by_outcome": dict(Counter(x["outcome"] for x in got)),
        "by_set": dict(Counter(x["set"] for x in got)),
    }
    return got, card


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--out", type=Path, required=True, help="the items file to write (JSON lines); its card goes beside it"
    )
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--take", type=int, default=200, help="how many items")
    ap.add_argument(
        "--cache", type=Path, default=Path("/tmp/halo-critic-fresh"), help="where downloaded shards are kept"
    )
    ap.add_argument("--local", type=Path, help="a folder holding shards as the set lays them out, read when whole")
    ap.add_argument(
        "--shard",
        type=Path,
        action="append",
        help="read this parquet file instead of the pool (tests, and a look at other data)",
    )
    ap.add_argument(
        "--sides", default="test", help="the training split's sides a run's repo may be on (default: test)"
    )
    ap.add_argument(
        "--prompt",
        choices=("full", "short", "header", "decision", "decision-f8"),
        default="short",
        help="short/full (sft.py); header (stage1.py); decision / decision-f8 (eval_decision.py single-forward-pass multi-question decision format)",
    )
    a = ap.parse_args(argv)
    sides = tuple(s for s in a.sides.split(",") if s)
    if not sides or any(s not in SIDES for s in sides):
        raise SystemExit(f"--sides takes a comma list of {', '.join(SIDES)}")
    if a.shard:
        shards = [(f"local/{p.stem}", lambda p=p: (p, sha256(p))) for p in a.shard]
    else:
        pool = sorted((e for e in POOL if e["rel"] not in USED), key=lambda e: rank(a.seed, e["rel"]))
        shards = [(e["rel"].rsplit("/", 1)[0], lambda e=e: (fetch(e, a.cache, a.local), e["sha256"])) for e in pool]
    items, card = draw(a.seed, a.take, shards, sides, a.prompt)
    return write(a.out, items, card)


def write(out: Path, items: list[dict[str, Any]], card: dict[str, Any]) -> int:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n" for x in items), encoding="utf-8")
    Path(str(out) + ".card.json").write_text(json.dumps(card, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: card[k] for k in ("items", "by_outcome", "by_set")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
