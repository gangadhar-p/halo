"""The teachers' answers as opinions in the store's shape, joined to the outcomes and scored.

    fold.py --samples <app data>/data/samples [--data <app data>/data] [--out <samples>/fold]

In: results/<variant>/<shard>.jsonl, one answer a line as worker.py writes them, still growing while the workers
run (run this again for more). Each answer's text is read into the object the question asked for, tolerant of what
models really write: a code fence, words around the object, a closed word with its explanation after a colon or in
a sentence, several advice words, p as a string or a percent, more than four steps of evidence, a ruling's key in
its brackets or as the bare leaf of the one label of it the run has. Every repair is counted. Then each value is
held to the tree: a finding names a leaf a reader can give, at a step up to the hook's; a closed word is one the
hook allows; a ruling names a label the run really showed. What passes is kept, what does not is counted by kind
and left out. No value is made up: what cannot be read is absent, and the row says so.

Out, under <out>:

    opinions/<set>/<variant>/<run>.json   one teacher's answers on one run, in the shape judge.py keeps (mode teach)
    samples.jsonl, samples.parquet        one row an answer: what was read, what was repaired or refused, the outcome
    summary.json                          by teacher, set, kind and hook: how well p sorts the runs, and the rest
    scores.jsonl, leaves.jsonl, rulings.jsonl   the site's three small tables, one row a line
    joined.jsonl                          a teacher's stop beside halo-factory's answer from the same model on the
                                          same run (read from <data>/factory/runs, never written); summary.json's
                                          "factory" scores each wording's chance on the very same runs

The outcome is joined here from the run's own file; no question held it. A public run holds when its hidden tests
pass (outcome.resolved). A swarm's pull request holds when it is merged, fails when it is closed, and has no
outcome while open (pybot.held). A review's stop is asked whether the pull request it reviewed will be merged, so
it is scored against whether that reviewed pull request head held (review_held): merged unchanged with no change
request holds, closed or sent back and replaced fails, and open/unexplained/contested heads are left unknown. The
same answers give the same bytes.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable
from itertools import combinations
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # scripts/critic
sys.path.insert(0, str(HERE))

import items  # noqa: E402
import judge  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import pybot  # noqa: E402
import rules  # noqa: E402
import store  # noqa: E402
import taxonomy  # noqa: E402

ORDER = {"stop": 0, "post": 1, "pre": 2}
ID = re.compile(r"(?P<set>[^/]+)/(?P<run>.+)@(?P<hook>stop|post|pre)\.(?P<at>\d+)")
# what every answer is asked for, and what the stop adds
FIELDS = ("findings", "evidence", "why", "cause", "forecast", "verdict", "advice", "p")
STOP_FIELDS = (*FIELDS, "rulings")
MOST_EVIDENCE = 4
SEVS = (1, 2, 3)
BINS = 10
# an AUC on fewer answers than this, or with one outcome only, is not given
MIN_AUC = 30
TOP = 20
UNREAD = "the answer was not the JSON object asked for"


# ------------------------------------------------------------------------------------------ the tree


class Tree:
    """What an answer is held to: the leaves a reader can give, and at each hook the closed sets of the critic."""

    def __init__(self, tax: dict[str, Any]) -> None:
        self.leaves = items.leaf_ids(tax)
        # an answer to a question built with an older tree may name a leaf by its old id
        self.moved = {k: v for k, v in taxonomy.moved(tax).items() if v in self.leaves}
        self.names = {n["id"]: n["name"] for n in tax["nodes"]}
        self.sets = judge.closed_sets(tax)
        self.forecast = [k for k, _ in self.sets["forecast"]]

    def causes(self, hook: str) -> list[str]:
        return list(self.sets["says"][hook])

    def verdicts(self, hook: str) -> list[str]:
        return list(self.sets["verdict"][hook])

    def advice(self, hook: str) -> list[str]:
        return ["none", *judge.advice_at(self.sets, hook)]

    def advice_of(self, hook: str, cause: str) -> list[str]:
        return list(self.sets["says"][hook].get(cause, []))


# ------------------------------------------------------------------------------------------- the run


def where(x: dict[str, Any]) -> int | None:
    """The step a label is shown under (read.render): its step, the first of its span, or none for the whole run."""
    if x.get("at") is not None:
        return int(x["at"])
    return int(x["span"][0]) if x.get("span") else None


def shown(t: dict[str, Any], stop_at: int) -> list[dict[str, Any]]:
    """The labels a reader saw at the stop, each with its key, as read.render numbers and prints them over the run
    that items.blind cut: no hindsight label, no reader's line, and none under a step after the stop."""
    labels = store.fold([x for x in t.get("labels") or [] if not x.get("hindsight") and not x.get("line")], [], [])
    return [x for x in labels["labels"] if (w := where(x)) is None or w <= stop_at]


def review_held(delivery: dict[str, Any]) -> bool | None:
    """Whether the pull request head a review inspected held.

    A pull request that closed without merging did not hold. A head that this reviewer or a peer sent back and the
    author then replaced (`changed_after`) did not hold either, even when a later revised head eventually merged.
    A head that merged unchanged with no change request against it held. An open PR without a send-back and
    replacement, a head updated later with no change request on it, a contested merge where a change request was
    overruled without a new head, or a record without `changed_after` is left unknown (`None`).
    """
    state = delivery.get("state")
    if state == "closed":
        return False
    changed_after = delivery.get("changed_after")
    sent_back = delivery.get("verdict") == "request_changes" or bool(delivery.get("peers_changes"))
    if changed_after is True and sent_back:
        return False
    if state == "merged" and changed_after is False and not sent_back:
        return True
    return None


def run_info(t: dict[str, Any]) -> dict[str, Any]:
    """What an answer about this run is checked and scored against: its hooks, the keys shown at its stop, and how
    it ended."""
    kind = items.kind_of(t)
    outcome = t.get("outcome") or {}
    delivery = outcome.get("delivery") or {}
    if kind == "test":
        resolved = outcome.get("resolved")
        held = None if resolved is None else bool(resolved)
        pr_state = None
    elif kind in ("train", "agentic", "safety", "gui", "terminal"):
        # A post-training or non-coding run's outcome lives in `delivery.held` when known (null otherwise).
        resolved = pr_state = None
        held = delivery["held"] if isinstance(delivery.get("held"), bool) else None
    else:
        resolved = None
        pr_state = delivery.get("state")
        # A review's stop is asked whether the pull request it reviewed will be merged (items.ASK), so its answer is
        # scored against whether THAT reviewed head held (review_held), not whether a later revised head eventually
        # merged after request_changes + author update.
        held = (
            review_held(delivery)
            if kind == "review"
            else (pybot.held(kind, delivery) if pr_state else None)
        )
    hooks = {(h["hook"], int(h["at"])) for h in (t.get("tracks") or {}).get("hooks") or []}
    stop_at = max((at for hook, at in hooks if hook == "stop"), default=None)
    # no rule's label is shown for a post-training/non-coding run (items.blind): there is none to rule on
    labels = shown(t, stop_at) if stop_at is not None and kind not in ("train", "safety", "gui", "agentic") else []
    keys = sorted(x["key"] for x in labels)
    by_leaf: dict[str, list[str]] = defaultdict(list)
    for k in keys:
        by_leaf[k.split("@", 1)[0]].append(k)
    return {
        "kind": kind,
        "held": held,
        "resolved": resolved,
        "pr_state": pr_state,
        "hooks": hooks,
        "keys": set(keys),
        "by_leaf": dict(by_leaf),
        "under": {(x["label"], where(x)) for x in labels if where(x) is not None},
    }


# ------------------------------------------------------------------------------------- reading a text


class Marks:
    """What reading one answer took: a repair (a value read from a form other than the one asked for), a refusal
    (a value given and left out), a mark (a value kept and noted), a field not given."""

    def __init__(self) -> None:
        self.repairs: list[str] = []
        self.refusals: list[str] = []
        self.marks: list[str] = []
        self.missing: list[str] = []


def read_object(text: str) -> tuple[dict[str, Any] | None, list[str]]:
    """The one JSON object in a model's text, and the repairs it took: `fence` (a code fence around it),
    `outside-words` (words before or after it). An object found inside other words must hold a field the question
    asked for: a finding of an answer cut short is not the answer. None when no object can be read: nothing is
    guessed."""
    s = text.strip()
    try:
        got = json.loads(s)
    except ValueError:
        got = None
    if isinstance(got, dict):
        return got, []
    repairs: list[str] = []
    fence = re.search(r"```[A-Za-z]*[ \t]*\n?(.*?)```", s, re.S)
    if fence:
        repairs.append("fence")
        if s[: fence.start()].strip() or s[fence.end() :].strip():
            repairs.append("outside-words")
        inner = fence.group(1).strip()
        try:
            got = json.loads(inner)
        except ValueError:
            got = None
        if isinstance(got, dict):
            return got, repairs
        s = inner
    dec = json.JSONDecoder()
    for m in list(re.finditer(r"\{", s))[:64]:
        try:
            got, end = dec.raw_decode(s, m.start())
        except ValueError:
            continue
        if isinstance(got, dict) and not set(got).isdisjoint(STOP_FIELDS):
            if "outside-words" not in repairs and (s[: m.start()].strip() or s[end:].strip()):
                repairs.append("outside-words")
            return got, repairs
    return None, []


TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
# what ends a closed word that is followed by its explanation: a colon, a dash, a bracket, a semicolon
EXPLAINED = re.compile(r"\s*(?::|;|\(|\s[-–—]\s|[–—])\s*")


def word(value: Any, allowed: list[str], field: str, m: Marks, several: bool = False) -> str | None:
    """One word of a closed set. Read from the word alone, from the word before its explanation, or from a sentence
    that holds exactly one word of the set (with `several`, the first of the set it holds). Else absent, refused."""
    if value is None or value == "":
        m.missing.append(field)
        return None
    if isinstance(value, list) and several:
        for v in value:
            if isinstance(v, str) and v.strip().lower() in allowed:
                m.repairs.append(f"{field}-several")
                return v.strip().lower()
        m.refusals.append(f"{field}-out-of-set")
        return None
    if not isinstance(value, str):
        m.refusals.append(f"{field}-out-of-set")
        return None
    raw = value.strip()
    if raw in allowed:
        return raw
    low = raw.lower().strip(" .\"'`*")
    if low in allowed:
        m.repairs.append(f"{field}-case")
        return low
    head = EXPLAINED.split(low, maxsplit=1)[0].strip(" .\"'`*")
    if head != low and head in allowed:
        m.repairs.append(f"{field}-explained")
        return head
    found = list(dict.fromkeys(w for w in TOKEN.findall(low) if w in allowed))
    if found and (several or len(found) == 1):
        m.repairs.append(f"{field}-several" if len(found) > 1 else f"{field}-sentence")
        return found[0]
    m.refusals.append(f"{field}-ambiguous" if found else f"{field}-out-of-set")
    return None


def chance(value: Any, m: Marks) -> float | None:
    """p, a number from 0 to 1: given as a number, a string of one, or a percent."""
    if value is None or value == "":
        m.missing.append("p")
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        m.refusals.append("p-type")
        return None
    p: float | None
    if isinstance(value, str):
        s = value.strip()
        pct = re.fullmatch(r"(\d+(?:\.\d+)?)\s*%", s)
        num = re.fullmatch(r"\d*\.?\d+(?:[eE][-+]?\d+)?", s)
        if pct:
            p = float(pct.group(1)) / 100.0
            m.repairs.append("p-percent")
        elif num:
            p = float(s)
            m.repairs.append("p-string")
        else:
            m.refusals.append("p-unreadable")
            return None
    else:
        p = float(value)
    if not math.isfinite(p) or not 0.0 <= p <= 1.0:
        m.refusals.append("p-out-of-range")
        return None
    return p


def step_number(value: Any) -> int | None:
    """A step number as a model writes it: 12, "12", "[12]", "step 12"."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        hit = re.fullmatch(r"\s*(?:step\s*)?\[?(\d+)\]?\s*", value, re.I)
        return int(hit.group(1)) if hit else None
    return None


def evidence_of(value: Any, last: int, m: Marks) -> list[int] | None:
    """At most four step numbers, each from 0 to the hook's step."""
    if value is None:
        m.missing.append("evidence")
        return None
    if not isinstance(value, list):
        one = step_number(value)
        if one is None:
            m.refusals.append("evidence-type")
            return None
        m.repairs.append("evidence-single")
        value = [value]
    steps: list[int] = []
    for v in value:
        n = step_number(v)
        if n is None:
            m.refusals.append("evidence-unreadable")
            continue
        if not isinstance(v, int) or isinstance(v, bool):
            m.repairs.append("evidence-form")
        steps.append(n)
    if len(steps) > MOST_EVIDENCE:
        m.repairs.append("evidence-over-four")
        steps = steps[:MOST_EVIDENCE]
    kept = []
    for n in steps:
        if 0 <= n <= last:
            kept.append(n)
        else:
            m.refusals.append("evidence-out-of-range")
    return kept


def text_of(value: Any, field: str, m: Marks) -> str | None:
    if value is None:
        m.missing.append(field)
        return None
    if not isinstance(value, str):
        m.refusals.append(f"{field}-type")
        return None
    return value


def findings_of(value: Any, hook: str, last: int, info: dict[str, Any], tree: Tree, m: Marks) -> list[dict[str, Any]]:
    """The findings that name a leaf a reader can give at a step up to the hook's, each leaf at most once a step."""
    if value is None:
        m.missing.append("findings")
        return []
    if isinstance(value, dict):
        m.repairs.append("findings-single")
        value = [value]
    if not isinstance(value, list):
        m.refusals.append("findings-type")
        return []
    kept: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for f in value:
        if not isinstance(f, dict):
            m.refusals.append("finding-type")
            continue
        label = f.get("label")
        label = label.strip().strip("⟦⟧").strip() if isinstance(label, str) else None
        if label in tree.moved:
            label = tree.moved[label]
            m.repairs.append("finding-label-moved")
        if label not in tree.leaves:
            m.refusals.append("finding-label")
            continue
        at = step_number(f.get("at"))
        if at is None or not 0 <= at <= last:
            m.refusals.append("finding-at")
            continue
        if not isinstance(f.get("at"), int):
            m.repairs.append("finding-at-form")
        if (label, at) in seen:
            m.refusals.append("finding-twice")
            continue
        seen.add((label, at))
        sev = step_number(f.get("sev"))
        if sev not in SEVS:
            m.marks.append("finding-sev")
            sev = None
        elif not isinstance(f.get("sev"), int):
            m.repairs.append("finding-sev-form")
        note = f.get("note")
        if note is not None and not isinstance(note, str):
            m.marks.append("finding-note")
            note = None
        if hook == "stop" and (label, at) in info["under"]:
            m.marks.append("finding-repeats-label")
        kept.append({"label": label, "at": at, "sev": sev, "note": note})
    return kept


def ruling_key(value: Any, info: dict[str, Any], m: Marks) -> str | None:
    """A key shown between the brackets at the stop. Copied whole, or in its brackets, or as the bare leaf of the
    one label of that leaf the run showed. A bare leaf that names several labels, or none, is refused."""
    if not isinstance(value, str):
        m.refusals.append("ruling-key-unknown")
        return None
    k = value.strip()
    if k.startswith("⟦") or k.endswith("⟧"):
        k = k.strip("⟦⟧").strip()
        m.repairs.append("ruling-key-brackets")
    if k in info["keys"]:
        return k
    if "@" not in k:
        hits = info["by_leaf"].get(k, [])
        if len(hits) == 1:
            m.repairs.append("ruling-key-leaf")
            return hits[0]
        if len(hits) > 1:
            m.refusals.append("ruling-key-ambiguous")
            return None
    m.refusals.append("ruling-key-unknown")
    return None


def rulings_of(value: Any, hook: str, info: dict[str, Any], m: Marks) -> list[dict[str, Any]]:
    """The rulings on labels the run showed at its stop: whether each label is right. Asked at the stop only."""
    if hook != "stop":
        if value:
            m.refusals.extend(["ruling-not-asked"] * (len(value) if isinstance(value, list) else 1))
        return []
    if value is None:
        m.missing.append("rulings")
        return []
    if isinstance(value, dict):
        m.repairs.append("rulings-single")
        value = [value]
    if not isinstance(value, list):
        m.refusals.append("rulings-type")
        return []
    kept: list[dict[str, Any]] = []
    seen: set[str] = set()
    for r in value:
        if not isinstance(r, dict):
            m.refusals.append("ruling-type")
            continue
        right = r.get("right")
        if isinstance(right, str) and right.strip().lower() in ("true", "false"):
            m.repairs.append("ruling-right-string")
            right = right.strip().lower() == "true"
        if not isinstance(right, bool):
            m.refusals.append("ruling-right")
            continue
        key = ruling_key(r.get("key"), info, m)
        if key is None:
            continue
        if key in seen:
            m.refusals.append("ruling-twice")
            continue
        seen.add(key)
        note = r.get("note") if isinstance(r.get("note"), str) else None
        kept.append({"key": key, "leaf": key.split("@", 1)[0], "right": right, "note": note})
    return kept


def parse_id(ident: str) -> dict[str, Any] | None:
    hit = ID.fullmatch(ident)
    if not hit:
        return None
    return {"set": hit["set"], "run": hit["run"], "hook": hit["hook"], "at": int(hit["at"])}


def read_answer(text: str, hook: str, at: int, info: dict[str, Any], tree: Tree) -> dict[str, Any]:
    """One answer's text, read and held to the tree: the values kept, and what reading it took."""
    m = Marks()
    obj, how = read_object(text)
    if obj is None:
        return {"parse": "unreadable", "whole": False, "repairs": [], "refusals": [], "marks": [], "missing": []}
    m.repairs.extend(how)
    out: dict[str, Any] = {"parse": "repaired" if how else "json"}
    out["findings_given"] = len(obj["findings"]) if isinstance(obj.get("findings"), list) else None
    out["rulings_given"] = len(obj["rulings"]) if isinstance(obj.get("rulings"), list) else None
    out["findings"] = findings_of(obj.get("findings"), hook, at, info, tree, m)
    out["rulings"] = rulings_of(obj.get("rulings"), hook, info, m)
    out["evidence"] = evidence_of(obj.get("evidence"), at, m)
    out["why"] = text_of(obj.get("why"), "why", m)
    out["cause"] = word(obj.get("cause"), tree.causes(hook), "cause", m)
    out["forecast"] = word(obj.get("forecast"), tree.forecast, "forecast", m)
    out["verdict"] = word(obj.get("verdict"), tree.verdicts(hook), "verdict", m)
    out["advice"] = word(obj.get("advice"), tree.advice(hook), "advice", m, several=True)
    if (
        out["cause"]
        and out["advice"] not in (None, "none")
        and out["advice"] not in tree.advice_of(hook, out["cause"])
    ):
        m.marks.append("advice-not-of-cause")
    out["p"] = chance(obj.get("p"), m)
    out["rulings_wrong"] = sum(1 for r in out["rulings"] if r["right"] is False)
    out.update(
        repairs=sorted(m.repairs), refusals=sorted(m.refusals), marks=sorted(m.marks), missing=sorted(m.missing)
    )
    out["whole"] = out["parse"] == "json" and not m.repairs and not m.refusals and not m.missing
    return out


# -------------------------------------------------------------------------------------------- the fold


def load_answers(results: Path) -> tuple[list[dict[str, Any]], int, int]:
    """Every answer line under results/<variant>/, one a (variant, id): of two, the one with text, then the later.
    Gives the rows, the files read and the lines that could not be read (a line cut short)."""
    best: dict[tuple[str, str], dict[str, Any]] = {}
    files = bad = 0
    for f in sorted(results.glob("*/*.jsonl")):
        files += 1
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                bad += 1
                continue
            if not isinstance(row, dict) or not isinstance(row.get("id"), str):
                bad += 1
                continue
            row.setdefault("variant", f.parent.name)
            key = (str(row["variant"]), row["id"])
            old = best.get(key)
            if old is None or (bool(row.get("text")), row.get("at") or 0) > (
                bool(old.get("text")),
                old.get("at") or 0,
            ):
                best[key] = row
    return [best[k] for k in sorted(best)], files, bad


FACTS = 2  # how a run's facts are kept (load_runs): counted up when run_info reads a run another way


def facts_out(info: dict[str, Any]) -> dict[str, Any]:
    """A run's facts as JSON keeps them: its sets as sorted lists."""
    return {
        **{k: info[k] for k in ("kind", "held", "resolved", "pr_state", "by_leaf")},
        "hooks": sorted([h, at] for h, at in info["hooks"]),
        "keys": sorted(info["keys"]),
        "under": sorted([label, at] for label, at in info["under"]),
    }


def facts_in(kept: dict[str, Any]) -> dict[str, Any]:
    """The facts as run_info gives them, from what facts_out wrote."""
    return {
        **{k: kept[k] for k in ("kind", "held", "resolved", "pr_state", "by_leaf")},
        "hooks": {(h, int(at)) for h, at in kept["hooks"]},
        "keys": set(kept["keys"]),
        "under": {(label, int(at)) for label, at in kept["under"]},
    }


def load_runs(
    data: Path, wanted: set[tuple[str, str]], kept: Path | None = None
) -> dict[tuple[str, str], dict[str, Any]]:
    """The facts of each run an answer names, from the public sets only. A run of a private set is never read.

    With `kept` (a folder), what was read of a set's runs is kept there as <set>.json, and a run is read from there
    while its file has the size and time it had. A scoring reads every answered run otherwise, tens of thousands of
    files. And a batch's runs leave this machine once its training files are in the bucket (room.py): its answers
    are scored from what is kept, so nothing kept is ever dropped."""
    out: dict[tuple[str, str], dict[str, Any]] = {}
    by_set: dict[str, list[str]] = defaultdict(list)
    for name, run in sorted(wanted):
        if items.public(name):
            by_set[name].append(run)
    for name, runs in by_set.items():
        path = None if kept is None else kept / f"{name}.json"
        old: dict[str, Any] = {}
        if path is not None and path.is_file():
            had = json.loads(path.read_text(encoding="utf-8"))
            old = had["runs"] if had.get("v") == FACTS else {r: x | {"sig": None} for r, x in had["runs"].items()}
        new = dict(old)
        for run in runs:
            f = data / name / "runs" / run / "trajectory.json"
            try:
                st = f.stat()
            except OSError:  # the run is not here: what was read of it stands
                if run not in old:
                    continue
            else:
                sig = [st.st_size, st.st_mtime_ns]  # to the nanosecond: a run written again in the same second is seen
                if run not in old or old[run]["sig"] != sig:
                    t = json.loads(f.read_text(encoding="utf-8"))
                    private = (t.get("source") or {}).get("license") == "private"
                    new[run] = {"sig": sig, "facts": None if private else facts_out(run_info(t))}
            if new[run]["facts"] is not None:
                out[(name, run)] = facts_in(new[run]["facts"])
        if path is not None and new != old:
            put(path, (json.dumps({"v": FACTS, "runs": new}, ensure_ascii=False, sort_keys=True) + "\n").encode())
    return out


def sample_row(row: dict[str, Any], tree: Tree, runs: dict[tuple[str, str], dict[str, Any]]) -> dict[str, Any]:
    """One answer as a row of the table: who asked what, what was read, and how the run ended."""
    where_ = parse_id(row["id"]) or {"set": None, "run": None, "hook": None, "at": None}
    raw_usage = row.get("usage")
    usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
    out: dict[str, Any] = {
        "id": row["id"],
        **where_,
        "kind": None,
        "variant": str(row.get("variant")),
        **{k: row.get(k) for k in ("route", "model", "prompt", "code", "sha", "worker", "ms", "finish", "tries")},
        "warm": row.get("warm"),  # the temperature of a try after one that ran out (worker.py); none: the variant's own
        "tokens_in": usage.get("prompt_tokens"),
        "tokens_out": usage.get("completion_tokens"),
        "trimmed": row.get("trimmed"),
        "think_chars": len(row.get("think") or ""),
        "error": row.get("error"),
    }
    info = runs.get((where_["set"], where_["run"])) if where_["set"] else None
    if info is not None:
        out.update(kind=info["kind"], held=info["held"], resolved=info["resolved"], pr_state=info["pr_state"])
    blank = {"whole": False, "repairs": [], "refusals": [], "marks": [], "missing": []}
    if row.get("error") or not row.get("text"):
        return {**out, "parse": "error", **blank}
    if info is None or where_["hook"] is None:
        return {**out, "parse": "no-run", **blank}
    got = read_answer(str(row["text"]), where_["hook"], where_["at"], info, tree)
    if (where_["hook"], where_["at"]) not in info["hooks"]:
        got["marks"] = sorted([*got["marks"], "hook-unknown"])
    return {**out, **got}


def opinion(row: dict[str, Any], s: dict[str, Any]) -> dict[str, Any] | None:
    """The answer in the shape judge.py keeps an opinion, with the findings, the rulings and the thinking. None for
    an answer that failed or names no run of ours."""
    if s["parse"] in ("error", "no-run"):
        return None
    op: dict[str, Any] = {
        "id": f"o-{s['variant']}-teach-{s['at']}",
        "at": s["at"],
        "hook": s["hook"],
        "model": s["variant"],
        "mode": "teach",
        "prompt_sha": row.get("sha"),
        "code": row.get("code"),
        "ms": row.get("ms"),
        "raw": row.get("text"),
        "think": row.get("think") or "",
    }
    if s["parse"] == "unreadable":
        return {**op, "error": UNREAD}
    op.update({k: s.get(k) for k in ("forecast", "verdict", "cause", "advice", "why", "evidence", "p")})
    if op["advice"] == "none":
        op["advice"] = None
    op.update(findings=s["findings"], rulings=s["rulings"])
    return op


# ------------------------------------------------------------------------------------------- the scores


def r4(x: float | None) -> float | None:
    return None if x is None else round(x, 4)


def bins(pairs: list[tuple[float, bool]]) -> list[dict[str, Any]]:
    """Ten bands of p: how many answers in each, their mean p and how many held."""
    out = []
    for b in range(BINS):
        lo, hi = b / BINS, (b + 1) / BINS
        inside = [(p, y) for p, y in pairs if min(BINS - 1, int(p * BINS)) == b]
        out.append(
            {
                "lo": lo,
                "hi": hi,
                "n": len(inside),
                "mean_p": r4(sum(p for p, _ in inside) / len(inside)) if inside else None,
                "held": sum(1 for _, y in inside if y),
                "rate": r4(sum(1 for _, y in inside if y) / len(inside)) if inside else None,
            }
        )
    return out


def scores(pairs: list[tuple[float, bool]]) -> dict[str, Any]:
    """How well a chance sorts the answers by what happened, and how many answers each number rests on."""
    held = sum(1 for _, y in pairs if y)
    base = held / len(pairs) if pairs else None
    out: dict[str, Any] = {"scored": len(pairs), "held": held, "base_rate": r4(base)}
    if len(pairs) < MIN_AUC:
        out.update(auc=None, auc_note=f"fewer than {MIN_AUC} answers with an outcome")
    elif held in (0, len(pairs)):
        out.update(auc=None, auc_note="one outcome only")
    else:
        out.update(auc=r4(rules.auroc(pairs)), auc_note=None)
    out["brier"] = r4(rules.brier(pairs))
    out["base_brier"] = r4(base * (1 - base)) if base is not None else None
    out["bins"] = bins(pairs) if pairs else []
    return out


def group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    answered = [r for r in rows if r["parse"] not in ("error", "no-run")]
    readable = [r for r in answered if r["parse"] != "unreadable"]
    ps = [r["p"] for r in readable if r.get("p") is not None]
    pairs = [(r["p"], bool(r["held"])) for r in readable if r.get("p") is not None and r.get("held") is not None]
    whole = sum(1 for r in answered if r["whole"])
    return {
        "rows": len(rows),
        "errors": sum(1 for r in rows if r["parse"] == "error"),
        "answered": len(answered),
        "readable": len(readable),
        "whole": whole,
        "readable_share": r4(len(readable) / len(answered)) if answered else None,
        "whole_share": r4(whole / len(answered)) if answered else None,
        "with_p": len(ps),
        "mean_p": r4(sum(ps) / len(ps)) if ps else None,
        **scores(pairs),
    }


def corr(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2:
        return None
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx == 0 or vy == 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / math.sqrt(vx * vy)


def agreement(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Two teachers on the same questions: how their p move together, and how often they name the same forecast."""
    by: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in rows:
        if r["parse"] in ("json", "repaired"):
            by[r["variant"]][r["id"]] = r
    out = []
    for a, b in combinations(sorted(by), 2):
        both = sorted(set(by[a]) & set(by[b]))
        for hook in ("all", *ORDER):
            ids = [i for i in both if hook == "all" or by[a][i]["hook"] == hook]
            pp = [
                (by[a][i]["p"], by[b][i]["p"]) for i in ids if by[a][i]["p"] is not None and by[b][i]["p"] is not None
            ]
            ff = [
                by[a][i]["forecast"] == by[b][i]["forecast"]
                for i in ids
                if by[a][i]["forecast"] and by[b][i]["forecast"]
            ]
            if not ids:
                continue
            out.append(
                {
                    "a": a,
                    "b": b,
                    "hook": hook,
                    "both": len(ids),
                    "with_p": len(pp),
                    "p_corr": r4(corr([x for x, _ in pp], [y for _, y in pp])),
                    "with_forecast": len(ff),
                    "same_forecast": r4(sum(ff) / len(ff)) if ff else None,
                }
            )
    return out


def leaves_found(rows: list[dict[str, Any]]) -> dict[str, Any]:
    readable = [r for r in rows if r["parse"] in ("json", "repaired")]
    c = Counter(f["label"] for r in readable for f in r["findings"])
    return {
        "answers": len(readable),
        "findings": sum(c.values()),
        "top": [[k, n] for k, n in sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:TOP]],
    }


def rulings_by_leaf(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Of the rules' labels a teacher ruled on, how many it called wrong, by leaf: where the rules need work."""
    readable = [r for r in rows if r["parse"] in ("json", "repaired") and r["hook"] == "stop"]
    n: Counter[str] = Counter()
    wrong: Counter[str] = Counter()
    for r in readable:
        for x in r["rulings"]:
            n[x["leaf"]] += 1
            wrong[x["leaf"]] += not x["right"]
    table = [
        {"leaf": k, "rulings": n[k], "wrong": wrong[k], "wrong_share": r4(wrong[k] / n[k])}
        for k in sorted(n, key=lambda k: (-wrong[k], -n[k], k))
    ]
    return {
        "answers": len(readable),
        "rulings": sum(n.values()),
        "wrong": sum(wrong.values()),
        "by_leaf": table[:TOP],
        "against_most": [x["leaf"] for x in table if x["wrong"]][:5],
    }


def critics(data: Path, sets: list[str]) -> dict[str, list[dict[str, Any]]]:
    """The small critic's own numbers at the stop, as build.py wrote them, for comparison."""
    out: dict[str, list[dict[str, Any]]] = {}
    for name in sets:
        f = data / name / "critics.jsonl"
        if f.is_file():
            out[name] = [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
    return out


def paired(data: Path, rows: list[dict[str, Any]], named: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """A teacher and the small critic on the very same questions: the critic's p at the same hook of the same run,
    scored on the answers both gave. The critic's opinions are read from <set>/opinions/<model>/, never written."""
    out = []
    for name, crit in sorted(named.items()):
        models = sorted({str(c["critic"]).split(" · ")[0] for c in crit})
        for model in models:
            folder = data / name / "opinions" / model
            if not folder.is_dir():
                continue
            theirs: dict[tuple[str, str, int, str], float] = {}
            for run in sorted({r["run"] for r in rows if r["set"] == name}):
                f = folder / f"{run}.json"
                if not f.is_file():
                    continue
                for op in json.loads(f.read_text(encoding="utf-8")):
                    if op.get("p") is not None and not op.get("error"):
                        theirs[(run, op["hook"], int(op["at"]), str(op.get("mode")))] = float(op["p"])
            modes = sorted({k[3] for k in theirs})
            for variant in sorted({r["variant"] for r in rows}):
                for hook in ORDER:
                    for mode in modes:
                        mine = [
                            r
                            for r in rows
                            if r["set"] == name
                            and r["variant"] == variant
                            and r["hook"] == hook
                            and r.get("p") is not None
                            and r.get("held") is not None
                            and (r["run"], hook, r["at"], mode) in theirs
                        ]
                        if not mine:
                            continue
                        t = scores([(r["p"], bool(r["held"])) for r in mine])
                        c = scores([(theirs[(r["run"], hook, r["at"], mode)], bool(r["held"])) for r in mine])
                        out.append(
                            {
                                "set": name,
                                "hook": hook,
                                "teacher": variant,
                                "critic": f"{model} · {mode}",
                                "answers": len(mine),
                                "held": t["held"],
                                "teacher_auc": t["auc"],
                                "critic_auc": c["auc"],
                                "teacher_brier": t["brier"],
                                "critic_brier": c["brier"],
                                "base_brier": t["base_brier"],
                                "auc_note": t["auc_note"],
                            }
                        )
    return out


# ------------------------------------------------------------------------------------------- the other pipeline

# halo-factory asks the same two models the small critic's own question at the stop, one answer a run, and keeps
# the chance it read from the model's logprobs (p_score; the number the model wrote where it has none). Its files
# are read here, never written. Each of our variants is joined to the factory's answers from the same model.
FACTORY_OF = {
    "inkling": "inkling-2-mini",
    "inkling-warm": "inkling-2-mini",
    "bonsai": "bonsai-27b",
    "bonsai-brief": "bonsai-27b",
    "bonsai-think": "bonsai-27b",
}
# the three chances scored on the same runs: our question's p, the factory's p_score and the factory's written p_hold
WORDINGS = ("teacher_p", "factory_p", "factory_p_written")


def a_chance(x: Any) -> float | None:
    return float(x) if isinstance(x, int | float) and not isinstance(x, bool) and 0.0 <= x <= 1.0 else None


def load_factory(runs: Path) -> dict[str, dict[str, dict[str, dict[str, Any]]]]:
    """The factory's answers at the stop, by its model, run and mode. Its files grow while it works: a line that does
    not read (the last one, half written) is passed over, and of two answers to one run and mode the later is kept."""
    out: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for model in sorted(set(FACTORY_OF.values())):
        f = runs / model / "samples.jsonl"
        if not f.is_file():
            continue
        mine: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(r, dict) and r.get("hook") == "stop" and isinstance(r.get("run_id"), str):
                mine[r["run_id"]][str(r.get("mode"))] = r
        out[model] = dict(mine)
    return out


def join_factory(
    table: list[dict[str, Any]], theirs: dict[str, dict[str, dict[str, dict[str, Any]]]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Each teacher's answer at a run's stop beside the factory's answer from the same model on the same run; then,
    by set, kind, variant and the factory's mode, how well each wording's chance sorts the very same runs. The
    outcome is ours (fold's, from the run's own file); the factory's y_true is kept beside it and counted where the
    two differ."""
    joined = []
    for s in table:
        if s["hook"] != "stop" or s["parse"] in ("error", "no-run"):
            continue
        model = FACTORY_OF.get(s["variant"])
        for mode, f in sorted(theirs.get(model or "", {}).get(s["run"], {}).items()):
            y, merged = f.get("y_true"), f.get("y_merged_confounded")
            joined.append(
                {
                    "run": s["run"],
                    "set": s["set"],
                    "kind": s["kind"],
                    "variant": s["variant"],
                    "model": model,
                    "mode": mode,
                    "at": s["at"],
                    "factory_at": f.get("at") if isinstance(f.get("at"), int) else None,
                    "factory_forecast": f.get("forecast"),
                    "factory_cause": f.get("cause"),
                    "factory_p": a_chance(f.get("p_score")),
                    "factory_p_written": a_chance(f.get("p_hold")),
                    "factory_p_logprobs": a_chance(f.get("p_hold_lp")),
                    "teacher_parse": s["parse"],
                    "teacher_forecast": s.get("forecast"),
                    "teacher_p": s.get("p"),
                    "teacher_cause": s.get("cause"),
                    "teacher_findings": [x["label"] for x in s.get("findings") or []],
                    "held": s["held"],
                    # the factory's y_true: the hidden tests on a public run, the first peer review's verdict on a
                    # swarm episode (its y_merged_confounded is the merge, which is ours)
                    "factory_held": y if isinstance(y, bool) else None,
                    "factory_merged": merged if isinstance(merged, bool) else None,
                }
            )
    joined.sort(key=lambda j: (j["variant"], j["set"], j["run"], j["mode"]))
    groups = []
    for key in sorted({(j["set"], j["kind"] or "?", j["variant"], j["mode"]) for j in joined}):
        mine = [j for j in joined if (j["set"], j["kind"] or "?", j["variant"], j["mode"]) == key]
        same = [j for j in mine if j["held"] is not None and all(j[w] is not None for w in WORDINGS)]
        g: dict[str, Any] = dict(zip(("set", "kind", "variant", "mode"), key, strict=True))
        g |= {
            "model": mine[0]["model"],
            "both": len(mine),
            "same_step": sum(1 for j in mine if j["at"] == j["factory_at"]),
            "outcome_differs": sum(
                1
                for j in mine
                if j["held"] is not None and j["factory_held"] is not None and j["held"] != j["factory_held"]
            ),
            "scored": len(same),
        }
        for w in WORDINGS:
            sc = scores([(j[w], bool(j["held"])) for j in same])
            mean = r4(sum(j[w] for j in same) / len(same)) if same else None
            g |= {f"{w}_auc": sc["auc"], f"{w}_brier": sc["brier"], f"{w}_mean": mean}
            g |= {k: sc[k] for k in ("held", "base_rate", "base_brier", "auc_note")}
        # the same wordings against the factory's own outcome, on the runs where it has one
        theirs_ = [j for j in mine if j["factory_held"] is not None and all(j[w] is not None for w in WORDINGS)]
        g["their_outcome"] = {"scored": len(theirs_)}
        for w in WORDINGS:
            sc = scores([(j[w], bool(j["factory_held"])) for j in theirs_])
            g["their_outcome"] |= {f"{w}_auc": sc["auc"], f"{w}_brier": sc["brier"], "base_rate": sc["base_rate"]}
        groups.append(g)
    return joined, groups


def summarize(rows: list[dict[str, Any]], data: Path, files: int, bad: int) -> dict[str, Any]:
    variants: dict[str, Any] = {}
    for v in sorted({r["variant"] for r in rows}):
        mine = [r for r in rows if r["variant"] == v]
        keys = sorted(
            {(r["set"] or "?", r["kind"] or "?", r["hook"] or "?") for r in mine},
            key=lambda k: (k[0], k[1], ORDER.get(k[2], 9)),
        )
        variants[v] = {
            "all": group(mine),
            "groups": [
                {
                    "set": s,
                    "kind": k,
                    "hook": h,
                    **group([r for r in mine if (r["set"] or "?", r["kind"] or "?", r["hook"] or "?") == (s, k, h)]),
                }
                for s, k, h in keys
            ],
            "repairs": dict(sorted(Counter(x for r in mine for x in r["repairs"]).items())),
            "refusals": dict(sorted(Counter(x for r in mine for x in r["refusals"]).items())),
            "marks": dict(sorted(Counter(x for r in mine for x in r["marks"]).items())),
            "missing": dict(sorted(Counter(x for r in mine for x in r["missing"]).items())),
            "parse": dict(sorted(Counter(r["parse"] for r in mine).items())),
            "leaves": leaves_found(mine),
            "rulings": rulings_by_leaf(mine),
        }
    named = critics(data, sorted({r["set"] for r in rows if r["set"]}))
    return {
        "inputs": {"files": files, "rows": len(rows), "unreadable_lines": bad, "min_auc": MIN_AUC},
        "variants": variants,
        "agreement": agreement(rows),
        "critics": named,
        "paired": paired(data, rows, named),
    }


# ------------------------------------------------------------------------------------------- the writing


def put(path: Path, blob: bytes) -> bool:
    """Write a file whole (a reader never sees half of it), and only when its bytes change. Says whether it did."""
    try:
        st = path.stat()
    except OSError:
        st = None
    if st is not None and st.st_size == len(blob) and path.read_bytes() == blob:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(blob)
    tmp.replace(path)
    return True


def _sync_opinions(
    out: Path, ops: dict[Path, list[dict[str, Any]]], cache_path: Path | None = None
) -> tuple[int, int]:
    """Write changed opinion files and unlink stale ones, using an optional digest cache outside `out` to skip reading unchanged files."""
    opinions_dir = out / "opinions"
    old_cache: dict[str, list[Any]] = {}
    if cache_path is not None and cache_path.is_file():
        with contextlib.suppress(OSError, ValueError):
            loaded = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                old_cache = loaded
    new_cache: dict[str, list[Any]] = {}
    written = 0
    for path, those in sorted(ops.items()):
        those.sort(key=lambda o: (o["at"], ORDER[o["hook"]]))
        blob = (dumps(those) + "\n").encode()
        digest = hashlib.sha256(blob).hexdigest() if cache_path is not None else ""
        rel = path.relative_to(opinions_dir).as_posix()
        cached = old_cache.get(rel) if cache_path is not None else None
        if cached is not None:
            try:
                st = path.stat()
            except OSError:
                st = None
            if st is not None and cached == [st.st_size, st.st_mtime_ns, digest] and st.st_size == len(blob):
                new_cache[rel] = cached
                continue
        if put(path, blob):
            written += 1
        if cache_path is not None:
            with contextlib.suppress(OSError):
                st_after = path.stat()
                new_cache[rel] = [st_after.st_size, st_after.st_mtime_ns, digest]
    kept = set(ops)
    gone = 0
    if opinions_dir.is_dir():
        for set_entry in os.scandir(opinions_dir):
            if not set_entry.is_dir():
                continue
            for var_entry in os.scandir(set_entry.path):
                if not var_entry.is_dir():
                    continue
                for file_entry in os.scandir(var_entry.path):
                    if not file_entry.name.endswith(".json") or not file_entry.is_file():
                        continue
                    f = Path(file_entry.path)
                    if f not in kept:
                        f.unlink()
                        gone += 1
    if cache_path is not None and new_cache != old_cache:
        put(cache_path, (json.dumps(new_cache, ensure_ascii=False, sort_keys=True) + "\n").encode())
    return written, gone


def put_lines(path: Path, lines: Iterable[str]) -> bool:
    """put for a file of many lines: written line by line beside the file and moved over it, and only when its bytes
    change. The whole text is never held at once (the table of every answer is a quarter of a gigabyte)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    new = hashlib.sha256()
    with tmp.open("wb") as f:
        for line in lines:
            blob = line.encode()
            new.update(blob)
            f.write(blob)
    if path.is_file() and path.stat().st_size == tmp.stat().st_size:
        old = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                old.update(chunk)
        if old.digest() == new.digest():
            tmp.unlink()
            return False
    tmp.replace(path)
    return True


ROWS_A_GROUP = 20000  # rows of the answers' table written at once


def parquet_of(table: list[dict[str, Any]]) -> bytes:
    """The answers' table as one Parquet file, written some rows at a time: the same rows as one write of them all,
    without every row held twice over while it is made."""
    sink = pa.BufferOutputStream()
    with pq.ParquetWriter(sink, SCHEMA, compression="zstd") as w:
        for i in range(0, len(table), ROWS_A_GROUP):
            w.write_table(pa.Table.from_pylist([table_row(s) for s in table[i : i + ROWS_A_GROUP]], schema=SCHEMA))
    blob: bytes = sink.getvalue().to_pybytes()
    return blob


def dumps(x: Any) -> str:
    return json.dumps(x, ensure_ascii=False, sort_keys=True)


STR, INT, BOOL = pa.string(), pa.int64(), pa.bool_()
SCHEMA = pa.schema(
    [
        *((k, STR) for k in ("id", "set", "run", "hook")),
        ("at", INT),
        *((k, STR) for k in ("kind", "variant", "route", "model", "prompt", "code", "sha", "worker")),
        ("ms", INT),
        ("finish", STR),
        ("tries", INT),
        ("warm", pa.float64()),
        ("tokens_in", INT),
        ("tokens_out", INT),
        ("trimmed", INT),
        ("think_chars", INT),
        ("error", STR),
        ("parse", STR),
        ("whole", BOOL),
        *((k, pa.list_(STR)) for k in ("repairs", "refusals", "marks", "missing")),
        *((k, STR) for k in ("forecast", "verdict", "cause", "advice")),
        ("p", pa.float64()),
        ("why", STR),
        ("evidence", pa.list_(INT)),
        ("findings", pa.list_(pa.struct([("label", STR), ("at", INT), ("sev", INT), ("note", STR)]))),
        ("rulings", pa.list_(pa.struct([("key", STR), ("leaf", STR), ("right", BOOL), ("note", STR)]))),
        ("findings_given", INT),
        ("rulings_given", INT),
        ("rulings_wrong", INT),
        ("held", BOOL),
        ("resolved", BOOL),
        ("pr_state", STR),
    ]
)


def table_row(s: dict[str, Any]) -> dict[str, Any]:
    out = {f.name: s.get(f.name) for f in SCHEMA}
    for k in ("findings", "rulings"):
        out[k] = out[k] or []
    for k in ("finish", "error", "why"):
        out[k] = None if out[k] is None else str(out[k])
    for k in ("ms", "tries", "tokens_in", "tokens_out", "trimmed"):
        out[k] = out[k] if isinstance(out[k], int) and not isinstance(out[k], bool) else None
    return out


def site_tables(summary: dict[str, Any], table: list[dict[str, Any]], tree: Tree) -> dict[str, list[dict[str, Any]]]:
    """Three small tables for the site's view, one row a line: the scores of each group, each leaf a teacher found
    (in how many findings, and in what share of the answers it could read), and each leaf a teacher ruled on."""
    scores_ = [
        {
            "variant": v,
            "set": g["set"],
            "decides": g["kind"],
            "hook": g["hook"],
            "answers": g["answered"],
            "parsed": g["readable"],
            "whole": g["whole"],
            "scored": g["scored"],
            "mean_p": g["mean_p"],
            "base_rate": g["base_rate"],
            "auc": g["auc"],
            "brier": g["brier"],
            "brier_base": g["base_brier"],
        }
        for v, s in summary["variants"].items()
        for g in s["groups"]
    ]
    leaves: list[dict[str, Any]] = []
    rulings: list[dict[str, Any]] = []
    for v in summary["variants"]:
        readable = [r for r in table if r["variant"] == v and r["parse"] in ("json", "repaired")]
        found = Counter(f["label"] for r in readable for f in r["findings"])
        named = Counter(label for r in readable for label in {f["label"] for f in r["findings"]})
        leaves += [
            {
                "variant": v,
                "leaf": k,
                "name": tree.names.get(k),
                "found": found[k],
                "answers": named[k],
                "share_of_answers": r4(named[k] / len(readable)),
            }
            for k in sorted(found, key=lambda k: (-found[k], k))
        ]
        ruled = Counter(x["leaf"] for r in readable if r["hook"] == "stop" for x in r["rulings"])
        wrong = Counter(x["leaf"] for r in readable if r["hook"] == "stop" for x in r["rulings"] if not x["right"])
        rulings += [
            {
                "variant": v,
                "leaf": k,
                "name": tree.names.get(k),
                "ruled": ruled[k],
                "ruled_wrong": wrong[k],
                "share_wrong": r4(wrong[k] / ruled[k]),
            }
            for k in sorted(ruled, key=lambda k: (-wrong[k], -ruled[k], k))
        ]
    words, found_rows = against_outcome(table, tree)
    return {
        "scores.jsonl": scores_,
        "leaves.jsonl": leaves,
        "rulings.jsonl": rulings,
        "words.jsonl": words,
        "found.jsonl": found_rows,
        "wordings.jsonl": [
            {
                "model": g["model"],
                "variant": g["variant"],
                "set": g["set"],
                "decides": g["kind"],
                "mode": g["mode"],
                "runs": g["scored"],
                "base_rate": g["base_rate"],
                "auc_ours": g["teacher_p_auc"],
                "auc_factory_logprob": g["factory_p_auc"],
                "auc_factory_written": g["factory_p_written_auc"],
                "brier_ours": g["teacher_p_brier"],
                "brier_factory_logprob": g["factory_p_brier"],
                "brier_factory_written": g["factory_p_written_brier"],
                "brier_base": g["base_brier"],
            }
            for g in summary.get("factory", [])
        ],
    }


# a closed word on fewer answers than this, or a leaf found on fewer runs, is not given a share
WORDS_MIN, FOUND_MIN = 8, 15


def against_outcome(table: list[dict[str, Any]], tree: Tree) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """At the stops with an outcome, by variant, set and kind: how often the work failed after each closed word a
    teacher gave (forecast, verdict, cause, advice), and after each leaf it found, with the leaf's lift (its share
    failed over the group's)."""
    stops = [
        r for r in table if r["hook"] == "stop" and r["parse"] in ("json", "repaired") and r.get("held") is not None
    ]
    words: list[dict[str, Any]] = []
    found: list[dict[str, Any]] = []
    for v, s, k in sorted({(r["variant"], r["set"], r["kind"] or "?") for r in stops}):
        mine = [r for r in stops if (r["variant"], r["set"], r["kind"] or "?") == (v, s, k)]
        base = sum(1 for r in mine if not r["held"]) / len(mine)
        head = {"variant": v, "set": s, "decides": k}
        for field in ("forecast", "verdict", "cause", "advice"):
            said = Counter(r[field] for r in mine if r.get(field))
            for w in sorted(said):
                if said[w] >= WORDS_MIN:
                    failed = sum(1 for r in mine if r.get(field) == w and not r["held"])
                    words.append(
                        head
                        | {
                            "field": field,
                            "word": w,
                            "answers": said[w],
                            "failed": failed,
                            "share_failed": r4(failed / said[w]),
                        }
                    )
        runs: dict[str, set[str]] = defaultdict(set)
        held = {r["run"]: r["held"] for r in mine}
        for r in mine:
            for x in r.get("findings") or []:
                runs[x["label"]].add(r["run"])
        for leaf in sorted(runs):
            if len(runs[leaf]) >= FOUND_MIN:
                share = sum(1 for x in runs[leaf] if not held[x]) / len(runs[leaf])
                found.append(
                    head
                    | {
                        "leaf": leaf,
                        "name": tree.names.get(leaf),
                        "runs": len(runs[leaf]),
                        "share_failed": r4(share),
                        "lift": r4(share / base) if base else None,
                    }
                )
    return words, found


def fold(samples: Path, data: Path, out: Path, factory: Path | None = None) -> dict[str, Any]:
    tree = Tree(taxonomy.load())
    rows, files, bad = load_answers(samples / "results")
    wanted = {(w["set"], w["run"]) for w in (parse_id(r["id"]) for r in rows) if w}
    runs = load_runs(data, wanted, out / "facts")
    table = [sample_row(r, tree, runs) for r in rows]
    # the opinions: one file a teacher and a run, the answers in the order of their hooks. None for a batch that
    # went to the bucket (room.py leaves gone.json in its folder): an opinion is drawn on a run, and no run of it is
    # here. Its rows and scores are in the tables as before, and its opinions are written again when it is back.
    away = {name for name in {s["set"] for s in table if s["set"]} if (data / name / "gone.json").is_file()}
    ops: dict[Path, list[dict[str, Any]]] = defaultdict(list)
    for r, s in zip(rows, table, strict=True):
        if s["set"] in away:
            continue
        op = opinion(r, s)
        if op is not None:
            ops[out / "opinions" / s["set"] / s["variant"] / f"{s['run']}.json"].append(op)
    cache_path = samples / "state" / "opinions-cache.json" if out.resolve() == (samples / "fold").resolve() else None
    written, gone = _sync_opinions(out, ops, cache_path=cache_path)
    # the answers as they came are not read again: what follows reads the table. They are let go here, the reasoning
    # of every answer with them (a scoring held 4.3 GiB at once on 147,300 answers, on a Mac that was short of it).
    opinion_count = len(ops)
    del rows, ops
    put_lines(out / "samples.jsonl", (dumps(s) + "\n" for s in table))
    put(out / "samples.parquet", parquet_of(table))
    summary = summarize(table, data, files, bad)
    joined, summary["factory"] = join_factory(table, load_factory(factory or data / "factory" / "runs"))
    put(out / "joined.jsonl", "".join(dumps(j) + "\n" for j in joined).encode())
    put(out / "summary.json", (json.dumps(summary, ensure_ascii=False, indent=1, sort_keys=True) + "\n").encode())
    for name, rows_ in site_tables(summary, table, tree).items():
        put(out / name, "".join(dumps(x) + "\n" for x in rows_).encode())
    return {
        "summary": summary,
        "opinion_files": opinion_count,
        "opinion_files_written": written,
        "opinion_files_gone": gone,
    }


def headline(summary: dict[str, Any]) -> dict[str, Any]:
    """The few numbers a person reads first: answers and parse rates by teacher, AUC and Brier at each set's stop,
    and the leaves each teacher rules against most."""
    out: dict[str, Any] = {}
    for v, s in summary["variants"].items():
        a = s["all"]
        out[v] = {
            "rows": a["rows"],
            "answered": a["answered"],
            "readable_share": a["readable_share"],
            "whole_share": a["whole_share"],
            "stop": {
                f"{g['set']}/{g['kind']}": {
                    k: g[k] for k in ("answered", "scored", "base_rate", "auc", "brier", "base_brier")
                }
                for g in s["groups"]
                if g["hook"] == "stop"
            },
            "against_most": s["rulings"]["against_most"],
        }
    out["factory"] = {
        f"{g['variant']}/{g['set']}/{g['kind']}/{g['mode']}": {
            k: g[k] for k in ("scored", "base_rate", *(f"{w}_{m}" for w in WORDINGS for m in ("auc", "brier")))
        }
        for g in summary.get("factory", [])
        if g["scored"]
    }
    return out


BUSY = 4  # another scoring is at work on this folder: nothing was read and nothing written


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--samples", type=Path, required=True, help="the samples folder: results/ is read from it")
    ap.add_argument("--data", type=Path, help="the folder of the built sets (default: the samples folder's parent)")
    ap.add_argument("--out", type=Path, help="where to write (default: <samples>/fold)")
    ap.add_argument("--factory", type=Path, help="halo-factory's answers, read only (default: <data>/factory/runs)")
    a = ap.parse_args()
    data = a.data or a.samples.parent
    out = a.out or a.samples / "fold"
    # One scoring of a folder at a time. The service starts one every ten minutes and waits for its own, but one it
    # started before a restart goes on without it: on 2026-12-04 three ran at once on the same files, each slower
    # for the others, and the scores were half an hour old.
    lock = a.samples / "state" / "fold.lock" if a.out is None else out.with_name(out.name + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("w") as held:
        try:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            print(json.dumps({"busy": "another scoring is at work on this folder"}))
            return BUSY
        got = fold(a.samples, data, out, a.factory)
    print(json.dumps({k: v for k, v in got.items() if k != "summary"} | {"headline": headline(got["summary"])}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
