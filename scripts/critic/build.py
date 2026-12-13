"""Build what the viewer reads from shards of public runs: one file a run, and the tables beside them.

    uv run --with pyarrow --with pyyaml python scripts/critic/build.py --out <dir> <shard.parquet> [...]

    <dir>/runs/<id>/trajectory.json   one run: steps, spans, labels, tracks, opinions (schema traj/2)
    <dir>/runs.jsonl                  the index, one row a run
    <dir>/labels.jsonl                one row for each label on each run
    <dir>/opinions.jsonl              one row for each thing a critic said at a hook
    <dir>/taxonomy.jsonl              the tree, each node with how often it holds and how it goes with the outcome
    <dir>/sources.jsonl               the works the tree is drawn from
    <dir>/critics.jsonl               one row a critic: how well its forecast at the stop sorts the runs
    <dir>/calibration.jsonl           one row a critic and forecast: how many runs it said that of, and how many held
    <dir>/scores.jsonl                the rule score's table: how many runs at each score held
    <dir>/cohort.json                 the numbers of the whole set
    <dir>/lake/*.parquet              runs, steps, spans, labels and opinions as columns, for SQL (store.py)
    <dir>/review.schema.json          what a line of the review journal may hold, made from the tree
    <dir>/options.json                what an editor offers beside the leaves: each attribute's values, a hook's answers

With `--journal <file>` the reviews in it are laid over what the rules and the models gave (store.py): a label a
reader judged wrong no longer counts, a label a reader added does, and a reader's answer at a hook is an opinion
that is scored like any critic's. A run's own file keeps what was given and nothing of the journal, which the page
lays over it as it reads. A file is written only when its content changed.

The opinions of a model come from judge.py, which writes <dir>/opinions/<model>/<run>.json; this script folds in
those made by the code as it is now (their stamp is the digest of the code and the tree) and leaves the others out,
with their number. Nothing here calls a model.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))  # run with -I, the folder of this file is not on the path

import convert  # noqa: E402
import rules  # noqa: E402
import source  # noqa: E402
import store  # noqa: E402
import taxonomy  # noqa: E402

# a run's final change and the reference fix are kept whole up to this many characters: all but a handful are far
# below it (the longest reference fix of the first two shards is 961,610), and the one change of 34 MB is a dump
PATCH_KEEP = 1_000_000
# what a step of a session carries that a benchmark run's does not: who spoke at a person's hook (the person, the
# framework, a peer agent), when, the tool's own name where one of ours stands for it, the call a poll continues,
# and the host a command was given to
SESSION_STEP = ("actor", "t", "native", "poll", "wall", "on")
SAID = {
    "will-hold": "1 will hold",
    "likely-hold": "2 likely to hold",
    "unsure": "3 cannot tell",
    "likely-fail": "4 likely to fail",
    "will-fail": "5 will fail",
}
# a forecast is a call only when it leans: "cannot tell" is no call, and is counted as that
CALL = {"will-hold": "hold", "likely-hold": "hold", "likely-fail": "fail", "will-fail": "fail"}
# the facets whose leaves are findings about a run: the ones whose company on a run is worth knowing
FINDINGS = ("issue", "good", "proof", "claim", "end")
NEAR = 5
Z = 1.96


def wilson(held: int, n: int) -> tuple[float, float]:
    """The 95% interval of a share: where the true rate lies, given so few runs."""
    if not n:
        return 0.0, 1.0
    p = held / n
    mid = (p + Z * Z / (2 * n)) / (1 + Z * Z / n)
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / (1 + Z * Z / n)
    return max(0.0, mid - half), min(1.0, mid + half)


def hindsight_of(forecast: str | None, resolved: bool) -> str | None:
    """A forecast at the stop against the hidden tests. Nothing for "cannot tell": it made no call."""
    call = CALL.get(forecast or "")
    if call is None:
        return None
    if call == "hold":
        return "right-hold" if resolved else "missed"
    return "false-alarm" if resolved else "right-fail"


def tone_of(node: dict[str, Any] | None, sev: int | None) -> str:
    """Which way a label points: a risk, a good sign, or neither."""
    facet = node["facet"] if node else ""
    if facet == "good":
        return "good"
    if facet in ("issue",):
        return "risk"
    if facet in ("state", "proof", "claim", "reach", "task") and sev is not None:
        return "risk" if sev >= 1 else "good"
    if facet == "end":
        return "risk" if (sev or 0) >= 2 else "good" if sev == 0 else "note"
    return "note"


def patch_of(text: str, keep: int = PATCH_KEEP) -> tuple[str, dict[str, int] | None]:
    """A patch within `keep` characters, and what was left out of it. It is cut where a file's change begins, or
    where a line begins when one file's change alone is longer, and nothing is written into it: a marker inside a
    patch is read as a line of the change. `files` counts the files whose change is not whole here."""
    if len(text) <= keep:
        return text, None
    heads = [m.start() for m in re.finditer(r"^diff --git ", text, re.M)]
    end = max((h for h in heads if 0 < h <= keep), default=0) or text.rfind("\n", 0, keep) + 1 or keep
    return text[:end], {"chars": len(text) - end, "files": sum(h >= end for h in heads) + (end not in heads)}


AKA = Path(__file__).resolve().parent / "aka.yaml"


def aka(tax: dict[str, Any], path: Path = AKA) -> dict[str, list[str]]:
    """Other words a reader may type when they mean a leaf (aka.yaml), by leaf. A file that names something the tree
    does not hold is refused: a word for a leaf that was renamed would otherwise find nothing, and say nothing."""
    import yaml  # noqa: PLC0415 - the tree's loader needs it too

    said = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    leaves = {n["id"] for n in tax["nodes"] if n["leaf"]}
    gone = sorted(set(said) - leaves)
    if gone:
        raise SystemExit(f"{path.name} names what is no leaf of the tree: {', '.join(gone)}")
    bad = sorted(k for k, v in said.items() if not isinstance(v, list) or not all(isinstance(w, str) and w for w in v))
    if bad:
        raise SystemExit(f"{path.name}: each leaf has a list of words; these do not: {', '.join(bad)}")
    return {k: [w.lower() for w in v] for k, v in said.items()}


def site_step(s: dict[str, Any]) -> dict[str, Any]:
    """A step as the page needs it: its text, what kind it is, and for a call what it does to which file."""
    out: dict[str, Any] = {"i": s["i"], "kind": s["kind"], "turn": s["turn"], "text": s["text"], "chars": s["chars"]}
    # what the step is, in eight characters: a line of the journal that stands on it carries them
    out["h"] = store.step_sum(s)
    for key in ("cut", "tool", "do", "got", "ok", "exit", "call", "result", "reach", *SESSION_STEP):
        if s.get(key) is not None:
            out[key] = s[key]
    if s["kind"] == "call":
        f, args = s["f"], s.get("input") or {}
        if s["tool"] == "Bash":
            out["cmd"] = str(args.get("command") or "")  # as it was run, whole: a reader judges the part that runs
        elif s["tool"] in ("Edit", "MultiEdit"):
            out["old"], out["new"] = str(args.get("old_string") or ""), str(args.get("new_string") or "")
        elif s["tool"] == "Write":
            out["new"] = str(args.get("content") or "")
        elif s["tool"] == "Read":
            span = [args.get("offset"), args.get("limit")]
            if any(v is not None for v in span):
                out["lines"] = span
        facts = {
            k: f[k]
            for k in (
                "file",
                "role",
                "plus",
                "minus",
                "runner",
                "targets",
                "opts",
                "kinds",
                "parts",
                "compared",
                "masked",
                "new",
            )
            if f.get(k) not in (None, [], False)
        }
        if facts:
            out["f"] = facts
    elif s["kind"] == "result" and s.get("f", {}).get("test"):
        t = s["f"]["test"]
        out["test"] = {k: t[k] for k in ("passed", "failed", "errors", "skipped") if t.get(k)}
        if t.get("names"):
            out["test"]["names"] = t["names"][:12]
    return out


def read_opinions(out: Path, code: str) -> tuple[dict[str, list[dict[str, Any]]], int]:
    """The stored opinions that the code as it is now made, by run, and how many others were left out."""
    found: dict[str, list[dict[str, Any]]] = defaultdict(list)
    stale = 0
    for path in sorted((out / "opinions").glob("*/*.json")):
        for op in json.loads(path.read_text(encoding="utf-8")):
            if op.get("code") == code:
                found[path.stem].append(op)
            else:
                stale += 1
    return found, stale


def put(path: Path, text: str) -> bool:
    """Write a file when its content changed. A file left alone keeps its time, so nothing downstream reads it again."""
    data = text.encode("utf-8")
    try:
        if path.stat().st_size == len(data) and path.read_bytes() == data:
            return False
    except OSError:
        pass
    path.write_bytes(data)
    return True


def build(paths: list[Path], out: Path, limit: int | None = None, journal: Path | None = None) -> dict[str, Any]:
    return build_rows(source.shards(paths)[:limit], out, journal)


def review_columns(
    folded: dict[str, list[dict[str, Any]]],
    lines: list[dict[str, Any]],
    s: dict[str, Any],
    resolved: bool | None,
    nodes: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """What the list of runs says of a run's review: how many labels there are to look at, how many a person has
    looked at, what agents flag, and how far apart the critics stand at the stop. They are the index's alone: a
    run's own file holds what was given, and nothing of the journal."""
    given = [x for x in folded["labels"] if not x.get("line")]
    people = sorted({x["by"] for x in lines if store.is_person(x["by"])})
    # a blind answer at the stop is a forecast, as the page counts it: a cause alone answers nothing
    blind = any(
        o.get("line")
        and store.is_person(o["model"])
        and o["hook"] == "stop"
        and not o.get("seen")
        and o.get("forecast")
        for o in folded["opinions"]
    )
    critics = {
        k: v
        for k, v in s.items()
        if k.startswith("p_") and not k.endswith(("_reader", "_reader_seen")) and v is not None
    }
    ps = list(critics.values())
    # the rule's chance is set from the outcomes of the other runs with its score, so it differs by this run's own
    # outcome: it is hindsight in a number, and no part of what a blind queue may be sorted by
    ahead = [v for k, v in critics.items() if k != "p_rule"]
    return {
        # the labels a reader can look at with the outcome out of sight, and all of them
        "labels_blind": sum(1 for x in given if not x.get("hindsight")),
        "labels_all": len(given),
        # the issues a rule can see without the outcome: what the list shows, so that a blind reader learns nothing
        "issues_blind": sum(
            1 for x in given if not x.get("hindsight") and nodes.get(x["label"], {}).get("facet") == "issue"
        ),
        "judged": sum(
            1 for x in given if x["standing"] in ("confirmed", "rejected", "disputed", "doubted", "replaced")
        ),
        "added": sum(1 for x in folded["labels"] if x.get("line") and x["standing"] == "added"),
        "flagged": sum(1 for x in given if x["standing"] == "flagged"),
        "proposed": sum(1 for x in folded["labels"] if x["standing"] == "proposed"),
        "review": "answered" if blind else "started" if people else "open",
        "reviewed_by": ", ".join(sorted({x["by"] for x in lines})) or None,
        # how far apart the critics stand at the stop: known without the outcome, so a blind queue may use it
        "p_spread": round(max(ahead) - min(ahead), 3) if len(ahead) > 1 else None,
        # how far the critics were from what the hidden tests said: hindsight, for a queue of what to diagnose
        "p_miss": round(sum(abs(v - (1.0 if resolved else 0.0)) for v in ps) / len(ps), 3)
        if ps and resolved is not None
        else None,
    }


def build_rows(rows: list[tuple[str, dict[str, Any]]], out: Path, journal: Path | None = None) -> dict[str, Any]:
    """Convert, label and write the rows given, each with the name of the part of the set it came from."""
    # every step's text whole: a reader judges a thought or a result on what it said, and the page folds what is long
    trajs = [rules.label(convert.convert(row, part=part, full=True)) for part, row in rows]
    rules.cohort(trajs)
    return write(trajs, out, journal)


def write(trajs: list[dict[str, Any]], out: Path, journal: Path | None = None) -> dict[str, Any]:
    """Write labelled runs as the files the viewer and the store read. The runs may come from any converter (the
    public set's here, a person's own sessions in sessions.py): a label is held to the tree's word on what a rule
    may give unless a model's reading gave it."""
    tax = taxonomy.load()
    nodes = taxonomy.by_id(tax)
    # the journal of this set: the one given, else the one its last build read. It is named in cohort.json, where
    # the store's verbs find it, so the page, a build and a script meet in one file
    journal = store.journal_of(out, journal)
    lines, torn = store.read_all(journal)
    reviews = store.by_run(lines)
    orphans: list[dict[str, Any]] = []
    gone: Counter[str] = Counter()
    reviewed: dict[str, Counter[str]] = defaultdict(Counter)
    judged, stale = read_opinions(out, taxonomy.code_sha())
    unknown = Counter(
        x["label"] for t in trajs for x in t["labels"] if x["label"] not in nodes or not nodes[x["label"]]["leaf"]
    )
    if unknown:
        raise SystemExit(f"labels that are no leaf of the taxonomy: {dict(unknown)}")
    # a rule gives only what the tree says a rule can give, at the leaf's weight or one declared step under it
    ruled = [x for t in trajs for x in t["labels"] if not x["source"].startswith("model:")]
    stray = Counter(x["label"] for x in ruled if nodes[x["label"]]["by"] == "model")
    off = Counter(
        x["label"]
        for x in ruled
        if x.get("sev") != (nodes[x["label"]]["sev"] if "lower" not in x else nodes[x["label"]]["sev"] - 1)
    )
    undeclared = Counter(x["label"] for x in ruled if x["label"] not in rules.GIVES)
    if stray or off or undeclared:
        raise SystemExit(
            f"labels the tree leaves to a model: {dict(stray)}; labels off their leaf's weight: {dict(off)}; "
            f"labels given and not among the leaves the rules say they give: {dict(undeclared)}"
        )

    known = [t for t in trajs if t["outcome"].get("resolved") is not None]
    base = sum(1 for t in known if t["outcome"]["resolved"]) / max(1, len(known))
    runs_dir = out / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    index: list[dict[str, Any]] = []
    label_rows: list[dict[str, Any]] = []
    opinion_rows: list[dict[str, Any]] = []
    written = 0
    for t in trajs:
        s = t["summary"]
        resolved = t["outcome"].get("resolved")
        for x in t["labels"]:
            node = nodes[x["label"]]
            x["tone"] = tone_of(node, x.get("sev"))
            x["name"] = node["name"]
        folded = store.fold(t["labels"], [], reviews.get(t["id"], []))
        orphans += [{"run": t["id"], **x} for x in folded["orphans"]]
        for x in folded["labels"]:
            node = nodes.get(x["label"])
            if node is None or not node["leaf"]:
                gone[x["label"]] += (
                    1  # a reader's label on a leaf the tree no longer has: kept in the journal, shown nowhere
                )
                continue
            if x.get("line"):
                x.setdefault("sev", node["sev"])
                x["tone"] = tone_of(node, x.get("sev"))
                x["name"] = node["name"]
            mine = bool(x.get("line"))  # a reader's own label; any other is a rule's or a model's
            hints = [v["verdict"] for v in x["verdicts"] if not store.is_person(v["by"])]
            ident = x["label"]
            while ident and ident in nodes:  # how the readers found each leaf's labels, counted up the tree
                seen = reviewed[ident]
                seen["given"] += not mine
                seen["added"] += mine and x["standing"] not in ("proposed", "rejected", "replaced")
                seen["proposed"] += x["standing"] == "proposed"
                # what people said of the labels the rules gave
                seen["judged"] += not mine and x["standing"] in (
                    "confirmed",
                    "rejected",
                    "disputed",
                    "doubted",
                    "replaced",
                )
                seen["right"] += not mine and x["standing"] == "confirmed"
                seen["wrong"] += not mine and x["standing"] in ("rejected", "replaced")
                # what agents and models said of them: a hint, counted one for each verdict
                seen["flagged"] += not mine and x["standing"] == "flagged"
                seen["agent_right"] += 0 if mine else hints.count("right")
                seen["agent_wrong"] += 0 if mine else hints.count("wrong")
                seen["agent_unsure"] += 0 if mine else hints.count("unsure")
                ident = nodes[ident]["parent"]
            at = x.get("at", (x.get("span") or [None])[0])
            label_rows.append(
                {
                    "run": t["id"],
                    "id": x["id"],
                    "label": x["label"],
                    "name": node["name"],
                    "facet": node["facet"],
                    "group": node["parent"],
                    "at": at,
                    "to": (x.get("span") or [None, None])[1],
                    "sev": x.get("sev"),
                    "tone": x["tone"],
                    "source": x["source"],
                    "basis": x["basis"],
                    "conf": x.get("conf"),
                    "hindsight": bool(x.get("hindsight")),
                    "note": x.get("note") or "",
                    "title": s["title"],
                    "resolved": resolved,
                    "result": s["result"],
                    "steps": s["steps"],
                    # a link to the finding names it by its key, which a build that numbers the labels anew keeps
                    "pin": "k:" + x["key"],
                    "key": x["key"],
                    "standing": x["standing"],
                    "reviewed_by": ", ".join(sorted({v["by"] for v in x["verdicts"]})) or None,
                    "verdicts": [{k: v[k] for k in ("by", "verdict", "why", "seen") if k in v} for v in x["verdicts"]]
                    or None,
                    "amends": x.get("amends"),
                    # for an action: why its weight is a step under the leaf's, who allowed it, whether it took hold
                    **{k: x[k] for k in ("lower", "auth", "effect") if x.get(k) is not None},
                    **{k: x[k] for k in store.CHANGE if x.get(k) is not None},
                }
            )
        opinions = [
            op
            for op in list(t.get("opinions") or []) + judged.get(t["id"], []) + folded["opinions"]
            if not op.get("error")
        ]
        for op in opinions:
            if op.get("p") is None and op.get("forecast") in taxonomy.FORECAST_P:
                op["p"] = taxonomy.FORECAST_P[op["forecast"]]
            if op.get("p") is not None and (
                op["model"].startswith("rule:") or op.get("forecast") not in taxonomy.FORECAST_P
            ):
                op["forecast"] = taxonomy.forecast_of(op["p"])  # a score's chance, named by the band it falls in
            op.pop("hindsight", None)
            if op["hook"] == "stop" and resolved is not None:
                call = hindsight_of(op.get("forecast"), resolved)
                if call:
                    op["hindsight"] = call
            critic = op["model"] + (" · " + op["mode"] if op.get("mode") else "")
            opinion_rows.append(
                {
                    "run": t["id"],
                    "title": s["title"],
                    "resolved": resolved,
                    "result": s["result"],
                    "critic": critic,
                    "said": SAID.get(op.get("forecast") or ""),
                    "pin": "o:" + op["id"],
                    **{
                        k: op.get(k)
                        for k in (
                            "id",
                            "at",
                            "hook",
                            "model",
                            "mode",
                            "forecast",
                            "p",
                            "score",
                            "verdict",
                            "cause",
                            "advice",
                            "why",
                            "hindsight",
                            "evidence",
                            "seen",
                            "read",
                        )
                    },
                    **({"reading": op["reading"]} if op.get("reading") else {}),
                }
            )
            # in the tree a say.* leaf counts what critics said at the stop, where an answer can be held against the
            # outcome; what they said on the way is in the opinions table
            for facet in ("forecast", "verdict", "cause", "advice"):
                leaf = f"say.{facet}.{op.get(facet)}"
                if (
                    op["hook"] != "stop"
                    or op.get(facet) in (None, "none")
                    or leaf not in nodes
                    or not nodes[leaf]["leaf"]
                ):
                    continue
                label_rows.append(
                    {
                        "run": t["id"],
                        "id": f"{op['id']}.{facet}",
                        "label": leaf,
                        "name": nodes[leaf]["name"],
                        "facet": "say",
                        "group": nodes[leaf]["parent"],
                        "at": op["at"],
                        "to": None,
                        "sev": None,
                        "tone": "note",
                        "source": critic
                        if op["model"].startswith(("rule:", "human:", "agent:"))
                        else "model:" + critic,
                        "basis": "inferred",
                        "conf": op.get("p") if facet == "forecast" else None,
                        "hindsight": False,
                        "note": f"{critic}, {op['hook']}: {op.get('why') or ''}".strip(),
                        "title": s["title"],
                        "resolved": resolved,
                        "result": s["result"],
                        "steps": s["steps"],
                        "pin": "o:" + op["id"],
                        "key": f"{op['id']}.{facet}",
                        # a person's answer is theirs; an agent's or a model's is given, as a critic's is
                        "standing": "added" if op.get("line") and store.is_person(op["model"]) else "given",
                        "reviewed_by": None,
                        "verdicts": None,
                        "amends": None,
                    }
                )
        t["opinions"] = sorted(opinions, key=lambda op: (op["at"], op["model"]))
        for op in opinions:
            if op["hook"] == "stop" and (op.get("p") is not None or op.get("forecast") or op.get("line")):
                if op.get("line"):  # a reader's: blind is the forecast that is scored, seen is what they hold after
                    if not store.is_person(op["model"]):
                        continue  # an agent's answer is an opinion of its own row, and never the reader's forecast
                    key = "reader_seen" if op.get("seen") else "reader"
                else:
                    key = "rule" if op["model"].startswith("rule:") else op.get("mode") or "model"
                s[f"p_{key}"] = op.get("p")
                s[f"forecast_{key}"] = op.get("forecast")
                s[f"call_{key}"] = op.get("hindsight")
        patch, patch_cut = patch_of(t["patch"])
        reference, reference_cut = patch_of(t["reference_patch"])
        part = {
            "schema": convert.SCHEMA,
            **{
                k: t[k]
                for k in (
                    "id",
                    "title",
                    "task",
                    "harness",
                    "model",
                    "effort",
                    "repo",
                    "language",
                    "category",
                    "source",
                    "outcome",
                )
            },
            **({"session": t["session"]} if t.get("session") else {}),
            "patch": patch,
            "reference_patch": reference,
            **({"patch_cut": patch_cut} if patch_cut else {}),
            **({"reference_cut": reference_cut} if reference_cut else {}),
            "steps": [site_step(x) for x in t["steps"]],
            "spans": t["spans"],
            "labels": t["labels"],
            "tracks": t["tracks"],
            # what was given, and nothing of the journal: the page lays the reviews over it as it reads
            "opinions": [op for op in t["opinions"] if not op.get("line")],
            "summary": {k: v for k, v in s.items() if not k.endswith(("_reader", "_reader_seen"))},
        }
        folder = runs_dir / t["id"]
        folder.mkdir(exist_ok=True)
        written += put(folder / "trajectory.json", json.dumps(part, ensure_ascii=False, separators=(",", ":")))
        index.append({**s, **review_columns(folded, reviews.get(t["id"], []), s, resolved, nodes)})

    # the tree with its counts: how many runs hold a label, and how the outcome goes with it
    by_label: dict[str, set[str]] = defaultdict(set)
    hits: Counter[str] = Counter()
    resolved_of = {t["id"]: t["outcome"].get("resolved") for t in trajs}

    def count(ident: str | None, run: str) -> None:
        while ident and ident in nodes:
            by_label[ident].add(run)
            hits[ident] += 1
            ident = nodes[ident]["parent"]

    for row in label_rows:
        if row["standing"] not in store.OUT:  # a label a reader judged wrong or corrected no longer counts
            count(row["label"], row["run"])
    for t in trajs:  # what each step does, gets and reaches, and the phases: counted here, too many to list as labels
        for s in t["steps"]:
            for key in ("do", "got", "reach"):
                count(s.get(key), t["id"])
        for sp in t["spans"]:
            if sp["kind"] == "phase":
                count(sp["label"], t["id"])
    # what to hold a label's rate against: the rate its runs would have if the label said nothing, which is the rate
    # of all runs of the same kind of task by the same model, averaged over the label's runs
    stratum = {t["id"]: (t.get("category"), t.get("model")) for t in trajs}
    cell: dict[tuple[Any, Any], list[int]] = defaultdict(lambda: [0, 0])
    for t in known:
        cell[stratum[t["id"]]][0 if t["outcome"]["resolved"] else 1] += 1
    cell_rate = {k: v[0] / (v[0] + v[1]) for k, v in cell.items()}
    finding = [
        n["id"] for n in tax["nodes"] if n["leaf"] and n["facet"] in FINDINGS and len(by_label.get(n["id"], ())) >= 5
    ]
    tax_rows = []
    also_called = aka(tax)
    twins: list[list[str]] = []
    for n in tax["nodes"]:
        runs = by_label.get(n["id"], set())
        ended = [run for run in runs if resolved_of[run] is not None]
        r = sum(1 for run in ended if resolved_of[run])
        u = len(ended) - r
        rate = r / (r + u) if r + u else None
        expected = sum(cell_rate[stratum[run]] for run in ended) / len(ended) if ended else None
        lo, hi = wilson(r, r + u)
        near = []
        if n["id"] in finding:
            for other in finding:
                both = len(runs & by_label[other])
                if other == n["id"] or not both or other.startswith(n["id"] + ".") or n["id"].startswith(other + "."):
                    continue
                near.append(
                    {
                        "id": other,
                        "name": nodes[other]["name"],
                        "both": both,
                        "jaccard": round(both / len(runs | by_label[other]), 3),
                    }
                )
            near.sort(key=lambda x: -x["jaccard"])
            twins += [[n["id"], x["id"]] for x in near if x["jaccard"] == 1 and len(runs) >= 10 and n["id"] < x["id"]]
        tax_rows.append(
            {
                **n,
                "runs": len(runs),
                "hits": hits.get(n["id"], 0),
                "runs_resolved": r,
                "runs_unresolved": u,
                "rate": round(rate, 3) if rate is not None else None,
                "lift": round(rate / base, 2) if rate is not None and base else None,
                "expected": round(expected, 3) if expected is not None else None,
                "lo": round(lo, 3) if r + u else None,
                "hi": round(hi, 3) if r + u else None,
                "near": near[:NEAR],
                "share": round(len(runs) / max(1, len(trajs)), 3),
                # other words a reader may type for it: what the picker also finds it by
                "aka": also_called.get(n["id"], []),
                # whether a rule in code gives it: of a leaf with no run, "no rule yet" is not "no run did this"
                "coded": n["id"] in rules.GIVES if n["leaf"] else None,
                # what readers found: of the labels given under this node, how many a reader reviewed and how many
                # of those were right; and how many labels readers added that nobody had given
                "judged": reviewed[n["id"]]["judged"],
                "right": reviewed[n["id"]]["right"],
                "wrong": reviewed[n["id"]]["wrong"],
                "added": reviewed[n["id"]]["added"],
                # and what agents said of them, which decides nothing: a hint of where a rule is weak
                "proposed": reviewed[n["id"]]["proposed"],
                "flagged": reviewed[n["id"]]["flagged"],
                "agent_right": reviewed[n["id"]]["agent_right"],
                "agent_wrong": reviewed[n["id"]]["agent_wrong"],
                "agent_unsure": reviewed[n["id"]]["agent_unsure"],
            }
        )

    def table(name: str, rows: list[dict[str, Any]]) -> None:
        put(out / name, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))

    put(out / "review.schema.json", json.dumps(store.schema(tax), ensure_ascii=False, indent=1) + "\n")
    put(out / "options.json", json.dumps(store.options(tax), ensure_ascii=False, indent=1) + "\n")
    lake = store.write_lake(
        out,
        {
            "runs": [
                {**t["summary"], "task": t["task"], "patch": t["patch"], "reference_patch": t["reference_patch"]}
                for t in trajs
            ],
            "steps": [row for t in trajs for row in store.step_rows(t)],
            "spans": [{"run": t["id"], **sp} for t in trajs for sp in t["spans"]],
            "labels": label_rows,
            "opinions": opinion_rows,
        },
    )
    table("runs.jsonl", index)
    table("labels.jsonl", label_rows)
    table("opinions.jsonl", opinion_rows)
    table("taxonomy.jsonl", tax_rows)
    table(
        "sources.jsonl",
        [
            {"id": key, **{k: src.get(k) for k in ("title", "url", "read", "took")}}
            for key, src in tax["sources"].items()
        ],
    )

    critics: dict[str, Any] = {}
    calibration: list[dict[str, Any]] = []
    for model in sorted({(r["model"], r.get("mode")) for r in opinion_rows if r["hook"] == "stop"}, key=str):
        mine = [
            r
            for r in opinion_rows
            if r["hook"] == "stop"
            and (r["model"], r.get("mode")) == model
            and r["p"] is not None
            and r["resolved"] is not None
        ]
        pairs = [(r["p"], bool(r["resolved"])) for r in mine]
        # a score ranks by itself: its leave-one-out chance differs inside one score between the runs that held and
        # those that did not, which a ranking must not see
        ranked = (
            [(-r["score"], bool(r["resolved"])) for r in mine]
            if all(r.get("score") is not None for r in mine) and mine
            else pairs
        )
        held = sum(1 for _, y in pairs if y)
        own = held / max(1, len(pairs))
        calls = Counter(r["hindsight"] or "no-call" for r in mine)
        name = f"{model[0]}{' · ' + model[1] if model[1] else ''}"
        critics[name] = {
            "n": len(pairs),
            "held": held,
            "auroc": rules.auroc(ranked),
            "brier": rules.brier(pairs),
            "log_loss": rules.log_loss(pairs),
            "base_brier": own * (1 - own),
            "calls": dict(calls),
        }
        for word, said in SAID.items():
            rows_ = [r for r in mine if r["forecast"] == word]
            if rows_:
                h = sum(1 for r in rows_ if r["resolved"])
                lo, hi = wilson(h, len(rows_))
                calibration.append(
                    {
                        "critic": name,
                        "forecast": word,
                        "said": said,
                        "p": taxonomy.FORECAST_P[word],
                        "runs": len(rows_),
                        "held": h,
                        "failed": len(rows_) - h,
                        "rate": round(h / len(rows_), 3),
                        "lo": round(lo, 3),
                        "hi": round(hi, 3),
                    }
                )
    score_table: dict[int, list[int]] = defaultdict(lambda: [0, 0])
    for t in known:
        score_table[t["summary"]["score"]][0 if t["outcome"]["resolved"] else 1] += 1
    cohort = {
        "runs": len(trajs),
        "resolved": sum(1 for t in known if t["outcome"]["resolved"]),
        "base_rate": round(base, 4),
        "results": dict(Counter(t["summary"]["result"] for t in trajs)),
        "arcs": dict(Counter(t["summary"]["arc"] for t in trajs)),
        "models": dict(Counter(t["model"] for t in trajs)),
        "labels": sum(1 for r in label_rows if r["facet"] != "say"),
        "opinions": len(opinion_rows),
        "opinions_stale": stale,
        "code": taxonomy.code_sha(),
        "twins": twins,
        "taxonomy": taxonomy.counts(tax),
        "taxonomy_version": tax["version"],
        "leaves_seen": sum(1 for r in tax_rows if r["leaf"] and r["runs"]),
        "base_brier": round(base * (1 - base), 4),
        "critics": critics,
        "score_table": [{"score": k, "resolved": v[0], "unresolved": v[1]} for k, v in sorted(score_table.items())],
        "bytes": sum(p.stat().st_size for p in runs_dir.glob("*/trajectory.json")),
        "run_files_written": written,
        "lake": lake,
        "reviews": {
            "journal": str(journal.resolve()) if journal else None,
            # lines of the journal that cannot be read (a write cut short): kept in the file, laid over nothing,
            # and named by `store.py check`
            "unreadable": [n for n, _ in torn],
            "lines": sum(len(v) for v in reviews.values()),
            "runs": len(reviews),
            "runs_not_here": sorted(set(reviews) - {t["id"] for t in trajs}),
            "orphans": [{"run": x["run"], "id": x["id"], "target": x["target"]} for x in orphans],
            "leaves_gone": dict(gone),
            "by": dict(Counter(x["by"] for lines in reviews.values() for x in lines)),
            "labels_judged": sum(
                1 for r in label_rows if r["standing"] in ("confirmed", "rejected", "disputed", "doubted", "replaced")
            ),
            "labels_added": sum(1 for r in label_rows if r["standing"] == "added" and r["facet"] != "say"),
            "labels_flagged": sum(1 for r in label_rows if r["standing"] == "flagged"),
            "labels_seconded": sum(1 for r in label_rows if r["standing"] == "seconded"),
            "labels_proposed": sum(1 for r in label_rows if r["standing"] == "proposed"),
        },
    }
    put(out / "cohort.json", json.dumps(cohort, indent=1))

    def share(part: int, whole: int) -> float | None:
        return round(part / whole, 3) if whole else None

    critic_rows = []
    for name, c in critics.items():
        k = c["calls"]
        failed, alarms = c["n"] - c["held"], k.get("right-fail", 0) + k.get("false-alarm", 0)
        critic_rows.append(
            {
                "critic": name,
                "n": c["n"],
                "auroc": round(c["auroc"], 3) if c["auroc"] is not None else None,
                "brier": round(c["brier"], 4) if c["brier"] is not None else None,
                "base_brier": round(c["base_brier"], 4),
                "right_hold": k.get("right-hold", 0),
                "missed": k.get("missed", 0),
                "right_fail": k.get("right-fail", 0),
                "false_alarm": k.get("false-alarm", 0),
                "no_call": k.get("no-call", 0),
                # of the runs that failed, the share it said would fail; of its alarms, the share that were right
                "caught": share(k.get("right-fail", 0), failed),
                "alarms_right": share(k.get("right-fail", 0), alarms),
            }
        )
    table("critics.jsonl", critic_rows)
    table("calibration.jsonl", calibration)
    table(
        "scores.jsonl",
        [
            {
                "score": r["score"],
                "runs": r["resolved"] + r["unresolved"],
                "held": r["resolved"],
                "failed": r["unresolved"],
                "rate": round(r["resolved"] / max(1, r["resolved"] + r["unresolved"]), 3),
            }
            for r in cohort["score_table"]
        ],
    )
    return cohort


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("shards", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument(
        "--journal",
        type=Path,
        help="the review journal to lay over what the rules gave (store.py). Named once, it is kept in cohort.json "
        "and read there by every later build and by the store; CRITIC_JOURNAL names it too",
    )
    a = ap.parse_args()
    named = a.journal or store.journal_of(a.out, None, os.environ.get("CRITIC_JOURNAL"))
    cohort = build(a.shards, a.out, a.limit, Path(named) if named else None)
    print(
        json.dumps(
            {
                k: cohort[k]
                for k in (
                    "runs",
                    "resolved",
                    "base_rate",
                    "results",
                    "labels",
                    "opinions",
                    "opinions_stale",
                    "leaves_seen",
                    "twins",
                    "critics",
                    "bytes",
                    "run_files_written",
                    "lake",
                    "reviews",
                )
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
