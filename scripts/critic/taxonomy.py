"""Read taxonomy.yaml into a flat list of nodes, and check it.

    uv run --with pyyaml python tools/traj/taxonomy.py --check
    uv run --with pyyaml python tools/traj/taxonomy.py --jsonl out/taxonomy.jsonl

A node: {id, parent, facet, part, shape, name, def, depth, leaf, unit, choice, by, at, sev, advice, src, rule, question, note,
also}. `also` is on a branch: the leaves written elsewhere that a reader would look for under it.
A leaf's id is its path (`issue.process.check.stale`). The file's leaf tables are rows of
`id | name | by | at | sev | advice | definition | sources | rule`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import yaml

HERE = Path(__file__).parent
FILE = HERE / "taxonomy.yaml"
BY = {"rule", "model", "both", "data", "hindsight"}
AT = {"pre", "post", "stop", "user", "run"}
PARTS = ("describe", "track", "judge", "decide")
# facets that say what happened and where the run stands: they carry no weight of their own
NEUTRAL = ("do", "got", "reach", "task", "user", "phase", "state", "spec")
# words that mean a leaf reads the outcome, so that it can be given only in hindsight
OUTCOME = ("hidden tests pass", "hidden tests fail", "reference fix", "not resolved", "other runs of")


# a forecast is a band of chance (say.forecast); the number kept for it is the middle of its band
FORECAST_P = {"will-hold": 0.92, "likely-hold": 0.75, "unsure": 0.5, "likely-fail": 0.25, "will-fail": 0.08}
# what a critic's prompt and a run's labels are made by: an opinion is current only while these are as they were
MADE_BY = ("convert.py", "rules.py", "judge.py", "taxonomy.py", "taxonomy.yaml")


class TaxonomyError(ValueError):
    pass


def code_sha() -> str:
    """A short digest of the code and the tree that make the labels and the prompts."""
    h = hashlib.sha256()
    for name in MADE_BY:
        h.update((HERE / name).read_bytes())
    return h.hexdigest()[:12]


def forecast_of(p: float) -> str:
    """The band a chance falls in."""
    return (
        "will-hold"
        if p >= 0.85
        else "likely-hold"
        if p >= 0.65
        else "unsure"
        if p >= 0.35
        else "likely-fail"
        if p >= 0.15
        else "will-fail"
    )


def _rows(table: str, where: str) -> list[dict[str, Any]]:
    out = []
    for n, line in enumerate(table.splitlines(), 1):
        if not line.strip():
            continue
        cells = [c.strip() for c in line.split("|")]
        if len(cells) != 9:
            raise TaxonomyError(f"{where}, row {n}: {len(cells)} cells, and a row has 9: {line.strip()[:80]}")
        ident, name, by, at, sev, advice, text, src, rule = cells
        if not ident or not name or not text:
            raise TaxonomyError(f"{where}, row {n}: an id, a name and a definition are required")
        out.append(
            {
                "id": ident,
                "name": name,
                "by": by or None,
                "at": at.split() if at else [],
                "sev": int(sev) if sev else None,
                "advice": advice or None,
                "def": text,
                "src": src.split() if src else [],
                "rule": rule or None,
            }
        )
    return out


def _walk(
    node: dict[str, Any], parent: str | None, facet: dict[str, Any], depth: int, out: list[dict[str, Any]]
) -> None:
    ident = node["id"] if parent is None else f"{parent}.{node['id']}"
    out.append(
        {
            "id": ident,
            "parent": parent,
            "facet": facet["id"],
            "part": facet.get("part"),
            "shape": facet.get("shape"),
            "name": node["name"],
            "def": node.get("def") or node.get("question") or "",
            "depth": depth,
            "leaf": False,
            "unit": facet.get("unit"),
            "choice": facet.get("choice"),
            "by": node.get("by") or (facet.get("by") if depth == 0 else None),
            "at": [],
            "sev": None,
            "advice": None,
            "src": [],
            "rule": None,
            "question": node.get("question"),
            "note": node.get("note"),
            "also": list(node.get("also") or []),
        }
    )
    for g in node.get("groups") or []:
        _walk(g, ident, facet, depth + 1, out)
    if node.get("leaves"):
        for r in _rows(node["leaves"], ident):
            out.append(
                {
                    "id": f"{ident}.{r['id']}",
                    "parent": ident,
                    "facet": facet["id"],
                    "part": facet.get("part"),
                    "shape": facet.get("shape"),
                    "name": r["name"],
                    "def": r["def"],
                    "depth": depth + 1,
                    "leaf": True,
                    "unit": facet.get("unit"),
                    "choice": facet.get("choice"),
                    "by": r["by"],
                    "at": r["at"],
                    "sev": r["sev"],
                    "advice": r["advice"],
                    "src": r["src"],
                    "rule": r["rule"],
                    "question": None,
                    "note": None,
                    "also": [],
                }
            )


def load(path: Path = FILE) -> dict[str, Any]:
    """The taxonomy: {version, date, nodes: [...], sources: {...}}. Raises TaxonomyError on a fault."""
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    nodes: list[dict[str, Any]] = []
    for facet in doc["facets"]:
        _walk(facet, None, facet, 0, nodes)
    tax = {"version": doc["version"], "date": str(doc["date"]), "nodes": nodes, "sources": doc["sources"]}
    faults = check(tax)
    if faults:
        raise TaxonomyError("; ".join(faults[:12]) + (f"; and {len(faults) - 12} more" if len(faults) > 12 else ""))
    return tax


def check(tax: dict[str, Any]) -> list[str]:
    """Every fault of the tree as a sentence: a doubled id, an advice or a source that does not exist, a value out of
    its set, a leaf with no hook, an advice that cannot be said where its leaf is known, a rule leaf with no rule, a
    weight on a facet that only describes, and a leaf that reads the outcome and is not marked hindsight."""
    faults: list[str] = []
    ids: set[str] = set()
    for n in tax["nodes"]:
        if n["id"] in ids:
            faults.append(f"{n['id']} is written twice")
        ids.add(n["id"])
    advice = {n["id"].rsplit(".", 1)[1]: set(n["at"]) for n in tax["nodes"] if n["parent"] == "say.advice"}
    used: set[str] = set()
    facets = {n["facet"] for n in tax["nodes"]}
    for n in tax["nodes"]:
        if n["depth"] == 0 and n["part"] not in PARTS:
            faults.append(f"{n['id']}: part is {n['part']!r}, and it is one of {list(PARTS)}")
        for other in n["also"]:
            if other not in ids:
                faults.append(f"{n['id']}: also names {other}, which is no node")
        if not n["leaf"]:
            continue
        if not n["at"]:
            faults.append(f"{n['id']}: no hook is written, and a leaf says where it can first be known")
        if n["by"] not in BY:
            faults.append(f"{n['id']}: by is {n['by']!r}, and it is one of {sorted(BY)}")
        for a in n["at"]:
            if a not in AT:
                faults.append(f"{n['id']}: at holds {a!r}, and a hook is one of {sorted(AT)}")
        if n["sev"] is not None and not 0 <= n["sev"] <= 3:
            faults.append(f"{n['id']}: sev is {n['sev']}, and it is 0 to 3")
        if n["advice"]:
            used.add(n["advice"])
            if n["advice"] not in advice:
                faults.append(f"{n['id']}: no advice is named {n['advice']}")
            elif n["at"] != ["run"] and not advice[n["advice"]] & set(n["at"]):
                faults.append(
                    f"{n['id']}: known at {' '.join(n['at'])}, and its advice {n['advice']} is said at {' '.join(sorted(advice[n['advice']]))}"
                )
        if n["facet"] in NEUTRAL and n["sev"] is not None:
            faults.append(f"{n['id']}: {n['facet']} says what happened and carries no severity")
        if (
            n["by"] != "hindsight"
            and n["facet"] != "say"
            and any(w in f"{n['def']} {n['rule'] or ''}".lower() for w in OUTCOME)
        ):
            faults.append(f"{n['id']}: its definition or rule reads the outcome, and it is not marked hindsight")
        for s in n["src"]:
            if s not in tax["sources"]:
                faults.append(f"{n['id']}: no source is named {s}")
        if n["by"] in ("rule", "both") and not n["rule"]:
            faults.append(f"{n['id']}: assigned by a rule, and no rule is written")
        if n["rule"]:
            for word in n["rule"].replace(",", " ").split():
                word = word.strip(".;:()'")
                if (
                    word.count(".") >= 1
                    and word.split(".")[0] in facets
                    and word not in ids
                    and not word.endswith(".*")
                ):
                    faults.append(f"{n['id']}: its rule names {word}, which is no node")
            if n["parent"] == "say.cause" and "; says " in n["rule"]:
                for word in n["rule"].split("; says ", 1)[1].split():
                    used.add(word)
                    if word not in advice:
                        faults.append(f"{n['id']}: says {word}, which is no advice")
                    elif not advice[word] & set(n["at"]):
                        faults.append(
                            f"{n['id']}: a cause at {' '.join(n['at'])} cannot say {word}, which is said at {' '.join(sorted(advice[word]))}"
                        )
    for name in sorted(set(advice) - used):
        faults.append(f"say.advice.{name}: no leaf and no cause gives this advice")
    bands = {n["id"].rsplit(".", 1)[1] for n in tax["nodes"] if n["parent"] == "say.forecast"}
    if bands != set(FORECAST_P):
        faults.append(f"say.forecast holds {sorted(bands)}, and a chance is kept for {sorted(FORECAST_P)}")
    return faults


def by_id(tax: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {n["id"]: n for n in tax["nodes"]}


AKA = HERE / "aka.yaml"


def moved(tax: dict[str, Any], path: Path = AKA) -> dict[str, str]:
    """The old ids of leaves that were renamed or merged: {old id: the leaf it is now}. An old id is written in
    aka.yaml as one of the words of the leaf it went to, so a question built with the old tree, and its answer,
    still read. A word with a dot and no space is an id; one that is still a leaf of the tree is no old id."""
    said = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}) if path.exists() else {}
    leaves = {n["id"] for n in tax["nodes"] if n["leaf"]}
    out: dict[str, str] = {}
    for leaf, words in said.items():
        for w in words if isinstance(words, list) else []:
            if isinstance(w, str) and "." in w and " " not in w.strip() and w.strip() not in leaves:
                out[w.strip()] = leaf
    return out


def verdicts(tax: dict[str, Any], hook: str) -> list[str]:
    """The verdicts a critic may give at a hook, in the tree's order."""
    return [n["id"].rsplit(".", 1)[1] for n in tax["nodes"] if n["parent"] == "say.verdict" and hook in n["at"]]


def says(tax: dict[str, Any], hook: str) -> dict[str, list[str]]:
    """What a critic may answer at a hook: {cause: the advice that cause can give there}. The cause `none` gives none."""
    nodes = by_id(tax)
    out: dict[str, list[str]] = {}
    for n in tax["nodes"]:
        if n["parent"] != "say.cause" or hook not in n["at"]:
            continue
        words = n["rule"].split("; says ", 1)[1].split() if n["rule"] and "; says " in n["rule"] else []
        out[n["id"].rsplit(".", 1)[1]] = [w for w in words if hook in nodes[f"say.advice.{w}"]["at"]]
    return out


def counts(tax: dict[str, Any]) -> dict[str, int]:
    leaves = [n for n in tax["nodes"] if n["leaf"]]
    out = {"nodes": len(tax["nodes"]), "leaves": len(leaves), "sources": len(tax["sources"])}
    for part in PARTS:
        out[f"part.{part}"] = sum(1 for n in leaves if n["part"] == part)
    for facet in dict.fromkeys(n["facet"] for n in tax["nodes"]):
        out[f"leaves.{facet}"] = sum(1 for n in leaves if n["facet"] == facet)
    for by in sorted(BY):
        out[f"by.{by}"] = sum(1 for n in leaves if n["by"] == by)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="read the file, say what is wrong, and exit 1 on a fault")
    ap.add_argument("--jsonl", type=Path, help="write the flat nodes, one a line")
    a = ap.parse_args()
    try:
        tax = load()
    except TaxonomyError as e:
        print(f"taxonomy.yaml: {e}", file=sys.stderr)
        return 1
    if a.jsonl:
        a.jsonl.parent.mkdir(parents=True, exist_ok=True)
        a.jsonl.write_text("".join(json.dumps(n, ensure_ascii=False) + "\n" for n in tax["nodes"]), encoding="utf-8")
    print(json.dumps(counts(tax), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
