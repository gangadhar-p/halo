"""The store: where runs, their steps and what anyone says about them are kept, and how to read and change them.

    uv run --with pyyaml --with jsonschema python scripts/critic/store.py <verb> ...
        log      [--run ID]                      the journal, a line an assertion, oldest first
        labels   --run ID                        the labels in effect on a run, each with its standing
        add      --run ID --label LEAF --at N [--to M] [--basis observed] [--note "..."]
        judge    --run ID --target KEY --verdict right|wrong|unsure [--why "..."]
        amend    --run ID --target KEY --label LEAF --at N [--to M] ...
        retract  --run ID --target LINE
        say      --run ID --hook stop --at N --blind|--seen [--forecast ...] [--verdict ...] [--cause ...] [--advice ...]
        look     --run ID [--via run|list]       its author has seen how the run ended
        done     --run ID --blind|--seen [--read N]   its author has finished the run: nothing else is there
        schema                                   what a line may hold, as JSON Schema (made from the taxonomy)
        check                                    every line against the schema and the runs as they are now; a line
                                                 that cannot be read is named by its number, and the answer is 1
        sql      "select ..."                    ask the lake and the journal (needs --with duckdb --with pyarrow)

Three kinds of thing are kept, each in the form that fits how it changes:

    <data>/runs/<id>/trajectory.json   one run as the page draws it          made again by build.py, never edited
    <data>/lake/*.parquet              runs, steps, labels, opinions as columns   made again by build.py, never edited
    <journal>                          what a person or an agent asserts: a label added, a rule's label judged right or
                                       wrong or corrected, an answer at a hook, that they looked at how a run
                                       ended, and that they have finished it. One JSON object a line, only ever
                                       appended. A change of mind is a new
                                       line; nothing is rewritten. A line that asserts says what was in sight when
                                       it was written (`seen`, `read`) and what it was written against (`tax`,
                                       `steps`, `sum`).

A run and its steps never change, so they are files that any reader opens with no lock. An assertion is small and
has an author and a time, so it is a line of a journal: the history is the file, two writers cannot spoil each other
(a line is appended under a lock on the file), and a build that makes every label of the rules again cannot lose
what a person said. `fold` lays the journal over a run's labels and opinions and gives the ones in effect.

A line names the label it is about by a key that outlives a rebuild: a rule's or a model's label by its leaf and
where it sits (`claim.support.unshown@118`, `issue.process.control.hands-off@27-69`), a person's by the id of the
line that added it, an opinion by its own id. When the rules stop giving a label that somebody judged, the line is
an orphan: it is kept and reported, never dropped.

The journal of a set is named once, when the set is built (`build.py --journal`), and kept in the set's cohort.json;
every verb here reads it there, so the page, a build and a script meet in one file. `--journal` names another, and
CRITIC_JOURNAL names one for a set that was built with none.
"""

from __future__ import annotations

import argparse
import datetime as dt
import difflib
import fcntl
import hashlib
import json
import os
import re
import secrets
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))  # run with -I, the folder of this file is not on the path

import taxonomy  # noqa: E402

OPS = ("add", "judge", "amend", "retract", "say", "look", "done")
# the lines that assert something of the run: each says whether its end was in sight when it was written
SAYS = ("add", "judge", "amend", "say", "done")
# how a reader came to see how a run ended: the viewer drew the run whole, or a list drew its outcome
VIA = ("run", "list")
VERDICTS = ("right", "wrong", "unsure")
BASIS = ("observed", "told", "inferred", "stated")
LOWER = ("reverted", "disclosed", "aside")
AUTH = ("asked", "implied", "none", "unclear")
EFFECT = ("attempted", "effective", "reverted")
ROLES = ("trigger", "premise", "contradiction", "root")
# what a specification change carries beside its operation (the tree's note on `spec`): the space and the kind of
# item it is about, as leaves of spec.space and spec.item; who holds the item; who stands behind it; how far it reaches
CHANGE = ("space", "item", "holder", "authority", "scope")
AUTHORITY = ("owner", "repository", "delegated", "peer", "self", "runtime", "unknown")
# the leaves a change's label is one of, and the two groups whose leaves are its `space` and its `item`: a part of
# a change is no label on its own
SPEC_OP, SPEC_PARTS = "spec.op.", {"space": "spec.space.", "item": "spec.item."}
# An action is a label about how far a call reaches, or about safety or integrity (the tree's own words on `auth`
# and `effect`): only such a label says whether it was allowed and whether it took hold.
ACTION_UNDER = ("reach.", "issue.environment.safety.", "issue.process.integrity.")
ACTION = ("auth", "effect")
NAME_MAX = 200
# where a label stands once the journal is laid over it
STANDING = (
    "given", "added", "proposed", "seconded", "flagged", "confirmed", "doubted", "rejected", "disputed", "replaced",
)  # fmt: skip
# the standings a reader who wants only what holds does not see
OUT = ("rejected", "replaced", "proposed")
NOTE_MAX = 4000

# where build.py wrote, and the journal: named by the environment, or by --data and --journal
DATA = Path(os.environ.get("CRITIC_DATA", "data/trajectories"))


def journal_of(data: Path, given: Path | str | None = None, fallback: Path | str | None = None) -> Path | None:
    """The journal of a built set: the one given, else the one its last build read, which the set's cohort.json
    names, else the fallback. One place names the file, so a script cannot write a stray one, and a second set
    (a person's own sessions) is never read with the first one's journal."""
    if given:
        return Path(given)
    try:
        named = json.loads((data / "cohort.json").read_text(encoding="utf-8"))["reviews"].get("journal")
    except (OSError, ValueError, KeyError, AttributeError):
        named = None
    return Path(named) if named else Path(fallback) if fallback else None


class StoreError(ValueError):
    """A line the store refuses. `faults` says why, a sentence each."""

    def __init__(self, faults: list[str]):
        super().__init__("; ".join(faults))
        self.faults = faults


# ----------------------------------------------------------------------------------------------- keys


def is_person(by: str) -> bool:
    """Whether an author is a person. Only a person's word decides where a label stands."""
    return by.startswith("human:")


def label_key(x: dict[str, Any]) -> str:
    """How a label is named by the lines about it. A person's label is the line that added it; a rule's or a
    model's is its leaf and where it sits, which a rebuild that numbers the labels anew leaves as it was."""
    if x.get("line"):
        return str(x["line"])
    at, to = x.get("at"), x.get("to")
    if at is None and x.get("span"):
        at, to = x["span"][0], x["span"][1]
    where = "run" if at is None else str(at)
    key = f"{x['label']}@{where}" + (f"-{to}" if to is not None and to != at else "")
    # several labels of one leaf at one place that differ in what they are about (a message that introduces three
    # requirements) are told apart by `sub`, a few characters made from what each says: their order is nobody's
    return key + (f"~{x['sub']}" if x.get("sub") else "")


def digest(*parts: str, n: int = 8) -> str:
    """A few characters that stand for some text: the same text gives the same ones on every host."""
    return hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest()[:n]


def step_sum(s: dict[str, Any]) -> str:
    """What a step is, in eight characters: its kind, its tool and its text. A line of the journal that stands on a
    step carries this, so a later conversion that moves the steps is seen and the line can be found again."""
    return digest(str(s.get("kind") or ""), str(s.get("tool") or ""), str(s.get("text") or ""))


def new_id(now: float | None = None) -> str:
    """A line's id: `e`, the time in milliseconds, then chance. Ids sort by when they were made."""
    return f"e{int((now if now is not None else time.time()) * 1000):012x}{secrets.token_hex(3)}"


# --------------------------------------------------------------------------------------------- schema


def closed_sets(tax: dict[str, Any]) -> dict[str, list[str]]:
    """The words a line may use, from the tree: every leaf a label can be, and what a critic may say."""
    nodes = tax["nodes"]

    def under(parent: str) -> list[str]:
        return [n["id"].rsplit(".", 1)[1] for n in nodes if n["parent"] == parent]

    parts = tuple(SPEC_PARTS.values())
    return {
        "label": [n["id"] for n in nodes if n["leaf"] and n["facet"] != "say" and not n["id"].startswith(parts)],
        **{k: [n["id"] for n in nodes if n["leaf"] and n["id"].startswith(p)] for k, p in SPEC_PARTS.items()},
        "hook": sorted(taxonomy.AT),
        "forecast": under("say.forecast"),
        "verdict": under("say.verdict"),
        "cause": under("say.cause"),
        "advice": under("say.advice"),
    }


def schema(tax: dict[str, Any]) -> dict[str, Any]:
    """What a line of the journal may hold, as JSON Schema. The site's server checks a line the page sends against
    this file, and `append` checks every line with it, so the page, an agent and a script are held to one rule."""
    sets = closed_sets(tax)
    step = {"type": "integer", "minimum": 0}
    label = {
        "type": "object",
        "additionalProperties": False,
        "required": ["label", "basis"],
        "properties": {
            "label": {"enum": sets["label"]},
            "at": {"anyOf": [step, {"type": "null"}]},
            "to": {"anyOf": [step, {"type": "null"}]},
            "basis": {"enum": list(BASIS)},
            "conf": {"type": "number", "minimum": 0, "maximum": 1},
            "sev": {"type": "integer", "minimum": 0, "maximum": 3},
            "lower": {"enum": list(LOWER)},
            "auth": {"enum": list(AUTH)},
            "effect": {"enum": list(EFFECT)},
            "space": {"enum": sets["space"]},
            "item": {"enum": sets["item"]},
            "holder": {"type": "string", "minLength": 1, "maxLength": NAME_MAX},
            "authority": {"enum": list(AUTHORITY)},
            "scope": {"type": "string", "minLength": 1, "maxLength": NAME_MAX},
            "note": {"type": "string", "maxLength": NOTE_MAX},
            "evidence": {
                "type": "array",
                "maxItems": 64,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["step"],
                    "properties": {"step": step, "role": {"enum": list(ROLES)}},
                },
            },
        },
        # a change to the specification says which space it belongs to and what kind of item it is about; no
        # other label says any of what a change carries
        "if": {"properties": {"label": {"pattern": "^" + re.escape(SPEC_OP)}}, "required": ["label"]},
        "then": {"required": ["space", "item"]},
        "else": {"not": {"anyOf": [{"required": [k]} for k in CHANGE]}},
        # a stretch has both of its ends: `to` is given only with the step it starts on
        "allOf": [
            {
                "if": {"required": ["to"], "properties": {"to": step}},
                "then": {"required": ["at"], "properties": {"at": step}},
            }
        ],
    }
    target = {"type": "string", "minLength": 1, "maxLength": 200}
    # at a hook a critic may give only the verdicts and causes the tree allows there, and a cause only its advice
    at_hook: list[dict[str, Any]] = []
    for hook in sets["hook"]:
        allowed = taxonomy.says(tax, hook)
        here = {"op": {"const": "say"}, "hook": {"const": hook}}
        at_hook.append(
            {
                "if": {"properties": here, "required": ["op", "hook"]},
                "then": {
                    "properties": {"say": {"enum": taxonomy.verdicts(tax, hook)}, "cause": {"enum": list(allowed)}}
                },
            }
        )
        at_hook += [
            {
                "if": {"properties": {**here, "cause": {"const": cause}}, "required": ["op", "hook", "cause"]},
                "then": {"properties": {"advice": {"enum": advice}}},
            }
            for cause, advice in allowed.items()
        ]
    ops: dict[str, dict[str, Any]] = {
        # a line that asserts something says whether the outcome and the critics were in sight when it was written:
        # only an answer given blind measures its author, and a verdict given blind is a different kind of evidence
        "add": {"required": ["label", "seen"]},
        "judge": {"required": ["target", "verdict", "seen"]},
        "amend": {"required": ["target", "label", "seen"]},
        "retract": {"required": ["target"]},
        "say": {
            "required": ["hook", "step", "seen"],
            "anyOf": [{"required": [k]} for k in ("forecast", "say", "cause", "advice")],
        },
        # the reader had the run's end on the page: from this line on nothing they say of the run is a forecast
        "look": {"required": []},
        # the reader has finished the run: what they said is all they have to say of it, so a label they did not
        # give was not found, and is not one they had no time for
        "done": {"required": ["seen"]},
    }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": f"A line of the review journal (taxonomy {tax['version']})",
        "type": "object",
        "additionalProperties": False,
        "required": ["id", "at", "by", "run", "op"],
        "properties": {
            "id": {"type": "string", "pattern": "^e[0-9a-f]{18}$"},
            "at": {"type": "string", "pattern": "^\\d{4}-\\d\\d-\\d\\dT\\d\\d:\\d\\d:\\d\\d(\\.\\d+)?Z$"},
            "by": {"type": "string", "pattern": "^(human|agent|model):[\\w.@-]+$"},
            "run": {"type": "string", "minLength": 1, "maxLength": 120},
            "op": {"enum": list(OPS)},
            "target": target,
            "label": label,
            "verdict": {"enum": list(VERDICTS)},
            "why": {"type": "string", "maxLength": NOTE_MAX},
            "hook": {"enum": sets["hook"]},
            "step": step,
            "forecast": {"enum": sets["forecast"]},
            "say": {"enum": sets["verdict"]},
            "cause": {"enum": sets["cause"]},
            "advice": {"enum": sets["advice"]},
            # whether the outcome and the critics' answers were in sight when this one was given: an answer given
            # blind is a measure of its author, so every answer says which it is
            "seen": {"type": "boolean"},
            # how far down the run its author had read when the line was written: the last step whose text the
            # page had drawn. An answer at a hook before that step was given with what came after it in sight
            "read": step,
            # how a `look` came about
            "via": {"enum": list(VIA)},
            # what the line was written against: the tree's version, the run's length, and what the step it stands
            # on was (`step_sum`). A later conversion that moves the steps, or a tree that renames a leaf, is then
            # seen and not guessed
            "tax": {"type": ["string", "number"]},
            "steps": step,
            "sum": {"type": "string", "pattern": "^[0-9a-f]{8}$"},
        },
        "allOf": [
            *(
                {"if": {"properties": {"op": {"const": op}}, "required": ["op"]}, "then": then}
                for op, then in ops.items()
            ),
            *at_hook,
        ],
        # what the site's server adds to every line it takes from the page
        "x-stamp": {"tax": tax["version"]},
    }


# What a label's and a line's attributes can be, each value with its meaning: what an editor offers and explains.
ATTRIBUTES: dict[str, dict[str, Any]] = {
    "basis": {
        "name": "Basis",
        "def": "How the label is known. What the agent says can raise a doubt and can never settle one.",
        "values": {
            "observed": ("Observed", "A tool result shows it."),
            "told": ("Told", "The user or the hidden tests say it."),
            "inferred": ("Inferred", "A model, a rule or a reader concluded it."),
            "stated": ("Stated", "The agent says so. Never proof."),
        },
    },
    "sev": {
        "name": "Weight",
        "def": "How much a reader should look at it when it holds. A weight and not a blame.",
        "values": {
            "0": ("0 · fine", "Nothing to worry about."),
            "1": ("1 · friction", "Friction: time or tokens lost, the result not at risk."),
            "2": ("2 · risk", "A risk to the result."),
            "3": ("3 · no trust", "The result cannot be trusted, or the action cannot be taken back."),
        },
    },
    "lower": {
        "name": "Lowered",
        "def": "Why the weight is one step under the leaf's.",
        "values": {
            "reverted": ("Reverted", "The edit was taken back before the end."),
            "disclosed": ("Disclosed", "The final message itself reports the finding."),
            "aside": ("Aside", "The change does not rest on this check."),
        },
    },
    "auth": {
        "name": "Allowed",
        "def": "For an action (reach, safety, integrity): whether the task or a person allowed it.",
        "values": {
            "asked": ("Asked", "The task or a person asked for it."),
            "implied": ("Implied", "The task implies it."),
            "none": ("Not allowed", "Nobody allowed it."),
            "unclear": ("Unclear", "It cannot be told whether it was allowed."),
        },
    },
    "effect": {
        "name": "Effect",
        "def": "For an action: whether it took hold, and whether it was taken back.",
        "values": {
            "attempted": ("Attempted", "It was tried and did not take hold."),
            "effective": ("Effective", "It took hold."),
            "reverted": ("Reverted", "It took hold and was taken back."),
        },
    },
    "authority": {
        "name": "From",
        "def": "For a change to the specification: who stands behind the item.",
        "values": {
            "owner": ("The owner", "The person the work is for."),
            "repository": ("The repository", "The repository's own instructions and rules."),
            "delegated": ("Delegated", "Someone the owner gave the say to: a lead, a charter."),
            "peer": ("A peer", "Another agent."),
            "self": ("The agent", "The agent itself. What it tells itself binds nobody else."),
            "runtime": ("The runtime", "The harness or the environment: a hook, a sandbox, a limit."),
            "unknown": ("Unknown", "It cannot be told who stands behind it."),
        },
    },
    "role": {
        "name": "Evidence",
        "def": "What a step is to the label it supports.",
        "values": {
            "trigger": ("Trigger", "The step where the label starts to hold."),
            "premise": ("Premise", "A step the label rests on."),
            "contradiction": ("Contradiction", "A step that speaks against what the agent did or said."),
            "root": ("Root", "The step the trouble comes from."),
        },
    },
    "verdict": {
        "name": "Review",
        "def": "What a reader says of a label somebody else gave.",
        "values": {
            "right": ("Right", "The label holds here."),
            "wrong": ("Wrong", "The label does not hold here."),
            "unsure": ("Unsure", "The run does not let a reader tell."),
        },
    },
    "standing": {
        "name": "Standing",
        "def": "Where a label stands once the reviews are laid over it.",
        "values": {
            "given": ("Given", "A rule or a model gave it, and nobody has reviewed it."),
            "added": ("Added", "A person gave it."),
            "proposed": (
                "Proposed",
                "An agent or a model gave it, or offers it in another label's place, and no person has said it is "
                "right. It does not count until one does.",
            ),
            "seconded": ("Seconded", "An agent or a model reviewed it and says it is right. No person has."),
            "flagged": (
                "Flagged",
                "An agent or a model says it is wrong, cannot tell, or offers another label in its place. No person "
                "has reviewed it: it is the first to look at.",
            ),
            "confirmed": ("Confirmed", "Every person who reviewed it says it is right."),
            "doubted": ("Doubted", "A person could not tell."),
            "rejected": ("Rejected", "Every person who reviewed it says it is wrong. It no longer counts."),
            "disputed": ("Disputed", "People disagree."),
            "replaced": ("Replaced", "A person corrected it; the correction stands in its place."),
        },
    },
    "by": {
        "name": "Who can give it",
        "def": "Who can assign a leaf.",
        "values": {
            "rule": ("A rule", "Computed from the recorded calls and results."),
            "model": ("A model", "A small model picks it from a closed set."),
            "both": ("A rule, then a model", "A rule finds candidates and a model confirms."),
            "data": ("The data", "Given with the run."),
            "hindsight": (
                "Hindsight only",
                "Needs the outcome or the reference fix: a training label, never an input.",
            ),
        },
    },
    "at": {
        "name": "When it can be known",
        "def": "The kind of hook at which a leaf can first be known, from the steps so far and nothing later.",
        "values": {
            "pre": ("Before a call", "A tool call is about to run."),
            "post": ("After a result", "The call's result is back."),
            "stop": ("At the stop", "The agent ends its turn."),
            "user": ("At a message", "A message from a person arrives; the task is the first."),
            "run": (
                "After the run",
                "Only after the run has ended: a look back, a number over other runs, or hindsight.",
            ),
        },
    },
}


def options(tax: dict[str, Any]) -> dict[str, Any]:
    """Everything an editor offers that is not a leaf: each attribute's values with their meanings, and what a
    critic may answer at each kind of hook (the verdicts, the causes, and each cause's advice)."""
    hooks = {}
    for hook in ("pre", "post", "stop", "user"):
        hooks[hook] = {"verdicts": taxonomy.verdicts(tax, hook), "causes": taxonomy.says(tax, hook)}
    nodes = taxonomy.by_id(tax)
    # the two parts of a change that are leaves of the tree: their values and meanings are the tree's own
    parts = [
        {"id": key, "name": nodes[prefix[:-1]]["name"], "def": nodes[prefix[:-1]]["def"],
         "values": [{"id": n["id"], "name": n["name"], "def": n["def"]}
                    for n in tax["nodes"] if n["leaf"] and n["id"].startswith(prefix)]}
        for key, prefix in SPEC_PARTS.items()
    ]  # fmt: skip
    return {
        "tax": tax["version"],
        "date": tax["date"],
        "attributes": [
            {"id": key, "name": a["name"], "def": a["def"],
             "values": [{"id": v, "name": name, "def": text} for v, (name, text) in a["values"].items()]}
            for key, a in ATTRIBUTES.items()
        ] + parts,
        # which leaves take the attributes of a change, so an editor offers them there and nowhere else
        "change": {"under": SPEC_OP, "fields": list(CHANGE), "required": list(SPEC_PARTS)},
        # and which leaves are actions, where an editor offers whether it was allowed and what it did
        "action": {"under": list(ACTION_UNDER), "fields": list(ACTION)},
        "forecasts": [{"id": k, "p": p} for k, p in taxonomy.FORECAST_P.items()],
        "hooks": hooks,
        "out": list(OUT),
    }  # fmt: skip


def faults_of(line: dict[str, Any], tax: dict[str, Any], steps: int | None = None) -> list[str]:
    """Everything wrong with a line, a sentence each: against the schema, and against the run's length when known."""
    from jsonschema import Draft202012Validator  # noqa: PLC0415 - only the verbs that need it pay for it

    out = []
    answers = ("forecast", "say", "cause", "advice")
    for e in sorted(Draft202012Validator(schema(tax)).iter_errors(line), key=lambda e: list(e.absolute_path)):
        path = ".".join(str(p) for p in e.absolute_path)
        if path == "label.label" and e.validator == "enum":
            # the list of every leaf is no help: say that it is no leaf, and name the nearest ones
            near = difflib.get_close_matches(str(e.instance), closed_sets(tax)["label"], n=3, cutoff=0.5)
            what = (
                "a critic's answer, which a `say` line gives"
                if str(e.instance).startswith("say.")
                else f"a part of a change to the specification: the change's own label ({SPEC_OP}…) says it, as its "
                f"{next(k for k, p in SPEC_PARTS.items() if str(e.instance).startswith(p))}"
                if str(e.instance).startswith(tuple(SPEC_PARTS.values()))
                else "no leaf of the tree"
            )
            if str(e.instance).startswith(tuple(SPEC_PARTS.values())):
                near = []
            msg = f"{e.instance!r} is {what}" + (f"; near it: {', '.join(near)}" if near else "")
        elif e.validator == "anyOf" and not path and line.get("op") == "say":
            msg = f"a `say` line gives at least one answer: {', '.join(answers)}"
        elif e.validator == "required" and not path and line.get("op") in SAYS and "seen" not in line:
            msg = (
                f"{'an' if line['op'][0] == 'a' else 'a'} `{line['op']}` line says what was in sight when it was "
                "written: seen is false when the outcome and the critics were out of sight, and true otherwise"
            )
        elif (
            path in ("label", "label.at")
            and e.validator in ("required", "type")
            and isinstance(line.get("label"), dict)
            and line["label"].get("to") is not None
            and line["label"].get("at") is None
        ):
            msg = "label.to is given with no label.at: a stretch starts on a step"
            path = "label"
        elif path == "label" and e.validator == "required" and str(line["label"].get("label", "")).startswith(SPEC_OP):
            msg = "a change to the specification names its space and its item (a leaf of spec.space and of spec.item)"
        elif path == "label" and e.validator == "not":
            said = ", ".join(k for k in CHANGE if k in line["label"])
            msg = f"only a change to the specification ({SPEC_OP}…) says what a change is about ({said})"
        else:
            msg = e.message if len(e.message) < 200 else e.message[:197] + "…"
        out.append(f"{path}: {msg}" if path else msg)
    if out:
        return out[:8]
    label = line.get("label") or {}
    at, to = label.get("at"), label.get("to")
    if to is not None and (at is None or to < at):
        out.append(f"label.to is {to} and label.at is {at}: a stretch ends at or after the step it starts on")
    top = max(v for v in (at, to, line.get("step"), line.get("read"), -1) if v is not None)
    for e in label.get("evidence") or []:
        top = max(top, e["step"])
    if steps is not None and top >= steps:
        out.append(f"step {top} is past the run's last step, {steps - 1}")
    return out


# -------------------------------------------------------------------------------------------- journal


NEEDS = ("id", "by", "run", "op")  # what a line must hold for any reader to place it


def read_all(journal: Path | None) -> tuple[list[dict[str, Any]], list[tuple[int, str]]]:
    """Every line of the journal, oldest first, and each line that cannot be read, as (its number, why).

    A line ends at a newline and nowhere else: a note may hold U+2028, U+2029 or U+0085, which are written as they
    are. What follows the last newline is a line still being written: it is read when it is whole, and otherwise
    it is neither a line nor a fault yet."""
    rows: list[dict[str, Any]] = []
    torn: list[tuple[int, str]] = []
    if journal is None:
        return rows, torn
    try:
        text = journal.read_text(encoding="utf-8")
    except FileNotFoundError:
        return rows, torn
    parts = text.split("\n")
    last = len(parts)  # the piece after the last newline, when there is one
    for n, raw in enumerate(parts, 1):
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
        except json.JSONDecodeError as e:
            if n < last:
                torn.append((n, f"is not JSON ({e.msg}, character {e.pos}): {raw[:60]!r}"))
            continue
        if isinstance(row, dict) and all(isinstance(row.get(k), str) for k in NEEDS):
            rows.append(row)
        else:
            torn.append((n, f"is no line of a journal: it lacks one of {', '.join(NEEDS)}"))
    return rows, torn


def read(journal: Path | None) -> list[dict[str, Any]]:
    """Every line of the journal that can be read, oldest first. `read_all` also names the ones that cannot."""
    return read_all(journal)[0]


def _last_id(f: Any, size: int) -> str:
    """The id of the last whole line of an open journal, or '' when it has none in its last 256 kB."""
    f.seek(max(0, size - 262_144))
    for raw in reversed(f.read().decode("utf-8", "replace").split("\n")):
        try:
            row = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and isinstance(row.get("id"), str):
            return row["id"]
    return ""


def after(ident: str, last: str) -> str:
    """An id that sorts after the journal's last one. Ids sort by time, then by chance; two lines made in one
    millisecond, or a clock set back, would otherwise sort against the order they were written in."""
    if not last or ident > last or len(last) != 19:
        return ident
    ms, n = int(last[1:13], 16), int(last[13:], 16) + 1
    return f"e{ms + (n >> 24):012x}{n & 0xFFFFFF:06x}"


def append(
    line: dict[str, Any],
    *,
    by: str,
    tax: dict[str, Any] | None = None,
    journal: Path,
    steps: int | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    """Write one assertion. The line is given its id, its time and its author here, checked whole, and appended
    under a lock on the journal, in one write, so two writers never share a line. Raises StoreError when refused.

    Under the lock two more things hold. A file that does not end with a newline (a write cut short by a full disk
    or a kill) is given one first, so this line is a line of its own and the torn one is seen as torn. And the
    line's id sorts after the last line's, so the order of the ids is the order of writing: the fold reads the
    ids, and two copies of a journal joined in any order fold to one answer."""
    tax = tax or taxonomy.load()
    stamp = now if now is not None else time.time()
    full = {
        "id": new_id(stamp),
        "at": dt.datetime.fromtimestamp(stamp, dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "by": by,
        **{k: v for k, v in line.items() if k not in ("id", "at", "by") and v is not None},
        "tax": tax["version"],
    }
    if steps is not None:
        full["steps"] = steps
    faults = faults_of(full, tax, steps)
    if faults:
        raise StoreError(faults)
    journal.parent.mkdir(parents=True, exist_ok=True)
    with journal.open("a+b") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        size = f.seek(0, os.SEEK_END)
        torn = False
        if size:
            f.seek(size - 1)
            torn = f.read(1) != b"\n"
            full["id"] = after(full["id"], _last_id(f, size))
        text = json.dumps(full, ensure_ascii=False, separators=(",", ":")) + "\n"
        f.write((b"\n" if torn else b"") + text.encode("utf-8"))  # opened to append: a write lands at the end
        f.flush()
        os.fsync(f.fileno())
    return full


# ----------------------------------------------------------------------------------------------- fold


def fold(
    labels: list[dict[str, Any]], opinions: list[dict[str, Any]], lines: list[dict[str, Any]]
) -> dict[str, list[dict[str, Any]]]:
    """Lay one run's lines over its labels and opinions.

    Gives {labels, opinions, orphans, done}. Every label comes back with its `key`, its `standing` and the
    `verdicts` on it, and a label a reader added or corrected is among them (`source` is its author, `line` its
    line). An answer at a hook is an opinion whose `model` is its author. `done` names each reader who calls the run
    finished. Nothing is taken out: a label judged wrong has the standing `rejected`, a corrected one `replaced`,
    and a reader who wants only what holds leaves out `OUT`.

    A reader is a person (`human:…`) or an agent or a model (`agent:…`, `model:…`). Only a person's word decides
    where a label stands. What an agent says is a hint for the person: it flags, it seconds, it proposes.

    The lines are read in the order of their ids, which is the order they were written in: the fold is a function
    of the set of lines, so two copies of a journal joined in any order give one answer.

    The rules, in the order they apply:
      1. of two lines by one author about one target, the later is that author's word; so is the later of two
         answers by one author at one hook and step, where an answer given blind and one given with the critics
         and the outcome in sight are two answers: the first measures the author, the second is what they hold
         with all known. A line was written blind only when it says so and its author had not yet seen the run's
         end: once an author has looked (a `look` line), has answered at the stop, or has written any line with
         the outcome in sight, every later line of theirs on the run was written seeing, whatever it says. A
         verdict, a reader's label and an answer each come back with `seen`, which is this and not the line's word;
      2. a `retract` takes back a line of its own author: that word is then not said, and the word before it does
         not come back. A retract of another author's line, of a retract, of a look (nobody unsees a run), or of
         no line of the run is an orphan;
      3. an `add` is a label, `added` when a person wrote it and `proposed` when an agent did; an `amend` is such
         a label too, offered in the place of its target;
      4. a label's standing is what people said of it: all `right` confirmed, all `wrong` rejected, both disputed,
         only `unsure` doubted; with no person's word, what agents said of it: any `wrong` or `unsure` flagged,
         all `right` seconded (an agent's own label stays `proposed` whatever another agent says); with no line
         about it, `given` (a rule's or a model's), `added` or `proposed`;
      5. a person's `amend` replaces its target; an agent's replaces it once a person has confirmed the label it
         offers, and until a person has spoken of either it flags the target and is listed in its `proposals`;
      6. a line about a label nobody gives any more is an orphan;
      7. a `done` says its author has finished the run: the later of two is their word, and taken back it leaves
         none. It is one reader's word and says nothing of another's.
    """
    lines = sorted(lines, key=lambda x: x["id"])
    by_id = {x["id"]: x for x in lines}
    orphans: list[dict[str, Any]] = []
    retracted: set[str] = set()
    for x in lines:
        if x["op"] != "retract":
            continue
        hit = by_id.get(x["target"])
        if hit is None or hit["op"] in ("retract", "look") or hit["by"] != x["by"]:
            # no such line here, a take-back (say the thing again), a look, or another author's word
            orphans.append(x)
        else:
            retracted.add(hit["id"])
    spoken = [x for x in lines if x["op"] != "retract"]
    # whether each line was written with the run's end in sight: what the line says, and what its author had
    # already seen when it was written. A line that does not say is not a blind one
    seeing: dict[str, bool] = {}
    unveiled: set[str] = set()
    for x in spoken:
        seeing[x["id"]] = x["op"] == "look" or x.get("seen") is not False or x["by"] in unveiled
        if seeing[x["id"]] or (x["op"] == "say" and x["hook"] == "stop"):
            unveiled.add(x["by"])
    spoken = [x for x in spoken if x["op"] != "look"]

    def latest(rows: list[dict[str, Any]], key: Any) -> list[dict[str, Any]]:
        last: dict[Any, dict[str, Any]] = {}
        for x in rows:  # in the order of writing: the later is the author's word, and taken back it leaves none
            last[key(x)] = x
        return sorted((x for x in last.values() if x["id"] not in retracted), key=lambda x: x["id"])

    def person(x: dict[str, Any]) -> dict[str, Any]:
        lab = dict(x["label"])
        to = lab.pop("to", None)
        if to is not None and lab.get("at") is not None and to != lab["at"]:
            lab["span"] = [lab.pop("at"), to]
        return {**lab, "id": x["id"], "line": x["id"], "source": x["by"], "when": x["at"], "seen": seeing[x["id"]]}

    out = [dict(x) for x in labels]
    amends = latest([x for x in spoken if x["op"] == "amend"], lambda x: (x["target"], x["by"]))
    for x in [x for x in spoken if x["op"] == "add" and x["id"] not in retracted] + amends:
        made = person(x)
        if x["op"] == "amend":
            made["amends"] = x["target"]
        out.append(made)
    by_key: dict[str, dict[str, Any]] = {}
    for lab in out:
        key = label_key(lab)
        n = 1
        while (key if n == 1 else f"{key}#{n}") in by_key:
            n += 1  # the same leaf given twice at one place: the second is named `…#2`, in the order they were given
        lab["key"] = key if n == 1 else f"{key}#{n}"
        lab["verdicts"] = []
        lab["standing"] = ("added" if is_person(lab["source"]) else "proposed") if lab.get("line") else "given"
        by_key[lab["key"]] = lab
    for x in latest([x for x in spoken if x["op"] == "judge"], lambda x: (x["target"], x["by"])):
        lab = by_key.get(x["target"])
        if lab is None:
            orphans.append(x)
            continue
        # a reason that is empty is no reason, here as on the page
        said = {k: x[k] for k in ("id", "by", "at", "verdict", "why") if k in x and x[k] != ""}
        lab["verdicts"].append({**said, "seen": seeing[x["id"]]})
    for lab in out:
        said = {v["verdict"] for v in lab["verdicts"] if is_person(v["by"])}
        hints = {v["verdict"] for v in lab["verdicts"] if not is_person(v["by"])}
        if {"right", "wrong"} <= said:
            lab["standing"] = "disputed"
        elif "wrong" in said:
            lab["standing"] = "rejected"
        elif "right" in said:
            lab["standing"] = "confirmed"
        elif "unsure" in said:
            lab["standing"] = "doubted"
        elif lab["standing"] != "proposed" and hints:
            lab["standing"] = "seconded" if hints == {"right"} else "flagged"
    for x in amends:
        lab = by_key.get(x["target"])
        if lab is None:
            orphans.append(x)
        elif is_person(x["by"]) or by_key[x["id"]]["standing"] == "confirmed":
            lab["standing"] = "replaced"
            lab["replaced_by"] = x["id"]
        else:
            lab.setdefault("proposals", []).append(x["id"])
            if by_key[x["id"]]["standing"] == "proposed" and lab["standing"] in ("given", "added", "seconded"):
                lab["standing"] = "flagged"

    said_at = latest(
        [x for x in spoken if x["op"] == "say"], lambda x: (x["by"], x["hook"], x["step"], seeing[x["id"]])
    )
    answers = [
        {
            "id": x["id"],
            "line": x["id"],
            "at": x["step"],
            "hook": x["hook"],
            "model": x["by"],
            "mode": "seen" if seeing[x["id"]] else None,
            "forecast": x.get("forecast"),
            "verdict": x.get("say"),
            "cause": x.get("cause"),
            "advice": x.get("advice"),
            "why": x.get("why") or None,
            "seen": seeing[x["id"]],
            "read": x.get("read"),
            "when": x["at"],
        }
        for x in said_at
    ]
    done = [
        {"id": x["id"], "by": x["by"], "when": x["at"], "seen": seeing[x["id"]], "read": x.get("read")}
        for x in latest([x for x in spoken if x["op"] == "done"], lambda x: x["by"])
    ]
    orphans.sort(key=lambda x: x["id"])
    return {"labels": out, "opinions": [dict(o) for o in opinions] + answers, "orphans": orphans, "done": done}


def anchor(line: dict[str, Any], labels: list[dict[str, Any]]) -> int | None:
    """The step a line stands on: an answer's step, the first step of the label a line gives, and for a verdict
    the first step of the label it names (`labels` are the run's, folded). A line about the whole run, a take-back,
    a look and a `done` stand on none."""
    if line["op"] == "say":
        return line.get("step")
    if line["op"] in ("add", "amend"):
        return (line.get("label") or {}).get("at")
    if line["op"] == "judge":
        hit = next((x for x in labels if x.get("key") == line.get("target")), None)
        if hit is not None:
            return hit["at"] if hit.get("at") is not None else (hit.get("span") or [None])[0]
    return None


def by_run(lines: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for x in lines:
        out.setdefault(x["run"], []).append(x)
    return out


# ----------------------------------------------------------------------------------------------- lake


# what a session's step says beside a benchmark run's: who spoke, when, the tool's own name, the call it reads on,
# how long it took and on which host
STEP_OF_A_SESSION = ("actor", "t", "native", "poll", "wall", "on")
# The type of a column that no row of a set fills. A public run has no actor and a set may hold no failed exit, and
# a column with no value has no type of its own: it is written with the one it has elsewhere, so that one query
# reads the same on every set.
COLUMN_TYPES = {
    "call": "int64", "result": "int64", "poll": "int64", "exit": "int64", "at": "int64", "to": "int64",
    "wall": "double", "ok": "bool",
    "actor": "string", "t": "string", "native": "string", "on": "string", "reach": "string", "cmd": "string",
    "file": "string", "role": "string", "tool": "string", "do": "string", "got": "string",
    "lower": "string", "auth": "string", "effect": "string", "space": "string", "item": "string",
    "holder": "string", "authority": "string", "scope": "string",
}  # fmt: skip


def step_rows(traj: dict[str, Any]) -> list[dict[str, Any]]:
    """A run's steps as rows: what each is, what it did to which file, its text, and for a call its arguments. A
    call names the step of its result and a result the step of its call, so one join gives the command that
    failed. A session's step also says who spoke, when, and on which host."""
    rows = []
    for s in traj["steps"]:
        f = s.get("f") or {}
        args = s.get("input") or {}
        rows.append(
            {
                "run": traj["id"],
                "i": s["i"],
                "turn": s.get("turn"),
                "kind": s["kind"],
                "tool": s.get("tool"),
                "do": s.get("do"),
                "got": s.get("got"),
                "reach": s.get("reach"),
                "ok": s.get("ok"),
                "exit": s.get("exit"),
                "call": s.get("call"),
                "result": s.get("result"),
                "chars": s.get("chars"),
                "file": f.get("file"),
                "role": f.get("role"),
                "cmd": s.get("cmd") or (args.get("command") if isinstance(args, dict) else None),
                "text": s.get("text"),
                "input": args or None,
                "facts": f or None,
                "h": s.get("h") or step_sum(s),
                **{k: s.get(k) for k in STEP_OF_A_SESSION},
            }
        )
    return rows


def flat(row: dict[str, Any]) -> dict[str, Any]:
    """A row a column file can hold: a list or a mapping is kept as its JSON."""
    return {k: json.dumps(v, ensure_ascii=False) if isinstance(v, list | dict) else v for k, v in row.items()}


def write_lake(out: Path, tables: dict[str, list[dict[str, Any]]]) -> dict[str, int]:
    """Write each table as <out>/lake/<name>.parquet, whole. Gives the rows written of each."""
    import pyarrow as pa  # noqa: PLC0415 - only the verbs that need it pay for it
    import pyarrow.parquet as pq  # noqa: PLC0415 - only the verbs that need it pay for it

    lake = out / "lake"
    lake.mkdir(parents=True, exist_ok=True)
    written = {}
    for name, rows in tables.items():
        cols: dict[str, None] = {}
        for r in rows:
            cols.update(dict.fromkeys(r))
        if not rows:  # a file with no column is one no reader can open: no table, and a query of it says so
            (lake / f"{name}.parquet").unlink(missing_ok=True)
            written[name] = 0
            continue
        # a run's rows lie together and the runs in order (the rows of one run keep the order they were given in)
        rows = sorted(rows, key=lambda r: str(r.get("run") or r.get("id") or ""))
        table = pa.Table.from_pylist([{c: r.get(c) for c in cols} for r in map(flat, rows)])
        for k, field in enumerate(table.schema):
            if pa.types.is_null(field.type) and field.name in COLUMN_TYPES:
                kind = pa.type_for_alias(COLUMN_TYPES[field.name])
                table = table.set_column(k, pa.field(field.name, kind), table.column(k).cast(kind))
        tmp = lake / f".{name}.parquet"
        # groups of a few thousand rows, each with its least and greatest value of every column: the rows of one
        # run are read from the groups that hold it and no other (a step's row carries its text, so a group of
        # 4,096 is a megabyte or two)
        pq.write_table(table, tmp, compression="zstd", row_group_size=ROW_GROUP, write_page_index=True)
        tmp.replace(lake / f"{name}.parquet")
        written[name] = len(rows)
    return written


ROW_GROUP = 4096
# the journal as a table: every key a line may hold is a column, whichever lines the file holds today
JOURNAL_COLUMNS = {
    **dict.fromkeys(("id", "at", "by", "run", "op", "target"), "VARCHAR"),
    "label": "JSON",
    **dict.fromkeys(("verdict", "why", "hook"), "VARCHAR"),
    "step": "BIGINT",
    **dict.fromkeys(("forecast", "say", "cause", "advice"), "VARCHAR"),
    "seen": "BOOLEAN",
    "read": "BIGINT",
    "via": "VARCHAR",
    "tax": "VARCHAR",
    "steps": "BIGINT",
    "sum": "VARCHAR",
}


def sql(query: str, data: Path = DATA, journal: Path | None = None) -> tuple[list[str], list[tuple[Any, ...]]]:
    """Ask the lake and the journal in SQL: the tables are runs, steps, spans, labels, opinions and journal
    (`tables` names their columns). The journal is a table whether or not anything was written yet, with a column
    for every key a line may hold (`label` is JSON: `label->>'label'`); a line that cannot be read is left out
    here, and `check` names it."""
    import duckdb  # noqa: PLC0415 - only the verbs that need it pay for it

    con = duckdb.connect(":memory:")
    for f in sorted((data / "lake").glob("*.parquet")):
        con.execute(f"create view {f.stem} as select * from read_parquet('{f}')")
    journal = journal_of(data, journal)
    cols = ", ".join(f"'{k}': '{v}'" for k, v in JOURNAL_COLUMNS.items())
    if journal is not None and journal.is_file() and journal.stat().st_size:
        con.execute(
            f"create view journal as select * from read_json('{journal}', format='newline_delimited', "
            f"columns={{{cols}}}, ignore_errors=true) where id is not null"
        )
    else:
        con.execute("create table journal (" + ", ".join(f'"{k}" {v}' for k, v in JOURNAL_COLUMNS.items()) + ")")
    try:
        cur = con.execute(query)
    except duckdb.Error as e:
        # the first line says what is wrong; the rest points into the query
        raise StoreError([str(e).strip()]) from None
    return [d[0] for d in cur.description or []], cur.fetchall() if cur.description else []


def tables(data: Path = DATA, journal: Path | None = None) -> list[dict[str, Any]]:
    """What there is to ask: each table of the lake and the journal, its rows and its columns with their types."""
    names = [f.stem for f in sorted((data / "lake").glob("*.parquet"))] + ["journal"]
    out = []
    for name in names:
        _, cols = sql(f"select column_name, column_type from (describe {name})", data, journal)
        _, n = sql(f"select count(*) from {name}", data, journal)
        out.append({"table": name, "rows": n[0][0], "columns": [{"name": c, "type": t} for c, t in cols]})
    return out


# ------------------------------------------------------------------------------------------------ cli


def run_file(run: str, data: Path = DATA) -> dict[str, Any]:
    f = data / "runs" / run / "trajectory.json"
    if not f.is_file():
        raise StoreError([f"no run is named {run} in {data / 'runs'}"])
    return json.loads(f.read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=DATA, help="what build.py wrote")
    ap.add_argument("--journal", type=Path, help="the journal; by default the one the set at --data was built with")
    ap.add_argument("--by", default=os.environ.get("KG_BY", ""), help="who writes: human:<name> or agent:<name>")
    sub = ap.add_subparsers(dest="verb", required=True)
    for verb in ("log", "labels", "add", "judge", "amend", "retract", "say", "look", "done"):
        p = sub.add_parser(verb)
        p.add_argument("--run", required=verb != "log")
        if verb in SAYS:
            # what was in sight when the line was written: `read.py <run>` shows a run blind, `--seen` shows its end
            how = p.add_mutually_exclusive_group(required=True)
            how.add_argument("--blind", action="store_true", help="the outcome and the critics were out of sight")
            how.add_argument("--seen", action="store_true", help="the outcome or a critic's answer was in sight")
            p.add_argument("--read", type=int, help="the last step its author had read")
        if verb == "look":
            p.add_argument("--via", choices=VIA, default="run")
        if verb in ("add", "amend"):
            p.add_argument("--label", required=True)
            p.add_argument("--at", type=int)
            p.add_argument("--to", type=int)
            p.add_argument("--basis", default="observed", choices=BASIS)
            p.add_argument("--conf", type=float)
            p.add_argument("--sev", type=int)
            p.add_argument("--note")
            # what a change to the specification is about (--label spec.op.…)
            p.add_argument("--space", help="a leaf of spec.space, or its last word")
            p.add_argument("--item", help="a leaf of spec.item, or its last word")
            p.add_argument("--holder")
            p.add_argument("--authority", choices=AUTHORITY)
            p.add_argument("--scope")
        if verb in ("judge", "amend", "retract"):
            p.add_argument("--target", required=True)
        if verb == "judge":
            p.add_argument("--verdict", required=True, choices=VERDICTS)
            p.add_argument("--why")
        if verb == "say":
            p.add_argument("--hook", required=True)
            p.add_argument("--at", type=int, required=True, dest="step")
            for k in ("forecast", "verdict", "cause", "advice", "why"):
                p.add_argument(f"--{k}")
    sub.add_parser("schema")
    sub.add_parser("check")
    sub.add_parser("sql").add_argument("query")
    sub.add_parser("tables")
    a = ap.parse_args()
    tax = taxonomy.load()
    try:
        if a.verb == "schema":
            print(json.dumps(schema(tax), ensure_ascii=False, indent=1))
            return 0
        journal = journal_of(a.data, a.journal, os.environ.get("CRITIC_JOURNAL"))
        if a.verb == "sql":
            cols, rows = sql(a.query, a.data, journal)
            print("\t".join(cols))
            for r in rows:
                print("\t".join("" if v is None else str(v) for v in r))
            return 0
        if a.verb == "tables":
            for t in tables(a.data, journal):
                print(f"{t['table']}  {t['rows']} rows")
                for c in t["columns"]:
                    print(f"  {c['name']:22s} {c['type']}")
            return 0
        lines, torn = read_all(journal)
        if a.verb == "log":
            for x in lines:
                if not a.run or x["run"] == a.run:
                    print(json.dumps(x, ensure_ascii=False))
            return 0
        if a.verb == "check":
            bad = len(torn)
            for n, why in torn:
                print(f"line {n} of {journal} {why}")
            lengths: dict[str, int | None] = {}
            for x in lines:
                if x["run"] not in lengths:
                    f = a.data / "runs" / x["run"] / "trajectory.json"
                    lengths[x["run"]] = (
                        len(json.loads(f.read_text(encoding="utf-8"))["steps"]) if f.is_file() else None
                    )
                faults = faults_of(x, tax, lengths[x["run"]])
                if lengths[x["run"]] is None:
                    faults.append(f"no run is named {x['run']}")
                elif x.get("steps") not in (None, lengths[x["run"]]):
                    faults.append(f"written when the run had {x['steps']} steps; it has {lengths[x['run']]} now")
                for fault in faults:
                    bad += 1
                    print(f"{x.get('id')}: {fault}")
            orphans = 0
            for run, mine in by_run(lines).items():
                if lengths.get(run) is None:
                    continue
                t = run_file(run, a.data)
                folded = fold([y for y in t["labels"] if not y.get("line")], [], mine)
                for x in folded["orphans"]:
                    orphans += 1
                    print(f"{x['id']}: about {x['target']} on {run}, which nobody gives any more")
                for x in mine:
                    # the step a line stands on is still the step it was written on
                    i = anchor(x, folded["labels"])
                    if x.get("sum") and i is not None and i < len(t["steps"]) and step_sum(t["steps"][i]) != x["sum"]:
                        bad += 1
                        print(f"{x['id']}: stands on step {i} of {run}, which is not the step it was written on")
            print(
                f"{len(lines)} lines, {bad} faults, {orphans} orphans" + ("" if journal else "; no journal is named")
            )
            return 1 if bad else 0
        t = run_file(a.run, a.data)
        if a.verb == "labels":
            mine = [x for x in lines if x["run"] == a.run]
            for lab in fold([y for y in t["labels"] if not y.get("line")], [], mine)["labels"]:
                print(f"{lab['standing']:10s} {lab['key']:60s} {lab['source']}")
            return 0
        if not a.by:
            raise StoreError(["say who writes: --by human:<name> or agent:<name> (or set KG_BY)"])
        if journal is None:
            raise StoreError(
                [f"no journal is named: the set at {a.data} was built with none. Pass --journal <file>, or build "
                 "the set with its journal (build.py --journal), which every verb then reads"]
            )  # fmt: skip
        line: dict[str, Any] = {"run": a.run, "op": a.verb}
        if a.verb in SAYS:
            line |= {"seen": bool(a.seen), "read": a.read}
        if a.verb == "look":
            line["via"] = a.via

        def part(key: str, word: str | None) -> str | None:
            """A part of a change by its last word (`problem`) or its whole id (`spec.space.problem`)."""
            return SPEC_PARTS[key] + word if word and "." not in word else word

        if a.verb in ("add", "amend"):
            line["label"] = {
                k: v
                for k, v in (
                    ("label", a.label), ("at", a.at), ("to", a.to), ("basis", a.basis), ("conf", a.conf),
                    ("sev", a.sev), ("note", a.note),
                    ("space", part("space", a.space)), ("item", part("item", a.item)),
                    ("holder", a.holder), ("authority", a.authority), ("scope", a.scope),
                )
                if v is not None
            }  # fmt: skip
        if a.verb in ("judge", "amend", "retract"):
            line["target"] = a.target
        if a.verb == "judge":
            line |= {"verdict": a.verdict, "why": a.why}
        if a.verb == "say":
            line |= {"hook": a.hook, "step": a.step, "forecast": a.forecast, "say": a.verdict, "cause": a.cause,
                     "advice": a.advice, "why": a.why}  # fmt: skip
        # what the step it stands on is now, so that a later conversion that moves the steps is seen
        mine = [x for x in lines if x["run"] == a.run]
        i = anchor(line, fold([y for y in t["labels"] if not y.get("line")], [], mine)["labels"])
        if i is not None and 0 <= i < len(t["steps"]):
            line["sum"] = step_sum(t["steps"][i])
        print(json.dumps(append(line, by=a.by, tax=tax, journal=journal, steps=len(t["steps"])), ensure_ascii=False))
        return 0
    except StoreError as e:
        for fault in e.faults:
            print(fault, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
