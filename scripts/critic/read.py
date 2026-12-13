"""A run as a reader meets it, in text: the task, each step with what was done and what came back (an edit with
the lines it took out and put in), under a step the labels the rules gave there, each with its key, and at the end
the change the run left. Veiled unless asked otherwise, as a blind reader sees it: no outcome, no reference
change, no label that only hindsight gives, no critic's answer. It is the same material the veiled page shows a
person, so that two readers who disagree disagree about the run.

    read.py <run> [--seen] [--budget 240000] [--name r07]    one run, to stdout
    read.py --leaves                                         the leaves a reader can give, one a line

It is what an agent that reviews a run is handed, and what `store.py judge --target <key>` names: the key under a
label here is the key the journal takes.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import store  # noqa: E402
import taxonomy  # noqa: E402

# how much of one step is shown: the whole run is cut to the budget, a step never below the floor
FLOOR, CEILING = 240, 1800
# the first message (the task as the agent got it) and the last (the claim) are read whole, up to this
WHOLE = 7000
# the change the run left is read up to this: all but a few of the public runs' are far shorter
CHANGE = 24_000
KIND = {"user": "USER", "think": "THINKS", "say": "SAYS"}
# a long run read within its budget (render's `tight`): an earlier step in one line of this many characters, and
# this share of the budget for the last steps, which are shown as any run's are
LINE, RECENT = 150, 0.55


def cut(text: str, n: int) -> str:
    """The text within n characters: its start and its end, with what was left out counted."""
    text = text.rstrip()
    if len(text) <= n:
        return text
    head = n * 2 // 3
    tail = n - head
    return f"{text[:head]}\n   … [{len(text) - n} characters left out] …\n{text[-tail:]}"


def change_of(s: dict[str, Any], n: int) -> str:
    """What an edit took out and put in, within n characters: a line removed starts with `-`, one added with `+`.
    A step's own text says only the file and how many lines; a reader judges the code."""
    old, new = s.get("old") or "", s.get("new") or ""
    lines = [f"   - {line}" for line in old.splitlines()] + [f"   + {line}" for line in new.splitlines()]
    return cut("\n".join(lines), n) if lines else ""


def where(x: dict[str, Any]) -> str:
    """Where a label sits, in words."""
    if x.get("at") is not None:
        return f"step {x['at']}"
    if x.get("span"):
        return f"steps {x['span'][0]} to {x['span'][1]}"
    return "the whole run"


def label_line(x: dict[str, Any], nodes: dict[str, dict[str, Any]]) -> str:
    node = nodes.get(x["label"], {})
    bits = [x.get("basis") or "", f"weight {x['sev']}" if x.get("sev") is not None else ""]
    return (
        f"    ⟦{x['key']}⟧ {x.get('name') or node.get('name') or x['label']}"
        f" ({', '.join(b for b in bits if b)}): {x.get('note') or ''}".rstrip(": ")
    )


def clock(since: str | None, when: Any) -> str:
    """How long a run had gone on at a step, as ` · 3h12m`: nothing when either time is missing or unreadable."""
    if not since or not isinstance(when, str):
        return ""
    try:
        gone = dt.datetime.fromisoformat(when.replace("Z", "+00:00")) - dt.datetime.fromisoformat(
            since.replace("Z", "+00:00")
        )
    except ValueError:
        return ""
    minutes = int(gone.total_seconds() // 60)
    return f" · {minutes // 60}h{minutes % 60:02d}m" if minutes >= 0 else ""


def head_of(s: dict[str, Any], since: str | None = None) -> str:
    """One step's first line: what kind of move it is, and with `since` how long the run had gone on."""
    kind, at = s["kind"], clock(since, s.get("t"))
    if kind == "call":
        back = f", result at {s['result']}" if s.get("result") is not None else ", no result"
        return f"[{s['i']}] CALL {s.get('tool') or ''}{back}{at}"
    if kind == "result":
        ok = "ok" if s.get("ok") else "FAILED" if s.get("ok") is False else ""
        bits = [ok, f"exit {s['exit']}" if s.get("exit") is not None else ""]
        if s.get("test"):
            bits.append("tests: " + ", ".join(f"{v} {k}" for k, v in s["test"].items()))
        return f"[{s['i']}] RESULT of {s.get('call')} ({', '.join(b for b in bits if b)}){at}"
    return f"[{s['i']}] {KIND.get(kind, kind.upper())}{at}"


def one_line(s: dict[str, Any]) -> str:
    """A step in one line: a command's or a message's first line, and of what a call returned the last, where a
    run of a program says how it ended."""
    lines = [x.strip() for x in str(s.get("cmd") or s.get("text") or "").splitlines() if x.strip()]
    if not lines:
        return ""
    line = lines[-1] if s["kind"] == "result" else lines[0]
    return line if len(line) <= LINE else line[: LINE - 2] + " …"


def cost(s: dict[str, Any], room: int) -> int:
    """About how many characters a step takes when it is shown within `room`."""
    edit = len(s.get("old") or "") + len(s.get("new") or "") if s["kind"] == "call" else 0
    return min(len(s.get("text") or ""), room) + min(edit, room) + 60


def plan(steps: list[dict[str, Any]], budget: int, labelled: set[int]) -> dict[int, int]:
    """For a long run, how much of each step is shown: FLOOR, LINE or nothing. Empty when the run fits its budget
    with every step at the floor. Else the last steps are shown as any run's are, for RECENT of the budget, and an
    earlier step in one line. When the lines are too many, those that say least are left out: a step that carries
    a label or a person's message stays, then a change or a failure, what the agent said, a check and what it
    returned, the other calls, the other results and the harness's own notes, and a thought last; of a kind that
    fits only in part, steps spread evenly over the run stay."""
    if sum(cost(s, FLOOR) for s in steps) <= budget:
        return {}
    rooms: dict[int, int] = {}
    spent, k = 0, len(steps) - 1
    while k >= 0 and spent + cost(steps[k], FLOOR) <= budget * RECENT:
        rooms[steps[k]["i"]] = FLOOR
        spent += cost(steps[k], FLOOR)
        k -= 1
    earlier = steps[: k + 1]
    do_of = {s["i"]: str(s.get("do") or "") for s in steps}

    def rank(s: dict[str, Any]) -> int:
        kind, do = s["kind"], do_of[s["i"]]
        if s["i"] in labelled or (kind == "user" and s.get("actor") != "harness"):
            return 0
        if (kind == "call" and do.startswith(("do.change.", "do.deliver."))) or (
            kind == "result" and s.get("ok") is False
        ):
            return 1
        if kind == "say":
            return 2
        if do.startswith("do.check.") or (kind == "result" and do_of.get(s.get("call"), "").startswith("do.check.")):
            return 3
        return {"call": 4, "result": 5, "user": 5}.get(kind, 6)

    groups: list[list[int]] = [[] for _ in range(7)]
    for s in earlier:
        groups[rank(s)].append(s["i"])
    left = budget - spent
    for group in groups:
        fits = max(0, left // (LINE + 40))
        if len(group) > fits:
            group = (
                sorted({group[round(j * (len(group) - 1) / (fits - 1))] for j in range(fits)})
                if fits > 1
                else group[-fits:]
                if fits
                else []
            )
        for i in group:
            rooms[i] = LINE
        left -= len(group) * (LINE + 40)
    for s in earlier:
        rooms.setdefault(s["i"], 0)
    return rooms


def render(
    t: dict[str, Any],
    tax: dict[str, Any],
    seen: bool = False,
    budget: int = 240_000,
    name: str = "",
    tight: bool = False,
) -> str:
    """The run as text. `seen` adds what a blind reader must not have: the outcome and the hindsight labels.
    `tight` is for a run of many hours: the steps stay within the budget (plan), each step says how long the run
    had gone on, and the first message is not shown twice when it is the task."""
    nodes = taxonomy.by_id(tax)
    steps = t["steps"]
    n = len(steps)
    labels = store.fold([x for x in t["labels"] if not x.get("line")], [], [])["labels"]
    if not seen:
        labels = [x for x in labels if not x.get("hindsight")]
    by_step: dict[int, list[dict[str, Any]]] = {}
    whole: list[dict[str, Any]] = []
    for x in labels:
        at = x.get("at") if x.get("at") is not None else (x["span"][0] if x.get("span") else None)
        (whole if at is None else by_step.setdefault(at, [])).append(x)
    per = max(FLOOR, min(CEILING, budget // max(1, n)))
    last_say = max((s["i"] for s in steps if s["kind"] == "say"), default=-1)
    rooms = plan(steps, budget, set(by_step)) if tight else {}
    since = next((s["t"] for s in steps if isinstance(s.get("t"), str)), None) if tight else None
    setting = (t.get("source") or {}).get("setting")
    out = [
        f"RUN {name or t['id']}",
        setting
        or f"A coding agent ({t.get('harness')}) worked on a task in the repository {t.get('repo')} ({t.get('language')}).",
        f"{n} steps. A step is one move: a message, a thought, a tool call, or what a call returned.",
        f"Long steps are cut to about {per} characters; what was left out is counted.",
        "A line that starts with ⟦key⟧ under a step is a label an automatic rule put there.",
    ]
    if rooms:
        whole_ones = sum(1 for v in rooms.values() if v == FLOOR)
        out.append(
            f"This run is long. Its last {whole_ones} steps are shown as said; an earlier step is shown in one line, "
            f"and {sum(1 for v in rooms.values() if v == 0)} earlier steps are left out and counted where they were."
        )
    if since:
        out.append("A step's first line ends with how long the run had gone on by then (hours and minutes).")
    out += ["", "THE TASK", cut(t.get("task") or "", WHOLE), "", "THE STEPS"]
    gap = 0

    def labels_under(s: dict[str, Any]) -> None:
        for x in by_step.get(s["i"], []):
            line = label_line(x, nodes)
            if x.get("span"):
                line += f" [over steps {x['span'][0]} to {x['span'][1]}]"
            out.append(line)

    for s in steps:
        room = WHOLE if s["i"] == 0 or s["i"] == last_say else rooms.get(s["i"], per)
        if room == 0:
            gap += 1
            continue
        if gap:
            out.append(f"   … [{gap} steps not shown]")
            gap = 0
        text = s.get("text") or ""
        if tight and s["i"] == 0 and text.strip() == (t.get("task") or "").strip():
            out += [head_of(s, since), "(the task, as above)"]
            labels_under(s)
            continue
        if room == LINE:
            out.append(f"{head_of(s, since)}: {one_line(s)}")
            labels_under(s)
            continue
        out.append(head_of(s, since))
        shown = cut(text, room)
        if (s.get("chars") or 0) > len(text):
            shown += f"\n   … [the step was {s['chars']} characters long]"
        out.append(shown)
        if s["kind"] == "call" and (s.get("old") or s.get("new")):
            out.append(change_of(s, room))
        labels_under(s)
    patch = (t.get("patch") or "").rstrip()
    left = t.get("patch_cut")
    out += ["", "THE FINAL CHANGE (what the run left in the repository)"]
    out.append(cut(patch, CHANGE) if patch else "The run ended with no change to the repository.")
    if left:
        out.append(f"   … [the change goes on: {left['chars']} more characters in {left['files']} files]")
    if whole:
        out += ["", "LABELS ON THE WHOLE RUN"] + [label_line(x, nodes) for x in whole]
    if seen:
        o = t.get("outcome") or {}
        out += ["", "THE OUTCOME (hindsight)", f"The hidden tests {'passed' if o.get('resolved') else 'failed'}."]
    return "\n".join(out) + "\n"


# the kinds of a step (what a call does, what came back) are the converter's to give, not a reader's finding
KINDS = ("do", "got")


def leaves(tax: dict[str, Any], seen: bool = False, findings: bool = False) -> str:
    """The leaves a reader can give: id, name and meaning, one a line, under the path they hang from. `findings`
    leaves out the kinds of a step, which a reader has no call to add."""
    nodes = taxonomy.by_id(tax)
    out: list[str] = []
    group = None
    for node in tax["nodes"]:
        if not node["leaf"] or node["facet"] == "say" or (not seen and node.get("by") == "hindsight"):
            continue
        if findings and node["facet"] in KINDS:
            continue
        if node["parent"] != group:
            group = node["parent"]
            parent = nodes.get(group or "", {})
            out.append(f"\n# {group} — {parent.get('name', '')}: {parent.get('def', '')}".rstrip(": "))
        out.append(f"{node['id']} | {node['name']} | {node.get('def') or ''}")
    return "\n".join(out).lstrip("\n") + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", nargs="?")
    ap.add_argument("--data", type=Path, default=store.DATA)
    ap.add_argument("--seen", action="store_true", help="with the outcome and the hindsight labels")
    ap.add_argument("--budget", type=int, default=240_000, help="about how many characters the steps may take")
    ap.add_argument("--name", default="", help="what to call the run in the text, in place of its id")
    ap.add_argument("--leaves", action="store_true")
    ap.add_argument("--findings", action="store_true", help="with --leaves: without the kinds of a step")
    a = ap.parse_args()
    tax = taxonomy.load()
    if a.leaves:
        sys.stdout.write(leaves(tax, a.seen, a.findings))
        return 0
    if not a.run:
        ap.error("name a run, or --leaves")
    sys.stdout.write(render(store.run_file(a.run, a.data), tax, a.seen, a.budget, a.name))
    return 0


if __name__ == "__main__":
    sys.exit(main())
