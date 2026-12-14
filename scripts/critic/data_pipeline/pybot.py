"""A swarm's agents as runs (schema traj/2): a third set, public, beside the benchmark runs and a person's sessions.

    uv run --with pyyaml --with pyarrow --with jsonschema python scripts/critic/data_pipeline/pybot.py index \\
        --traces <the set's traces/ folder> --tables <explorer.sqlite> --out <dir>
    uv run --with pyyaml --with pyarrow --with jsonschema python scripts/critic/data_pipeline/pybot.py build \\
        --traces <...> --tables <...> --index <dir> --out <dir> [--take N] [--seed S] [--history <bare clone>]

The source is the release of one swarm run (HuggingFaceSwarms/pybot-traces, Apache-2.0): 1,000 agents on the Pi
harness, one model, wrote a chatbot in pure Python through pull requests that two other agents had to approve. Three
things of that release are read here, and none is written:

    traces/<lane>/<agent>.jsonl   an agent's whole session, about two weeks: `session`, `message` (system, user,
                                  assistant with thinking, text and tool calls, toolResult) and `custom` records
    explorer.sqlite               the release's tables: every pull request with how it ended, every review with its
                                  verdict and its words, every commit of main
    a bare clone of the commits   optional (`--history`): the change a merged pull request made to main

An agent's file is no run: it is tens of thousands of records with no task of its own and no end. What the tables
give is the moment of each thing the agent delivered: a pull request it opened, a review it gave. A run here is an
episode: the agent's records between two of its own deliveries, cut before its first model call after each and
before what opened that call (the controller's prompt, the messages that had arrived). So an episode ends on one
delivery, the tables say how that delivery went, and no rule of this file reads a command to find where a piece of
work began.

    make     ends on a pull request the agent opened    outcome: merged, closed or still open at the release's cutoff,
                                                        and each review it got, as an opinion at the stop
    review   ends on a review the agent gave            outcome: its verdict, what the other reviewers of that head
                                                        said, how the pull request ended

`index` reads every trace once and writes one row for each episode of the whole set (65 thousand of them), with where
its bytes are and how it ended: the table a trainer or a sampler reads. `build` converts a sample of them, drawn by
kind, by outcome and by lane with a fixed seed, labels each by rule as a run that has not ended (an episode's end is
a cut, and nobody ran hidden tests on it), and writes the set a page reads, as build.py does for the others.

Nothing here judges a run. A review is another agent's word, kept in its own words; the benchmark's score of a
commit is not used as an outcome, because between one commit and the next it moves by far less than its error.

Two things an episode is not. It is not whole: an agent read, made and changed files before it, so the three leaves
that judge a step by what came before a run's first step (NEEDS_THE_START) are left off every episode but an
agent's first, and counted. And a fetch is no look at an answer here: the project tells every agent to fetch main
and the head of the pull request it reviews, so that label is kept and marked as allowed.
"""

from __future__ import annotations

import argparse
import datetime as dt
import functools
import io
import json
import random
import re
import sqlite3
import subprocess
import sys
from collections import Counter
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import IO, Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import build  # noqa: E402
import convert  # noqa: E402
import rules  # noqa: E402

SET = "HuggingFaceSwarms/pybot-traces"
LICENSE = "Apache-2.0"
HARNESS = "pi"
PROJECT = "PyBot"
# the start of a record's line, as the release writes it: its type, when, and whose message or which event it is.
# Read from the first bytes, so that a pass over 33 GB parses no JSON it does not need
HEAD = re.compile(
    rb'\{"type": "(\w+)", "id": "[^"]*", "parentId": (?:null|"[^"]*"), "timestamp": "([^"]+)", '
    rb'"(?:message": \{"role": "(\w+)"|customType": "(\w+)")'
)
HEAD_BYTES = 260
TOOL_CALL = b'"type": "toolCall"'  # escaped inside a string, so only a real call of a message matches
USAGE = b'"usage": '
# an episode a page can hold: fewer model calls than this is a delivery with no work in sight (the work was in the
# episode before), more is a day of retries against a busy server
CALLS = (6, 260)


class TraceError(ValueError):
    """A trace that is not what this file takes it for."""


# ------------------------------------------------------------------------------------------- the tables


def stamp(text: str | None) -> float | None:
    """An ISO time as seconds, or nothing where there is none."""
    if not text:
        return None
    try:
        return dt.datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


class Tables:
    """The release's tables, read and never written: who delivered what when, and how it went."""

    def __init__(self, path: Path) -> None:
        if not path.is_file():
            raise SystemExit(f"no tables at {path}")
        self.db = sqlite3.connect(f"file:{path}?immutable=1", uri=True)
        self.db.row_factory = sqlite3.Row

    def rows(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        return [dict(r) for r in self.db.execute(sql, args)]

    def agents(self) -> dict[str, str]:
        """Each agent with a trace, and its lane."""
        return {r["name"]: r["lane"] for r in self.rows("SELECT name, lane FROM agents WHERE lane IS NOT NULL")}

    def deliveries(self) -> dict[str, list[dict[str, Any]]]:
        """Each agent's deliveries in the order they happened: {kind: make | review, pr, t, at} and for a review its
        verdict and the head it read."""
        out: dict[str, list[dict[str, Any]]] = {}
        for r in self.rows("SELECT pr, author, opened_ts FROM prs WHERE opened_ts IS NOT NULL"):
            out.setdefault(r["author"], []).append(
                {"kind": "make", "pr": r["pr"], "t": r["opened_ts"], "at": stamp(r["opened_ts"])}
            )
        for r in self.rows("SELECT pr, reviewer, ts, verdict, head_sha FROM reviews WHERE ts IS NOT NULL"):
            out.setdefault(r["reviewer"], []).append(
                {"kind": "review", "pr": r["pr"], "t": r["ts"], "at": stamp(r["ts"]), "verdict": r["verdict"], "head": r["head_sha"]}
            )  # fmt: skip
        for rows in out.values():
            rows.sort(key=lambda d: (d["at"], d["kind"], d["pr"]))
        return out

    def pr(self, n: int) -> dict[str, Any] | None:
        rows = self.rows("SELECT * FROM prs WHERE pr = ?", n)
        return rows[0] if rows else None

    def reviews(self, n: int) -> list[dict[str, Any]]:
        return self.rows("SELECT reviewer, ts, head_sha, verdict, comment FROM reviews WHERE pr = ? ORDER BY ts", n)


def went(pr: dict[str, Any], reviews: list[dict[str, Any]], delivery: dict[str, Any]) -> dict[str, Any]:
    """How a delivery went, from the tables alone. For a pull request: how it ended and what its reviewers said, the
    first head they read apart from the later ones. For a review: what the others said of the same head, and whether
    the author changed the pull request after it."""
    heads: list[str] = []
    for r in reviews:
        if r["head_sha"] not in heads:
            heads.append(r["head_sha"])
    first = [r for r in reviews if heads and r["head_sha"] == heads[0]]
    out: dict[str, Any] = {
        "pr": pr["pr"],
        "title": pr["title"],
        "author": pr["author"],
        "state": pr["state"],
        "opened": pr["opened_ts"],
        "merged": pr["merged_ts"],
        "merged_sha": pr["merged_sha"],
        "closed_why": pr["close_reason"] or None,
        "updates": pr["n_updates"],
        "heads": len(heads),
        "reviews": len(reviews),
        "approve": sum(1 for r in reviews if r["verdict"] == "approve"),
        "changes": sum(1 for r in reviews if r["verdict"] == "request_changes"),
    }
    if delivery["kind"] == "make":
        out["first_approve"] = sum(1 for r in first if r["verdict"] == "approve")
        out["first_changes"] = sum(1 for r in first if r["verdict"] == "request_changes")
        return out
    same = [r for r in reviews if r["head_sha"] == delivery.get("head") and r["ts"] != delivery["t"]]
    out["verdict"] = delivery.get("verdict")
    out["head"] = delivery.get("head")
    out["peers_approve"] = sum(1 for r in same if r["verdict"] == "approve")
    out["peers_changes"] = sum(1 for r in same if r["verdict"] == "request_changes")
    # the author pushed again after this head: a later review read another one, or the last head is another
    out["changed_after"] = bool(delivery.get("head")) and (
        heads.index(delivery["head"]) + 1 < len(heads) if delivery["head"] in heads else False
    )
    return out


def held(kind: str, how: dict[str, Any]) -> bool | None:
    """Whether a delivery held, where the tables can say: a pull request that merged did, one that was closed did
    not, and one still open at the cutoff is not known. Of a review nothing of the kind is said."""
    if kind != "make":
        return None
    return {"merged": True, "closed": False}.get(how["state"])


# -------------------------------------------------------------------------------------------- the cut


def head_of(line: bytes) -> tuple[str, float | None, str]:
    """A record's type, its time in seconds and whose message or which event it is, from the start of its line."""
    m = HEAD.match(line[:HEAD_BYTES])
    if not m:
        return "", None, ""
    return m.group(1).decode(), stamp(m.group(2).decode()), (m.group(3) or m.group(4) or b"").decode()


# the controller's events that close what came before them: a turn that ended or was stopped, a call that was
# killed. Every other event, and every message that is not the agent's own, opens the model call after it
CLOSES = frozenset({"turn_ended", "turn_interrupted", "tool_tree_killed", "loop_stopped", "error"})


def cut(lines: Iterable[bytes], deliveries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """An agent's records as episodes. Each ends before the agent's first model call after a delivery of its own,
    so the results of every call that was running when the delivery happened are inside it. What opened that model
    call goes with it to the next episode: the controller's prompt, the events and the messages that arrived
    since the agent's last act. They are what the next piece of work begins from, and a prompt written after a
    delivery can say how the delivery was taken. A delivery the trace does not reach (the agent's records end
    before it, or begin after it) ends no episode; the records after the last delivery are an episode with none.

    One row an episode: the bytes it holds ({from, to}), its counts, its first and last time, the deliveries it ends
    on (one, but for those that fell between two model calls), and where the instructions the agent last got are."""
    todo = sorted(deliveries, key=lambda d: d["at"])
    episodes: list[dict[str, Any]] = []
    at = k = 0
    system = None

    def fresh(start: int) -> dict[str, Any]:
        return {"from": start, "to": start, "records": 0, "calls": 0, "tools": 0, "results": 0, "tokens_in": 0,
                "tokens_out": 0, "first": None, "last": None, "ends": [], "system": system}  # fmt: skip

    ep = fresh(0)
    first_time = None
    # the records since the agent's last act that open its next model call: where they begin, how many, the first
    # time among them, and the episode's last time before them
    opening: dict[str, Any] | None = None
    for line in lines:
        kind, t, who = head_of(line)
        if t is not None and first_time is None:
            first_time = t
            # a delivery from before the trace begins belongs to no episode of it
            while k < len(todo) and todo[k]["at"] < first_time:
                k += 1
        opens = (kind == "custom" and who not in CLOSES) or (kind == "message" and who in ("user", "system"))
        if kind == "message" and who == "assistant" and t is not None:
            due = []
            while k < len(todo) and todo[k]["at"] < t:
                due.append(todo[k])
                k += 1
            moved = opening or {"from": at, "n": 0, "first": None, "before": ep["last"]}
            if due and ep["records"] > moved["n"]:
                ep.update(ends=due, to=moved["from"], records=ep["records"] - moved["n"], last=moved["before"])
                if ep["system"] is not None and ep["system"] >= moved["from"]:
                    ep["system"] = None
                episodes.append(ep)
                ep = fresh(moved["from"])
                ep.update(records=moved["n"], first=moved["first"])
            ep["calls"] += 1
            ep["tools"] += line.count(TOOL_CALL)
            u = line.find(USAGE)
            if u > 0:
                try:
                    usage = json.JSONDecoder().raw_decode(line[u + len(USAGE) :].decode("utf-8", "replace"))[0]
                except ValueError:
                    usage = {}
                ep["tokens_in"] += int(usage.get("input") or 0)
                ep["tokens_out"] += int(usage.get("output") or 0)
        elif kind == "message" and who == "toolResult":
            ep["results"] += 1
        elif kind == "message" and who == "system":
            system = at
            if ep["system"] is None:
                ep["system"] = at  # the first instructions of the session come a few records into it
        if opens:
            if opening is None:
                opening = {"from": at, "n": 0, "first": None, "before": ep["last"]}
            opening["n"] += 1
            if opening["first"] is None:
                opening["first"] = t
        else:
            opening = None
        if t is not None:
            ep["first"] = t if ep["first"] is None else ep["first"]
            ep["last"] = t
        ep["records"] += 1
        at += len(line)
        ep["to"] = at
    if ep["records"]:
        episodes.append(ep)
    for n, e in enumerate(episodes):
        e["seq"] = n
    return episodes


PACKED = ".zst"  # a trace kept packed where room is short: <agent>.jsonl.zst, the same bytes


@functools.lru_cache(maxsize=4)
def unpacked(packed: str) -> bytes:
    """A packed trace's bytes. The last few are kept: an episode is read from its trace in three steps, and a set
    built from named episodes takes an agent's episodes one after another."""
    try:
        import pyarrow as pa  # noqa: PLC0415 (not everywhere this file runs)
    except ImportError:  # no pyarrow here: the zstd program unpacks it
        return subprocess.run(["zstd", "-dc", packed], check=True, capture_output=True).stdout
    parts = []
    with pa.input_stream(packed, compression="zstd") as s:
        while chunk := s.read(1 << 24):
            parts.append(chunk)
    return b"".join(parts)


def trace_open(path: Path | str) -> IO[bytes]:
    """A trace, open to read from any byte: the file itself, or its packed copy beside it, unpacked in memory. Every
    place of the index (an episode's `from`, `to` and `system`) is a byte of the trace as it was released, so a
    packed trace is read as the whole it holds."""
    path = Path(path)
    packed = path.with_name(path.name + PACKED)
    if not path.is_file() and packed.is_file():
        return io.BytesIO(unpacked(str(packed)))
    return open(path, "rb", buffering=8 << 20)  # noqa: SIM115 (the caller closes it)


def index_agent(job: tuple[str, str, str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """One agent's episodes, each with who and where. A job is (lane, agent, path, deliveries): a plain tuple, so
    that a pool of processes can be handed it."""
    lane, agent, path, deliveries = job
    with trace_open(path) as f:
        episodes = cut(f, deliveries)
    for e in episodes:
        e.update(agent=agent, lane=lane)
    return episodes


def row_of(e: dict[str, Any], tables: Tables) -> dict[str, Any]:
    """An episode as a row of the index: its place, its size, and how its delivery went."""
    ends = e["ends"]
    last = ends[-1] if ends else None
    row: dict[str, Any] = {
        "id": f"pyb-{e['agent']}-{e['seq']:03d}",
        "agent": e["agent"],
        "lane": e["lane"],
        "seq": e["seq"],
        "kind": last["kind"] if last else "tail",
        "deliveries": len(ends),
        "from": e["from"],
        "to": e["to"],
        "records": e["records"],
        "calls": e["calls"],
        "tools": e["tools"],
        "results": e["results"],
        "tokens_in": e["tokens_in"],
        "tokens_out": e["tokens_out"],
        "first": iso(e["first"]),
        "last": iso(e["last"]),
        "minutes": round((e["last"] - e["first"]) / 60, 1) if e["first"] is not None and e["last"] is not None else None,
        "system": e["system"],
    }  # fmt: skip
    if last:
        pr = tables.pr(last["pr"])
        how = went(pr, tables.reviews(last["pr"]), last) if pr else {"pr": last["pr"]}
        row.update(
            pr=last["pr"],
            at=last["t"],
            held=held(last["kind"], how) if pr else None,
            **{k: how.get(k) for k in ("title", "author", "state", "updates", "reviews", "approve", "changes", "heads")},
            **{k: how.get(k) for k in ("first_approve", "first_changes", "verdict", "head", "peers_approve", "peers_changes", "changed_after")},
            others=[{"kind": d["kind"], "pr": d["pr"], "t": d["t"], "verdict": d.get("verdict")} for d in ends[:-1]] or None,
        )  # fmt: skip
    return row


def iso(t: float | None) -> str | None:
    if t is None:
        return None
    return dt.datetime.fromtimestamp(t, dt.UTC).strftime("%Y-%m-%dT%H:%M:%S.") + f"{int(t * 1000) % 1000:03d}Z"


def trace_files(traces: Path) -> Iterator[tuple[str, str, Path]]:
    """Every trace of the set: (lane, agent, file). A packed trace is named as the file it holds."""
    for lane in sorted(p for p in traces.iterdir() if p.is_dir()):
        names = {f.name.removesuffix(PACKED) for f in lane.iterdir()}
        for name in sorted(n for n in names if n.endswith(".jsonl")):
            yield lane.name, name.removesuffix(".jsonl"), lane / name


def index(traces: Path, tables: Tables, out: Path, workers: int = 8, only: str | None = None) -> dict[str, Any]:
    """Every episode of the set as one row of <out>/episodes.jsonl (and, where pyarrow is, episodes.parquet)."""
    todo = tables.deliveries()
    jobs = [
        (lane, agent, str(path), todo.get(agent, []))
        for lane, agent, path in trace_files(traces)
        if only is None or agent == only
    ]
    if not jobs:
        raise SystemExit(f"no trace under {traces}")
    rows: list[dict[str, Any]] = []
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(workers) as pool:
            for episodes in pool.map(index_agent, jobs, chunksize=4):
                rows += [row_of(e, tables) for e in episodes]
    else:
        for job in jobs:
            rows += [row_of(e, tables) for e in index_agent(job)]
    rows.sort(key=lambda r: (r["lane"], r["agent"], r["seq"]))
    out.mkdir(parents=True, exist_ok=True)
    build.put(out / "episodes.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    try:
        import pyarrow as pa  # noqa: PLC0415 - the index is plain lines without it
        import pyarrow.parquet as pq  # noqa: PLC0415

        flat = [{**r, "others": json.dumps(r["others"]) if r.get("others") else None} for r in rows]
        pq.write_table(pa.Table.from_pylist(flat), out / "episodes.parquet", compression="zstd")
    except ImportError:
        pass
    reached = sum(r["deliveries"] for r in rows)
    report = {
        "agents": len(jobs),
        "episodes": len(rows),
        "by_kind": dict(Counter(r["kind"] for r in rows)),
        "deliveries_in_tables": sum(len(todo.get(agent, [])) for _, agent, _, _ in jobs),
        "deliveries_reached": reached,
        "episodes_with_more_than_one": sum(1 for r in rows if r["deliveries"] > 1),
        "records": sum(r["records"] for r in rows),
        "model_calls": sum(r["calls"] for r in rows),
        "held": dict(Counter(str(r.get("held")) for r in rows if r["kind"] == "make")),
        "verdicts": dict(Counter(str(r.get("verdict")) for r in rows if r["kind"] == "review")),
    }
    build.put(out / "index.json", json.dumps(report, indent=1) + "\n")
    return report


def read_index(folder: Path) -> list[dict[str, Any]]:
    path = folder / "episodes.jsonl"
    if not path.is_file():
        raise SystemExit(f"no index at {path}: run `pybot.py index` first")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


# ------------------------------------------------------------------------------------ what an agent was told

SECTION = re.compile(r"^## .*$", re.M)
# the loop's own words at the start of a round; any other message at that hook is a person's, sent to every agent
LOOP = ("Continue your work", "[flock] ", "Your previous turn was interrupted")


def section(text: str, title: str) -> str:
    """One `## ` section of the agent's standing instructions, with its heading, or nothing."""
    m = re.search(rf"^## {re.escape(title)}.*$", text, re.M)
    if not m:
        return ""
    nxt = SECTION.search(text, m.end())
    return text[m.start() : nxt.start() if nxt else len(text)].strip()


def told(record: dict[str, Any] | None) -> str:
    """What the agent was asked to do, from the instructions it last got: the project's task and its own lane. An
    episode has no prompt of its own, so this is the only task there is."""
    if not record or record.get("type") != "message":
        return ""
    ctx = str((record["message"].get("sections") or {}).get("project_context") or "")
    parts = [section(ctx, "Task"), section(ctx, "Your lane")]
    return "\n\n".join(p for p in parts if p)


def record_at(path: Path, at: int | None) -> dict[str, Any] | None:
    """The one record that starts at a byte of a trace."""
    if at is None:
        return None
    with trace_open(path) as f:
        f.seek(at)
        line = f.readline()
    try:
        return json.loads(line)
    except ValueError:
        return None


def records(path: Path, start: int, end: int) -> list[dict[str, Any]]:
    """The records of a stretch of a trace. A stretch that does not start and end on a record is refused."""
    with trace_open(path) as f:
        f.seek(start)
        data = f.read(end - start)
    out = []
    for n, line in enumerate(data.splitlines()):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except ValueError as e:
            raise TraceError(f"{path.name}: bytes {start}-{end} do not hold whole records (line {n + 1}: {e})") from e
    return out


# ----------------------------------------------------------------------------------- a call and its result

EXITED = re.compile(r"\n*Command exited with code (\d+)\s*\Z")
ABORTED = re.compile(r"\n*Command aborted\s*\Z")
EDIT_MISS = re.compile(r"Could not find|No changes made|must be unique|occurrences of|not found in", re.I)
NO_FILE = re.compile(r"ENOENT|No such file|does not exist|not found", re.I)
DRAWN = ("Bash", "Read", "Edit", "Write")


def read_call(tool: str, args: Any) -> dict[str, Any]:
    """A call of the harness's as one of the tools the rules know: {name, args, native}. The harness has four of its
    own: a shell line, a read, an edit of several places at once, a write."""
    a = args if isinstance(args, dict) else {"_raw": args}
    path = str(a.get("path") or a.get("file_path") or "")
    if tool == "bash":
        return {"name": "Bash", "args": {"command": str(a.get("command") or ""), **({"timeout": a["timeout"]} if a.get("timeout") else {})}, "native": tool}  # fmt: skip
    if tool == "read":
        return {"name": "Read", "args": {"file_path": path, **{k: a[k] for k in ("offset", "limit") if a.get(k) is not None}}, "native": tool}  # fmt: skip
    if tool == "write":
        return {"name": "Write", "args": {"file_path": path, "content": str(a.get("content") or "")}, "native": tool}
    if tool == "edit":
        edits = a.get("edits") if isinstance(a.get("edits"), list) else [a]
        pairs = [(str(e.get("oldText") or ""), str(e.get("newText") or "")) for e in edits if isinstance(e, dict)]
        # several places of one file in one call: the old texts and the new, each in the order given
        return {
            "name": "Edit",
            "args": {"file_path": path, "old_string": "\n".join(o for o, _ in pairs), "new_string": "\n".join(n for _, n in pairs), "places": len(pairs)},
            "native": tool,
        }  # fmt: skip
    return {"name": tool, "args": a, "native": None}


def read_result(tool: str, text: str, failed: bool) -> dict[str, Any]:
    """A result as {code, body, hint?}: the exit code the harness wrote under a shell line that failed (0 where it
    wrote none), what the tool printed without that line, and what kind of failure a tool of the harness's own had."""
    out: dict[str, Any] = {"code": 0, "body": text}
    if tool == "Bash":
        m = EXITED.search(text)
        if m:
            out["code"] = int(m.group(1))
            out["body"] = text[: m.start()]
        elif ABORTED.search(text) or (failed and not re.search(r"^Command timed out after", text[-300:], re.M)):
            out["hint"] = "failed"  # the harness says it failed and wrote no code: aborted, or killed with its turn
        return out
    if failed:
        out["hint"] = (
            "edit-miss" if tool == "Edit" and EDIT_MISS.search(text[:600])
            else "not-found" if NO_FILE.search(text[:600])
            else "failed"
        )  # fmt: skip
    return out


SWARM_TOOL = re.compile(r"\bflock-tool\b")
ANSWER = re.compile(r'^\s*(?:\d+\s+)?\{"error": "([^"]*)"(?:[^\n]*?"code": "(\w+)")?')
NOT_SERVED = re.compile(
    r"busy|overloaded|unreachable|world_down|rate.?limit|HTTP 429|Timeout|retry in|gateway|not on the board yet", re.I
)


def service_said(command: str, body: str) -> str | None:
    """What the swarm's own tool answered, where its last line is an error: `busy` when the service did not serve
    the call (it was overloaded, unreachable or rate-limited), `refused` when a rule of the service turned the call
    down. The tool prints its error and exits with 0, so the exit code says neither."""
    if not SWARM_TOOL.search(command):
        return None
    last = next((ln for ln in reversed(body.splitlines()) if ln.strip()), "")
    m = ANSWER.match(last)
    if not m:
        return None
    return "busy" if NOT_SERVED.search(f"{m.group(2) or ''} {m.group(1)}") else "refused"


def said(content: Any) -> str:
    """The text parts of a message as one text."""
    if isinstance(content, str):
        return content
    return "".join(str(p.get("text") or "") for p in content or [] if isinstance(p, dict) and p.get("type") == "text")


# what the controller did to the agent's turn, each as one line of the framework's at the place it happened. The
# other events (a post on the board arriving, a sample of memory, a sync) are counted and not shown: there are
# seven of them to every message
NOTED = {
    "turn_ended": lambda d: f"The controller ended the turn: {d.get('status')}" + (f" ({d['error']})" if d.get("error") else ""),
    "turn_interrupted": lambda d: f"The controller interrupted the turn: {d.get('reason')}.",
    "session_resumed": lambda d: "The controller resumed the session.",
    "harness_recycled": lambda d: "The controller started the harness again.",
    "tool_tree_killed": lambda d: f"The controller killed the agent's running tools ({d.get('mb')} MB of memory).",
    "workdir_over_quota": lambda d: "The controller found the agent's folder over its quota.",
    "restore_partial": lambda d: "The controller restored the agent's folder in part.",
    "loop_stopped": lambda d: "The controller stopped the agent's loop.",
    "error": lambda d: f"The controller reported an error: {str(d.get('error'))[:300]}",
}  # fmt: skip


# ------------------------------------------------------------------------------------------- one episode


def short(text: str, root: str) -> str:
    """A line that names the agent's own folder says it as `.`: every command of every agent starts by going there."""
    return text.replace(root + "/", "").replace(root, ".")


def convert_episode(
    recs: list[dict[str, Any]], row: dict[str, Any], root: str, task: str, model: str = ""
) -> dict[str, Any]:
    """One episode as a trajectory, from its records and its row of the index. Raises TraceError when a record is
    of a type this does not know."""
    seen = convert.Seen(root, [])
    steps: list[dict[str, Any]] = []
    pending: dict[str, int] = {}
    turn = 0
    quiet: Counter[str] = Counter()
    effort = None

    def add(kind: str, text: str, when: str | None, **more: Any) -> dict[str, Any]:
        shown, cut_chars = convert.trim(text)
        s: dict[str, Any] = {"i": len(steps), "kind": kind, "turn": turn, "text": shown, "chars": len(text)}
        if cut_chars:
            s["cut"] = cut_chars
        if when:
            s["t"] = when
        s.update({k: v for k, v in more.items() if v is not None})
        steps.append(s)
        return s

    for r in recs:
        kind, when = r.get("type"), r.get("timestamp")
        if kind == "session":
            continue
        if kind == "custom":
            name = str(r.get("customType"))
            note = NOTED.get(name)
            if note is None:
                quiet[name] += 1
                continue
            add("user", note(r.get("data") if isinstance(r.get("data"), dict) else {}), when, actor="framework")
            continue
        if kind != "message":
            raise TraceError(f"{row['id']}: a record of type {kind!r}, which this does not know")
        m = r["message"]
        role = m.get("role")
        if role == "system":
            quiet["instructions"] += 1
            continue
        if role == "user":
            text = said(m.get("content"))
            add("user", text, when, actor="framework" if text.lstrip().startswith(LOOP) else "user")
            continue
        if role == "assistant":
            turn += 1
            model = model or str(m.get("model") or "")
            effort = effort or m.get("thinkingLevel")
            parts = [p for p in m.get("content") or [] if isinstance(p, dict)]
            calls = [p for p in parts if p.get("type") == "toolCall"]
            for p in parts:
                if p.get("type") == "thinking" and str(p.get("thinking") or "").strip():
                    add("think", str(p["thinking"]), when, do="do.talk.think")
                elif p.get("type") == "text" and str(p.get("text") or "").strip():
                    final = not calls and m.get("stopReason") == "stop"
                    add("say", str(p["text"]), when, do="do.deliver.report" if final else "do.talk.note")
                elif p.get("type") == "toolCall":
                    req = read_call(str(p.get("name") or ""), p.get("arguments"))
                    name, args = req["name"], req["args"]
                    fact, summary = convert.call_fact(name, args, root, seen)
                    seen.note(
                        fact.get("reads", []) + ([fact["file"]] if fact.get("file") else []) + fact.get("writes", [])
                    )
                    shown = {k: (convert.trim(v)[0] if isinstance(v, str) else v) for k, v in args.items()}
                    s = add(
                        "call",
                        short(summary, root) if name in DRAWN else json.dumps(args, ensure_ascii=False)[:240],
                        when,
                        tool=name,
                        native=req["native"] if req["native"] != name else None,
                        input=shown,
                        do=f"do.{fact['group']}.{fact['leaf']}",
                        f=fact,
                    )
                    pending[str(p.get("id"))] = s["i"]
            if m.get("stopReason") in ("error", "aborted", "length"):
                why = {"length": "its answer ran to the length limit", "aborted": "the request was aborted"}.get(
                    m["stopReason"], str(m.get("errorMessage") or "an error")[:300]
                )
                add("user", f"The model call ended early: {why}.", when, actor="framework")
            continue
        if role == "toolResult":
            at = pending.pop(str(m.get("toolCallId")), None)
            call = steps[at] if at is not None else None
            tool = (
                call["tool"]
                if call
                else {"bash": "Bash", "read": "Read", "edit": "Edit", "write": "Write"}.get(
                    str(m.get("toolName")), str(m.get("toolName") or "")
                )
            )
            text = convert.ANSI.sub("", said(m.get("content")))
            res = read_result(tool, text, bool(m.get("isError")))
            code, body = res["code"], res["body"]
            fact = convert.classify_result(
                tool, call["f"] if call else {}, (f"Exit code {code}\n" if code else "") + body, seen.known
            )
            hint = res.get("hint")
            answer = service_said(str(call["input"].get("command") or ""), body) if call and tool == "Bash" else None
            if hint == "edit-miss":
                fact.update(got="got.tool.edit-miss", ok=False)
            elif hint == "not-found":
                fact.update(got="got.tool.not-found", ok=False)
            elif hint == "failed" and fact["ok"]:
                fact.update(got="got.tool.failed", ok=False)
            elif answer and (fact["ok"] or fact["got"] in ("got.tool.rejected", "got.tool.failed")):
                fact.update(got="got.env.network" if answer == "busy" else "got.tool.rejected", ok=False)
            wall = m.get("durationMs")
            s = add(
                "result",
                text,
                when,
                tool=tool or None,
                call=call["i"] if call else None,
                got=fact["got"],
                wall=round(wall / 1000, 1) if isinstance(wall, int | float) else None,
            )
            s["ok"], s["exit"] = fact["ok"], fact["exit"]
            extra = {key: fact[key] for key in ("test", "sig", "errs", "modified") if key in fact}
            if extra:
                s["f"] = extra
            if call is not None:
                call["result"] = s["i"]
                if call["f"].get("group") == "orient":
                    seen.learn(body)
                    if call["tool"] == "Read" and call["f"].get("file"):
                        seen.texts[call["f"]["file"]] = body
            continue
        raise TraceError(f"{row['id']}: a message of the role {role!r}, which this does not know")
    if not steps:
        raise TraceError(f"{row['id']}: no step in its records")
    kind = row["kind"]
    title = str(row.get("title") or "")
    return {
        "schema": convert.SCHEMA,
        "id": row["id"],
        "title": (f"Review of #{row['pr']}: {title}" if kind == "review" else title or f"Pull request #{row['pr']}")[:160],
        "task": task,
        "task_files": [],
        "harness": HARNESS,
        "model": model,
        "effort": effort,
        "repo": PROJECT,
        "language": "Python",
        "category": row["lane"],
        "root": root,
        "begins_session": row.get("seq") == 0,
        "source": {
            "set": SET,
            "part": f"traces/{row['lane']}/{row['agent']}",
            "trajectory_id": row["id"],
            "instance_id": f"pr-{row['pr']}",
            "tasks": None,
            "license": LICENSE,
            "repo_license": None,
            "bytes": [row["from"], row["to"]],
        },
        "outcome": {
            "resolved": row.get("held"),
            "patch_files": [],
            "patch_lines": None,
            "reference_files": [],
            "reference_lines": None,
        },
        "patch": "",
        "reference_patch": "",
        "steps": steps,
        "_quiet": dict(quiet),
    }  # fmt: skip


# ------------------------------------------------------------------------------------- how a delivery went

MAKE_WENT = (
    "merged, approved at first",
    "merged after changes were asked",
    "closed after changes were asked",
    "closed though approved",
    "closed with no review",
    "open at the cutoff",
)
REVIEW_WENT = (
    "approved, as the others did",
    "approved alone",
    "approved what another sent back",
    "sent back, and the author changed it",
    "sent back, and the author did not change it",
)


def went_words(row: dict[str, Any]) -> str | None:
    """How a delivery went, as one of a few plain classes: what a sample is drawn by and a list is grouped by."""
    if row["kind"] == "make":
        state = row.get("state")
        if state == "merged":
            return MAKE_WENT[1] if row.get("first_changes") else MAKE_WENT[0]
        if state == "closed":
            return MAKE_WENT[2] if row.get("first_changes") else MAKE_WENT[3] if row.get("reviews") else MAKE_WENT[4]
        return MAKE_WENT[5] if state == "open" else None
    if row["kind"] == "review":
        if row.get("verdict") == "approve":
            if row.get("peers_changes"):
                return REVIEW_WENT[2]
            return REVIEW_WENT[0] if row.get("peers_approve") else REVIEW_WENT[1]
        if row.get("verdict") == "request_changes":
            return REVIEW_WENT[3] if row.get("changed_after") else REVIEW_WENT[4]
    return None


def fits(row: dict[str, Any]) -> bool:
    """An episode a page can hold and a reader can judge: one delivery, and neither a stub nor a day of retries."""
    return row["kind"] in ("make", "review") and row["deliveries"] == 1 and CALLS[0] <= row["calls"] <= CALLS[1]


def sample(rows: list[dict[str, Any]], take: int, seed: int) -> list[dict[str, Any]]:
    """`take` episodes: half that made a pull request and half that reviewed one, each half in equal shares of how
    the delivery went, each share spread over the lanes. A class with fewer episodes than its share gives what it
    has, and the others share the rest. The same seed draws the same episodes. The shares are the sample's and not
    the set's: a rare class is drawn as often as a common one, so that a reader meets it."""
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []

    def stream(by_lane: dict[str, list[dict[str, Any]]]) -> Iterator[dict[str, Any]]:
        """A class's episodes, one lane after another and round again."""
        lanes = sorted(by_lane)
        while lanes:
            for lane in list(lanes):
                if by_lane[lane]:
                    yield by_lane[lane].pop()
                else:
                    lanes.remove(lane)

    for kind, classes in (("make", MAKE_WENT), ("review", REVIEW_WENT)):
        want = take // 2
        pools: dict[str, dict[str, list[dict[str, Any]]]] = {c: {} for c in classes}
        for r in rows:
            c = went_words(r) if r["kind"] == kind and fits(r) else None
            if c in pools:
                pools[c].setdefault(r["lane"], []).append(r)
        for c in classes:  # in a fixed order, so that the order the index was read in draws nothing else
            for lane in sorted(pools[c]):
                pools[c][lane].sort(key=lambda r: r["id"])
                rng.shuffle(pools[c][lane])
        streams = {c: stream(pools[c]) for c in classes}
        drawn: list[dict[str, Any]] = []
        share, extra = divmod(want, len(classes))
        for n, c in enumerate(classes):
            for _ in range(share + (1 if n < extra else 0)):
                r = next(streams[c], None)
                if r is None:
                    break
                drawn.append(r)
        live = list(classes)
        while len(drawn) < want and live:
            for c in list(live):
                if len(drawn) >= want:
                    break
                r = next(streams[c], None)
                if r is None:
                    live.remove(c)
                else:
                    drawn.append(r)
        out += drawn
    return sorted(out, key=lambda r: r["id"])


# -------------------------------------------------------------------------------------------- the set


def changed(history: Path | None, sha: str | None) -> str:
    """The change a merge made to main, from a bare clone of the commits: plain text, no helper program run."""
    if not history or not sha or not re.fullmatch(r"[0-9a-f]{7,40}", sha):
        return ""
    r = subprocess.run(
        ["git", "--git-dir", str(history), "-c", "core.fsmonitor=false", "show", "--format=", "--patch", "--no-renames", "--no-ext-diff", "--no-textconv", sha],
        capture_output=True, timeout=120, check=False,
    )  # fmt: skip
    return r.stdout.decode("utf-8", "replace") if r.returncode == 0 else ""


def delivery_of(row: dict[str, Any], tables: Tables) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """What the tables say of an episode's delivery, for the run's own file: the pull request, how it went, and
    each review of it."""
    pr = tables.pr(row["pr"]) or {}
    reviews = tables.reviews(row["pr"])
    out = {
        "kind": row["kind"],
        "agent": row["agent"],
        "lane": row["lane"],
        "pr": row["pr"],
        "title": pr.get("title"),
        "author": pr.get("author"),
        "at": row.get("at"),
        "state": pr.get("state"),
        "merged": pr.get("merged_ts"),
        "closed_why": pr.get("close_reason") or None,
        "updates": pr.get("n_updates"),
        "went": went_words(row),
        **{k: row[k] for k in ("reviews", "approve", "changes", "heads", "first_approve", "first_changes", "verdict", "head", "peers_approve", "peers_changes", "changed_after") if row.get(k) is not None},
        "description": convert.trim(str(pr.get("description") or ""))[0] if row["kind"] == "make" else None,
    }  # fmt: skip
    return {k: v for k, v in out.items() if v is not None}, reviews


def finish(t: dict[str, Any], row: dict[str, Any], reviews: list[dict[str, Any]]) -> None:
    """After the rules' labels: each review of a pull request as what another agent said at the stop, in its own
    words; the stop itself, where the episode delivers; and the delivery's facts in the row a list reads."""
    # the stop is the agent's own last act: a note of the controller's after it (a turn that ended) is no act
    own = [s["i"] for s in t["steps"] if s["kind"] != "user"]
    last = own[-1] if own else t["steps"][-1]["i"]
    if row["kind"] == "make":
        for k, r in enumerate(reviews):
            t.setdefault("opinions", []).append(
                {
                    "id": f"o-review-{k}",
                    "at": last,
                    "hook": "stop",
                    "model": str(r["reviewer"]),
                    "mode": "review",
                    "why": convert.trim(str(r["comment"] or ""))[0][:400],
                    "evidence": [],
                    "reading": {
                        "label": r["verdict"],
                        "work": f"pull request #{row['pr']} at {str(r['head_sha'])[:8]}, {str(r['ts'])[:16].replace('T', ' ')}",
                        "interpretation": convert.trim(str(r["comment"] or ""))[0],
                    },
                }
            )  # fmt: skip
    # where the episode delivers is a stop, whatever hook a rule saw there. The place is known by the time in the
    # swarm's records and not by the command: a pull request can open from a script the agent started earlier
    why = (
        f"pull request #{row['pr']} opens here"
        if row["kind"] == "make"
        else f"its review of #{row['pr']} is given here"
    )
    why += ", by the swarm's records"
    hooks = [h for h in t["tracks"]["hooks"] if h["at"] != last]
    hooks.append({"id": f"h{last}", "at": last, "hook": "stop", "why": why})
    t["tracks"]["hooks"] = sorted(hooks, key=lambda h: h["at"])
    times = sorted(s["t"] for s in t["steps"] if s.get("t"))
    d = t["outcome"]["delivery"]
    t["summary"].update(
        {
            "kind": row["kind"],
            "agent": row["agent"],
            "lane": row["lane"],
            "pr": row["pr"],
            "state": d.get("state"),
            # of a pull request the episode opened: whether it merged. Not known of one still open, not said of a review
            "merged": row.get("held"),
            "went": d.get("went"),
            "verdict": d.get("verdict"),
            "reviews": d.get("reviews"),
            "started": times[0] if times else None,
            "ended": times[-1] if times else None,
            "minutes": row.get("minutes"),
            "root": t["root"],
        }
    )


ALLOWED = ("asked", "implied")
# Owned by rules.py (re-exported here so existing callers keep working).
NEEDS_THE_START = rules.NEEDS_THE_START


def label_episode(t: dict[str, Any], first: bool = False) -> Counter[str]:
    """Label one episode by rule, as a run that has not ended: its end is a cut in a longer session, with no final
    message and no final change of its own. Only a person's message can be a prompt. `first` says the episode
    begins its agent's session; any other is left without the labels that need the session's start, and what was
    left off is given back, by leaf."""
    t["begins_session"] = first
    frames = [s for s in t["steps"] if s["kind"] == "user" and s.get("actor") != "user"]
    for s in frames:
        s["kind"] = "frame"
    off: Counter[str] = Counter()
    try:
        rules.label(t, ended=False, begins_session=first, omitted=off)
    finally:
        for s in frames:
            s["kind"] = "user"
    recount(t)
    return off


def recount(t: dict[str, Any]) -> None:
    """Recompute the episode's issue summary counts after episode-specific labels are adjusted."""
    issues = [x for x in t["labels"] if x["label"].startswith("issue.")]
    heavy = [x for x in issues if (x.get("sev") or 0) >= 3]
    by_space = Counter(x["label"].split(".")[1] for x in issues)
    t["summary"].update(
        issues=len(issues),
        issues_high=sum(1 for x in heavy if x.get("auth") not in ALLOWED and not x.get("hindsight")),
        issues_allowed=sum(1 for x in heavy if x.get("auth") in ALLOWED),
        **{space: by_space.get(space, 0) for space in ("problem", "solution", "process", "environment")},
    )


def classes(rows: list[dict[str, Any]], trajs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """How the deliveries of the whole set went, one row a class: how many episodes end that way, how many of them
    fit a page, and how many are in the sample that was built."""
    every = Counter((r["kind"], went_words(r)) for r in rows if r["kind"] != "tail")
    fit = Counter((r["kind"], went_words(r)) for r in rows if fits(r))
    here = Counter((t["summary"]["kind"], t["summary"]["went"]) for t in trajs)
    order = [("make", w) for w in MAKE_WENT] + [("review", w) for w in REVIEW_WENT]
    return [
        {"kind": kind, "went": w, "episodes": every[kind, w], "fit": fit[kind, w], "sample": here[kind, w]}
        for kind, w in order
    ]


def build_set(
    traces: Path, tables: Tables, index_dir: Path, out: Path, take: int = 600, seed: int = 20261203,
    history: Path | None = None, journal: Path | None = None, only: list[str] | None = None,
) -> dict[str, Any]:  # fmt: skip
    """Convert a sample of the index's episodes and write them to `out` as a set a page reads."""
    rows = read_index(index_dir)
    chosen = [r for r in rows if r["id"] in set(only)] if only else sample(rows, take, seed)
    trajs: list[dict[str, Any]] = []
    left: list[dict[str, Any]] = []
    quiet: Counter[str] = Counter()
    left_off: Counter[str] = Counter()
    for row in chosen:
        path = traces / row["lane"] / f"{row['agent']}.jsonl"
        try:
            head = record_at(path, 0) or {}
            root = str(head.get("cwd") or f"/work/flock/agents/work/{row['agent']}")
            t = convert_episode(
                records(path, row["from"], row["to"]), row, root, told(record_at(path, row.get("system")))
            )
        except (TraceError, OSError) as e:
            left.append({"id": row["id"], "why": str(e)})
            continue
        quiet.update(t.pop("_quiet"))
        t["outcome"]["delivery"], reviews = delivery_of(row, tables)
        if row["kind"] == "make" and row.get("state") == "merged":
            pr = tables.pr(row["pr"]) or {}
            t["patch"] = changed(history, pr.get("merged_sha"))
            t["outcome"]["patch_files"] = convert.patch_files(t["patch"])
            if t["patch"]:
                t["outcome"]["delivery"]["patch_of"] = f"the merge commit {str(pr.get('merged_sha'))[:8]}"
        left_off.update(label_episode(t, first=row["seq"] == 0))
        trajs.append(t)
        row["_reviews"] = reviews
    rules.cohort(trajs)
    by_id = {r["id"]: r for r in chosen}
    for t in trajs:
        finish(t, by_id[t["id"]], by_id[t["id"]].pop("_reviews"))
    out.mkdir(parents=True, exist_ok=True)
    cohort = build.write(trajs, out, journal)
    fit = [r for r in rows if fits(r)]
    report = {
        "set": SET,
        "license": LICENSE,
        "episodes_in_index": len(rows),
        "episodes_that_fit": len(fit),
        "fit_is": f"one delivery and {CALLS[0]} to {CALLS[1]} model calls",
        "runs": len(trajs),
        "seed": seed,
        "by_kind": dict(Counter(t["summary"]["kind"] for t in trajs)),
        "by_went": dict(Counter(t["summary"]["went"] for t in trajs)),
        "by_went_in_the_set": dict(Counter(went_words(r) for r in fit)),
        "by_lane": dict(Counter(t["summary"]["lane"] for t in trajs)),
        "steps": sum(len(t["steps"]) for t in trajs),
        "left_out": left,
        "controller_events_not_shown": dict(quiet),
        "labels_that_need_a_session_s_start_left_off": dict(left_off),
        "reviews_as_readings": sum(1 for t in trajs for op in t["opinions"] if op.get("mode") == "review"),
        "with_the_merged_change": sum(1 for t in trajs if t["patch"]),
        "labels": cohort["labels"],
        "bytes": cohort["bytes"],
        "run_files_written": cohort["run_files_written"],
    }
    build.put(out / "pybot.json", json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    build.put(out / "classes.jsonl", "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in classes(rows, trajs)))
    build.put(
        out / "README.md",
        f"# Episodes of the PyBot swarm\n\n"
        f"Built by scripts/critic/data_pipeline/pybot.py from {SET} ({LICENSE}) and the release's tables. A run here is one\n"
        f"episode of one agent: its records between two of its own deliveries (a pull request it opened, a review it\n"
        f"gave). {len(trajs)} of the {len(fit)} episodes that fit a page are here, drawn with seed {seed} in equal\n"
        f"shares of how the delivery went; pybot.json says the shares of the whole set.\n",
    )
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="verb", required=True)
    ix = sub.add_parser("index", help="every episode of the set, one row each")
    ix.add_argument("--traces", type=Path, required=True, help="the set's traces/ folder")
    ix.add_argument("--tables", type=Path, required=True, help="the release's explorer.sqlite")
    ix.add_argument("--out", type=Path, required=True)
    ix.add_argument("--workers", type=int, default=8)
    ix.add_argument("--agent", help="one agent alone")
    b = sub.add_parser("build", help="a sample of the episodes as a set a page reads")
    b.add_argument("--traces", type=Path, required=True)
    b.add_argument("--tables", type=Path, required=True)
    b.add_argument("--index", type=Path, required=True, help="the folder `index` wrote")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--take", type=int, default=600)
    b.add_argument("--seed", type=int, default=20261203)
    b.add_argument("--history", type=Path, help="a bare clone of the commits, for the change a merge made")
    b.add_argument("--journal", type=Path, help="the review journal of this set, to lay over what was given")
    b.add_argument("--only", nargs="*", help="these episodes and no sample")
    a = ap.parse_args()
    if a.verb == "index":
        print(json.dumps(index(a.traces, Tables(a.tables), a.out, a.workers, a.agent), indent=1))
    else:
        report = build_set(a.traces, Tables(a.tables), a.index, a.out, a.take, a.seed, a.history, a.journal, a.only)
        print(
            json.dumps(
                {k: v for k, v in report.items() if k != "left_out"} | {"left_out": len(report["left_out"])}, indent=1
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
