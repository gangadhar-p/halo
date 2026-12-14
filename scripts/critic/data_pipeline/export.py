"""The training files: every question Inkling answered readably, with its side, the critic's own prompt at that hook,
the teacher's cleaned answer, what the other variants said, and, apart from all of it, the outcome.

    export.py --samples <app data>/data/samples [--data <app data>/data] [--out <samples>/train]

In: fold/samples.jsonl (fold.py's rows), the questions under jobs/ (manifest.json names each question's shard and
digest), the runs under <data>/<set>/runs/<run>/trajectory.json, <data>/pybot-wide/split.json, and a public run's
source shard under <data>/sets/open-swe-traces/<part>/ (the stored run is slimmed for the page; the critic's prompt
is made from the run rebuilt from its source, as judge.py makes it).

Out, under <out>:

    rows.jsonl                     one row a question: id, set, run, hook, at, kind, side, sys, user, critic (the
                                   small critic's own prompt, mode header; public runs only: a swarm episode is not
                                   yet rebuilt from its traces), target (the teacher's cleaned answer), others (the
                                   other variants on the same question), outcome
    sft/{train,validation,test}.jsonl   one chat a line: system, user (the question as asked), assistant (target)
    summary.json                   rows by set, kind, hook and side; with an outcome; prompt sizes; what was left out

The side: a swarm episode takes its side from split.json (by the pull request's author); a public run takes its
repo's, by a hash of the repo's name (80/10/10), so no repo is on two sides. The outcome is never in a prompt or a
target: the question was asked blind (items.py), and the critic's prompt is judge.py's own, from the run cut at the hook. The same
answers give the same bytes.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import gzip
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # scripts/critic
sys.path.insert(0, str(HERE))

import fold  # noqa: E402
import items  # noqa: E402
import judge  # noqa: E402
import sources  # noqa: E402
import taxonomy  # noqa: E402

TEACHER = "inkling"
OTHERS = ("inkling-warm", "inkling-deep", "bonsai-brief")
SIDES = ("train", "validation", "test")
NO_SWARM = sources.SWARM.no_rebuild
NO_SHARD = sources.SWE.no_rebuild  # critic_prompt's word for a run not rebuilt here; the summary says its source's own
NO_HOOK = "the hook is not one of the rebuilt run's"


def source_of(name: str) -> sources.Source:
    src = sources.of_set(name)
    if src is None:
        raise SystemExit(f"the set {name} is of no source sources.py knows")
    return src


def repo_side(repo: str) -> str:
    """A public run's side, by its repo's name alone: 80 in a hundred train, 10 validation, 10 test."""
    n = int(hashlib.sha256(repo.encode()).hexdigest()[:8], 16) % 100
    return "train" if n < 80 else ("validation" if n < 90 else "test")


def target(row: dict[str, Any]) -> dict[str, Any]:
    """The teacher's cleaned answer, the fields fold kept, in the question's order."""
    fields = fold.STOP_FIELDS if row["hook"] == "stop" else fold.FIELDS
    out: dict[str, Any] = {}
    for k in fields:
        v = row.get(k)
        if k == "findings":
            v = [{x: f[x] for x in ("label", "at", "sev", "note") if f.get(x) is not None} for f in v or []]
        elif k == "rulings":
            v = [{x: r[x] for x in ("key", "right", "note") if r.get(x) is not None} for r in v or []]
        out[k] = v
    return out


def questions(jobs: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Each question's shard and digest, from the manifest."""
    m = json.loads((jobs / "manifest.json").read_text(encoding="utf-8"))
    shard_of, sha_of = {}, {}
    for s in m["shards"]:
        for i, sha in zip(s["ids"], s["shas"], strict=True):
            shard_of[i], sha_of[i] = s["name"], sha
    return shard_of, sha_of


GONE = "has gone to the bucket (room.py): bring its batch back first, with `room.py --samples <samples> --series <series> --back`"


def read_questions(jobs: Path, shards: set[str]) -> dict[str, dict[str, Any]]:
    out = {}
    for name in sorted(shards):
        if not (jobs / f"{name}.jsonl.gz").is_file():
            raise SystemExit(f"the question shard {name} {GONE}")
        with gzip.open(jobs / f"{name}.jsonl.gz", "rt", encoding="utf-8") as f:
            for line in f:
                q = json.loads(line)
                out[q["id"]] = q
    return out


def hook_at(t: dict[str, Any], hook: str, at: int) -> dict[str, Any] | None:
    return next(
        (x for x in (t.get("tracks") or {}).get("hooks") or [] if x["hook"] == hook and int(x["at"]) == at), None
    )


def rebuilt(data: Path, stored: dict[str, dict[str, Any]], sets: tuple[str, ...] = ()) -> dict[str, dict[str, Any]]:
    """The runs as judge.py reads them, rebuilt whole by their sources (sources.Source.rebuild: swe.rebuild,
    ptb.rebuild), by run id. The stored run is slimmed for the page. `sets` are the sets the runs are of; each
    source is handed its own. A run that its source cannot rebuild here is left out."""
    out: dict[str, dict[str, Any]] = {}
    for src in sources.REGISTRY.values():
        if src.rebuild:
            out |= src.call_rebuild(data, stored, tuple(n for n in sets if src.owns(n)))
    return out


def critic_prompt(
    stored: dict[str, Any], full: dict[str, Any] | None, hook: str, at: int, sets: dict[str, Any], tax: dict[str, Any]
) -> tuple[str | None, str | None]:
    """The small critic's own prompt at the hook, mode header, as judge.py makes it: from the run rebuilt from its
    source, cut at the hook and labelled again by the rules from that much alone; or None and why not. A private run
    is refused first, on the stored run, as items.blind refuses it."""
    h = hook_at(stored, hook, at)
    if h is None:
        return None, "the hook is not one of the stored run's"
    items.blind(stored, h, tax)  # raises items.Private for a private run
    if full is None:
        return None, NO_SHARD
    hf = hook_at(full, hook, at)
    if hf is None:
        return None, NO_HOOK
    return judge.prompt(full, judge.prefix(full, hf), hf, "header", sets), None


def series_ids(jobs: Path, series: str) -> set[str]:
    """The questions of one series of the queue (a batch), by the manifest."""
    m = json.loads((jobs / "manifest.json").read_text(encoding="utf-8"))
    return {i for s in m["shards"] if s.get("series", "") == series for i in s["ids"]}


def write(path: Path, text: str, gz: bool) -> None:
    """A file of the export, compressed when asked. The compressed bytes carry no time, so the same rows give the
    same file, and fold.put leaves a file alone that did not change."""
    if gz:
        fold.put(path.with_name(path.name + ".gz"), gzip.compress(text.encode(), compresslevel=6, mtime=0))
        path.unlink(missing_ok=True)  # an older export's plain file beside it would be read as this one's
    else:
        fold.put(path, text.encode())


def table(samples: Path) -> list[dict[str, Any]]:
    """fold.py's table of every answer: a quarter of a gigabyte, read once for all the series of one call."""
    return [json.loads(x) for x in (samples / "fold" / "samples.jsonl").read_text(encoding="utf-8").splitlines() if x]


def export(
    samples: Path, data: Path, out: Path, series: str | None = None, gz: bool = False, rows: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    """Every row, or one series' rows alone: a batch the service fed is exported by itself as its answers arrive,
    so that the files of all batches never have to fit in memory, or on the disk uncompressed, at once. Writing a
    series again replaces its files whole (a row a question, by its id): nothing is added twice. `rows` is fold's
    table when the caller has read it already."""
    tax = taxonomy.load()
    sets = judge.closed_sets(tax)
    rows = table(samples) if rows is None else rows
    shard_of, sha_of = questions(samples / "jobs")
    only = None if series is None else series_ids(samples / "jobs", series)
    split: dict[str, str] = {}  # each such set's own split.json: the swarm's wide sample holds the first 600 too
    for src in sources.REGISTRY.values():
        for name in src.sets(data) if src.split_sides else ():
            if (data / name / "split.json").is_file():
                split |= json.loads((data / name / "split.json").read_text(encoding="utf-8"))
    left: Counter[str] = Counter()
    no_critic: Counter[str] = Counter()
    mine = []
    for r in rows:
        if r["variant"] != TEACHER or (only is not None and r["id"] not in only):
            continue
        if not items.public(r["set"]):
            left["not a public set"] += 1
        elif r["parse"] not in ("json", "repaired"):
            left["unreadable" if r["parse"] == "unreadable" else r["parse"]] += 1
        elif r.get("p") is None:
            left["no p"] += 1
        elif sha_of.get(r["id"]) != r.get("sha"):
            left["stale: its sha is not the question's"] += 1
        else:
            mine.append(r)
    others: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        if r["variant"] in OTHERS and r["parse"] in ("json", "repaired") and sha_of.get(r["id"]) == r.get("sha"):
            others.setdefault(r["id"], []).append(
                {"variant": r["variant"], "p": r.get("p"), "forecast": r.get("forecast")}
            )
    qs = read_questions(samples / "jobs", {shard_of[r["id"]] for r in mine})
    runs: dict[tuple[str, str], dict[str, Any]] = {}
    for r in mine:
        key = (r["set"], r["run"])
        if key not in runs:
            if (data / r["set"] / "gone.json").is_file():
                raise SystemExit(f"the set {r['set']} {GONE}")
            runs[key] = json.loads(
                (data / r["set"] / "runs" / r["run"] / "trajectory.json").read_text(encoding="utf-8")
            )
    full: dict[str, dict[str, Any]] = {}  # each source rebuilds its own runs, from the sets they are of
    for src in {source_of(s).name: source_of(s) for s, _ in runs}.values():
        if src.rebuild:
            own = {run: t for (s, run), t in runs.items() if src.owns(s)}
            full |= src.call_rebuild(data, own, tuple(sorted({s for s, _ in runs if src.owns(s)})))
    out_rows = []
    for r in sorted(mine, key=lambda r: r["id"]):
        t = runs[(r["set"], r["run"])]
        src = source_of(r["set"])
        side = split.get(r["run"]) if src.split_sides else repo_side(str(t.get("repo") or r["run"]))
        if side not in SIDES:
            left["no side"] += 1
            continue
        q = qs[r["id"]]
        row: dict[str, Any] = {k: r[k] for k in ("id", "set", "run", "hook", "at", "kind")}
        row |= {"side": side, "repo": t.get("repo") if src.repo else None}
        row |= {"sys": q["sys"], "user": q["user"]}
        try:
            critic, why = critic_prompt(t, full.get(r["run"]) if src.rebuild else None, r["hook"], r["at"], sets, tax)
        except items.Private:
            left["private"] += 1
            continue
        if critic is not None:
            row["critic"] = critic
        else:
            no_critic[src.no_rebuild if why == NO_SHARD else str(why)] += 1
        row["target"] = target(r)
        row["others"] = sorted(others.get(r["id"], []), key=lambda o: o["variant"])
        delivery = (t.get("outcome") or {}).get("delivery") or {}
        outcome: dict[str, Any] = {"held": r.get("held")}
        if r["kind"] == "make":
            outcome |= {k: delivery.get(k) for k in src.delivery if delivery.get(k) is not None}
        row["outcome"] = outcome
        out_rows.append(row)
    write(out / "rows.jsonl", "".join(fold.dumps(x) + "\n" for x in out_rows), gz)
    for side in SIDES:
        chats = [
            {
                "id": x["id"],
                "messages": [
                    {"role": "system", "content": x["sys"]},
                    {"role": "user", "content": x["user"]},
                    {"role": "assistant", "content": json.dumps(x["target"], ensure_ascii=False)},
                ],
            }
            for x in out_rows
            if x["side"] == side
        ]
        write(out / "sft" / f"{side}.jsonl", "".join(fold.dumps(c) + "\n" for c in chats), gz)
    sizes = sorted(len(x["user"]) for x in out_rows)

    def quantile(f: float) -> int | None:
        return sizes[min(len(sizes) - 1, int(f * len(sizes)))] if sizes else None

    by = Counter((x["set"], x["kind"], x["hook"], x["side"]) for x in out_rows)
    held = Counter((x["set"], x["side"], x["outcome"]["held"]) for x in out_rows if x["hook"] == "stop")
    repos = {x["repo"] for x in out_rows if x["repo"]}
    summary = {
        **({} if series is None else {"series": series}),
        "rows": len(out_rows),
        "by": [{"set": s, "kind": k, "hook": h, "side": d, "rows": n} for (s, k, h, d), n in sorted(by.items())],
        "with_outcome": sum(1 for x in out_rows if x["outcome"]["held"] is not None),
        "stops_held": [
            {"set": s, "side": d, "held": h, "rows": n}
            for (s, d, h), n in sorted(held.items(), key=lambda kv: str(kv[0]))
        ],
        "without_critic_prompt": sum(1 for x in out_rows if "critic" not in x),
        "why_no_critic_prompt": dict(sorted(no_critic.items())),
        "prompt_chars": {"p50": quantile(0.5), "p90": quantile(0.9), "max": sizes[-1] if sizes else None},
        "repos": len(repos),
        "left_out": dict(sorted(left.items())),
    }
    fold.put(out / "summary.json", (json.dumps(summary, ensure_ascii=False, indent=1, sort_keys=True) + "\n").encode())
    return summary


BUSY = 4  # another export is at work on this folder: nothing was read and nothing written


@contextlib.contextmanager
def locked(path: Path) -> Iterator[bool]:
    """Acquire a non-blocking exclusive advisory lock on `path`; yield True if acquired, False if busy."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--samples", type=Path, required=True)
    ap.add_argument("--data", type=Path, help="the folder of the built sets (default: the samples folder's parent)")
    ap.add_argument("--out", type=Path, help="where to write (default: <samples>/train, or train/<series>)")
    ap.add_argument(
        "--series", action="append", help="one series of the queue alone (a batch), into its own folder; given again, each in turn, fold's table read once"
    )
    ap.add_argument("--gz", action="store_true", help="write rows.jsonl.gz and sft/*.jsonl.gz")
    a = ap.parse_args()
    data = a.data or a.samples.parent
    if a.out and a.series and len(a.series) > 1:
        raise SystemExit("--out names one folder: give one --series with it")
    lock = a.samples / "state" / "export.lock" if a.out is None else a.out.with_name(a.out.name + ".lock")
    with locked(lock) as ok:
        if not ok:
            print(
                json.dumps({"busy": f"another export is at work on this folder ({lock})"}),
                file=sys.stderr,
                flush=True,
            )
            return BUSY
        if not a.series:
            s = export(a.samples, data, a.out or a.samples / "train", None, a.gz)
            print(json.dumps({k: v for k, v in s.items() if k != "by"}))
            return 0
        rows, failed = table(a.samples), 0
        for name in a.series:  # one series that cannot be written (its batch went to the bucket) stops none of the others
            try:
                s = export(a.samples, data, a.out or a.samples / "train" / name, name, a.gz, rows)
            except SystemExit as e:
                print(json.dumps({"series": name, "failed": str(e)}), flush=True)
                failed += 1
                continue
            print(json.dumps({k: v for k, v in s.items() if k != "by"}), flush=True)
        return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
