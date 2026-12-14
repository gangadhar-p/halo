"""The SFT set in one command: every training row export.py wrote, checked, into train, validation and test files in
the chat form a trainer takes, with a card of what went in and why the rest did not.

    sft.py --samples <app data>/data/samples [--out <samples>/sft] [--keep agree|all] [--max-tokens 65536]

In: every rows.jsonl[.gz] under <samples>/train (the first export at its root, and one folder a batch), read in the
order of their paths. Out, under <out>:

    train.jsonl.gz, validation.jsonl.gz, test.jsonl.gz   one chat a line: {"id", "messages": [system, user,
                                       assistant], "weight"}; the assistant's turn is the teacher's cleaned answer
    index.jsonl                         one line a chat: id, side, source, set, run, hook, kind, held, p, tokens,
                                       weight. The outcome is here and never in a chat
    card.json, card.md                  the counts: by source, hook, side and outcome; what was left out and why

What it checks, and what it does about it:

- **One id, once.** A question exported twice (the first export and a batch's) is kept the first time.
- **One run, one side.** A run whose rows came with two sides is put on one, by a hash of its name with the seed.
  The same for a public repo: every run of it takes the repo's side.
- **No prompt holds its label.** A row whose system or user turn holds the outcome's own fields, the outcome block
  of read.py, or the teacher's own answer (its "why") is left out and counted.
- **It fits.** A row longer than --max-tokens (characters / 3.3, the campaign's measure) is left out and counted.
- **The target agrees with what happened** (--keep agree, the default). In train and validation a row is kept when
  its run has an outcome and the teacher's chance p is on the side of it (p > 0.5 and the work held, or p < 0.5 and
  it did not). The critic is taught by what happened: a teacher's answer that the outcome refutes is not taught.
  The test side keeps every row with an outcome, so it measures against what happened, not against the teacher.
  --keep all keeps every row, with or without an outcome.
- **The classes weigh the same.** In train, each row's weight makes held and not held weigh the same within each
  source and hook.

The same input and seed give the same bytes: the rows keep the order of their files, and the files are written
compressed with no time in them.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import appdata  # noqa: E402

SIDES = ("train", "validation", "test")
CHARS_A_TOKEN = 3.3  # the campaign's measure (sampling-data.md)
BINS = (8192, 16384, 32768, 65536, 131072)
# The outcome's own fields as a row or a run stores them, and read.py's block that shows it to a reader who may see it.
# A key with a value as the outcome stores it: an agent's own code may say "held": held, and that is no leak.
LEAKS = re.compile(
    r'"(?:held|resolved)"\s*:\s*(?:true|false|null)\b|"(?:first_approve|first_changes)"\s*:\s*\d'
    r'|"pr_state"\s*:\s*"|"reference_patch"\s*:\s*"|THE OUTCOME \(hindsight\)'
)
SEED = appdata.sft_seed()


def source(set_name: str) -> str:
    """The source family of a set: pybot-w (the swarm's batches, the two hand-built ones with them), swe-s, ptb-p, or
    the set's own name."""
    if set_name == "pybot" or set_name.startswith("pybot"):
        return "pybot-w"
    for fam in ("swe-s", "ptb-p"):
        if set_name.startswith(fam):
            return fam
    return set_name


LEAVES_AT, QUESTION_AT = "\nTHE LEAVES (", "\n\nTHE QUESTION\n"
TAUGHT = "\nTHE LEAVES: the leaf ids you were taught.\n"


def short(user: str) -> str:
    """The question less the catalogue of leaves (about 9,000 tokens, the same in every question): the student is
    taught the ids by its targets, so its own prompt need not list them. A question without the block is unchanged."""
    i = user.find(LEAVES_AT)
    j = user.find(QUESTION_AT, i + 1) if i >= 0 else -1
    return user if i < 0 or j < 0 else user[:i] + TAUGHT + user[j:]


def leak(row: dict[str, Any]) -> str | None:
    """Why the row's prompt gives away its label, or None."""
    prompt = row["sys"] + "\n" + row["user"]
    m = LEAKS.search(prompt)
    if m:
        return f"the outcome in the prompt ({m.group(0)[:30]})"
    why = str((row.get("target") or {}).get("why") or "")
    if len(why) >= 30 and why in prompt:
        return "the teacher's answer in the prompt"
    return None


def agrees(p: Any, held: Any) -> bool | None:
    """Whether the teacher's chance is on the side of what happened; None when either is missing."""
    if held is None or not isinstance(p, (int, float)):
        return None
    return (p > 0.5 and held) or (p < 0.5 and not held)


def files(train: Path) -> list[Path]:
    return sorted(p for p in train.rglob("rows.jsonl*") if p.name in ("rows.jsonl", "rows.jsonl.gz"))


def lines(path: Path) -> Iterator[str]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:  # type: ignore[operator]
        yield from f


def scan(path: Path) -> list[dict[str, Any]]:
    """Pass one, a file at a time: what each row is, without its prompt."""
    out = []
    for n, line in enumerate(lines(path)):
        if not line.strip():
            continue
        r = json.loads(line)
        t = r.get("target") or {}
        answer = len(json.dumps(t, ensure_ascii=False, separators=(",", ":")))
        chars = len(r["sys"]) + len(r["user"]) + answer
        chars_short = len(r["sys"]) + len(short(r["user"])) + answer
        out.append(
            {
                "file": str(path),
                "n": n,
                "id": r["id"],
                "set": r["set"],
                "run": r["run"],
                "repo": r.get("repo"),
                "hook": r["hook"],
                "kind": r.get("kind"),
                "side": r["side"],
                "held": (r.get("outcome") or {}).get("held"),
                "p": t.get("p"),
                "forecast": t.get("forecast"),
                "tokens": int(chars / CHARS_A_TOKEN) + 1,
                "tokens_short": int(chars_short / CHARS_A_TOKEN) + 1,
                "leak": leak(r),
                "digest": hashlib.sha256((r["sys"] + "\0" + r["user"]).encode()).hexdigest()[:16],
            }
        )
    return out


def pick_side(key: str, seed: str) -> str:
    n = int(hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()[:8], 16) % 100
    return "train" if n < 80 else ("validation" if n < 90 else "test")


def choose(
    metas: list[dict[str, Any]], keep: str, max_tokens: int, seed: str, form: str = "full"
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Which rows go in, on which side and with what weight; and the card's counts of the rest."""
    left: Counter[str] = Counter()
    seen_id: set[str] = set()
    seen_prompt: set[tuple[str, str]] = set()
    rows = []
    for m in metas:
        if m["id"] in seen_id:
            left["the same id again"] += 1
            continue
        seen_id.add(m["id"])
        rows.append(m)
    # One run, one side; one public repo, one side. A run's key is its name: the hand-built swarm sets share runs.
    moved = 0
    for key in ("repo", "run"):
        sides: dict[str, set[str]] = defaultdict(set)
        for m in rows:
            if m[key]:
                sides[m[key]].add(m["side"])
        for m in rows:
            if m[key] and len(sides[m[key]]) > 1:
                new = pick_side(m[key], seed)
                if new != m["side"]:
                    moved += 1
                    m["side"] = new
    kept = []
    for m in rows:
        why = None
        if m["leak"]:
            why = m["leak"]
        elif (m["digest"], m["hook"]) in seen_prompt:
            why = "the same prompt again (another set's copy of the run)"
        elif m["tokens_short" if form == "short" else "tokens"] > max_tokens:
            why = f"longer than {max_tokens} tokens"
        elif keep == "agree":
            a = agrees(m["p"], m["held"])
            if a is None:
                why = "no outcome to check the target against"
            elif not a and m["side"] != "test":
                why = "the teacher's answer is refuted by what happened"
        if why:
            left[why] += 1
            continue
        seen_prompt.add((m["digest"], m["hook"]))
        kept.append(m)
    # Weights: held and not held weigh the same within each source and hook, in train. Elsewhere 1.
    count: Counter[tuple[str, str, Any]] = Counter(
        (source(m["set"]), m["hook"], m["held"]) for m in kept if m["side"] == "train"
    )
    for m in kept:
        g = (source(m["set"]), m["hook"])
        n_true, n_false = count[(*g, True)], count[(*g, False)]
        if m["side"] != "train" or m["held"] is None or not n_true or not n_false:
            m["weight"] = 1.0
        else:
            m["weight"] = round((n_true + n_false) / (2 * (n_true if m["held"] else n_false)), 4)
    return kept, {"moved_to_one_side": moved, "left_out": dict(sorted(left.items()))}


def clean(t: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """The target less the findings its own rulings deny: a finding of label@at that the same answer rules wrong
    (the teacher copies a rule's label as a finding and says in its note that it does not hold). And how many."""
    wrong = {str(r.get("key")) for r in t.get("rulings") or [] if r.get("right") is False}
    if not wrong or not t.get("findings"):
        return t, 0
    keep = [f for f in t["findings"] if f"{f.get('label')}@{f.get('at')}" not in wrong]
    return {**t, "findings": keep}, len(t["findings"]) - len(keep)


def chat(r: dict[str, Any], weight: float, form: str = "full") -> tuple[str, int]:
    t, denied = clean(r["target"])
    target = json.dumps(t, ensure_ascii=False, separators=(",", ":"))
    msgs = [
        {"role": "system", "content": r["sys"]},
        {"role": "user", "content": short(r["user"]) if form == "short" else r["user"]},
        {"role": "assistant", "content": target},
    ]
    return json.dumps({"id": r["id"], "messages": msgs, "weight": weight}, ensure_ascii=False) + "\n", denied


def write_part(args: tuple[str, dict[int, tuple[str, float]], str, str]) -> tuple[dict[str, str], int]:
    """Pass two, a file at a time: its chosen rows as chats, one compressed part a side; and the findings denied."""
    path, chosen, tmp, form = args
    by_side: dict[str, list[str]] = {s: [] for s in SIDES}
    denied = 0
    for n, line in enumerate(lines(Path(path))):
        if n in chosen:
            side, w = chosen[n]
            text, d = chat(json.loads(line), w, form)
            by_side[side].append(text)
            denied += d
    out = {}
    tag = hashlib.sha256(path.encode()).hexdigest()[:12]
    for side, chunk in by_side.items():
        if chunk:
            p = Path(tmp) / f"{tag}.{side}.gz"
            p.write_bytes(gzip.compress("".join(chunk).encode(), compresslevel=6, mtime=0))
            out[side] = str(p)
    return out, denied


def card(kept: list[dict[str, Any]], metas: list[dict[str, Any]], extra: dict[str, Any], args: dict[str, Any]) -> dict[str, Any]:
    def by(keys: tuple[str, ...], rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        c = Counter(tuple(source(m["set"]) if k == "source" else m[k] for k in keys) for m in rows)
        return [dict(zip((*keys, "rows"), (*k, n), strict=True)) for k, n in sorted(c.items(), key=lambda kv: str(kv[0]))]

    toks = sorted(m["tokens"] for m in kept)
    short_toks = sorted(m["tokens_short"] for m in kept)

    def qs(f: float) -> int | None:
        return short_toks[min(len(short_toks) - 1, int(f * len(short_toks)))] if short_toks else None

    def q(f: float) -> int | None:
        return toks[min(len(toks) - 1, int(f * len(toks)))] if toks else None

    agree = Counter(
        (source(m["set"]), m["hook"], str(agrees(m["p"], m["held"]))) for m in metas if m["held"] is not None
    )
    runs_sides: dict[str, set[str]] = defaultdict(set)
    for m in kept:
        runs_sides[m["run"]].add(m["side"])
    return {
        "args": args,
        "rows_read": len(metas),
        "rows": len(kept),
        "by_side": by(("side",), kept),
        "by_source_hook_side": by(("source", "hook", "side"), kept),
        "by_side_held": by(("side", "held"), kept),
        "by_source_hook_held": by(("source", "hook", "held"), kept),
        "teacher_vs_outcome_read": [
            {"source": s, "hook": h, "agrees": a, "rows": n} for (s, h, a), n in sorted(agree.items())
        ],
        "runs": len(runs_sides),
        "runs_on_two_sides": sum(1 for v in runs_sides.values() if len(v) > 1),
        "tokens": {"p50": q(0.5), "p90": q(0.9), "max": toks[-1] if toks else None},
        "tokens_read_fit": {str(b): sum(1 for m in metas if m["tokens"] <= b) for b in BINS},
        "tokens_short_read_fit": {str(b): sum(1 for m in metas if m["tokens_short"] <= b) for b in BINS},
        "tokens_short": {"p50": qs(0.5), "p90": qs(0.9), "max": short_toks[-1] if short_toks else None},
        "weight_sum_train": round(sum(m["weight"] for m in kept if m["side"] == "train"), 2),
        **extra,
    }


def card_md(c: dict[str, Any]) -> str:
    out = [f"# The SFT set: {c['rows']} chats of {c['rows_read']} rows read", ""]
    out += ["| side | chats |", "|---|---|"] + [f"| {r['side']} | {r['rows']} |" for r in c["by_side"]]
    out += ["", "| source | hook | side | chats |", "|---|---|---|---|"]
    out += [f"| {r['source']} | {r['hook']} | {r['side']} | {r['rows']} |" for r in c["by_source_hook_side"]]
    out += ["", "| side | held | chats |", "|---|---|---|"] + [f"| {r['side']} | {r['held']} | {r['rows']} |" for r in c["by_side_held"]]
    out += ["", "| left out because | rows |", "|---|---|"] + [f"| {k} | {v} |" for k, v in c["left_out"].items()]
    out += ["", f"Runs on two sides after the fix: {c['runs_on_two_sides']} (rows moved: {c['moved_to_one_side']}).",
            f"Tokens a chat (chars / {CHARS_A_TOKEN}): p50 {c['tokens']['p50']}, p90 {c['tokens']['p90']}, max {c['tokens']['max']};"
            f" less the catalogue of leaves (--prompt short): p50 {c['tokens_short']['p50']}, p90 {c['tokens_short']['p90']}."]
    return "\n".join(out) + "\n"


def build(
    samples: Path,
    out: Path,
    keep: str = "agree",
    max_tokens: int = 65536,
    seed: str = SEED,
    jobs: int | None = None,
    form: str = "full",
) -> dict[str, Any]:
    paths = files(samples / "train")
    if not paths:
        raise SystemExit(f"no rows.jsonl[.gz] under {samples / 'train'}: run export.py first")
    jobs = jobs or max(1, min(8, (os.cpu_count() or 2) // 2))
    with ProcessPoolExecutor(jobs) as ex:
        metas = [m for part in ex.map(scan, paths) for m in part]
    if form == "short":  # the tokens of the chat as written; the full question's stay as tokens_full
        for m in metas:
            m["tokens_full"], m["tokens"] = m["tokens"], m["tokens_short"]
    kept, extra = choose(metas, keep, max_tokens, seed, form)
    chosen: dict[str, dict[int, tuple[str, float]]] = defaultdict(dict)
    for m in kept:
        chosen[m["file"]][m["n"]] = (m["side"], m["weight"])
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / ".parts"
    tmp.mkdir(exist_ok=True)
    with ProcessPoolExecutor(jobs) as ex:
        done = list(ex.map(write_part, [(str(p), chosen.get(str(p), {}), str(tmp), form) for p in paths]))
    parts = [d[0] for d in done]
    extra["findings_denied_by_own_rulings"] = sum(d[1] for d in done)
    for side in SIDES:  # gzip members end to end are one gzip stream
        with (out / f"{side}.jsonl.gz.new").open("wb") as f:
            for part in parts:
                if side in part:
                    f.write(Path(part[side]).read_bytes())
                    Path(part[side]).unlink()
        (out / f"{side}.jsonl.gz.new").replace(out / f"{side}.jsonl.gz")
    tmp.rmdir()
    index_keys = ("id", "side", "set", "run", "hook", "kind", "held", "p", "tokens", "weight")
    (out / "index.jsonl").write_text(
        "".join(json.dumps({**{k: m[k] for k in index_keys}, "source": source(m["set"])}) + "\n" for m in kept),
        encoding="utf-8",
    )
    c = card(kept, metas, extra, {"keep": keep, "max_tokens": max_tokens, "seed": seed, "prompt": form, "files": [str(p.relative_to(samples)) for p in paths]})
    (out / "card.json").write_text(json.dumps(c, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (out / "card.md").write_text(card_md(c), encoding="utf-8")
    return c


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--samples", type=Path, required=True)
    ap.add_argument("--out", type=Path, help="where to write (default: <samples>/sft)")
    ap.add_argument("--keep", choices=("agree", "all"), default="agree")
    ap.add_argument("--max-tokens", type=int, default=65536)
    ap.add_argument("--seed", default=SEED)
    ap.add_argument("--jobs", type=int)
    ap.add_argument("--prompt", choices=("full", "short"), default="full", help="short: the question less its catalogue of leaves")
    a = ap.parse_args()
    c = build(a.samples, a.out or a.samples / "sft", a.keep, a.max_tokens, a.seed, a.jobs, a.prompt)
    print(json.dumps({k: c[k] for k in ("rows_read", "rows", "by_side", "left_out", "runs_on_two_sides", "tokens")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
