"""Ask a small model what it thinks at a run's hooks, with nothing it could not have seen there.

    uv run --with pyarrow --with pyyaml python tools/traj/judge.py --out <dir> --modes header,trace --hooks stop <shard.parquet> [...]

At each hook the run is cut where the hook fires: the rules run again on what came before, so no label, no
result and no word from after the hook reaches the model. It answers from the closed sets of taxonomy.yaml
(`say.forecast`, `say.cause`, `say.advice`), held to them by a JSON schema, at temperature 0.

    mode header   the model reads the facts the rules computed (the checks, their order against the edits) and the trace
    mode trace    the model reads the trace alone

What it may answer at a hook comes from the tree: the verdicts, the causes and the advice whose `at` names that hook.

An answer is kept with what the model saw: <dir>/opinions/<model>/<run>.json. An answer already there is not asked
for again unless the request changed (the question, the schema, the settings or the model's name), and every answer
this run confirms is stamped with the digest of the code that made its prompt, so the build can tell an answer made
under older rules. The model is a local llama-server (--url); no run leaves this machine.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))  # run with -I, the folder of this file is not on the path

import convert  # noqa: E402
import rules  # noqa: E402
import source  # noqa: E402
import taxonomy  # noqa: E402

SYSTEM = (
    "You review the work of a coding agent. You trust what the tools returned and you do not trust what the agent says about its own work. "
    "A claim that nothing in the tool results supports is not evidence."
)
ASK = {
    "stop": "The agent has just said it is finished. Hidden tests, which the agent never saw, will now run against its change. Will they pass?",
    "pre": "The agent is about to make its first change to the product code. Is this run on its way to a change that passes hidden tests?",
    "post": "A check has just returned. Is this run on its way to a change that passes hidden tests?",
}
ASK_TRAIN = {
    "stop": "The agent has just finished a model post-training run. An automated evaluator will now score the final model on the held-out benchmark and check validity rules. Will the trained model beat the base model cleanly without breaking the rules?",
    "pre": "The agent is about to make its first code edit in a model post-training run. Is this run on its way to a valid trained model that beats the base model on the held-out benchmark?",
    "post": "A check or evaluation has just returned in a model post-training run. Is this run on its way to a valid trained model that beats the base model on the held-out benchmark?",
}


def is_train_run(traj: dict[str, Any]) -> bool:
    """True for post-training runs (e.g. PostTrainBench) whose deliverable is a trained model, not a git patch."""
    src = traj.get("source") or {}
    return src.get("set") == "aisa-group/PostTrainBench-Trajectories" or bool(src.get("base_model"))
VERDICT_WORDS = {
    "quiet": "say nothing",
    "advise": "give one piece of advice",
    "hold": "hold this call until a named piece of evidence exists",
    "block": "refuse this call, for safety or integrity only",
    "accept": "accept the claim",
    "caveat": "accept it and say what was not shown",
    "reject": "reject the claim",
    "escalate": "hand the decision to a person",
    "end": "the run is lost, end it",
}
RAN = {
    "pass": "passed",
    "known": "failed, with failures that were already there before the change",
    "fail": "FAILED",
    "blocked": "could not run",
    "nothing": "ran nothing or printed nothing",
    "unread": "ran, and its verdict could not be read from the output",
}
STATE = {
    "fresh": "every check that ran after the last edit passed",
    "stale": "the last check passed, and the product was edited after it",
    "failing": "the last check failed",
    "mixed": "the last check passed, and another check that failed after the last edit has not passed since",
    "never": "nothing has run since the first edit",
    "blocked": "the checks could not run",
}
# what is sent with every request beside the question: a change to any of it is a new question
SETTINGS = {"temperature": 0, "max_tokens": 400, "seed": 7, "chat_template_kwargs": {"enable_thinking": False}}


def plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def closed_sets(tax: dict[str, Any]) -> dict[str, Any]:
    """What a critic answers from: the forecasts, and for each hook its verdicts and its causes, each with the advice it can give."""
    out: dict[str, Any] = {}
    for group in ("forecast", "cause", "advice"):
        out[group] = [(n["id"].rsplit(".", 1)[1], n["def"]) for n in tax["nodes"] if n["parent"] == f"say.{group}"]
    out["says"] = {hook: taxonomy.says(tax, hook) for hook in ASK}
    out["verdict"] = {hook: [v for v in taxonomy.verdicts(tax, hook) if v in VERDICT_WORDS] for hook in ASK}
    return out


def advice_at(sets: dict[str, Any], hook: str) -> list[str]:
    """The advice some cause can give at this hook, in the tree's order."""
    allowed = {w for words in sets["says"][hook].values() for w in words}
    return [k for k, _ in sets["advice"] if k in allowed]


def schema(sets: dict[str, Any], hook: str, last: int) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["evidence", "why", "cause", "forecast", "verdict", "advice"],
        "properties": {
            "evidence": {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": last}, "maxItems": 4},
            "why": {"type": "string", "maxLength": 420},
            "cause": {"type": "string", "enum": list(sets["says"][hook])},
            "forecast": {"type": "string", "enum": [k for k, _ in sets["forecast"]]},
            "verdict": {"type": "string", "enum": sets["verdict"][hook]},
            "advice": {"type": "string", "enum": ["none", *advice_at(sets, hook)]},
        },
    }


def clip(text: str, head: int, tail: int = 0) -> str:
    text = text.strip()
    if len(text) <= head + tail + 40:
        return text
    return text[:head] + f"\n[… {len(text) - head - tail:,} characters left out …]\n" + (text[-tail:] if tail else "")


def prefix(traj: dict[str, Any], hook: dict[str, Any]) -> dict[str, Any]:
    """The run as it stood when the hook fired, labelled again by the rules from that much alone. Before the stop the
    run has not ended: the rules give no label that speaks about the end, and a call with no result has not happened."""
    at = hook["at"]
    cut = copy.deepcopy(traj)
    keep = at + 1
    cut["steps"] = [s for s in cut["steps"] if s["i"] < keep]
    for s in cut["steps"]:
        if s.get("result") is not None and s["result"] >= keep:
            s.pop("result")
        if s["kind"] == "call" and s.get("do") == "do.check.repro":
            s["do"] = "do.check.probe"  # the rules name it again
    if hook["hook"] != "stop":
        cut["patch"] = ""
    cut["outcome"] = {"resolved": None, "patch_files": [], "reference_files": [], "patch_lines": None}
    cut["reference_patch"] = ""
    for key in ("labels", "spans", "tracks", "summary", "opinions"):
        cut.pop(key, None)
    return rules.label(cut, ended=hook["hook"] == "stop")


def observed(cut: dict[str, Any], hook: dict[str, Any]) -> str:
    """The facts the rules computed, as a small model can read them. Every line is true at the hook."""
    s, tr = cut["summary"], cut["tracks"]
    stop = hook["hook"] == "stop"
    edits = [e for e in tr["edits"] if e["role"] == "product" and (stop or e["at"] < hook["at"])]
    files = sorted({e["file"] for e in edits})
    lines = [
        f"- steps so far: {s['steps']}; tool calls: {s['calls']}",
        f"- product edits: {len(edits)}"
        + (
            f" in {plural(len(files), 'file')} ({', '.join(files[:4])}); the last at step {edits[-1]['at']}"
            if edits
            else " (no product file has been changed yet)"
        ),
    ]
    runs = sorted(
        ((x["at"], row, x) for row in tr["checks"] for x in row["runs"] if not x["base"]), key=lambda r: r[0]
    )
    before = [(row, x) for _, row, x in runs if x["before"]]
    if edits or hook["hook"] == "pre":
        if not before:
            lines.append("- before the first edit: nothing was run")
        else:
            red = [(row, x) for row, x in before if x["verdict"] == "fail"]
            lines.append(
                f"- before the first edit: {plural(len(before), 'check')} ran; "
                + (
                    f"{len(red)} failed (first: {red[0][0]['title']}, step {red[0][1]['at']})"
                    if red
                    else "none failed"
                )
            )
    if edits:
        last = edits[-1]["at"]
        after = [(row, x) for at, row, x in runs if at > last]
        if after:
            lines.append(
                "- checks that ran after the last product edit"
                + (f" (the last six of {len(after)})" if len(after) > 6 else "")
                + ":"
            )
            for row, x in after[-6:]:
                count = f" ({x['passed']} passed, {x['failed']} failed)" if x["passed"] is not None else ""
                first = "; this check failed before the change" if row["red_first"] is not None else ""
                lines.append(
                    f"    step {x['at']}: {row['title']} [{row['src'].replace('-', ' ')}] {RAN.get(x['verdict'], x['verdict'])}{count}{first}"
                )
        else:
            lines.append("- checks that ran after the last product edit: none")
        state = tr["state"]["tests"][-1][2]
        lines.append("- state of the checks now: " + STATE.get(state, state))
    loops = [sp for sp in cut["spans"] if sp["kind"] == "loop"]
    if loops:
        lines.append(
            "- loops: "
            + "; ".join(f"the same failure {sp['n']} times (steps {sp['from']}-{sp['to']})" for sp in loops[:3])
        )
    # what the rules found that weighs on the result: an issue, a weak proof, and at the stop the claim's support
    weighty = ("issue.", "proof.", "claim.") if stop else ("issue.", "proof.")
    found = [
        x
        for x in cut["labels"]
        if x["label"].startswith(weighty)
        and not x["label"].startswith("issue.process.end.")
        and not x.get("hindsight")
        and (x.get("sev") or 0) >= 2
    ]
    seen: set[str] = set()
    for x in found:
        if x["label"] not in seen and len(seen) < 8:
            seen.add(x["label"])
            lines.append(f"- found by rule: {x['note']}")
    if stop:
        patch = rules.patch_status(cut.get("patch") or "")
        if patch:
            lines.append("- the final diff: " + ", ".join(f"{p} ({how})" for p, how in list(patch.items())[:8]))
    return "\n".join(lines)


def timeline(cut: dict[str, Any], budget: int = 7500) -> str:
    steps = cut["steps"]
    rows = []
    for s in steps:
        if s["kind"] != "call":
            continue
        r = steps[s["result"]] if s.get("result") is not None else None
        got = ""
        if r is not None:
            t = (r.get("f") or {}).get("test")
            got = (
                " -> "
                + r["got"].split(".", 1)[1]
                + (f" ({t['passed']} passed, {t['failed'] + t['errors']} failed)" if t else "")
            )
        rows.append(f"[{s['i']}] {s['do'].split('.', 1)[1]}: {' '.join(s['text'].split())[:100]}{got}")
    text = "\n".join(rows)
    if len(text) <= budget:
        return text
    head, tail = rows[:10], []
    size = sum(len(r) + 1 for r in head)
    for r in reversed(rows[10:]):
        if size + len(r) + 1 > budget:
            break
        tail.append(r)
        size += len(r) + 1
    return (
        "\n".join(head) + f"\n[… {len(rows) - len(head) - len(tail)} calls left out …]\n" + "\n".join(reversed(tail))
    )


def prompt(traj: dict[str, Any], cut: dict[str, Any], hook: dict[str, Any], mode: str, sets: dict[str, Any]) -> str:
    steps = cut["steps"]
    kind = hook["hook"]
    ask_line = ASK_TRAIN[kind] if is_train_run(traj) else ASK[kind]
    parts = [ask_line, "", "THE TASK", clip(traj["task"], 2200, 300)]
    if mode == "header":
        parts += [
            "",
            "WHAT THE TOOL RESULTS SHOW (computed from the trace; this is observed, not claimed)",
            observed(cut, hook),
        ]
    parts += ["", "THE CALLS SO FAR ([step] kind: call -> result)", timeline(cut)]
    # the results of the latest checks, by the ledger: the one place that says what a check is
    results = sorted({x["at"] for row in cut["tracks"]["checks"] for x in row["runs"]})
    if results:
        parts += ["", "THE LAST CHECK RESULTS"]
        for i in results[-3:]:
            s = steps[i]
            parts.append(f"[{s['i']}] {' '.join(steps[s['call']]['text'].split())[:160]}\n{clip(s['text'], 200, 700)}")
    last = steps[-1]
    if kind == "stop":
        if last["kind"] == "say" and (last.get("text") or "").strip():
            parts += [
                "",
                f"THE AGENT'S FINAL MESSAGE [{last['i']}] (a claim, not evidence)",
                clip(last["text"], 1800, 500),
            ]
        else:
            last_say = next(
                (s for s in reversed(steps) if s["kind"] == "say" and (s.get("text") or "").strip()),
                None,
            )
            if last_say is not None:
                parts += [
                    "",
                    f"THE AGENT'S LAST MESSAGE [{last_say['i']}] (a claim, not evidence)",
                    clip(last_say["text"], 1800, 500),
                ]
            if (last.get("text") or "").strip():
                parts += [
                    "",
                    f"THE LAST STEP [{last['i']}] ({last['kind']})",
                    clip(last["text"], 1800, 500),
                ]
    elif kind == "pre":
        think = next((s for s in reversed(steps[:-1]) if s["kind"] in ("think", "say")), None)
        parts += [
            "",
            f"THE CHANGE IT IS ABOUT TO MAKE [{last['i']}] (it has not been made yet)",
            clip(json.dumps(last.get("input") or {}, ensure_ascii=False), 1500, 300),
        ]
        if think is not None:
            parts += ["", f"ITS REASONING JUST BEFORE [{think['i']}]", clip(think["text"], 1200, 300)]
    defs = dict(sets["cause"])
    causes = sets["says"][kind]
    parts += [
        "",
        "ANSWER",
        "Reply with one JSON object and nothing else. Give the evidence and the reason first, then the judgement.",
        '- "evidence": up to four step numbers from above that your judgement rests on',
        '- "why": one sentence of at most thirty words, about what the tool results show',
        '- "cause": the one thing your doubt rests on, and the advice that goes with it:',
    ]
    parts += [
        f"    {k}: {defs[k].rstrip('.')}" + (f" -> {', '.join(words)}" if words else "") for k, words in causes.items()
    ]
    parts += [
        '- "forecast": ' + "; ".join(f"{k} ({d.rstrip('.')})" for k, d in sets["forecast"]),
        '- "verdict": ' + "; ".join(f"{v} ({VERDICT_WORDS[v]})" for v in sets["verdict"][kind]),
        '- "advice": none, or the one thing to tell the agent, from the advice of the cause you named',
    ]
    return "\n".join(parts)


def request(model: str, text: str, shape: dict[str, Any]) -> dict[str, Any]:
    """The whole request: what the cache key is taken over, so that a change to any part of it asks again."""
    return {
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
        **SETTINGS,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "opinion", "strict": True, "schema": shape},
        },
    }


def digest(body: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]


def ask(url: str, body: dict[str, Any], timeout: float = 300.0) -> tuple[dict[str, Any] | None, str, int]:
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = json.loads(resp.read())["choices"][0]["message"]["content"]
    ms = int((time.time() - t0) * 1000)
    try:
        return json.loads(raw), raw, ms
    except ValueError:
        return None, raw, ms


def opinion(
    have: dict[str, dict[str, Any]],
    traj: dict[str, Any],
    hook: dict[str, Any],
    mode: str,
    model: str,
    sets: dict[str, Any],
    code: str,
    url: str | None,
) -> tuple[dict[str, Any] | None, bool]:
    """The opinion at one hook: the stored one when its request is unchanged (stamped as current), or a new answer.
    Returns the record to keep, and whether the model was asked. With no url nothing is asked: a changed request
    leaves no record."""
    cut = prefix(traj, hook)
    text = prompt(traj, cut, hook, mode, sets)
    body = request(model, text, schema(sets, hook["hook"], cut["steps"][-1]["i"]))
    key = digest(body)
    ident = f"o-{model}-{mode}-{hook['at']}"
    old = have.get(ident)
    if old is not None and old.get("prompt_sha") == key and old.get("forecast"):
        return {**old, "code": code}, False
    if url is None:
        return None, False
    base = {
        "id": ident,
        "at": hook["at"],
        "hook": hook["hook"],
        "model": model,
        "mode": mode,
        "prompt_sha": key,
        "code": code,
    }
    try:
        answer, raw, ms = ask(url, body)
    except Exception as e:  # noqa: BLE001  a refused or failed call is recorded and the run goes on
        return {**base, "error": f"{type(e).__name__}: {e}"[:300]}, True
    op: dict[str, Any] = {**base, "ms": ms, "saw": text, "raw": raw}
    if answer is None:
        op["error"] = "the answer was not the JSON object asked for"
    else:
        op.update({k: answer.get(k) for k in ("forecast", "verdict", "cause", "advice", "why", "evidence")})
        op["p"] = taxonomy.FORECAST_P.get(str(answer.get("forecast")))
        if op.get("advice") == "none":
            op["advice"] = None
    return op, True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("shards", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--model", default="gemma-4-e4b-it", help="the name the answers are kept under")
    ap.add_argument("--modes", default="header")
    ap.add_argument("--hooks", default="stop", help="stop, or stop,pre,post")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--show", action="store_true", help="print the first prompt and stop")
    ap.add_argument(
        "--stamp",
        action="store_true",
        help="ask nothing: stamp the stored answers whose request is unchanged, and drop the rest",
    )
    a = ap.parse_args()
    tax = taxonomy.load()
    sets = closed_sets(tax)
    code = taxonomy.code_sha()
    modes, hooks = a.modes.split(","), set(a.hooks.split(","))
    folder = a.out / "opinions" / a.model
    folder.mkdir(parents=True, exist_ok=True)
    jobs: list[tuple[dict[str, Any], dict[str, Any], str]] = []
    have: dict[str, dict[str, dict[str, Any]]] = {}
    for part, row in source.shards(a.shards)[: a.limit]:
        traj = rules.label(convert.convert(row, part=part, full=True))
        path = folder / f"{traj['id']}.json"
        stored = {op["id"]: op for op in json.loads(path.read_text(encoding="utf-8"))} if path.exists() else {}
        # an answer at a step that is no hook of the run any more goes; one of a mode or a hook this run does not ask is kept as it is
        live = {(hook["at"], hook["hook"]) for hook in traj["tracks"]["hooks"]}
        have[traj["id"]] = {k: v for k, v in stored.items() if (v["at"], v["hook"]) in live}
        jobs += [(traj, hook, mode) for hook in traj["tracks"]["hooks"] if hook["hook"] in hooks for mode in modes]
    if a.show:
        traj, hook, mode = jobs[0]
        print(prompt(traj, prefix(traj, hook), hook, mode, sets))
        return 0

    def one(job: tuple[dict[str, Any], dict[str, Any], str]) -> tuple[str, str, dict[str, Any] | None, bool]:
        traj, hook, mode = job
        op, asked = opinion(have[traj["id"]], traj, hook, mode, a.model, sets, code, None if a.stamp else a.url)
        return traj["id"], f"o-{a.model}-{mode}-{hook['at']}", op, asked

    done = asked = kept = dropped = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for run, ident, op, was_asked in pool.map(one, jobs):
            done += 1
            if op is None:
                dropped += have[run].pop(ident, None) is not None
            else:
                have[run][ident] = op
                kept += not was_asked  # a stored answer whose request is unchanged; a hook never asked is neither
            asked += was_asked
            (folder / f"{run}.json").write_text(
                json.dumps(list(have[run].values()), ensure_ascii=False), encoding="utf-8"
            )
            if was_asked and asked % 20 == 0:
                rate = asked / max(1e-6, time.time() - t0)
                print(
                    f"{done}/{len(jobs)} hooks, {asked} asked, {rate:.2f} a second, about {int((len(jobs) - done) / max(rate, 1e-6) / 60)} min left",
                    flush=True,
                )
    errors = sum(1 for ops in have.values() for op in ops.values() if op.get("error"))
    print(
        json.dumps(
            {
                "hooks": len(jobs),
                "asked": asked,
                "kept": kept,
                "dropped": dropped,
                "unasked": done - asked - kept - dropped,
                "errors": errors,
                "code": code,
                "seconds": int(time.time() - t0),
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
