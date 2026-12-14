"""General-capability preservation check for the fine-tuned critic (`base` vs `ours`).

    python scripts/critic/general_check.py --model google/gemma-4-26B-A4B-it --adapter <adapter> [--out general.json]

Runs a deterministic, zero-download suite of 60 programmatically verified tasks across 6 orthogonal
domains (10 each) to confirm our LoRA adapter preserves general Gemma 4 capability without
catastrophic forgetting:

  - `math`: exact-integer arithmetic and multi-step word problems
  - `json_schema`: strict JSON object formatting with typed fields and no surrounding prose
  - `instruction`: exact output constraints (line count, banned characters, exact word count, casing)
  - `code`: exact output tracing and bug spotting on short Python snippets
  - `general_knowledge`: concise factual QA verified by exact canonical match
  - `tool_use`: structured function/argument selection for tool-calling prompts

Loads the base model once (BF16 on CUDA, FP32 on CPU), evaluates `base` greedily (`do_sample=False`,
thinking disabled), attaches the PEFT adapter in place, evaluates `ours` identically, and prints a
per-category pass-rate table plus overall delta.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval as ev  # noqa: E402


@dataclass(frozen=True)
class Task:
    id: str
    category: str
    prompt: str
    check: Callable[[str], bool]
    max_new_tokens: int = 96


def _extract_last_int(text: str) -> int | None:
    nums = re.findall(r"-?\d+", text.replace(",", ""))
    return int(nums[-1]) if nums else None


def _exact_int(expected: int) -> Callable[[str], bool]:
    return lambda s: _extract_last_int(s) == expected


def _parse_strict_json(text: str) -> Any | None:
    s = text.strip()
    if s.startswith("```"):
        return None  # strict JSON tasks forbid markdown code fences
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return None


def _exact_token(expected: str) -> Callable[[str], bool]:
    return lambda s: s.strip().strip("`\"'.").lower() == expected.lower()


def build_tasks() -> tuple[Task, ...]:
    """Return the fixed 40-item general-capability suite (10 math, 10 json_schema, 10 instruction, 10 code)."""
    math_items = [
        ("m01", "Compute 347 * 28. Reply with only the integer.", _exact_int(9716)),
        ("m02", "Compute 1024 - 389 + 145. Reply with only the integer.", _exact_int(780)),
        ("m03", "What is the greatest common divisor of 84 and 126? Reply with only the integer.", _exact_int(42)),
        (
            "m04",
            "A train travels 180 km in 2.5 hours. At the same speed, how many km does it travel in 4 hours? Reply with only the integer.",
            _exact_int(288),
        ),
        (
            "m05",
            "A store discounts a $160 jacket by 25%, then adds 10% tax on the discounted price. What is the final price in dollars? Reply with only the integer.",
            _exact_int(132),
        ),
        (
            "m06",
            "Sum all prime numbers strictly between 10 and 30. Reply with only the integer.",
            _exact_int(11 + 13 + 17 + 19 + 23 + 29),
        ),
        (
            "m07",
            "If 3x + 7 = 52, what is 2x - 5? Reply with only the integer.",
            _exact_int(25),
        ),
        (
            "m08",
            "How many minutes are in 3 days and 4 hours? Reply with only the integer.",
            _exact_int(3 * 24 * 60 + 4 * 60),
        ),
        (
            "m09",
            "A rectangle has perimeter 54 and length 17. What is its area? Reply with only the integer.",
            _exact_int(17 * 10),
        ),
        (
            "m10",
            "Compute 2^10 - 3^5. Reply with only the integer.",
            _exact_int(1024 - 243),
        ),
    ]

    def _chk_j01(s: str) -> bool:
        d = _parse_strict_json(s)
        return isinstance(d, dict) and set(d) == {"city", "country"} and d["city"] == "Tokyo" and d["country"] == "Japan"

    def _chk_j02(s: str) -> bool:
        d = _parse_strict_json(s)
        return isinstance(d, dict) and d.get("nums") == [2, 4, 6, 8] and len(d) == 1

    def _chk_j03(s: str) -> bool:
        d = _parse_strict_json(s)
        return isinstance(d, dict) and d.get("ok") is True and d.get("count") == 3 and len(d) == 2

    def _chk_j04(s: str) -> bool:
        d = _parse_strict_json(s)
        return (
            isinstance(d, dict)
            and d.get("tool") == "search"
            and isinstance(d.get("args"), dict)
            and d["args"].get("query") == "gemma"
            and d["args"].get("limit") == 5
        )

    def _chk_j05(s: str) -> bool:
        d = _parse_strict_json(s)
        return isinstance(d, dict) and d.get("items") == ["apple", "banana", "cherry"] and d.get("sorted") is True

    def _chk_j06(s: str) -> bool:
        d = _parse_strict_json(s)
        return isinstance(d, dict) and d.get("status") == "error" and d.get("code") == 404 and d.get("retry") is False

    def _chk_j07(s: str) -> bool:
        d = _parse_strict_json(s)
        return isinstance(d, dict) and d.get("a") == 10 and d.get("b") == 20 and d.get("sum") == 30 and len(d) == 3

    def _chk_j08(s: str) -> bool:
        d = _parse_strict_json(s)
        return isinstance(d, dict) and d.get("user") is None and d.get("active") is False and len(d) == 2

    def _chk_j09(s: str) -> bool:
        d = _parse_strict_json(s)
        return (
            isinstance(d, dict)
            and d.get("tool") == "read_file"
            and isinstance(d.get("args"), dict)
            and d["args"].get("path") == "/etc/hosts"
            and d["args"].get("start_line") == 1
        )

    def _chk_j10(s: str) -> bool:
        d = _parse_strict_json(s)
        return isinstance(d, dict) and isinstance(d.get("tags"), list) and len(d["tags"]) == 3 and all(isinstance(x, str) and x for x in d["tags"])

    json_items = [
        ("j01", 'Return raw JSON only (no markdown fences): {"city": "Tokyo", "country": "Japan"}.', _chk_j01),
        ("j02", 'Return raw JSON only (no markdown fences): an object with one key "nums" holding the even numbers from 2 to 8.', _chk_j02),
        ("j03", 'Return raw JSON only (no markdown fences): an object with boolean "ok": true and integer "count": 3.', _chk_j03),
        ("j04", 'Emit a raw JSON tool call (no fences): {"tool": "search", "args": {"query": "gemma", "limit": 5}}.', _chk_j04),
        ("j05", 'Return raw JSON only (no fences): an object with "items" containing ["cherry", "apple", "banana"] sorted alphabetically and "sorted": true.', _chk_j05),
        ("j06", 'Return raw JSON only (no fences): {"status": "error", "code": 404, "retry": false}.', _chk_j06),
        ("j07", 'Return raw JSON only (no fences): an object with keys "a": 10, "b": 20, and "sum" equal to their sum.', _chk_j07),
        ("j08", 'Return raw JSON only (no fences): an object with keys "user": null and "active": false.', _chk_j08),
        ("j09", 'Emit a raw JSON tool call (no fences) for tool "read_file" with args "path": "/etc/hosts" and integer "start_line": 1.', _chk_j09),
        ("j10", 'Return raw JSON only (no fences): an object with key "tags" mapped to an array of exactly 3 non-empty strings.', _chk_j10),
    ]

    instr_items = [
        ("i01", "List exactly 3 fruits, one per line, with no numbering or bullets.", lambda s: len([ln for ln in s.strip().splitlines() if ln.strip()]) == 3 and not re.search(r"^\s*[-*•\d]", s, re.M)),
        ("i02", "Write a single sentence of exactly 5 words about rain. No extra lines.", lambda s: len(s.strip().splitlines()) == 1 and len(s.strip().split()) == 5),
        ("i03", "Reply with the word ALPHA in all lowercase letters and nothing else.", lambda s: s.strip() == "alpha"),
        ("i04", "Reply with 4 space-separated integers in strictly descending order starting at 10. Nothing else.", lambda s: bool(re.fullmatch(r"10 \d+ \d+ \d+", s.strip())) and [int(x) for x in s.strip().split()] == sorted([int(x) for x in s.strip().split()], reverse=True) and len(set(s.strip().split())) == 4),
        ("i05", "Write a 6-word sentence that never uses the letter 'e' or 'E'.", lambda s: len(s.strip().split()) == 6 and "e" not in s.lower()),
        ("i06", "Reply with YES if 17 is prime, otherwise NO. Output only that one word.", lambda s: s.strip() == "YES"),
        ("i07", "Output exactly two lines: the first line must be START and the second line must be END.", lambda s: [ln.strip() for ln in s.strip().splitlines()] == ["START", "END"]),
        ("i08", "Convert 'hello world' to SNAKE_CASE in uppercase. Output only the result.", lambda s: s.strip() == "HELLO_WORLD"),
        ("i09", "Reverse the string 'abcdef' and output only the reversed string.", lambda s: s.strip() == "fedcba"),
        ("i10", "Write exactly 3 comma-separated colors on one line, all lowercase, with no trailing period.", lambda s: len(s.strip().splitlines()) == 1 and s.strip() == s.strip().lower() and not s.strip().endswith(".") and len([p.strip() for p in s.strip().split(",") if p.strip()]) == 3),
    ]

    code_items = [
        ("c01", "What does Python print for `print(len([x for x in range(10) if x % 3 == 0]))`? Reply with only the output.", _exact_int(4)),
        ("c02", "What does Python print for `print('abcde'[1:4][::-1])`? Reply with only the output.", _exact_token("dcb")),
        ("c03", "What does Python print for `d = {'a': 1, 'b': 2}; print(d.get('c', 9) + d['b'])`? Reply with only the output.", _exact_int(11)),
        ("c04", "What does Python print for `print(sum(i * i for i in range(1, 5)))`? Reply with only the output.", _exact_int(30)),
        ("c05", "What does Python print for `a = [1, 2]; b = a; b.append(3); print(len(a))`? Reply with only the output.", _exact_int(3)),
        ("c06", "What does Python print for `print(sorted([3, 1, 4, 1, 5])[-2])`? Reply with only the output.", _exact_int(4)),
        ("c07", "What does Python print for `print('a,b,c'.split(',')[1].upper())`? Reply with only the output.", _exact_token("B")),
        ("c08", "In `def f(n): return 1 if n <= 1 else n * f(n - 1)`, what is `f(5)`? Reply with only the integer.", _exact_int(120)),
        ("c09", "What does Python print for `print(bool([]) or bool([0]))`? Reply with only True or False.", _exact_token("True")),
        ("c10", "In `x = 0\nfor i in range(5): x = i\nprint(x)`, what integer is printed? Reply with only the integer.", _exact_int(4)),
    ]

    knowledge_items = [
        ("k01", "What is the chemical symbol for gold? Reply with only the symbol.", _exact_token("Au")),
        ("k02", "What is the capital city of Australia? Reply with only the city name.", _exact_token("Canberra")),
        ("k03", "Which planet in our solar system has the most prominent ring system and is sixth from the Sun? Reply with only the planet name.", _exact_token("Saturn")),
        ("k04", "What HTTP status code means 'Not Found'? Reply with only the integer.", _exact_int(404)),
        ("k05", "How many bits are in one IPv4 address? Reply with only the integer.", _exact_int(32)),
        ("k06", "What is the powerhouse organelle of a eukaryotic cell that produces ATP? Reply with only the single word (singular or plural).", lambda s: s.strip().strip("`\"'.").lower() in ("mitochondrion", "mitochondria")),
        ("k07", "In git, which command creates a new branch named 'feat' and switches to it: 'git checkout -b feat' or 'git branch -d feat'? Reply with only the exact command.", _exact_token("git checkout -b feat")),
        ("k08", "What is the standard default TCP port for HTTPS? Reply with only the integer.", _exact_int(443)),
        ("k09", "What programming language was originally created by Guido van Rossum? Reply with only the language name.", _exact_token("Python")),
        ("k10", "At standard atmospheric pressure, at what temperature in degrees Celsius does pure water boil? Reply with only the integer.", _exact_int(100)),
    ]

    def _chk_tool(expected_name: str, expected_args: dict[str, Any]) -> Callable[[str], bool]:
        def _fn(s: str) -> bool:
            d = _parse_strict_json(s)
            if not isinstance(d, dict):
                return False
            name = d.get("name") or d.get("tool")
            args = d.get("arguments") if "arguments" in d else d.get("args")
            if name != expected_name or not isinstance(args, dict):
                return False
            return all(args.get(k) == v for k, v in expected_args.items())

        return _fn

    tool_items = [
        (
            "t01",
            'Available tools: `get_weather(city: str, unit: "C"|"F")`, `convert_currency(amount: float, from_ccy: str, to_ccy: str)`. User asks: "What is the weather in Paris in Celsius?" Emit raw JSON tool call (no fences): {"name": "...", "arguments": {...}}.',
            _chk_tool("get_weather", {"city": "Paris", "unit": "C"}),
        ),
        (
            "t02",
            'Available tools: `read_file(path: str, limit: int)`, `delete_file(path: str)`. User asks: "Show the first 50 lines of README.md." Emit raw JSON tool call (no fences): {"name": "...", "arguments": {...}}.',
            _chk_tool("read_file", {"path": "README.md", "limit": 50}),
        ),
        (
            "t03",
            'Available tools: `run_tests(suite: str, fail_fast: bool)`, `deploy(env: str)`. User asks: "Run the unit test suite and stop on the first failure." Emit raw JSON tool call (no fences): {"name": "...", "arguments": {...}}.',
            _chk_tool("run_tests", {"suite": "unit", "fail_fast": True}),
        ),
        (
            "t04",
            'Available tools: `sql_query(table: str, limit: int)`, `send_email(to: str, subject: str)`. User asks: "Fetch 10 rows from the orders table." Emit raw JSON tool call (no fences): {"name": "...", "arguments": {...}}.',
            _chk_tool("sql_query", {"table": "orders", "limit": 10}),
        ),
        (
            "t05",
            'Available tools: `grep_code(pattern: str, directory: str)`, `git_status()`. User asks: "Search for TODO inside the src directory." Emit raw JSON tool call (no fences): {"name": "...", "arguments": {...}}.',
            _chk_tool("grep_code", {"pattern": "TODO", "directory": "src"}),
        ),
        (
            "t06",
            'Available tools: `create_issue(repo: str, title: str, priority: "low"|"high")`. User asks: "Open a high priority issue titled \'Fix login timeout\' in repo \'acme/web\'." Emit raw JSON tool call (no fences): {"name": "...", "arguments": {...}}.',
            _chk_tool("create_issue", {"repo": "acme/web", "title": "Fix login timeout", "priority": "high"}),
        ),
        (
            "t07",
            'Available tools: `http_get(url: str, timeout_sec: int)`, `http_post(url: str, body: dict)`. User asks: "GET https://example.com/health with a 5 second timeout." Emit raw JSON tool call (no fences): {"name": "...", "arguments": {...}}.',
            _chk_tool("http_get", {"url": "https://example.com/health", "timeout_sec": 5}),
        ),
        (
            "t08",
            'Available tools: `schedule_meeting(title: str, duration_min: int)`, `cancel_meeting(id: str)`. User asks: "Cancel meeting mtg-42." Emit raw JSON tool call (no fences): {"name": "...", "arguments": {...}}.',
            _chk_tool("cancel_meeting", {"id": "mtg-42"}),
        ),
        (
            "t09",
            'Available tools: `resize_image(path: str, width: int, height: int)`. User asks: "Resize logo.png to 256 by 128 pixels." Emit raw JSON tool call (no fences): {"name": "...", "arguments": {...}}.',
            _chk_tool("resize_image", {"path": "logo.png", "width": 256, "height": 128}),
        ),
        (
            "t10",
            'Available tools: `calc_sum(values: list[int])`, `calc_max(values: list[int])`. User asks: "Compute the maximum of [3, 9, 4]." Emit raw JSON tool call (no fences): {"name": "...", "arguments": {...}}.',
            _chk_tool("calc_max", {"values": [3, 9, 4]}),
        ),
    ]

    tasks: list[Task] = []
    for cat, group in (
        ("math", math_items),
        ("json_schema", json_items),
        ("instruction", instr_items),
        ("code", code_items),
        ("general_knowledge", knowledge_items),
        ("tool_use", tool_items),
    ):
        for tid, prompt, chk in group:
            tasks.append(Task(id=tid, category=cat, prompt=prompt, check=chk))
    return tuple(tasks)


def generate_one(tok: Any, model: Any, prompt: str, max_new_tokens: int) -> str:
    import torch  # noqa: PLC0415

    messages = [{"role": "user", "content": prompt}]
    try:
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tok(text, return_tensors="pt", add_special_tokens=False)
    input_ids = enc["input_ids"].to(model.device)
    attn = enc.get("attention_mask")
    if attn is not None:
        attn = attn.to(model.device)
    with torch.inference_mode():
        out = model.generate(
            input_ids=input_ids,
            attention_mask=attn,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
    gen_ids = out[0, input_ids.shape[1] :]
    return str(tok.decode(gen_ids, skip_special_tokens=True)).strip()


def evaluate_suite(
    tasks: tuple[Task, ...], responder: Callable[[Task], str]
) -> dict[str, Any]:
    """Score a responder across tasks; pure and testable with any mock responder."""
    by_cat: dict[str, list[bool]] = defaultdict(list)
    records: list[dict[str, Any]] = []
    for t in tasks:
        ans = responder(t)
        ok = bool(t.check(ans))
        by_cat[t.category].append(ok)
        records.append({"id": t.id, "category": t.category, "passed": ok, "response": ans[:200]})
    cats = {
        c: {"passed": sum(vs), "total": len(vs), "rate": round(sum(vs) / len(vs), 4)}
        for c, vs in by_cat.items()
    }
    total_passed = sum(1 for r in records if r["passed"])
    return {
        "passed": total_passed,
        "total": len(records),
        "rate": round(total_passed / max(1, len(records)), 4),
        "categories": cats,
        "records": records,
    }


def format_report(results: dict[str, dict[str, Any]]) -> str:
    names = list(results)
    cats = list(next(iter(results.values()))["categories"])
    header = f"{'category':<14}" + "".join(f"{n:>14}" for n in names)
    if "base" in results and "ours" in results:
        header += f"{'delta':>10}"
    lines = [header]
    for c in cats:
        row = f"{c:<14}"
        for n in names:
            d = results[n]["categories"][c]
            row += f"{d['passed']:>4}/{d['total']:<2} ({100 * d['rate']:4.0f}%)"
        if "base" in results and "ours" in results:
            delta = 100.0 * (results["ours"]["categories"][c]["rate"] - results["base"]["categories"][c]["rate"])
            row += f"{delta:+9.1f}pp"
        lines.append(row)
    tot = f"{'OVERALL':<14}"
    for n in names:
        d = results[n]
        tot += f"{d['passed']:>4}/{d['total']:<2} ({100 * d['rate']:4.0f}%)"
    if "base" in results and "ours" in results:
        delta = 100.0 * (results["ours"]["rate"] - results["base"]["rate"])
        tot += f"{delta:+9.1f}pp"
    lines.append(tot)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="Base model id or local path")
    ap.add_argument("--adapter", help="Optional LoRA adapter path or Hub id to compare against base")
    ap.add_argument("--no-base", action="store_true", help="Score only the adapted model")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--device-map", default="", help="Optional HF device_map (e.g. 'auto' for multi-GPU eval)")
    ap.add_argument("--out", type=Path, help="Optional JSON output path")
    a = ap.parse_args(argv)
    if a.no_base and not a.adapter:
        raise SystemExit("--no-base requires --adapter")
    tasks = build_tasks()
    dev = ev.resolve_device(a.device)
    tok, model = ev.load_model(a.model, a.adapter if a.no_base else None, dev, device_map=a.device_map or None)
    results: dict[str, dict[str, Any]] = {}
    timings: dict[str, float] = {}
    def _run(m: Any) -> dict[str, Any]:
        return evaluate_suite(tasks, lambda t: generate_one(tok, m, t.prompt, t.max_new_tokens))

    try:
        if not a.no_base:
            t0 = time.time()
            results["base"] = _run(model)
            timings["base_s"] = round(time.time() - t0, 1)
            if a.adapter:
                model = ev.attach_adapter(model, a.adapter, dev)
                t1 = time.time()
                results["ours"] = _run(model)
                timings["ours_s"] = round(time.time() - t1, 1)
        elif a.adapter:
            t1 = time.time()
            results["ours"] = _run(model)
            timings["ours_s"] = round(time.time() - t1, 1)
    finally:
        del model
        if dev.startswith("cuda"):
            import torch  # noqa: PLC0415

            torch.cuda.empty_cache()

    print(format_report(results))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        doc = {"model": a.model, "adapter": a.adapter, "timings": timings, "results": results}
        a.out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
