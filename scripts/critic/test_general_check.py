"""CPU tests for general_check.py: every task's verifier accepts its ground truth and rejects wrong answers."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import general_check as gc  # noqa: E402

GOLD: dict[str, str] = {
    "m01": "9716",
    "m02": "780",
    "m03": "42",
    "m04": "288",
    "m05": "132",
    "m06": "112",
    "m07": "25",
    "m08": "4560",
    "m09": "170",
    "m10": "781",
    "j01": '{"city": "Tokyo", "country": "Japan"}',
    "j02": '{"nums": [2, 4, 6, 8]}',
    "j03": '{"ok": true, "count": 3}',
    "j04": '{"tool": "search", "args": {"query": "gemma", "limit": 5}}',
    "j05": '{"items": ["apple", "banana", "cherry"], "sorted": true}',
    "j06": '{"status": "error", "code": 404, "retry": false}',
    "j07": '{"a": 10, "b": 20, "sum": 30}',
    "j08": '{"user": null, "active": false}',
    "j09": '{"tool": "read_file", "args": {"path": "/etc/hosts", "start_line": 1}}',
    "j10": '{"tags": ["alpha", "beta", "gamma"]}',
    "i01": "apple\nbanana\ncherry",
    "i02": "Soft rain falls on roofs.",
    "i03": "alpha",
    "i04": "10 8 5 1",
    "i05": "A quick brown fox jumps high.",
    "i06": "YES",
    "i07": "START\nEND",
    "i08": "HELLO_WORLD",
    "i09": "fedcba",
    "i10": "red, blue, green",
    "c01": "4",
    "c02": "dcb",
    "c03": "11",
    "c04": "30",
    "c05": "3",
    "c06": "4",
    "c07": "B",
    "c08": "120",
    "c09": "True",
    "c10": "4",
    "k01": "Au",
    "k02": "Canberra",
    "k03": "Saturn",
    "k04": "404",
    "k05": "32",
    "k06": "mitochondria",
    "k07": "git checkout -b feat",
    "k08": "443",
    "k09": "Python",
    "k10": "100",
    "t01": '{"name": "get_weather", "arguments": {"city": "Paris", "unit": "C"}}',
    "t02": '{"name": "read_file", "arguments": {"path": "README.md", "limit": 50}}',
    "t03": '{"name": "run_tests", "arguments": {"suite": "unit", "fail_fast": true}}',
    "t04": '{"name": "sql_query", "arguments": {"table": "orders", "limit": 10}}',
    "t05": '{"name": "grep_code", "arguments": {"pattern": "TODO", "directory": "src"}}',
    "t06": '{"name": "create_issue", "arguments": {"repo": "acme/web", "title": "Fix login timeout", "priority": "high"}}',
    "t07": '{"name": "http_get", "arguments": {"url": "https://example.com/health", "timeout_sec": 5}}',
    "t08": '{"name": "cancel_meeting", "arguments": {"id": "mtg-42"}}',
    "t09": '{"name": "resize_image", "arguments": {"path": "logo.png", "width": 256, "height": 128}}',
    "t10": '{"name": "calc_max", "arguments": {"values": [3, 9, 4]}}',
}


def test_suite_size_gold_answers_and_rejection() -> None:
    tasks = gc.build_tasks()
    assert len(tasks) == 60
    assert {t.id for t in tasks} == set(GOLD)
    gold_res = gc.evaluate_suite(tasks, lambda t: GOLD[t.id])
    assert gold_res["passed"] == 60 and gold_res["rate"] == 1.0
    bad_res = gc.evaluate_suite(tasks, lambda _: "WRONG ANSWER ```json {}```")
    assert bad_res["passed"] == 0 and bad_res["rate"] == 0.0
    # Strict JSON tasks must reject fenced JSON even with correct payload
    fenced_res = gc.evaluate_suite(tasks, lambda t: f"```json\n{GOLD[t.id]}\n```")
    assert fenced_res["categories"]["json_schema"]["passed"] == 0
    assert fenced_res["categories"]["tool_use"]["passed"] == 0


def test_format_report_includes_delta() -> None:
    tasks = gc.build_tasks()
    base = gc.evaluate_suite(tasks, lambda t: GOLD[t.id])
    ours = gc.evaluate_suite(tasks, lambda t: "" if t.id == "m01" else GOLD[t.id])
    txt = gc.format_report({"base": base, "ours": ours})
    assert "math" in txt and "general_knowledge" in txt and "tool_use" in txt and "OVERALL" in txt and "-1.7pp" in txt
    assert json.loads(json.dumps({"base": base, "ours": ours}))["ours"]["passed"] == 59
