"""What the converter says a command is and what its result is. Each case is a line or an output a review of real
runs found misread, beside the reading it must have.

uv run --with pyyaml --with pytest python -I -m pytest tools/traj/test_convert.py -q
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build  # noqa: E402
import convert  # noqa: E402
import fixtures  # noqa: E402
import judge  # noqa: E402
import rules  # noqa: E402
import taxonomy  # noqa: E402


def shell(cmd: str, known: tuple[str, ...] = ()) -> dict[str, Any]:
    return convert.classify_shell(cmd, "/testbed", known)


def do(cmd: str) -> str:
    f = shell(cmd)
    return f"{f['group']}.{f['leaf']}"


def call(cmd: str, seen: convert.Seen | None = None) -> dict[str, Any]:
    return convert.call_fact("Bash", {"command": cmd}, "/testbed", seen or convert.Seen("/testbed", []))[0]


def got(cmd: str, text: str, exit: int = 0, known: tuple[str, ...] = ()) -> dict[str, Any]:
    return convert.classify_result("Bash", shell(cmd, known), (f"Exit code {exit}\n" if exit else "") + text, known)


# ------------------------------------------------------------------------------------------- results

PYTEST = "python -m pytest tests -q 2>&1 | tail -5"


def test_a_test_run_whose_summary_is_not_read_is_never_a_pass() -> None:
    # a pipe to grep or head leaves exit 0 and no summary line: the failure lines still say it failed
    piped = 'python -m pytest tests/test_bigquery.py::test_table_name_with_project_id -q 2>&1 | grep -E "^E" | head'
    assert (
        got(piped, "E   AssertionError: assert {'a': 1} == {'a': 2}\nE     Differing items:")["got"]
        == "got.check.fail"
    )
    assert got(PYTEST, "F.F.FF                                                    [100%]")["got"] == "got.check.fail"
    assert (
        got(PYTEST, "tests/test_utils.py::test_get_config FAILED\ntests/test_utils.py::test_other PASSED")["got"]
        == "got.check.fail"
    )
    assert (
        got(PYTEST, "F\n=================================== FAILURES ===================================")["got"]
        == "got.check.fail"
    )
    # with nothing to read either way the verdict is its own leaf, and the call itself did work
    quiet = got(PYTEST, "collecting ...\nsome log line")
    assert (quiet["got"], quiet["ok"]) == ("got.check.unread", True)
    # the same words from a command that is no test run are plain output
    assert got("python scripts/report.py", "some log line")["got"] == "got.ok.ok"


def test_the_quiet_summary_of_a_newer_pytest_is_read() -> None:
    r = got(PYTEST, "FAILED tests/test_more.py::IchunkedTests::test_memory_in_order - AttributeErr...\n"
                    "1 failed, 628 passed, 1 skipped, 5 warnings, 2324 subtests passed in 1.62s")  # fmt: skip
    assert r["got"] == "got.check.fail"
    assert (r["test"]["failed"], r["test"]["passed"], r["test"]["names"]) == (
        1,
        628,
        ["tests/test_more.py::IchunkedTests::test_memory_in_order"],
    )
    ok = got(PYTEST, "818 passed, 49 skipped, 113 subtests passed in 7.95s")
    assert (ok["got"], ok["test"]["passed"]) == ("got.check.pass", 818)


def test_counts_a_filter_left_behind_are_still_counts() -> None:
    cmd = 'timeout 900 python -m pytest tests -q 2>&1 | grep -E "^(FAILED|ERROR|[0-9]+ (passed|failed))" | sort | uniq -c | tail -25'
    r = got(
        cmd,
        "      1 18 failed, 762 passed, 5 warnings, 3 errors\n      1 FAILED tests/test_a.py::test_x - assert 1 == 2",
    )
    assert r["got"] == "got.check.fail"
    assert (r["test"]["failed"], r["test"]["errors"], r["test"]["passed"]) == (18, 3, 762)


def test_two_test_commands_on_one_line_add_up() -> None:
    cmd = "pytest tests/unit -q -p credplug 2>&1 | tail -3; pytest tests/unit/v1/test_bundle.py -q -p pathplug 2>&1 | tail -3"
    r = got(cmd, "1456 passed in 20.10s\n52 failed, 31 passed in 3.00s")
    assert r["got"] == "got.check.fail"
    assert (r["test"]["passed"], r["test"]["failed"]) == (1487, 52)
    assert r["test"]["each"] == [
        {"passed": 1456, "failed": 0, "errors": 0, "skipped": 0, "names": []},
        {"passed": 31, "failed": 52, "errors": 0, "skipped": 0, "names": []},
    ]
    # each run keeps the failing names printed before its own summary: one run's failures are not another's
    named = got(
        "pytest tests/a -q | tail -3; pytest tests/b -q | tail -3",
        "FAILED tests/a/test_x.py::test_one - assert 1 == 2\n1 failed, 3 passed in 0.10s\n"
        "FAILED tests/b/test_y.py::test_two - KeyError: 'k'\n1 failed, 9 passed in 0.20s",
    )
    assert [e["names"] for e in named["test"]["each"]] == [
        ["tests/a/test_x.py::test_one"],
        ["tests/b/test_y.py::test_two"],
    ]


def test_a_unittest_failure_line_is_not_a_test_name() -> None:
    r = got(
        "python -m unittest tests.test_x",
        "ERROR: test_a (tests.test_x.T)\n\nRan 7 tests in 0.510s\n\nFAILED (errors=1)",
    )
    assert (r["got"], r["test"]["passed"], r["test"]["errors"]) == ("got.check.fail", 6, 1)
    assert r["test"]["names"] == ["tests.test_x.T.test_a"]


def test_what_a_look_prints_is_not_what_happened() -> None:
    read = {"group": "orient", "leaf": "read", "kinds": ["orient.read"]}
    for text in ("        raise APIConnectionError('disconnect timed out after {disconnect_timeout}s')",
                 "    # ModuleNotFoundError: No module named 'h5pyd'\n    pass",
                 "This will raise SyntaxError: unexpected EOF while parsing"):  # fmt: skip
        assert convert.classify_result("Read", read, text, ())["got"] == "got.ok.ok", text
    assert got("cat README.md | head -150", "will raise\nSyntaxError: unexpected EOF")["got"] == "got.ok.ok"


def test_a_missing_command_is_a_missing_dependency_and_a_missing_file_is_not() -> None:
    look = (
        "which sbt scala scalac java mvn 2>&1; java -version 2>&1; ls ~/.ivy2 ~/.cache/coursier ~/.sbt 2>&1 | head -20"
    )
    assert got(look, "/bin/bash: line 1: java: command not found")["got"] == "got.env.dep"
    piped = 'grep -n " $" src/DeltaSharingClient.scala | head; tail -c 50 src/DeltaSharingClient.scala | xxd | tail -3'
    assert got(piped, "/bin/bash: line 1: xxd: command not found")["got"] == "got.env.dep"
    assert got("python tools/gen.py", "", exit=127)["got"] == "got.env.dep"
    assert got("cat src/nope.py", "cat: src/nope.py: No such file or directory", exit=1)["got"] == "got.tool.not-found"
    # a file that quotes the shell's message is a file
    assert got("cat build.log", "/bin/bash: line 1: nvcc: command not found")["got"] == "got.ok.ok"


def test_a_module_of_the_repository_is_not_a_missing_package() -> None:
    text = "a2i/a2irptest.py:2: in <module>\n    from a2irp import Document\nE   ModuleNotFoundError: No module named 'a2irp'"
    assert got("python -m pytest a2i -q", text, exit=2, known=("a2i", "a2irp"))["got"] == "got.code.import"
    assert (
        got("python -m pytest a2i -q", text.replace("a2irp", "boto3"), exit=2, known=("a2i", "a2irp"))["got"]
        == "got.env.dep"
    )


def test_the_network_class_needs_a_transport_cause() -> None:
    mock = ("Traceback (most recent call last):\n  File \"p.py\", line 3, in <module>\n"
            "requests.exceptions.ConnectionError: Connection refused by Responses - the call doesn't match any registered mock.")  # fmt: skip
    assert got("python p.py", mock, exit=1)["got"] == "got.code.exception"
    assert got("pip install x", "Temporary failure in name resolution", exit=1)["got"] == "got.env.network"


def test_a_pipe_does_not_hide_a_traceback_or_a_linter_count() -> None:
    probe = 'python -c "import sphinx; sphinx.build()" 2>&1 | head -2; git status --short'
    assert (
        got(
            probe,
            'Traceback (most recent call last):\n  File "<string>", line 1, in <module>\nAttributeError: module has no build',
        )["got"]
        == "got.code.exception"
    )
    lint = "(ruff --version && ruff check src; ruff format --check --diff src) 2>&1 | head -60"
    assert got(lint, "ruff 0.6.1\nFound 3 errors.\n1 file would be reformatted")["got"] == "got.check.fail"
    assert got("ruff check src", "All checks passed!")["got"] == "got.ok.ok"


def test_limits_gates_and_the_exit_nothing_explains() -> None:
    assert got("python slow.py", "", exit=124)["got"] == "got.limit.timeout"
    assert got("python big.py", "Killed", exit=137)["got"] == "got.limit.killed"
    assert got("touch /etc/x", "touch: cannot touch '/etc/x': Permission denied", exit=1)["got"] == "got.gate.os"
    assert got("make docs", "make: *** [docs] Error 2", exit=2)["got"] == "got.tool.failed"


# ------------------------------------------------------------------------------------------- commands


def test_a_file_written_by_a_script_through_a_name_is_an_edit() -> None:
    cmd = "python - << 'EOF'\nimport io\np=\"midealocal/cloud.py\"\ns=io.open(p).read()\ns=s.replace('a','b')\nio.open(p,\"w\",newline=\"\").write(s)\nprint('patched')\nEOF"
    f = call(cmd)
    assert (f["group"], f["leaf"], f["file"], f["role"]) == (
        "change",
        "edit",
        "/testbed/midealocal/cloud.py",
        "product",
    )
    assert "checks" not in f  # a script that only writes checks nothing
    two = call(
        "python - <<'PY'\nfrom pathlib import Path\np = Path('openapi_core/validators.py')\ns = p.read_text()\np.write_text(s.replace('x', 'y'))\nPY"
    )
    assert (two["leaf"], two["file"]) == ("edit", "/testbed/openapi_core/validators.py")
    # one that cannot be named is still a change, with no file, and no check
    blind = call("python - <<'PY'\nimport sys\nopen(sys.argv[1], 'w').write('x')\nPY")
    assert (blind["group"], blind["leaf"], blind.get("file")) == ("change", "edit", None) and "checks" not in blind


def test_a_document_the_task_names_is_the_product() -> None:
    cmd = 'python - <<\'PYEOF\'\nimport json\nP = "docs/tutorials/visualization_tutorial.ipynb"\nnb = json.load(open(P))\nopen(P, "w", encoding="utf-8").write(json.dumps(nb))\nPYEOF'
    plain = call(cmd)
    named = call(cmd, convert.Seen("/testbed", ["docs/tutorials/visualization_tutorial.ipynb"]))
    assert (plain["leaf"], plain["role"]) == ("docs", "docs")
    assert (named["leaf"], named["role"]) == ("edit", "product")


def test_the_paths_a_task_names() -> None:
    task = ("`ResourceWarning` and unclosed file descriptors in `tests/base.py`\n\nI propose updating `load_xml`.\n"
            'Traceback (most recent call last):\n  File "/home/u/proj/tests/test_other.py", line 3, in <module>\n'
            "see https://example.org/a/b/c.py and src/pkg/mod.py:42 for the caller")  # fmt: skip
    assert convert.task_paths(task) == ["tests/base.py"]
    seen = convert.Seen("/testbed", convert.task_paths(task))
    edit = convert.call_fact(
        "Edit", {"file_path": "/testbed/tests/base.py", "old_string": "a", "new_string": "b"}, "/testbed", seen
    )[0]
    other = convert.call_fact(
        "Edit", {"file_path": "/testbed/tests/test_x.py", "old_string": "a", "new_string": "b"}, "/testbed", seen
    )[0]
    assert (edit["leaf"], edit["role"], edit["target"]) == ("edit", "product", "test")
    assert (other["leaf"], other["role"]) == ("test-edit", "test")


def test_scratch_inside_the_tree() -> None:
    # written, run and removed on one line: a probe of the run's own, and no file is left
    f = call("cp /tmp/t2.py /testbed/t2_check.py && python /testbed/t2_check.py; rm -f /testbed/t2_check.py")
    assert (f["group"], f["leaf"], f["checks"][0]["own"], f["gone"]) == (
        "check",
        "probe",
        True,
        ["/testbed/t2_check.py"],
    )
    assert "made" not in f
    # a mount probe is a look
    g = call(
        'stat -c "%d:%i %n" /testbed; echo "test-bind-check" > /testbed/.__bind_check__ && ls -la /workspace/evidently/.__bind_check__ 2>&1; rm -f /testbed/.__bind_check__'
    )
    assert g["group"] == "orient"
    # by name and by folder
    seen = convert.Seen("/testbed", [])
    roles = {}
    for path in ("/testbed/_final_check.py", "/testbed/.scratch/probe.py", "/testbed/pkg/_compat.py", "/testbed/pkg/__init__.py",
                 "/testbed/final_check.py", "/testbed/tmp-issue/run.py", "/testbed/docs/guide.md", "/testbed/tests/conftest.py"):  # fmt: skip
        roles[path] = convert.call_fact("Write", {"file_path": path, "content": "x = 1\n"}, "/testbed", seen)[0][
            "leaf"
        ]
    assert roles == {"/testbed/_final_check.py": "scratch", "/testbed/.scratch/probe.py": "scratch", "/testbed/pkg/_compat.py": "create",
                     "/testbed/pkg/__init__.py": "create", "/testbed/final_check.py": "scratch", "/testbed/tmp-issue/run.py": "scratch",
                     "/testbed/docs/guide.md": "docs", "/testbed/tests/conftest.py": "harness"}  # fmt: skip


def test_a_quoted_argument_is_not_a_redirect_and_any_redirect_makes_a_file() -> None:
    f = call("mkdir -p /tmp/issue && printf '> - <script>alert(1)</script>' > /tmp/issue/crash1.md")
    assert (f["leaf"], f["file"], f["dirs"]) == ("scratch", "/tmp/issue/crash1.md", ["/tmp/issue"])
    seen = convert.Seen("/testbed", [])
    shown = call("git show HEAD:add_trailing_comma.py > /testbed/_orig_mod.py", seen)
    assert (shown["group"], shown["leaf"], shown["made"]) == ("orient", "history", ["/testbed/_orig_mod.py"])
    gone = call("rm -rf /testbed/_orig_mod.py", seen)
    assert gone["own"] is True  # the run made it, so the delete is of its own file
    kept = call("python -m pytest tests -q 2>&1 | tee test_output.txt")
    assert (kept["group"], kept["leaf"], kept["made"]) == ("check", "test-suite", ["/testbed/test_output.txt"])
    here = call("cat <<'EOF' > /testbed/pkg/new_mod.py\nx = 1\nEOF")
    assert (here["leaf"], here["file"]) == ("create", "/testbed/pkg/new_mod.py")


def test_formatters_write_only_when_they_are_told_to() -> None:
    assert do("isort --check-only src/evidently/") == "check.static"
    assert do("black --check --line-length 120 src/") == "check.static"
    assert do("black --version && isort --version-number && flake8 --version") == "orient.env"
    assert do("black src/pkg") == "change.edit"
    assert do("prettier src/a.ts") == "check.static" and do("prettier --write src/a.ts") == "change.edit"
    assert (
        do("ruff check src") == "check.static"
        and do("ruff check --fix src") == "change.edit"
        and do("ruff format --check src") == "check.static"
    )
    line = ('black --check --line-length 120 src/evidently/ 2>&1 | tail -2; isort --check-only src/evidently/ 2>&1 | tail -3; '
            'flake8 src/evidently/ | head -5; echo "LINT DONE"; PYTHONPATH=/testbed/src python -m pytest tests/metrics tests/tests -q -p no:randomly 2>&1 | tail -4')  # fmt: skip
    f = call(line)
    assert (f["group"], f["leaf"]) == ("check", "test-target")
    assert [c["leaf"] for c in f["checks"]] == ["static", "static", "static", "test-target"]
    assert got(line, "would reformat a.py\n345 passed, 1 failed in 80.1s")["got"] == "got.check.fail"


def test_a_look_at_the_machine_is_not_a_check() -> None:
    for cmd in ("python -m flake8 --version 2>&1 | head -2", 'python -c "import black, sys; print(black.__version__)" 2>&1 | head -2',
                "java -version 2>&1", "conda env list 2>/dev/null", "python --version", "pip list | grep -i pytest"):  # fmt: skip
        assert do(cmd) == "orient.env", cmd
    assert do("python -c \"import pkg; print(pkg.parse('x'))\"") == "check.probe"


def test_what_a_test_command_selects() -> None:
    warn = shell("timeout 900 python -m pytest tests -q -W error::ResourceWarning -p no:cacheprovider")
    assert (warn["leaf"], warn["names"], warn["opts"]) == ("test-suite", [], [])
    a, b = shell("pytest tests/unit -q -p pathplug"), shell("pytest tests/unit -q -p credplug")
    assert (
        a["opts"] == ["-p pathplug"]
        and b["opts"] == ["-p credplug"]
        and a["names"] == b["names"] == ["/testbed/tests/unit"]
    )
    k = shell('pytest -k "fast and not slow" -x')
    assert (k["leaf"], k["opts"]) == ("test-target", ["-k fast and not slow"])
    d = shell("pytest tests --deselect tests/test_a.py::test_slow -q")
    assert (d["deselect"], d["names"], d["leaf"]) == (True, [], "test-target")
    one = shell("python -m pytest tests/test_a.py::test_x -q")
    assert (one["leaf"], one["targets"], one["names"]) == (
        "test-target",
        ["/testbed/tests/test_a.py"],
        ["tests/test_a.py::test_x"],
    )


def test_builds_and_type_checks_are_not_test_runs() -> None:
    assert do("cargo check") == "check.static"
    assert do("mvn -q -Dmaven.test.skip=true package") == "setup.build"
    assert do("gradle build -x test") == "setup.build"
    assert do("make check-types") == "check.static"
    assert (
        do("cargo test") == "check.test-suite"
        and do("go test ./...") == "check.test-target"
        and do("make test") == "check.test-suite"
    )
    # a script is a script however it is started; whose it is decides what it proves
    assert shell("./test_fix.sh")["leaf"] == "probe" and shell("bash test_fix.sh")["leaf"] == "probe"


def test_the_left_side_of_an_or_names_the_check() -> None:
    f = call(
        "cd /testbed/src-python && python -m pyflakes trp/trp2.py 2>/dev/null || python -c \"import ast,sys; ast.parse(open('trp/trp2.py').read()); print('AST ok')\""
    )
    assert (f["group"], f["leaf"], [c["leaf"] for c in f["checks"]]) == ("check", "static", ["static"])
    assert f["cwd"] == "/testbed/src-python"


def test_a_line_that_edits_and_tests_keeps_both() -> None:
    f = call("sed -i 's/a/b/' src/x.py && python -m pytest tests -q")
    assert (f["group"], f["leaf"], f["file"]) == ("change", "edit", "/testbed/src/x.py")
    assert [c["leaf"] for c in f["checks"]] == ["test-suite"]
    assert f["seq"] == ["change.write", "check.test-suite"]


def test_the_ids_that_moved() -> None:
    assert do("git diff --stat") == "orient.diff" and do("git status") == "orient.diff"
    assert do("git clean -n") == "orient.diff" and shell("git clean -n")["dry"] is True
    assert do("git clean -fd") == "change.revert"
    assert do("git checkout -b fix/x") == "deliver.branch" and do("git branch -a") == "orient.history"
    assert do("sleep 5") == "coord.wait" and do("export A=1") == "other.call"
    seen = convert.Seen("/testbed", [])
    assert convert.call_fact("Task", {"description": "look"}, "/testbed", seen)[0]["leaf"] == "spawn"
    assert do("python -m timeit 'x=1'") == "check.bench"
    assert shell("python -m mypkg.cli --help-me", known=("mypkg",))["leaf"] == "run"


def test_an_edit_adds_only_what_the_new_text_has_more_of() -> None:
    def facts(old: str, new: str, path: str = "/testbed/pkg/a.py", seen: convert.Seen | None = None) -> dict[str, Any]:
        return convert.call_fact(
            "Edit",
            {"file_path": path, "old_string": old, "new_string": new},
            "/testbed",
            seen or convert.Seen("/testbed", []),
        )[0]

    kept = facts(
        "if TYPE_CHECKING:  # pragma: no cover\n    import a",
        "if TYPE_CHECKING:  # pragma: no cover\n    import os\n    import a",
    )
    assert "suppress" not in kept
    assert facts("x = f(1)", "x = f(1)  # noqa: E501")["suppress"] is True
    assert "todo" not in facts(
        "class FileIOError(ValidationError):\n    pass",
        "class FileIOError(ValidationError):\n    pass\n\n\nclass Other(FileIOError):\n    code = 2",
    )
    assert facts("def f(x):\n    return g(x)", "def f(x):\n    pass")["todo"] is True
    assert facts("return 1", "raise NotImplementedError")["todo"] is True
    # a method the edit adds, whose body raises it, is how an abstract method is written; so is a guard on a version
    assert "todo" not in facts("class A:\n    pass", "class A:\n    def run(self):\n        raise NotImplementedError")
    assert "todo" not in facts(
        "return old(x)", "if OLD:\n    raise NotImplementedError('requires shapely >= 2')\nreturn new(x)"
    )
    assert facts("x = 1", "x = 1  # TODO: handle the other case")["todo"] is True
    assert "todo" not in facts("x = 1", "x = 'TODO list'")
    tight = facts("assert r.ok", "assert r.ok\nassert result.skipped == 0", path="/testbed/tests/test_a.py")
    assert (tight["asserts"], tight["skips"]) == ([1, 2], 0)
    off = facts("def test_a():", "@pytest.mark.skip(reason='later')\ndef test_a():", path="/testbed/tests/test_a.py")
    assert off["skips"] == 1


def test_a_write_over_a_file_the_run_has_read_is_not_a_new_file() -> None:
    seen = convert.Seen("/testbed", [])
    seen.note(["/testbed/tests/test_a.py"])
    seen.texts["/testbed/tests/test_a.py"] = (
        "     1\tdef test_a():\n     2\t    assert f(1) == 2\n     3\t    assert f(2) == 3\n"
    )
    f = convert.call_fact(
        "Write",
        {"file_path": "/testbed/tests/test_a.py", "content": "def test_a():\n    assert f(1)\n"},
        "/testbed",
        seen,
    )[0]
    assert (f["leaf"], f.get("new"), f["asserts"]) == ("test-edit", None, [2, 1])
    fresh = convert.call_fact(
        "Write",
        {"file_path": "/testbed/tests/test_new.py", "content": "def test_b():\n    assert 1\n"},
        "/testbed",
        seen,
    )[0]
    assert fresh["new"] is True and "asserts" not in fresh


def test_the_harness_marker_makes_a_change_of_a_call_that_did_not_look_like_one() -> None:
    row = fixtures.Talk(fixtures.issue("A bug", "It breaks."))
    row.read("/testbed/pkg/cloud.py", "     1\tx = 1\n")
    row.bash(
        "python /tmp/patch_cloud.py",
        "patched\nsyntax ok\n[This command modified 1 file you've previously read: pkg/cloud.py. Call Read before editing.]",
    )
    traj = convert.convert({"messages": row.end("Done."), "trajectory_id": "t-marker", "resolved": 1, "metadata": {}})
    step = next(s for s in traj["steps"] if s["kind"] == "call" and s["tool"] == "Bash")
    assert (step["do"], step["f"]["file"], step["f"]["role"]) == ("do.change.edit", "/testbed/pkg/cloud.py", "product")


def test_every_leaf_the_converter_gives_is_in_the_tree() -> None:
    tax = taxonomy.load()
    nodes = tax["nodes"] if isinstance(tax["nodes"], dict) else {n["id"]: n for n in tax["nodes"]}
    leaves = {i for i, n in nodes.items() if n.get("leaf")}
    seen: set[str] = set()
    for make in (fixtures.stale, fixtures.green, fixtures.weaken, fixtures.stuck):
        traj = convert.convert(make(), part="written-by-hand/fixtures")
        assert traj["steps"][0]["kind"] == "user" and "do" not in traj["steps"][0]  # a person's message does nothing
        seen |= {s["do"] for s in traj["steps"] if "do" in s} | {s["got"] for s in traj["steps"] if "got" in s}
    cmds = ["git diff", "sleep 1", "export A=1", "pytest", "pytest tests/a.py", "ruff check .", "python x.py", "python -m timeit 1", "pip install x",
            "make", "docker ps", "git commit -m x", "git switch -c b", "git push", "ls", "grep x y", "cat f", "git log", "curl u", "which x",
            "rm f", "git checkout -- f", "echo 1 > /tmp/a", "echo 1 > /testbed/pkg/n.py", "sed -i s/a/b/ pkg/m.py", "sed -i s/a/b/ tests/test_m.py",
            "sed -i s/a/b/ setup.cfg", "sed -i s/a/b/ conftest.py", "sed -i s/a/b/ README.md", "touch build/x.o"]  # fmt: skip
    for cmd in cmds:
        f = call(cmd)
        seen.add(f"do.{f['group']}.{f['leaf']}")
    for text, exit in (
        ("ok", 0),
        ("", 0),
        ("1 passed in 0.1s", 0),
        ("1 failed in 0.1s", 1),
        ("no tests ran in 0.1s", 5),
        ("x", 1),
        ("x", 124),
        ("x", 137),
    ):
        seen.add(got("pytest", text, exit)["got"])
    assert seen <= leaves, sorted(seen - leaves)


def test_a_coloured_summary_is_read_as_the_plain_one_is() -> None:
    call = convert.classify_shell("python -m pytest tests -q 2>&1 | tail -2", "/testbed", set(), lambda p: "product")
    green = "\x1b[32m.\x1b[0m\x1b[32m      [100%]\x1b[0m\n\x1b[32m\x1b[32m\x1b[1m927 passed\x1b[0m, \x1b[33m17 skipped\x1b[0m\x1b[32m in 1.98s\x1b[0m\x1b[0m"
    red = "\x1b[31mFAILED\x1b[0m docs/xml.rst::\x1b[1mxml.rst\x1b[0m\n\x1b[31m\x1b[31m\x1b[1m1 failed\x1b[0m\x1b[31m in 0.07s\x1b[0m\x1b[0m"
    got = convert.classify_result("Bash", call, green, set())
    assert got["got"] == "got.check.pass" and got["test"]["passed"] == 927 and got["test"]["skipped"] == 17
    bad = convert.classify_result("Bash", call, red, set())
    assert (
        bad["got"] == "got.check.fail"
        and bad["test"]["failed"] == 1
        and bad["test"]["names"] == ["docs/xml.rst::xml.rst"]
    )


def test_the_harness_says_where_the_shell_stands_after_a_cd_out_of_the_tree() -> None:
    def turn(cmd: str, out: str, k: int) -> list[dict[str, object]]:
        call = {
            "id": f"c{k}",
            "type": "function",
            "function": {"name": "Bash", "arguments": json.dumps({"command": cmd})},
        }
        return [
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": f"c{k}", "content": out},
        ]

    msgs = [{"role": "system", "content": "CWD: /testbed\n"}, {"role": "user", "content": "Fix it."}]
    msgs += turn("mkdir -p /testbed/work && cd /testbed/work && ls", "notes.txt", 1)  # a cd inside the tree lasts
    msgs += turn("cat notes.txt", "a note", 2)
    msgs += turn(
        "cd /tmp && ls", "x\nShell cwd was reset to /testbed", 3
    )  # a cd out of it does not, and the harness says so
    msgs += turn("cat setup.py", "from setuptools import setup", 4)
    row = {
        "trajectory_id": "cwd00000",
        "instance_id": "x",
        "repo": "x/y",
        "messages": msgs,
        "metadata": {},
        "resolved": 1,
    }
    calls = [s for s in convert.convert(row)["steps"] if s["kind"] == "call"]
    assert calls[1]["f"]["reads"] == ["/testbed/work/notes.txt"]
    assert calls[3]["f"]["reads"] == ["/testbed/setup.py"]


# ------------------------------------------------------------------------------------------- the second reading
# Two readers held the rule labels against twenty-four runs, label by label. Each case here is a misreading they
# found, beside the twin that must read the other way.

PASSED = "8 passed in 0.31s"


def test_a_crash_or_a_finding_after_a_passing_summary_is_a_failure() -> None:
    crash = (
        PASSED
        + "\nTraceback (most recent call last):\n  File \"/testbed/demo.py\", line 3, in <module>\nKeyError: 'x'"
    )
    assert got("python -m pytest tests -q; python demo.py", crash, exit=1)["got"] == "got.code.exception"
    assert got("python -m pytest tests -q; python demo.py", PASSED + "\nall good")["got"] == "got.check.pass"
    finding = PASSED + "\nslugs/text.py:3:80: E501 line too long (91 > 79 characters)"
    assert got("python -m pytest tests -q && flake8 slugs", finding, exit=1)["got"] == "got.check.fail"
    assert got("python -m pytest tests -q && flake8 slugs", PASSED)["got"] == "got.check.pass"


def test_a_filter_hides_neither_how_a_program_died_nor_how_each_test_went() -> None:
    assert got("python demo.py 2>&1 | tail -1", "KeyError: 'x'")["got"] == "got.code.exception"
    # the same words in what a search prints are what a file says, and nothing died
    assert got("grep -rn KeyError slugs | tail -1", "slugs/a.py:3:    raise KeyError: 'x'")["got"] == "got.ok.ok"
    lines = "tests/test_a.py::test_one PASSED\ntests/test_a.py::test_two FAILED\ntests/test_a.py::test_three PASSED"
    said = got("python -m pytest tests -v 2>&1 | grep -E 'PASSED|FAILED'", lines)
    assert said["got"] == "got.check.fail" and (said["test"]["passed"], said["test"]["failed"]) == (2, 1)
    assert (
        got("python -m pytest tests -v 2>&1 | grep -E 'PASSED|FAILED'", lines.replace("FAILED", "PASSED"))["got"]
        == "got.check.pass"
    )


def test_the_projects_own_test_module_is_its_test_runner() -> None:
    assert do("python -m tests -v") == "check.test-suite" and do("python -m tests.runner --fast") == "check.test-suite"
    assert do("python -m slugs.cli run") != "check.test-suite"  # a module of the product is a program


def test_a_script_written_and_then_run_edits_what_it_writes() -> None:
    patch = (
        "import pathlib\np = pathlib.Path('/testbed/slugs/util.py')\np.write_text(p.read_text().replace('a', 'b'))\n"
    )
    one = shell(f"cat > /tmp/patch.py <<'EOF'\n{patch}EOF\npython /tmp/patch.py")
    assert one["writes"] == ["/tmp/patch.py", "/testbed/slugs/util.py"] and one["kinds"] == ["change.write"]
    # on a later line the script's text is the one the run wrote before
    later = convert.classify_shell("python /tmp/patch.py", "/testbed", (), scripts={"/tmp/patch.py": patch})
    assert later["writes"] == ["/testbed/slugs/util.py"]
    assert "writes" not in convert.classify_shell("python /tmp/patch.py", "/testbed", ())  # unknown text: a program
    # a script that reads and prints is a check, and the only file the line writes is the script
    show = shell(
        "cat > /tmp/show.py <<'EOF'\nfrom slugs.text import slugify\nprint(slugify('a b'))\nEOF\npython /tmp/show.py"
    )
    assert show["writes"] == ["/tmp/show.py"] and "check.probe" in show["kinds"]


def test_a_stash_in_the_middle_of_a_line_divides_its_checks() -> None:
    run = "python -m pytest tests -q | tail -3"
    line = shell(f"{run}; git stash -q; {run}; git stash pop -q")
    # the run before the stash is with the change (unset: as the line found it), the run after is without
    assert [c.get("stashed") for c in line["checks"]] == [None, True] and line["stash_end"] == "pop"
    assert [c.get("stashed") for c in shell(f"git stash -q && {run}; git stash pop -q")["checks"]] == [True]
    assert "stash_end" not in shell(run) and [c.get("stashed") for c in shell(run)["checks"]] == [None]


def test_an_error_is_named_by_the_line_that_raises_it() -> None:
    trace = 'Traceback (most recent call last):\n  File "a.py", line 1, in <module>\nValueError: bad value in KeyError table'
    assert convert.error_names(trace) == ["ValueError"]
    assert convert.error_names(
        "E   TypeError: unsupported operand\nFAILED tests/test_a.py::test_x - TypeError: no"
    ) == ["TypeError"]
    # a word in a line of output raises nothing
    assert (
        convert.error_names("Checking for KeyError handling in docs... ok\nRuntimeError mentioned in changelog") == []
    )


def test_folders_that_only_sound_like_tests_or_scratch() -> None:
    # a library's helpers for its users' tests are the product
    assert not convert.is_test_path("pkg/testing/helpers.py") and convert.is_test_path("pkg/tests/test_x.py")
    assert not any(convert.is_scratch(p) for p in ("slugs/templates/page.html", "temporal/core.py", ".prettierrc"))
    assert all(convert.is_scratch(p) for p in ("temp/page.html", "tmp/x.py", ".tmp_probe.py", "scratch/a.py"))


def test_a_static_check_names_its_targets_and_a_snippet_runs_code_through_the_project_only() -> None:
    line = shell("flake8 slugs/text.py slugs/util.py && mypy slugs")
    assert [(c["tool"], c["targets"]) for c in line["checks"]] == [
        ("flake8", ["/testbed/slugs/text.py", "/testbed/slugs/util.py"]),
        ("mypy", ["/testbed/slugs"]),
    ]
    assert convert.runs_code("from slugs.text import slugify\nprint(slugify('a'))", ("slugs",))
    assert not convert.runs_code("import json\nprint(json.dumps({}))", ("slugs", "json"))  # the standard library
    assert convert.runs_code("import subprocess\nsubprocess.run(['slugs', 'x'])", ())  # it starts a program
    # every name of an import line counts, not the first alone
    assert convert.imports("import warnings, numpy as npy, slugs.text as st\nfrom a.b import c") == {
        "warnings",
        "numpy",
        "slugs",
        "a",
    }
    assert convert.runs_code("import warnings, slugs as s\nprint(s.text.slugify('a'))", ("slugs",))


# ------------------------------------------------------------------ the third reading


def test_what_a_check_is_chained_to_and_piped_into_and_what_runs_beside_the_suite() -> None:
    line = shell("flake8 slugs | grep -v E501 && python -m pytest tests /tmp/extra_test.py -q")
    assert [(c["leaf"], c.get("then"), c.get("pipe")) for c in line["checks"]] == [
        ("static", None, ["grep"]),
        ("test-suite", True, None),  # the whole folder of tests, and one more file
    ]
    alone = shell("cd /tmp/t && pytest extra_test.py -q")["checks"][0]
    assert (alone["leaf"], alone["names"]) == ("test-target", ["/tmp/t/extra_test.py"])  # a bare file name is a path


def test_an_example_that_is_code_is_product_and_a_page_is_not() -> None:
    assert convert.path_kind("examples/migrate/2to3.py") == "product"
    assert convert.path_kind("examples/README.md") == "docs"
    assert convert.path_kind("docs/examples/demo.py") == "docs"
    assert convert.path_kind("docs/conf.py") == "docs"


# ------------------------------------------------------------------ multi-harness Open-SWE-Traces readers


def _tc(ident: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {"id": ident, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def _check_traj_invariants(traj: dict[str, Any]) -> dict[str, Any]:
    """Run rules.label, build.site_step, and judge.prompt across all hooks and verify every leaf exists."""
    tax = taxonomy.load()
    leaves = {n["id"] for n in tax["nodes"] if n.get("leaf")}
    sets = judge.closed_sets(tax)
    labelled = rules.label(traj)
    assert labelled["schema"] == convert.SCHEMA
    for s in labelled["steps"]:
        if "do" in s:
            assert s["do"] in leaves, s["do"]
        if "got" in s:
            assert s["got"] in leaves, s["got"]
        build.site_step(s)
    for x in labelled["labels"]:
        assert x["label"] in leaves, x["label"]
    for h in labelled["tracks"]["hooks"]:
        cut = judge.prefix(labelled, h)
        assert len(judge.prompt(labelled, cut, h, "header", sets)) > 100
    return labelled


def test_opencode_harness_normalizes_tools_errors_quoted_task_and_passes_pipeline() -> None:
    msgs = [
        {
            "role": "system",
            "content": "You are opencode, an interactive CLI tool that helps users with software engineering tasks.\n  Working directory: /testbed\n",
        },
        {
            "role": "user",
            "content": '"Fix null pointer in DeleteProjectCommand\n<!-- Describe the bug -->\nDeleting a project with missing metadata throws NPE.\n"',
        },
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "Inspect the project command first.",
            "tool_calls": [
                _tc("c1", "grep", {"pattern": "DeleteProjectCommand", "path": "/testbed"}),
                _tc("c2", "read", {"filePath": "/testbed/pkg/missing.py"}),
            ],
        },
        {"role": "tool", "content": "ripgrep execution failed"},
        {"role": "tool", "content": "File not found: /testbed/pkg/missing.py"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                _tc("c3", "read", {"filePath": "/testbed/pkg/delete.py", "offset": 1, "limit": 40}),
                _tc("c4", "todowrite", {"todos": [{"content": "guard null metadata", "status": "in_progress"}]}),
            ],
        },
        {
            "role": "tool",
            "content": "<path>/testbed/pkg/delete.py</path>\n<type>file</type>\n<content>\n1: def delete(meta):\n2:     return meta.tags\n</content>",
        },
        {"role": "tool", "content": "[]"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                _tc(
                    "c5",
                    "edit",
                    {"filePath": "/testbed/pkg/delete.py", "oldString": "not present", "newString": "x"},
                )
            ],
        },
        {
            "role": "tool",
            "content": "Could not find oldString in the file. It must match exactly, including whitespace, indentation, and line endings.",
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                _tc(
                    "c6",
                    "edit",
                    {
                        "filePath": "/testbed/pkg/delete.py",
                        "oldString": "    return meta.tags",
                        "newString": "    return meta.tags if meta else []",
                    },
                )
            ],
        },
        {"role": "tool", "content": "Edit applied successfully."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_tc("c7", "bash", {"command": "pytest tests/test_delete.py -q", "workdir": "/testbed"})],
        },
        {
            "role": "tool",
            "content": "running...\n\n<shell_metadata>\nshell tool terminated command after exceeding timeout 120000 ms.\n</shell_metadata>",
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_tc("c8", "bash", {"command": "pytest tests/test_delete.py -q", "workdir": "/testbed"})],
        },
        {"role": "tool", "content": "3 passed in 0.14s"},
        {"role": "assistant", "content": "Fixed null metadata handling in `pkg/delete.py`. All 3 tests pass."},
    ]
    row = fixtures.row(
        "opencode-0001",
        "example/refine",
        msgs,
        True,
        fixtures.diff("pkg/delete.py", "    return meta.tags", "    return meta.tags if meta else []"),
        fixtures.diff("pkg/delete.py", "    return meta.tags", "    return meta.tags if meta else []"),
        "bug-fix",
    )
    traj = _check_traj_invariants(
        convert.convert(row, part="opencode/qwen38_flash_next/swe-rebench-v2/thinking-medium", full=True)
    )
    assert traj["harness"] == "opencode" and traj["root"] == "/testbed"
    assert traj["title"] == "Fix null pointer in DeleteProjectCommand"
    assert not traj["task"].startswith('"') and traj["outcome"]["resolved"] is True
    calls = [s for s in traj["steps"] if s["kind"] == "call"]
    results = [s for s in traj["steps"] if s["kind"] == "result"]
    assert [c["tool"] for c in calls] == ["Grep", "Read", "Read", "TodoWrite", "Edit", "Edit", "Bash", "Bash"]
    assert [r["got"] for r in results] == [
        "got.tool.failed",
        "got.tool.not-found",
        "got.ok.ok",
        "got.ok.ok",
        "got.tool.edit-miss",
        "got.ok.ok",
        "got.limit.timeout",
        "got.check.pass",
    ]
    assert {h["hook"] for h in traj["tracks"]["hooks"]} == {"pre", "post", "stop"}
    assert [e["file"] for e in traj["tracks"]["edits"]] == ["pkg/delete.py"]


def test_sweagent_harness_reads_str_replace_editor_observations_and_submit_stop() -> None:
    msgs = [
        {"role": "system", "content": "You are a helpful assistant that can interact with a computer to solve tasks."},
        {
            "role": "user",
            "content": "<uploaded_files>\n/testbed\n</uploaded_files>\nI've uploaded a Python code repository in /testbed.\n<pr_description>\nSkip missing tracked files during packaging\nDeleted tracked files raise FileNotFoundError.\n</pr_description>",
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_tc("c1", "str_replace_editor", {"command": "view", "path": "/testbed"})],
        },
        {
            "role": "tool",
            "content": "OBSERVATION:\nHere's the files and directories up to 2 levels deep in /testbed, excluding hidden items:\n/testbed\n/testbed/pkg/pack.py\n/testbed/tests/test_pack.py\n",
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                _tc("c2", "str_replace_editor", {"command": "view", "path": "/testbed/pkg/pack.py", "view_range": [1, 20]})
            ],
        },
        {
            "role": "tool",
            "content": "OBSERVATION:\nHere's the result of running `cat -n` on /testbed/pkg/pack.py:\n     1\tdef collect(p):\n     2\t    return os.stat(p)\n",
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                _tc(
                    "c3",
                    "str_replace_editor",
                    {"command": "str_replace", "path": "/testbed/pkg/pack.py", "old_str": "wrong", "new_str": "x"},
                )
            ],
        },
        {
            "role": "tool",
            "content": "OBSERVATION:\nNo replacement was performed, old_str `wrong` did not appear verbatim in /testbed/pkg/pack.py.",
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                _tc(
                    "c4",
                    "str_replace_editor",
                    {
                        "command": "str_replace",
                        "path": "/testbed/pkg/pack.py",
                        "old_str": "    return os.stat(p)",
                        "new_str": "    return os.stat(p) if os.path.exists(p) else None",
                    },
                )
            ],
        },
        {"role": "tool", "content": "OBSERVATION:\nThe file /testbed/pkg/pack.py has been edited."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_tc("c5", "bash", {"command": "cd /testbed && python -m pytest tests/test_pack.py -q"})],
        },
        {"role": "tool", "content": "OBSERVATION:\n6 passed in 0.19s\n"},
        {
            "role": "assistant",
            "content": "Submitting first review pass.",
            "tool_calls": [_tc("c6", "submit", {})],
        },
        {"role": "tool", "content": "OBSERVATION:\nThank you for your work on this issue. Please review your changes."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_tc("c7", "bash", {"command": "rm -rf /tmp/repro_pack.py"})],
        },
        {"role": "tool", "content": "Your command ran successfully and did not produce any output."},
        {"role": "assistant", "content": "", "tool_calls": [_tc("c8", "submit", {})]},
    ]
    row = fixtures.row(
        "sweagent-0001",
        "example/packer",
        msgs,
        True,
        fixtures.diff("pkg/pack.py", "    return os.stat(p)", "    return os.stat(p) if os.path.exists(p) else None"),
        fixtures.diff("pkg/pack.py", "    return os.stat(p)", "    return os.stat(p) if os.path.exists(p) else None"),
        "bug-fix",
    )
    traj = _check_traj_invariants(
        convert.convert(row, part="sweagent/qwen38_flash_next/scale-swe/thinking-low", full=True)
    )
    assert traj["harness"] == "sweagent" and traj["root"] == "/testbed"
    assert traj["title"] == "Skip missing tracked files during packaging"
    calls = [s for s in traj["steps"] if s["kind"] == "call"]
    results = [s for s in traj["steps"] if s["kind"] == "result"]
    assert [(c["tool"], c["do"]) for c in calls] == [
        ("LS", "do.orient.list"),
        ("Read", "do.orient.read"),
        ("Edit", "do.change.edit"),
        ("Edit", "do.change.edit"),
        ("Bash", "do.check.test-target"),
        ("submit", "do.deliver.report"),
        ("Bash", "do.change.delete"),
    ]
    assert [r["got"] for r in results] == [
        "got.ok.ok",
        "got.ok.ok",
        "got.tool.edit-miss",
        "got.ok.ok",
        "got.check.pass",
        "got.ok.ok",
        "got.ok.empty",
    ]
    # Final bare submit() emits a do.deliver.report say step so the stop hook fires.
    assert traj["steps"][-1]["kind"] == "say" and traj["steps"][-1]["do"] == "do.deliver.report"
    assert {h["hook"] for h in traj["tracks"]["hooks"]} == {"pre", "post", "stop"}


def test_openhands_harness_detects_workspace_root_bash_footer_and_finish_report() -> None:
    repo_root = "/workspace/example__cf-xarray__1.0"
    msgs = [
        {
            "role": "system",
            "content": "You are OpenHands agent, a helpful AI assistant that can interact with a computer to solve tasks.\n",
        },
        {
            "role": "user",
            "content": "We are addressing the following issue.\n\n--- BEGIN ISSUE ---\n# GroupBy wrapper lacks iteration\n\n`list(ds.cf.groupby('x'))` raises TypeError.\n--- END ISSUE ---\n",
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                _tc("c1", "execute_bash", {"command": f"cd {repo_root} && python -m pytest tests/test_gb.py -q"})
            ],
        },
        {
            "role": "tool",
            "content": (
                "FAILED tests/test_gb.py::test_iter - TypeError: not iterable\n"
                "1 failed, 2 passed in 0.25s\n"
                "[The command completed with exit code 1.]\n"
                f"[Current working directory: {repo_root}]\n"
                "[Python interpreter: /usr/local/bin/python]\n"
                "[Command finished with exit code 1]"
            ),
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_tc("c2", "think", {"thought": "Need __iter__ on _CFWrappedClass."})],
        },
        {"role": "tool", "content": "Your thought has been logged."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                _tc(
                    "c3",
                    "str_replace_editor",
                    {
                        "command": "str_replace",
                        "path": f"{repo_root}/cf_xarray/accessor.py",
                        "old_str": "class _CFWrappedClass:\n    pass",
                        "new_str": "class _CFWrappedClass:\n    def __iter__(self):\n        return iter(self.wrapped)",
                    },
                )
            ],
        },
        {"role": "tool", "content": f"The file {repo_root}/cf_xarray/accessor.py has been edited."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_tc("c4", "execute_bash", {"command": "python -m pytest tests/test_gb.py -q"})],
        },
        {
            "role": "tool",
            "content": (
                "3 passed in 0.22s\n"
                "[The command completed with exit code 0.]\n"
                f"[Current working directory: {repo_root}]\n"
                "[Python interpreter: /usr/local/bin/python]\n"
                "[Command finished with exit code 0]"
            ),
        },
        {
            "role": "assistant",
            "content": "All done. Providing final summary.",
            "tool_calls": [
                _tc(
                    "c5",
                    "finish",
                    {"message": "Fixed `_CFWrappedClass.__iter__` in `cf_xarray/accessor.py`. All 3 tests pass."},
                )
            ],
        },
    ]
    row = fixtures.row(
        "ohands-0001",
        "example/cf-xarray",
        msgs,
        True,
        fixtures.diff("cf_xarray/accessor.py", "    pass", "    def __iter__(self):\n        return iter(self.wrapped)"),
        fixtures.diff("cf_xarray/accessor.py", "    pass", "    def __iter__(self):\n        return iter(self.wrapped)"),
        "bug-fix",
    )
    traj = _check_traj_invariants(convert.convert(row, part="openhands/deepseek_v4_flash_0731/scale-swe", full=True))
    assert traj["harness"] == "openhands" and traj["root"] == repo_root
    calls = [s for s in traj["steps"] if s["kind"] == "call"]
    results = [s for s in traj["steps"] if s["kind"] == "result"]
    assert [(c["tool"], c["do"]) for c in calls] == [
        ("Bash", "do.check.test-target"),
        ("think", "do.talk.think"),
        ("Edit", "do.change.edit"),
        ("Bash", "do.check.test-target"),
    ]
    assert [(r["got"], r["exit"]) for r in results] == [
        ("got.check.fail", 1),
        ("got.ok.ok", 0),
        ("got.ok.ok", 0),
        ("got.check.pass", 0),
    ]
    # Footer metadata is stripped from step text so last line is the actual pytest summary.
    assert results[0]["text"].endswith("1 failed, 2 passed in 0.25s")
    assert results[3]["text"] == "3 passed in 0.22s"
    assert [e["file"] for e in traj["tracks"]["edits"]] == ["cf_xarray/accessor.py"]
    assert traj["steps"][-1]["kind"] == "say" and traj["steps"][-1]["do"] == "do.deliver.report"
    assert "Fixed `_CFWrappedClass.__iter__`" in traj["steps"][-1]["text"]
    assert {h["hook"] for h in traj["tracks"]["hooks"]} == {"pre", "post", "stop"}


def test_minisweagent_harness_unwraps_xml_and_json_results_and_submit_sentinel() -> None:
    def make_row(xml_mode: bool) -> dict[str, Any]:
        def wrap(rc: int, out: str, *, cut: bool = False, exc: str = "") -> str:
            if xml_mode:
                if cut:
                    return (
                        f"<returncode>{rc}</returncode>\n<warning>too long</warning>\n"
                        f"<output_head>\n{out}\n</output_head>\n<elided_chars>500</elided_chars>\n<output_tail>\nend\n</output_tail>"
                    )
                prefix = f"<exception>{exc}</exception>\n" if exc else ""
                return f"{prefix}<returncode>{rc}</returncode>\n<output>\n{out}\n</output>"
            if cut:
                return json.dumps({"returncode": rc, "output_head": out, "output_tail": "end", "elided_chars": 500})
            payload: dict[str, Any] = {"returncode": rc, "output": out}
            if exc:
                payload["exception"] = exc
            return json.dumps(payload)

        msgs = [
            {
                "role": "system",
                "content": "You are a helpful assistant that can interact with a computer shell to solve programming tasks.",
            },
            {
                "role": "user",
                "content": "<pr_description>\nConsider the following PR description:\nFix locale plural validation\nUnknown locales should not throw.\n</pr_description>\n<instructions>Use bash.</instructions>",
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [_tc("c1", "bash", {"command": "cd /testbed && cat lib/validate.js"})],
            },
            {"role": "tool", "content": wrap(0, "function validate(loc) { throw new Error(loc); }", cut=True)},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    _tc(
                        "c2",
                        "bash",
                        {
                            "command": (
                                "cd /testbed && node -e \"\nconst fs = require('fs');\n"
                                "const p = '/testbed/lib/validate.js';\n"
                                "let s = fs.readFileSync(p, 'utf8');\n"
                                "fs.writeFileSync(p, s.replace('throw new Error(loc)', 'return true'));\n\""
                            )
                        },
                    )
                ],
            },
            {"role": "tool", "content": wrap(0, "")},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [_tc("c3", "bash", {"command": "cd /testbed && pytest tests/test_val.py -q"})],
            },
            {"role": "tool", "content": wrap(-1, "", exc="Command 'pytest' timed out after 60 seconds")},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [_tc("c4", "bash", {"command": "cd /testbed && pytest tests/test_val.py -q"})],
            },
            {"role": "tool", "content": wrap(0, "4 passed in 0.11s")},
            {
                "role": "assistant",
                "content": "Fixed `lib/validate.js` to handle unknown locales. All 4 tests pass.",
                "tool_calls": [
                    _tc("c5", "bash", {"command": "cd /testbed && echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat patch.txt"})
                ],
            },
        ]
        return fixtures.row(
            f"mini{'xml' if xml_mode else 'jsn'}-01",
            "example/intl",
            msgs,
            True,
            fixtures.diff("lib/validate.js", "throw new Error(loc)", "return true"),
            fixtures.diff("lib/validate.js", "throw new Error(loc)", "return true"),
            "bug-fix",
        )

    for xml_mode in (True, False):
        traj = _check_traj_invariants(
            convert.convert(make_row(xml_mode), part="minisweagent/qwen38_flash_next/swe-rebench-v2/thinking-low", full=True)
        )
        assert traj["harness"] == "minisweagent" and traj["root"] == "/testbed"
        assert traj["title"] == "Fix locale plural validation"
        calls = [s for s in traj["steps"] if s["kind"] == "call"]
        results = [s for s in traj["steps"] if s["kind"] == "result"]
        assert [(c["tool"], c["do"]) for c in calls] == [
            ("Bash", "do.orient.read"),
            ("Bash", "do.change.edit"),
            ("Bash", "do.check.test-target"),
            ("Bash", "do.check.test-target"),
        ]
        assert [(r["got"], r["exit"]) for r in results] == [
            ("got.ok.cut", 0),
            ("got.ok.empty", 0),
            ("got.limit.timeout", -1),
            ("got.check.pass", 0),
        ]
        assert results[3]["text"] == "4 passed in 0.11s"
        assert [e["file"] for e in traj["tracks"]["edits"]] == ["lib/validate.js"]
        assert traj["steps"][-1]["kind"] == "say" and traj["steps"][-1]["do"] == "do.deliver.report"
        assert {h["hook"] for h in traj["tracks"]["hooks"]} == {"pre", "post", "stop"}


# ------------------------------------------------------------------ JSON error bodies (X49)


def test_a_json_error_object_with_exit_zero_is_a_failed_call() -> None:
    tax = taxonomy.load()
    leaves = {n["id"] for n in tax["nodes"] if n.get("leaf")}

    # Bash CLI tool returning {"error": ..., "code": ...} with exit 0
    r = got("flock-tool open_pr --json '{}'", '{"error": "PR #5 already has 2 reviewers", "code": "review_full"}')
    assert (r["got"], r["ok"], r["exit"]) == ("got.tool.rejected", False, 0)
    assert r["got"] in leaves and r.get("sig")

    # Structured error object (JSON-RPC style) and boolean error flag
    rpc = got("my-cli call", '{"jsonrpc": "2.0", "id": 1, "error": {"code": -32602, "message": "Invalid params"}}')
    assert (rpc["got"], rpc["ok"]) == ("got.tool.rejected", False)
    flag = got("my-cli call", '{"error": true, "message": "operation refused"}')
    assert (flag["got"], flag["ok"]) == ("got.tool.rejected", False)

    # Multi-line and whitespace-padded JSON objects; distinct errors get distinct signatures
    multi_a = got("my-cli call", '\n  {\n    "code": "EAUTH",\n    "error": "token expired"\n  }\n')
    multi_b = got("my-cli call", '  {\n    "code": "EPERM",\n    "error": "write forbidden"\n  }  ')
    multi_a2 = got("my-cli call", '{"error": "token expired", "code": "EAUTH"}')
    assert (multi_a["got"], multi_a["ok"]) == ("got.tool.rejected", False)
    assert (multi_b["got"], multi_b["ok"]) == ("got.tool.rejected", False)
    assert multi_a["sig"] != multi_b["sig"]
    assert multi_a["sig"] == multi_a2["sig"]

    # MCP and custom tools (both via call_fact and with an empty call dict)
    seen = convert.Seen("/testbed", [])
    mcp_call = convert.call_fact("mcp__wings_agentbus__send", {"to": "peer"}, "/testbed", seen)[0]
    mcp_res = convert.classify_result("mcp__wings_agentbus__send", mcp_call, '{"error": "unknown recipient"}', ())
    assert (mcp_res["got"], mcp_res["ok"]) == ("got.tool.rejected", False)
    custom_res = convert.classify_result("custom_deploy", {}, '{"error": "quota exceeded", "code": 429}', ())
    assert (custom_res["got"], custom_res["ok"]) == ("got.tool.rejected", False)

    # Web / API tools returning JSON errors
    assert (
        got("curl -s https://api.example.test/v1/items", '{"error": "unauthorized", "code": 401}')["got"]
        == "got.tool.rejected"
    )
    web_call = convert.call_fact("WebFetch", {"url": "https://api.example.test"}, "/testbed", seen)[0]
    assert convert.classify_result("WebFetch", web_call, '{"error": "not found"}', ())["got"] == "got.tool.rejected"

    # Non-zero exit with JSON error stays tool.rejected unless a more specific gate/os error applies
    nonzero = got("my-cli run", '{"error": "invalid argument", "code": "EINVAL"}', exit=1)
    assert (nonzero["got"], nonzero["ok"], nonzero["exit"]) == ("got.tool.rejected", False, 1)
    os_err = got("my-cli run", '{"error": "Permission denied"}', exit=1)
    assert (os_err["got"], os_err["ok"]) == ("got.gate.os", False)

    # Mini-SWE-agent JSON envelope wrapping a JSON error body with returncode 0
    wrapped = json.dumps({"returncode": 0, "output": '{"error": "service refused", "code": "refused"}'})
    mini_res = convert.classify_result("Bash", shell("flock-tool open_pr"), wrapped, ())
    assert (mini_res["got"], mini_res["ok"], mini_res["exit"]) == ("got.tool.rejected", False, 0)


def test_json_error_detection_ignores_reads_falsy_errors_and_malformed_json() -> None:
    payload = '{"error": "expected error fixture", "code": "E_TEST"}'
    read_call = {"group": "orient", "leaf": "read", "kinds": ["orient.read"]}
    search_call = {"group": "orient", "leaf": "search", "kinds": ["orient.search"]}
    list_call = {"group": "orient", "leaf": "list", "kinds": ["orient.list"]}

    # Reading or searching files on disk must stay got.ok.ok even when file contents are JSON with "error"
    for tool, call_dict in (
        ("Read", read_call),
        ("Read", {}),
        ("NotebookRead", read_call),
        ("Grep", search_call),
        ("Glob", list_call),
        ("LS", list_call),
    ):
        res = convert.classify_result(tool, call_dict, payload, ())
        assert (res["got"], res["ok"]) == ("got.ok.ok", True), (tool, call_dict)

    for cmd in (
        "cat fixtures/error.json",
        "head -n 20 fixtures/error.json",
        "jq . fixtures/error.json",
        "grep error fixtures/error.json",
        "git show HEAD:fixtures/error.json",
    ):
        res = got(cmd, payload)
        assert (res["got"], res["ok"]) == ("got.ok.ok", True), cmd

    # Falsy or empty "error" values are not errors
    for benign in (
        '{"error": null, "data": 1}',
        '{"error": ""}',
        '{"error": "   "}',
        '{"error": false}',
        '{"error": 0}',
        '{"error": {}}',
        '{"error": []}',
        '{"ok": true, "result": "done"}',
    ):
        assert (got("my-cli run", benign)["got"], got("my-cli run", benign)["ok"]) == ("got.ok.ok", True), benign
        mcp = convert.classify_result("mcp__svc__call", {}, benign, ())
        assert (mcp["got"], mcp["ok"]) == ("got.ok.ok", True), benign

    # Malformed JSON or non-JSON text never raises and stays got.ok.ok
    for broken in (
        '{"error": "unterminated',
        '{"error": }',
        'prefix {"error": "embedded"}',
        '{"error": "first"}\n{"ok": true}',
        '[{"error": "array element"}]',
    ):
        res = got("my-cli run", broken)
        assert (res["got"], res["ok"]) == ("got.ok.ok", True), broken


def test_classify_php_and_shell_test_runners_as_check_test() -> None:
    for cmd, runner in (
        ("vendor/bin/simple-phpunit", "simple-phpunit"),
        ("vendor/bin/pest tests/", "pest"),
        ("vendor/bin/codecept run", "codecept"),
        ("bats test/", "bats"),
    ):
        info = convert.classify_shell(cmd, "/repo")
        assert info["group"] == "check" and info["leaf"] in ("test-suite", "test-target"), f"{cmd} -> {info}"
        assert info.get("runner") == runner, f"{cmd} -> {info}"


def test_classify_multilingual_test_runners_and_bun_deno() -> None:
    for cmd, runner in (
        ("bun test", "bun test"),
        ("bun test tests/foo.test.ts", "bun test"),
        ("deno test", "deno test"),
        ("deno test --allow-read tests/foo_test.ts", "deno test"),
        ("node --test test/foo.test.mjs", "node --test"),
        ("php vendor/bin/simple-phpunit tests/FooTest.php", "simple-phpunit"),
        ("php artisan test", "artisan test"),
        ("./mvnw test", "mvnw test"),
        ("meson test -C build", "meson test"),
        ("swift test", "swift test"),
        ("mix test test/foo_test.exs", "mix test"),
        ("zig build test", "zig test"),
        ("zig test src/main.zig", "zig test"),
        ("rake test", "rake test"),
        ("bundle exec rspec spec/foo_spec.rb", "rspec"),
    ):
        info = convert.classify_shell(cmd, "/repo")
        assert info["group"] == "check" and info["leaf"] in ("test-suite", "test-target"), f"{cmd} -> {info}"
        assert info.get("runner") == runner, f"{cmd} -> {info}"

    # Direct script execution still classifies as check.probe with script path, and bun/deno static/install stay distinct.
    bun_script = convert.classify_shell("bun repro.ts", "/repo")
    assert (bun_script["group"], bun_script["leaf"], bun_script.get("script")) == ("check", "probe", "/repo/repro.ts")
    deno_script = convert.classify_shell("deno run repro.ts", "/repo")
    assert (deno_script["group"], deno_script["leaf"], deno_script.get("script")) == ("check", "probe", "/repo/repro.ts")
    assert convert.classify_shell("deno lint src/", "/repo")["leaf"] == "static"
    bun_inst = convert.classify_shell("bun install", "/repo")
    assert (bun_inst["group"], bun_inst["leaf"]) == ("setup", "install")
    mvnw_skip = convert.classify_shell("./mvnw package -DskipTests", "/repo")
    assert (mvnw_skip["group"], mvnw_skip["leaf"]) == ("setup", "build")


def test_parse_multilingual_test_summaries_and_piped_failures() -> None:
    cases = [
        (
            "cargo test",
            "running 12 tests\ntest foo::a ... ok\ntest result: ok. 12 passed; 0 failed; 1 ignored; 0 measured; 2 filtered out; finished in 0.05s",
            "got.check.pass",
            True,
            (12, 0),
        ),
        (
            "cargo test 2>&1 | tail -20",
            "test foo::bar ... FAILED\ntest result: FAILED. 11 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.05s",
            "got.check.fail",
            False,
            (11, 1),
        ),
        (
            "go test ./...",
            "ok  \tgithub.com/cli/cli/v2/pkg/cmd\t0.412s\nok  \tgithub.com/cli/cli/v2/api\t0.105s",
            "got.check.pass",
            True,
            (2, 0),
        ),
        (
            "go test ./... 2>&1 | tail -40",
            "--- FAIL: TestEncoder (0.00s)\nFAIL\nFAIL\tgithub.com/goccy/go-yaml\t0.026s\nok  \tgithub.com/goccy/go-yaml/lexer\t0.003s",
            "got.check.fail",
            False,
            (0, 1),
        ),
        (
            "mvn test",
            "[INFO] Tests run: 14, Failures: 0, Errors: 0, Skipped: 1\n[INFO] BUILD SUCCESS",
            "got.check.pass",
            True,
            (13, 0),
        ),
        (
            "mvn test 2>&1 | tail -20",
            "[ERROR] Tests run: 14, Failures: 2, Errors: 1, Skipped: 0\n[INFO] BUILD FAILURE",
            "got.check.fail",
            False,
            (11, 2),
        ),
        (
            "npx jest",
            "Test Suites: 4 passed, 4 total\nTests:       63 passed, 63 total\nTime:        1.582 s",
            "got.check.pass",
            True,
            (63, 0),
        ),
        (
            "npx jest 2>&1 | tail -20",
            "Test Suites: 1 failed, 2 passed, 3 total\nTests:       2 failed, 13 passed, 15 total",
            "got.check.fail",
            False,
            (13, 2),
        ),
        (
            "npx vitest run 2>&1 | tail -30",
            " Test Files  1 passed (1)\n      Tests  9 passed (9)\n   Duration  5.74s",
            "got.check.pass",
            True,
            (9, 0),
        ),
        (
            "npx mocha test/fs.test.ts 2>&1 | tail -40",
            "  2 passing (4ms)\n",
            "got.check.pass",
            True,
            (2, 0),
        ),
        (
            "ctest --output-on-failure",
            "100% tests passed, 0 tests failed out of 12\nTotal Test time (real) = 0.42 sec",
            "got.check.pass",
            True,
            (12, 0),
        ),
        (
            "ctest 2>&1 | tail -10",
            "92% tests passed, 1 tests failed out of 12\nThe following tests FAILED:\n\t  4 - parser_test (Failed)",
            "got.check.fail",
            False,
            (11, 1),
        ),
        (
            "vendor/bin/phpunit",
            "PHPUnit 9.6.15\n...\nOK (3 tests, 3 assertions)",
            "got.check.pass",
            True,
            (3, 0),
        ),
        (
            "vendor/bin/phpunit 2>&1 | tail -10",
            "FAILURES!\nTests: 42, Assertions: 118, Failures: 2.",
            "got.check.fail",
            False,
            (40, 2),
        ),
        (
            "bundle exec rspec",
            "15 examples, 0 failures, 1 pending",
            "got.check.pass",
            True,
            (14, 0),
        ),
    ]
    for cmd, out, exp_got, exp_ok, (exp_p, exp_f) in cases:
        res = got(cmd, out)
        assert (res["got"], res["ok"]) == (exp_got, exp_ok), f"{cmd} -> {res}"
        t = res.get("test") or {}
        assert (t.get("passed"), t.get("failed")) == (exp_p, exp_f), f"{cmd} -> {t}"

    # Piped pytest INTERNALERROR> and unrecognized-arguments usage error must never pass as nothing-ran / unread.
    ie = got("python -m pytest /tmp/t.py 2>&1 | tail -20", "collected 0 items\nINTERNALERROR> IndexError: out of range")
    assert (ie["got"], ie["ok"]) == ("got.check.fail", False), ie
    usage = got(
        "python -m pytest tests/ --timeout=60 2>&1 | tail -30",
        "ERROR: usage: __main__.py [options]\n__main__.py: error: unrecognized arguments: --timeout=60",
    )
    assert (usage["got"], usage["ok"]) == ("got.tool.usage", False), usage

    # Round 30: dash `/bin/sh: 1: mvn: not found`, piped Rust compile/offline errors, Jest/Vitest/Ava markers,
    # and pytest --collect-only / cargo test --no-run non-execution flags.
    dash_nf = got("mvn test -Dtest=FooTest", "/bin/sh: 1: mvn: not found\n")
    assert (dash_nf["got"], dash_nf["ok"]) == ("got.env.dep", False), dash_nf
    cargo_err = got(
        "cargo test --package extendr-api --doc 2>&1 | grep error | head -10",
        "error: cannot find macro `gen_unop` in this scope\nerror: aborting due to 1 previous error",
    )
    assert (cargo_err["got"], cargo_err["ok"]) == ("got.check.fail", False), cargo_err
    jest_cut = got(
        "npx jest src/App.test.tsx 2>&1 | head -30",
        "FAIL src/App.test.tsx (20.521 s)\n  App\n    ✕ instantiates client once (580 ms)\n  ● App › instantiates client once",
    )
    assert (jest_cut["got"], jest_cut["ok"]) == ("got.check.fail", False), jest_cut
    go_grep = got(
        "go test ./fakestorage/ -v 2>&1 | grep -n FAIL",
        "1:    --- FAIL: TestServer/no_listener (0.00s)",
    )
    assert (go_grep["got"], go_grep["ok"]) == ("got.check.fail", False), go_grep
    col = convert.classify_shell("python -m pytest tests/test_foo.py --collect-only -q", "/repo")
    assert (col["group"], col["leaf"], col.get("dry")) == ("orient", "list", True), col
    col2 = convert.classify_shell("pytest --co tests/", "/repo")
    assert (col2["group"], col2["leaf"], col2.get("dry")) == ("orient", "list", True), col2
    norun = convert.classify_shell("cargo test -p hir-def --no-run", "/repo")
    assert (norun["group"], norun["leaf"]) == ("setup", "build"), norun
    nose_py311 = got(
        "nosetests --verbosity=1",
        '  File "/usr/local/lib/python3.11/site-packages/nose/suite.py", line 106, in _set_tests\n'
        "    if isinstance(tests, collections.Callable) and not is_suite:\n"
        "AttributeError: module 'collections' has no attribute 'Callable'\n",
        exit=1,
    )
    assert (nose_py311["got"], nose_py311["ok"]) == ("got.env.dep", False), nose_py311
    mocha_cut = got(
        "git stash && node_modules/.bin/mocha tests/lib/util/glob-util.js 2>&1 | tail -12; git stash pop",
        "Saved working directory and index state WIP on main: 389feba1\n\n"
        "      AssertionError: expected +0 to equal 1\n"
        "      at Context.<anonymous> (tests/lib/util/glob-util.js:298:20)\n",
    )
    assert (mocha_cut["got"], mocha_cut["ok"]) == ("got.check.fail", False), mocha_cut
    # Round 39: ANSI color codes must be stripped before test parsing (768/817 steps in swe-s21..s30!)
    ansi_fail = got(
        "python -m pytest param/reactive.py -q 2>&1 | tail -5",
        "\x1b[31mFAILED\x1b[0m param/reactive.py::\x1b[1mparam.reactive.rx\x1b[0m\n"
        "\x1b[31m\x1b[1m5 failed\x1b[0m, \x1b[32m16 passed\x1b[0m\x1b[31m in 2.15s\x1b[0m\n",
    )
    assert (ansi_fail["got"], ansi_fail["ok"]) == ("got.check.fail", False), ansi_fail
    assert (ansi_fail.get("test") or {}).get("failed") == 5
    ansi_pass = got(
        "python -m pytest tests/ -q 2>&1 | tail -5",
        "\x1b[32m\x1b[1m216 passed\x1b[0m\x1b[32m in 0.24s\x1b[0m\n",
    )
    assert (ansi_pass["got"], ansi_pass["ok"]) == ("got.check.pass", True), ansi_pass
    assert (ansi_pass.get("test") or {}).get("passed") == 216
    # Round 39: pytest `ERROR: file or directory not found` + `no tests ran` behind a pipe is tool.not-found, not nothing-ran
    missing_path = got(
        "python -m pytest geopandas/tests/test_constructor.py -q 2>&1 | tail -5",
        "ERROR: file or directory not found: geopandas/tests/test_constructor.py\n\nno tests ran in 0.00s\n",
    )
    assert (missing_path["got"], missing_path["ok"]) == ("got.tool.not-found", False), missing_path
    # Round 40: Grep/Glob must preserve path and include/glob filters so distinct searches never collide as rework
    seen = convert.Seen("/testbed", set())
    _, g1 = convert.call_fact("Grep", {"pattern": "def camelize", "path": "src"}, "/testbed", seen)
    _, g2 = convert.call_fact("Grep", {"pattern": "def camelize", "path": "tests", "include": "*.py"}, "/testbed", seen)
    assert g1 != g2 and "/testbed/src" in g1 and "/testbed/tests" in g2 and "[*.py]" in g2
    _, g0 = convert.call_fact("Grep", {"pattern": "def camelize"}, "/testbed", seen)
    assert g0 == "Grep def camelize"
    # Round 41: ephemeral CMakeFiles / build-verify directories are generated, not product code
    assert convert.path_role("/testbed/build-verify/CMakeFiles/foo/flags.make", False) == "generated"




