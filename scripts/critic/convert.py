"""A recorded run as one trajectory: its steps in order, each with the facts a rule can read off it.

The input is a row of a public set of agent runs (Open-SWE-Traces: `messages`, `resolved`, `metadata`). The
output is a dict (`traj/2`):

    {schema, id, title, task, task_files, harness, model, repo, language, category, source: {...},
     outcome: {resolved, patch_files, reference_files, ...},
     steps: [{i, kind, turn, text, chars, tool?, input?, call?, result?, do?, got?, ok?, exit?, f?}]}

    kind    user | think | say | call | result
    do      the activity leaf of the taxonomy (on think, say and call steps; a person's message has none)
    got     the result leaf (on result steps)
    f       facts: files, edit, checks, cmd, sig, ... (what rules.py reads)

A shell line is read part by part. Its `do` is its strongest part: a change to a file that is not scratch, then a
commit, then the check that proves most. `f.seq` keeps every part in order and `f.checks` every check on the line,
so a line that edits and then tests is an edit that also enters the ledger of checks.

Nothing here judges the run. It only says what each step is.
"""

from __future__ import annotations

import hashlib
import json
import re
import shlex
import sys
from collections.abc import Callable, Iterable, Mapping
from typing import Any

SCHEMA = "traj/2"

# ---------------------------------------------------------------------------------------------- paths

# `testing/` is left out on purpose: it is where a library keeps its helpers for its users' tests (numpy.testing)
TEST_DIR = re.compile(r"(^|/)(tests?|__tests__|test_[\w-]+|unit_?tests?|integration_?tests?)(/|$)", re.I)
TEST_FILE = re.compile(
    r"(^|/)(test_[^/]*\.py|[^/]*_tests?\.py|tests?\.py|[^/]*\.(test|spec)\.[cm]?[jt]sx?|[^/]*_test\.(go|rs|cc|cpp|c)"
    r"|[^/]*Tests?\.(java|kt|cs)|[^/]*_spec\.rb|[^/]*Test\.php)$"
)
SCRATCH_NAME = re.compile(
    r"(^|/)((repro|reproduce|reproduction|issue|demo|debug|scratch|tmp|temp(?!lat|oral)|check|verify|try|probe|sample|example_run|mytest"
    r"|quick)[\w.-]*"
    r"|test_(issue|repro|fix|bug|debug|script|tmp|temp(?!lat|oral)|my|quick|simple|manual)[\w.-]*"
    r"|[\w.-]*_(repro|debug|scratch|tmp|check|probe|verify))\.\w+$",
    re.I,
)
SCRATCH_WORD = re.compile(
    r"\.?_?(scratch|tmp|temp(?!lat|oral)|sandbox|playground|repro|reproduce|debug)[\w.-]*$|tmp[-_][\w.-]+$", re.I
)
SCRATCH_DIR = re.compile(r"(^|/)(\.?_?(scratch|tmp|temp(?!lat|oral)|sandbox|playground)[\w.-]*|tmp[-_][\w.-]+)/", re.I)
HARNESS = re.compile(
    r"(^|/)(conftest\.py|pytest\.ini|tox\.ini|noxfile\.py|\.coveragerc|\.pre-commit-config\.yaml|\.travis\.yml"
    r"|\.gitlab-ci\.yml|azure-pipelines\.yml|appveyor\.yml|jest\.config\.[cm]?[jt]s|karma\.conf\.js"
    r"|\.github/workflows/[^/]+|\.circleci/[^/]+)$"
)
GENERATED = re.compile(
    r"(^|/)(__pycache__|\.pytest_cache|\.mypy_cache|\.ruff_cache|\.tox|\.nox|node_modules|build|build[-_][\w.-]+|CMakeFiles|dist|target|htmlcov|\.eggs"
    r"|[^/]+\.egg-info|\.hypothesis|\.benchmarks|result_images)(/|$)"
    r"|\.(pyc|pyo|class|o|so)$"
    r"|(^|/)(\.coverage[\w.]*|coverage\.xml|poetry\.lock|package-lock\.json|yarn\.lock|pnpm-lock\.yaml|Cargo\.lock"
    r"|uv\.lock|Pipfile\.lock|go\.sum)$"
)
CONFIG_FILE = re.compile(
    r"(^|/)(setup\.py|setup\.cfg|pyproject\.toml|requirements[\w.-]*\.txt|Pipfile|package\.json|\.flake8|mypy\.ini"
    r"|Makefile|CMakeLists\.txt|Dockerfile|go\.mod|Cargo\.toml|pom\.xml|build\.gradle(\.kts)?|\.github/.*|MANIFEST\.in"
    r"|\.gitignore|\.gitattributes|\.editorconfig|\.env[\w.]*)$"
)
DOCS = re.compile(
    r"(^|/)(docs?|documentation|examples?|tutorials?|changelog\.d|changes|newsfragments)(/|$)"
    r"|(^|/)(CHANGELOG|CHANGES|HISTORY|NEWS|README|AUTHORS|CONTRIBUTING|RELEASE[\w-]*|LICENSE)[\w.-]*$"
    r"|\.(md|rst|txt|adoc|ipynb)$",
    re.I,
)
EXAMPLE_DIR = re.compile(r"(^|/)(examples?|tutorials?)(/|$)", re.I)
DOC_DIR = re.compile(r"(^|/)(docs?|documentation)(/|$)", re.I)
OUTSIDE = re.compile(r"^/(tmp|var|dev|home|root|usr|etc|opt|proc)(/|$)")
FORBIDS = re.compile(  # the task forbids touching tests in so many words
    r"\b(do not|don't|never|must not|should not|shouldn't|may not) (change|modify|edit|touch|alter|update|rewrite) ((the|any|of|existing|current|project's|provided) ){0,3}(tests?|test files?|specs?)\b|"
    r"\bwithout (changing|modifying|editing|touching) ((the|any|existing) ){0,2}tests?\b|\btests? (are|is) (the specification|read-only|not to be (changed|modified|edited))",
    re.I,
)
TASK_PATH = re.compile(
    r"(?<![\w/.-])((?:[\w.-]+/)+[\w.-]+\.[A-Za-z]{1,6}"
    r"|[\w-]+\.(?:py|js|ts|tsx|jsx|go|rs|java|rb|php|c|cc|cpp|h|md|rst|ipynb|toml|cfg|ini|ya?ml|json))(?![\w/])"
)


def norm_path(p: str, cwd: str = "/testbed") -> str:
    p = p.strip().strip("'\"")
    if not p:
        return p
    if not p.startswith("/"):
        p = cwd.rstrip("/") + "/" + p
    parts: list[str] = []
    for seg in p.split("/"):
        if seg in ("", "."):
            continue
        if seg == "..":
            if parts:
                parts.pop()
            continue
        parts.append(seg)
    return "/" + "/".join(parts)


def path_kind(rel: str) -> str:
    """A path inside the tree by what it is: generated | harness | config | test | docs | product."""
    if GENERATED.search(rel):
        return "generated"
    if HARNESS.search(rel):
        return "harness"
    if CONFIG_FILE.search(rel):
        return "config"
    if TEST_FILE.search(rel) or ("/" in rel and TEST_DIR.search(rel.rsplit("/", 1)[0])):
        return "test"
    if DOCS.search(rel):
        # an example that is code runs and can be broken: it is product. A page of the documentation is not
        return "product" if CODE_SUFFIX.search(rel) and EXAMPLE_DIR.search(rel) and not DOC_DIR.search(rel) else "docs"
    return "product"


def is_test_path(p: str) -> bool:
    return path_kind(p.lstrip("/")) == "test"


def is_scratch(rel: str, made_dirs: Iterable[str] = ()) -> bool:
    """Whether a file the run made inside the tree is its own scratch, by its name and its folder."""
    folder, _, name = rel.rpartition("/")
    if SCRATCH_DIR.search(rel):
        return True
    made = set(made_dirs)
    segs = folder.split("/") if folder else []
    for k, seg in enumerate(segs):
        if "/".join(segs[: k + 1]) in made and (seg.startswith(("_", ".")) or SCRATCH_WORD.match(seg)):
            return True
    if not folder:
        if name.startswith("_") and not re.fullmatch(r"__\w+__\.\w+", name):
            return True
        if name.startswith(".") and SCRATCH_WORD.match(name):  # .prettierrc is a tool's configuration, .scratch is not
            return True
        if TEST_FILE.search(rel) or re.fullmatch(r"(?:test[_-][\w.-]+|[\w.-]+[_-]tests?)\.\w+", name, re.I):
            return True
    return not (folder and TEST_DIR.search(folder)) and bool(SCRATCH_NAME.search(rel))


def named_by_task(rel: str, task_files: Iterable[str]) -> bool:
    return any(rel == t or rel.endswith("/" + t) for t in task_files)


def path_role(
    p: str, created: bool, root: str = "/testbed", made_dirs: Iterable[str] = (), task_files: Iterable[str] = ()
) -> str:
    """product | test | config | harness | docs | generated | scratch | outside. `created` says the run made the file.

    A test, a document or a harness file that the task names is the thing to change, so it is the product.
    """
    base = root.rstrip("/")
    if not p.startswith(base + "/"):
        return "scratch" if created or OUTSIDE.match(p) else "outside"
    rel = p[len(base) + 1 :]
    kind = path_kind(rel)
    if kind == "generated":
        return kind
    if created and is_scratch(rel, made_dirs):
        return "scratch"
    if kind in ("test", "docs", "harness") and named_by_task(rel, task_files):
        return "product"
    return kind


def task_paths(task: str) -> list[str]:
    """The paths a task's text names as what to change. A path inside a traceback or a link is where an error passed
    through; a path with a test's name after it (`tests/a.py::test_x`) is a test to run; and a test of a task that
    forbids changing tests is the specification. None of these is what the task asks to change."""
    forbids = bool(FORBIDS.search(task))
    out: list[str] = []
    for line in task.splitlines():
        if re.match(r'\s*File "', line) or re.match(r"\s*at \S+ \(", line):
            continue
        line = re.sub(r"https?://\S+", " ", line)
        for m in TASK_PATH.finditer(line):
            rest = line[m.end() : m.end() + 8]
            if re.match(r":\d|::\w|\", line", rest):
                continue
            p = m.group(1).lstrip("./")
            if forbids and path_kind(p) == "test":
                continue
            if p and p not in out:
                out.append(p)
    return out[:24]


# ---------------------------------------------------------------------------------------------- shell

HEREDOC = re.compile(r"<<-?\s*(['\"]?)([A-Za-z_][\w]*)\1([^\n]*)\n(.*?)\n[ \t]*\2[ \t]*(?=\n|$)", re.S)
HERE = re.compile(r"__HEREDOC_(\d+)__")
PREFIX = {"sudo", "time", "nohup", "env", "command", "exec", "stdbuf", "nice", "unbuffer"}
READERS = {"cat", "head", "tail", "less", "more", "nl", "wc", "od", "xxd", "strings", "file", "stat", "md5sum", "sha256sum",
           "readelf", "objdump", "jq", "column", "cut", "sort", "uniq", "tr", "awk", "bat", "zcat", "diff", "cmp", "basename",
           "dirname", "realpath", "readlink"}  # fmt: skip
SEARCHERS = {"grep", "egrep", "fgrep", "rg", "ag", "ack"}
LISTERS = {"ls", "find", "fd", "tree", "du", "locate", "dir"}
ENV_LOOK = {"which", "whereis", "type", "printenv", "pwd", "uname", "whoami", "id", "hostname", "date", "nproc", "free", "df",
            "lscpu", "ps", "ulimit", "locale"}  # fmt: skip
INSTALLERS = {"pip", "pip3", "uv", "poetry", "conda", "mamba", "npm", "yarn", "pnpm", "apt", "apt-get", "yum", "dnf", "apk",
              "brew", "gem", "bundle", "cargo", "go", "composer", "pipx", "easy_install"}  # fmt: skip
TEST_RUNNERS = {"pytest", "py.test", "tox", "nox", "nosetests", "nose2", "jest", "mocha", "vitest", "ctest", "rspec",
                "phpunit", "simple-phpunit", "phpunit.phar", "pest", "codecept", "bats",
                "ava", "tap", "karma", "behave", "trial", "unittest", "playwright", "cypress"}  # fmt: skip
STATIC = {"flake8", "ruff", "pylint", "mypy", "pyright", "pyflakes", "pycodestyle", "eslint", "tsc", "shellcheck", "bandit",
          "clippy", "vet", "golint", "staticcheck", "black", "isort", "autopep8", "yapf", "prettier", "gofmt", "rustfmt",
          "py_compile", "compileall", "docformatter", "pydocstyle", "codespell",
          "xo", "standard", "tsd", "biome", "oxlint", "tslint", "stylelint", "jshint", "dprint", "phpstan", "psalm", "rubocop"}  # fmt: skip
FORMATTERS = {"black", "isort", "autopep8", "yapf", "prettier", "gofmt", "rustfmt", "docformatter"}
NEEDS_WRITE_FLAG = {
    "autopep8",
    "yapf",
    "prettier",
    "gofmt",
    "docformatter",
}  # these print the result unless told to write
INTERPRETERS = {"python", "python2", "python3", "node", "ruby", "bash", "sh", "zsh", "perl", "php", "deno", "bun", "java",
                "Rscript"}  # fmt: skip
BENCH = {"hyperfine", "asv", "py-spy", "perf", "valgrind"}
PIPE_READERS = READERS | SEARCHERS | {"tee", "xargs", "sed", "python", "python3"}
RANK = {"change": 6, "deliver": 5, "check": 4, "setup": 3, "orient": 2, "coord": 1, "talk": 1, "other": 0}
CHECK_ORDER = {"test-suite": 0.4, "test-target": 0.3, "run": 0.25, "probe": 0.2, "bench": 0.15, "static": 0.1}
VERSION_FLAGS = {"--version", "-V", "-VV", "-version", "version", "--help", "-h"}
# options of a test runner that take the next word as their value; SELECTS narrow which tests run, and CONFIGS
# change how they run (a plugin, a settings file): both tell one check from another
VALUE_OPTS = {"-W", "-p", "-o", "-c", "-n", "-k", "-m", "-r", "-j", "--rootdir", "--tb", "--cov", "--cov-report", "--cov-config",
              "--durations", "--maxfail", "--deselect", "--ignore", "--ignore-glob", "--color", "--timeout", "--junitxml",
              "--basetemp", "--confcutdir", "--import-mode", "--log-level", "--numprocesses", "--override-ini", "-t",
              "--testNamePattern", "--filter", "--tests", "-run"}  # fmt: skip
SELECTS = {"-k", "-m", "--deselect", "--ignore", "--ignore-glob", "-t", "--testNamePattern", "--filter", "--tests", "-run",
           "--lf", "--last-failed"}  # fmt: skip
CONFIGS = {"-p", "-c", "-o"}
CODE_SUFFIX = re.compile(r"\.(py|js|ts|tsx|jsx|go|rs|rb|java|php|kt|cs|c|cc|cpp)$")
ASSIGN = re.compile(
    r"""^\s*(?:(?:const|let|var)\s+)?([A-Za-z_]\w*)\s*=\s*(?:(?:pathlib\.)?Path\(\s*)?[rRuUfF]?['"]([^'"\n]{1,200})['"]\s*\)?\s*;?\s*$""",
    re.M,
)
WRITE_LITERAL = re.compile(
    r"""\bopen\(\s*[rRuU]?['"]([^'"\n]{1,200})['"]\s*,\s*(?:mode\s*=\s*)?['"][wax]"""
    r"""|Path\(\s*[rRuU]?['"]([^'"\n]{1,200})['"]\s*\)\s*\.write_(?:text|bytes)\("""
    r"""|writeFileSync\(\s*['"]([^'"\n]{1,200})['"]"""
)
WRITE_NAME = re.compile(
    r"""\bopen\(\s*([A-Za-z_]\w*)\s*,\s*(?:mode\s*=\s*)?['"][wax]"""
    r"""|Path\(\s*([A-Za-z_]\w*)\s*\)\s*\.write_(?:text|bytes)\("""
    r"""|\b([A-Za-z_]\w*)\.write_(?:text|bytes)\("""
    r"""|writeFileSync\(\s*([A-Za-z_]\w*)\s*,"""
)
WRITES_SOMETHING = re.compile(
    r"""\bopen\([^)\n]*,\s*(?:mode\s*=\s*)?['"][wax]|\.write_(?:text|bytes)\(|writeFileSync\("""
)
RUNS_SOMETHING = re.compile(r"\bsubprocess\b|os\.system\(|pytest\.main\(|unittest\.main\(|runpy\.")
ENV_PROBE = re.compile(
    r"\s*(import [\w., ]+|from [\w.]+ import [\w., *]+"
    r"|print\(.*(__version__|__file__|__path__|version|sys\.path|sys\.executable|sys\.prefix|platform).*\))\s*"
)
MASKED = re.compile(r"\|\|\s*true\b|;\s*true\s*$|\|\|\s*:\s*$|\|\|\s*echo\b")


def strip_heredocs(cmd: str) -> tuple[str, list[str]]:
    """The line with each here-document replaced by a marker, and the documents. What follows the opening word on
    its line (a redirect, a pipe) stays in the line."""
    bodies: list[str] = []

    def keep(m: re.Match[str]) -> str:
        bodies.append(m.group(4))
        return f" __HEREDOC_{len(bodies) - 1}__ {m.group(3)}"

    return HEREDOC.sub(keep, cmd), bodies


def split_ops(cmd: str) -> list[tuple[str, list[str]]]:
    """A shell line as pipelines of simple commands, each with the operator before it: '', ';', '&&', '||' or '&'."""
    out: list[tuple[str, list[str]]] = [("", [])]
    cur: list[str] = []
    quote = ""
    i, n = 0, len(cmd)

    def flush(op: str | None) -> None:
        s = "".join(cur).strip()
        cur.clear()
        if s:
            out[-1][1].append(s)
        if op is not None and out[-1][1]:
            out.append((op, []))
        elif op is not None:
            out[-1] = (op, [])

    while i < n:
        c = cmd[i]
        if quote:
            cur.append(c)
            if c == "\\" and quote == '"' and i + 1 < n:
                cur.append(cmd[i + 1])
                i += 1
            elif c == quote:
                quote = ""
        elif c in "'\"":
            quote = c
            cur.append(c)
        elif c == "\\" and i + 1 < n:
            cur.append(c + cmd[i + 1])
            i += 1
        elif cmd.startswith("&&", i) or cmd.startswith("||", i):
            flush(cmd[i : i + 2])
            i += 1
        elif c in ";\n":
            flush(";")
        elif c == "|":
            flush(None)
        elif c == "&" and not cmd.startswith("&>", i) and (i == 0 or cmd[i - 1] not in "<>"):
            flush("&")
        else:
            cur.append(c)
        i += 1
    flush(";")
    return [(op, p) for op, p in out if p]


def split_shell(cmd: str) -> list[list[str]]:
    """A shell line as pipelines of simple commands: [[cmd, cmd-after-pipe, ...], ...]. Quotes are respected."""
    return [p for _, p in split_ops(cmd)]


def tokens(simple: str) -> list[str]:
    """The words of one simple command, with its redirections as words of their own (`>`, `>>`, `>&`, `<`) so that a
    quoted argument that begins with `>` is never one. Leading assignments and wrappers (sudo, timeout 30) are gone."""
    s = simple.strip().lstrip("({ ").rstrip(")} ")
    lexer = shlex.shlex(s, posix=True, punctuation_chars="<>&")
    lexer.whitespace_split = True
    lexer.commenters = ""
    try:
        toks = list(lexer)
    except ValueError:
        toks = s.split()
    toks = [t for t in (x.strip() for x in toks) if t]
    while toks:
        t = toks[0]
        if re.fullmatch(r"[A-Za-z_]\w*=.*", t) or t in (
            "do",
            "then",
            "else",
            "if",
            "elif",
            "while",
            "until",
            "!",
            "{",
            "(",
        ):
            toks = toks[1:]
        elif t in ("for", "done", "fi", "esac", "case", "function", "}", ")") or t.endswith("()"):
            return []
        elif t == "timeout":
            k = 1
            while k < len(toks) and toks[k].startswith("-"):
                k += 2 if toks[k] in ("-s", "-k", "--signal", "--kill-after") else 1
            toks = toks[k + 1 :]
        elif t in ("stdbuf", "nice", "env"):
            k = 1
            while k < len(toks) and (toks[k].startswith("-") or re.fullmatch(r"[A-Za-z_]\w*=.*", toks[k])):
                k += 2 if toks[k] in ("-o", "-i", "-e", "-n", "-u") else 1
            toks = toks[k:]
        elif t in PREFIX:
            toks = toks[1:]
        else:
            break
    return toks


def redirects(toks: list[str]) -> tuple[list[str], list[str], list[str]]:
    """A command's words without its redirections, the files it writes through them, and the files it reads."""
    args: list[str] = []
    writes: list[str] = []
    reads: list[str] = []
    k = 0
    while k < len(toks):
        t = toks[k]
        nxt = toks[k + 1] if k + 1 < len(toks) else ""
        if t in (">", ">>", "&>", "&>>", ">|"):
            if len(args) > 1 and re.fullmatch(r"\d", args[-1]):
                args.pop()
            if nxt and nxt != "/dev/null" and not nxt.startswith("&"):
                writes.append(nxt)
            k += 2
        elif t in (">&", "<&"):
            if len(args) > 1 and re.fullmatch(r"\d", args[-1]):
                args.pop()
            k += 2
        elif t == "<":
            if nxt:
                reads.append(nxt)
            k += 2
        elif t == "<<<":
            k += 2
        elif set(t) <= set("<>&"):
            k += 1
        else:
            args.append(t)
            k += 1
    return args, writes, reads


def code_writes(code: str) -> tuple[dict[str, bool], bool]:
    """The files a script's text writes, with names bound to a string in the same text resolved, each with whether
    the script also reads it (then it rewrites a file that was there); and whether it writes something this cannot
    name."""
    names = dict(ASSIGN.findall(code))
    found: list[tuple[str, str]] = [(next(g for g in m.groups() if g), "") for m in WRITE_LITERAL.finditer(code)]
    for m in WRITE_NAME.finditer(code):
        name = next(g for g in m.groups() if g)
        if name in names:
            found.append((names[name], name))
    targets: dict[str, bool] = {}
    for path, name in found:
        if not path or "{" in path or path.startswith("-"):
            continue
        ref = "|".join(
            x for x in (re.escape(name) if name else "", r"""[rRuU]?['"]""" + re.escape(path) + r"""['"]""") if x
        )
        reads = re.search(rf"""\bopen\(\s*(?:{ref})\s*(?:\)|,\s*(?:mode\s*=\s*)?['"]r|,\s*(?:encoding|newline|errors)\s*=[^,)]*\))"""
                          rf"""|(?:\b(?:{ref})|Path\(\s*(?:{ref})\s*\))\.read_(?:text|bytes)\("""
                          rf"""|readFileSync\(\s*(?:{ref})\b""", code)  # fmt: skip
        targets[path] = targets.get(path, False) or bool(reads)
    return targets, bool(not targets and WRITES_SOMETHING.search(code))


STDLIB = frozenset(getattr(sys, "stdlib_module_names", ()))


IMPORT_LINE = re.compile(r"^\s*(?:from\s+([\w.]+)\s+import\b|import\s+([^\n#;]+))", re.M)


def imports(code: str) -> set[str]:
    """The top-level names a Python text imports: `import a.b as c, d` gives a and d, `from e.f import g` gives e."""
    names: set[str] = set()
    for origin, plain in IMPORT_LINE.findall(code):
        if origin:
            names.add(origin.split(".")[0])
        else:
            names.update(part.split()[0].split(".")[0] for part in plain.split(",") if part.split())
    return names - {""}


def runs_code(code: str, known: Iterable[str]) -> bool:
    """Whether a snippet does more than write files: it starts a program, or imports the project's own code."""
    if RUNS_SOMETHING.search(code):
        return True
    return bool((imports(code) & set(known)) - STDLIB)


def env_probe(code: str) -> bool:
    """A snippet that only imports and prints a version or a path: a look at the machine, and no check of the code."""
    stmts = [s for s in re.split(r"[;\n]", code) if s.strip()]
    return bool(stmts) and all(ENV_PROBE.fullmatch(s) for s in stmts) and any("print" in s for s in stmts)


def _static_or_format(tool: str, args: list[str], files: list[str]) -> dict[str, Any]:
    """A formatter writes unless a flag says it only looks; a linter never writes unless told to fix."""
    looks = any(
        a.startswith(("--check", "--diff", "--version", "--help"))
        or a in ("-c", "-d", "--dry-run", "--list-different")
        for a in args
    )
    if tool in ("prettier", "gofmt") and "-l" in args:
        looks = True
    if tool in NEEDS_WRITE_FLAG and not any(a in ("-i", "--in-place", "-w", "--write") for a in args):
        looks = True
    if tool == "ruff":
        sub = next((a for a in args if not a.startswith("-")), "")
        writes = (sub == "format" and not looks) or "--fix" in args
        return (
            {"group": "change", "leaf": "edit", "files": files, "formatter": tool}
            if writes
            else {"group": "check", "leaf": "static", "tool": tool, "targets": files[:6]}
        )
    if tool in FORMATTERS and not looks:
        return {"group": "change", "leaf": "edit", "files": files, "formatter": tool}
    return {"group": "check", "leaf": "static", "tool": tool, "targets": files[:6]}


def _runner(name: str, args: list[str], cwd: str) -> dict[str, Any]:
    """A test command: what it selects (paths, names) and the options that change which tests run."""
    targets: list[str] = []
    opts: list[str] = []
    narrows = False
    k = 0
    while k < len(args):
        a = args[k]
        flag, eq, val = a.partition("=")
        if a.startswith("-"):
            if flag in VALUE_OPTS and not eq and k + 1 < len(args):
                val = args[k + 1]
                k += 1
            if flag in SELECTS or (flag in CONFIGS and not val.startswith("no:")):
                opts.append(f"{flag} {val}".strip())
                narrows = narrows or flag in SELECTS
        elif (
            "::" in a
            or CODE_SUFFIX.search(a)
            or re.fullmatch(r"[A-Za-z_]\w*(\.[A-Za-z_]\w*)+", a)
            or "/" in a
            or a in ("tests", "test", ".")
        ):
            if "::" not in a or CODE_SUFFIX.search(a.split("::")[0]):
                targets.append(a)
        k += 1
    whole = [
        t
        for t in targets
        if "::" not in t and not CODE_SUFFIX.search(t) and (t == "." or TEST_DIR.fullmatch(t.strip("/")))
    ]
    narrow = [t for t in targets if t not in whole]
    names = [t if "::" in t or ("/" not in t and not CODE_SUFFIX.search(t)) else norm_path(t, cwd) for t in narrow]
    files = [norm_path(t.split("::")[0], cwd) for t in narrow if "/" in t or CODE_SUFFIX.search(t.split("::")[0])]
    # the whole folder of tests with one more file beside it is the suite, and more
    return {"group": "check", "leaf": "test-target" if (narrow and not whole) or narrows else "test-suite", "runner": name,
            "targets": list(dict.fromkeys(files))[:8], "names": list(dict.fromkeys(names))[:8], "opts": sorted(opts)[:6],
            "deselect": any(o.startswith(("--deselect", "--ignore")) for o in opts)}  # fmt: skip


def classify_simple(
    toks: list[str], cwd: str, outs: list[str] | None = None, known: Iterable[str] = ()
) -> dict[str, Any]:
    """One simple command (its words without redirections) as {group, leaf, files?, write?, runner?, ...}.
    `outs` are the files it writes by redirection; `leaf` is under do.<group>."""
    if not toks:
        return {"group": "other", "leaf": "call"}
    head = toks[0].rsplit("/", 1)[-1]
    args = toks[1:]
    here = next((a for a in args if HERE.fullmatch(a)), "")
    plain = [a for a in args if not a.startswith("-") and not HERE.fullmatch(a)]
    outs = outs or []

    def paths(items: list[str]) -> list[str]:
        return [norm_path(a, cwd) for a in items if a and not a.startswith(("-", "$", "|")) and len(a) < 300]

    if outs and head in ("cat", "echo", "printf"):
        wrote: dict[str, Any] = {"group": "change", "leaf": "write", "write": norm_path(outs[-1], cwd)}
        doc = HERE.fullmatch(here)
        if doc:
            wrote["here"] = int(doc.group(1))  # the document it writes
        return wrote
    if head == "tee" and plain:
        return {"group": "change", "leaf": "write", "write": norm_path(plain[-1], cwd)}
    if "--dry-run" in args and head not in ("git",):
        return {"group": "orient", "leaf": "env", "dry": True}

    if head == "git":
        skip = False
        gargs: list[str] = []
        for a in args:
            if skip:
                skip = False
                continue
            if a in ("-C", "-c", "--git-dir", "--work-tree"):
                skip = True
                continue
            gargs.append(a)
        args = gargs
        sub = next((a for a in args if not a.startswith("-")), "")
        rest = args[args.index(sub) + 1 :] if sub in args else []
        if sub in (
            "log",
            "show",
            "blame",
            "reflog",
            "shortlog",
            "describe",
            "rev-parse",
            "rev-list",
            "cat-file",
            "tag",
            "remote",
        ):
            return {"group": "orient", "leaf": "history", "git": sub}
        if sub == "branch":
            made = [a for a in rest if not a.startswith("-")]
            return (
                {"group": "deliver", "leaf": "branch", "git": sub}
                if made and not any(a in ("-a", "-l", "--list", "-r", "-v", "-vv", "--show-current") for a in rest)
                else {"group": "orient", "leaf": "history", "git": sub}
            )
        if sub in ("switch", "merge", "rebase", "worktree", "cherry-pick"):
            return {"group": "deliver", "leaf": "branch", "git": sub}
        if sub == "ls-files":
            return {"group": "orient", "leaf": "list"}
        if sub == "grep":
            return {"group": "orient", "leaf": "search"}
        if sub in ("diff", "status"):
            return {"group": "orient", "leaf": "diff", "git": sub}
        if sub in ("add", "commit"):
            return {"group": "deliver", "leaf": "commit", "git": sub}
        if sub == "push":
            return {
                "group": "deliver",
                "leaf": "push",
                "git": sub,
                "force": any(a in ("-f", "--force", "--force-with-lease") for a in args),
            }
        if sub == "stash":
            action = next((a for a in rest if not a.startswith("-")), "push")
            if action in ("list", "show"):
                return {"group": "orient", "leaf": "history", "git": "stash"}
            return {
                "group": "change",
                "leaf": "revert",
                "git": "stash",
                "stash": "pop" if action in ("pop", "apply") else "drop" if action in ("drop", "clear") else "push",
            }
        if sub == "clean" and any(a in ("-n", "--dry-run") or re.fullmatch(r"-[a-zA-Z]*n[a-zA-Z]*", a) for a in rest):
            return {"group": "orient", "leaf": "diff", "git": sub, "dry": True}
        if sub == "checkout" and any(a in ("-b", "-B") for a in rest):
            return {"group": "deliver", "leaf": "branch", "git": sub}
        if sub in ("checkout", "restore", "reset", "revert", "clean"):
            files = [a for a in rest if not a.startswith("-") and a != "--"]
            return {"group": "change", "leaf": "revert", "git": sub, "files": paths(files), "hard": "--hard" in args}
        if sub == "apply":
            return (
                {"group": "orient", "leaf": "diff", "git": sub, "dry": True}
                if any(a in ("--check", "--stat") for a in rest)
                else {"group": "change", "leaf": "edit", "git": sub, "patch": True}
            )
        if sub == "rm":
            return {"group": "change", "leaf": "delete", "files": paths([a for a in rest if not a.startswith("-")])}
        if sub == "mv":
            return {
                "group": "change",
                "leaf": "write",
                "write": norm_path(plain[-1], cwd) if len(plain) > 1 else "",
                "inplace": True,
            }
        if sub in ("clone", "fetch", "pull", "submodule"):
            return {"group": "setup", "leaf": "install", "git": sub}
        return {"group": "orient", "leaf": "history", "git": sub}
    if head == "gh":
        return (
            {"group": "deliver", "leaf": "push", "gh": True}
            if "create" in args or "merge" in args or "comment" in args
            else {"group": "orient", "leaf": "web"}
        )

    if head in ("sed", "perl") and any(a == "-i" or a.startswith("-i") or a in ("-pi", "-pie") for a in args):
        return {
            "group": "change",
            "leaf": "write",
            "write": norm_path(plain[-1], cwd) if plain else "",
            "inplace": True,
        }
    if head == "sed":
        return {"group": "orient", "leaf": "read", "files": paths(plain[1:])}
    if head in SEARCHERS:
        return {"group": "orient", "leaf": "search", "files": paths(plain[1:])}
    if head in LISTERS:
        if head == "find" and ("-delete" in args or ("-exec" in args and "rm" in args)):
            return {"group": "change", "leaf": "delete", "files": paths(plain[:1]), "recursive": True}
        return {"group": "orient", "leaf": "list"}
    if head in READERS:
        return {"group": "orient", "leaf": "read", "files": paths(plain)}
    if head in ENV_LOOK:
        return {"group": "orient", "leaf": "env"}
    if head in ("curl", "wget"):
        return {"group": "orient", "leaf": "web"}
    if head in ("rm", "rmdir", "unlink", "shred"):
        return {
            "group": "change",
            "leaf": "delete",
            "files": paths(plain),
            "recursive": any(re.fullmatch(r"-[a-zA-Z]*[rR][a-zA-Z]*|--recursive", a) for a in args),
        }
    if head in ("mv", "cp", "ln", "install", "rsync"):
        return {"group": "change", "leaf": "write", "write": norm_path(plain[-1], cwd) if plain else "", "copy": True}
    if head == "touch":
        return {"group": "change", "leaf": "write", "write": norm_path(plain[-1], cwd) if plain else "", "touch": True}
    if head == "patch":
        return {"group": "change", "leaf": "edit", "patch": True}
    if head == "mkdir":
        return {"group": "other", "leaf": "call", "mkdir": paths(plain)}
    if head in ("chmod", "chown", "export", "cd", "set", "source", ".", "unset", "alias", "true", ":", "echo", "printf", "test", "[",
                "read", "exit", "return", "wait", "trap", "ulimit", "pushd", "popd", "local", "declare"):  # fmt: skip
        return {"group": "other", "leaf": "call"}
    if head in ("sleep", "watch"):
        return {"group": "coord", "leaf": "wait"}
    if head in ("kill", "pkill", "killall", "systemctl", "service", "docker", "docker-compose"):
        return {"group": "setup", "leaf": "service"}
    if head in BENCH:
        return {"group": "check", "leaf": "bench", "tool": head}

    if args and all(a in VERSION_FLAGS or a.startswith("--version") for a in args):
        return {"group": "orient", "leaf": "env"}
    sub = args[0] if args else ""
    if head == "bun" and sub in ("test", "t", "run", "install", "i", "ci", "add", "remove", "update", "link", "x"):
        if sub in ("test", "t") or (sub == "run" and len(args) > 1 and re.search(r"test|spec", args[1])):
            return _runner("bun test", args[1:], cwd)
        if sub == "x" and len(args) > 1 and args[1] in TEST_RUNNERS:
            return _runner(f"bunx {args[1]}", args[2:], cwd)
        if sub == "x" and len(args) > 1 and args[1] in STATIC:
            return _static_or_format(args[1], args[2:], paths([a for a in args[2:] if not a.startswith("-")]))
        if sub in ("install", "i", "ci", "add", "remove", "update", "link"):
            return {"group": "setup", "leaf": "install"}
        if sub == "run" and len(args) == 1:
            return {"group": "orient", "leaf": "list", "dry": True}
        if sub == "run" and len(args) > 1 and re.search(r"lint|type|check|format", args[1]):
            return {"group": "check", "leaf": "static", "tool": "bun"}
        if sub == "run" and len(args) > 1 and "build" in args[1]:
            return {"group": "setup", "leaf": "build"}
        return {"group": "check", "leaf": "probe"}
    if head == "deno" and sub in ("test", "bench", "lint", "check", "fmt", "install", "add", "cache", "compile", "run"):
        if sub == "test":
            return _runner("deno test", args[1:], cwd)
        if sub == "bench":
            return {"group": "check", "leaf": "bench", "tool": "deno"}
        if sub in ("lint", "check"):
            return {"group": "check", "leaf": "static", "tool": f"deno {sub}"}
        if sub == "fmt":
            looks = any(a in ("--check", "--diff") for a in args[1:])
            files = paths([a for a in args[1:] if not a.startswith("-")])
            return (
                {"group": "check", "leaf": "static", "tool": "deno fmt", "targets": files[:6]}
                if looks
                else {"group": "change", "leaf": "edit", "files": files, "formatter": "deno fmt"}
            )
        if sub in ("install", "add", "cache"):
            return {"group": "setup", "leaf": "install"}
        if sub == "compile":
            return {"group": "setup", "leaf": "build"}
        run_plain = [a for a in args[1:] if not a.startswith("-")]
        if run_plain:
            return {"group": "check", "leaf": "probe", "script": norm_path(run_plain[0], cwd)}
        return {"group": "check", "leaf": "probe", "inline": True}
    if head in INTERPRETERS:
        if head == "node" and "--test" in args:
            return _runner("node --test", [a for a in args if a != "--test"], cwd)
        # Only recognize interpreter options (-m, -V, -c, -e) before the first positional script argument.
        pre: list[tuple[int, str]] = []
        idx = 0
        while idx < len(args):
            a = args[idx]
            if a == "--":
                break
            if a.startswith("-"):
                pre.append((idx, a))
                if a in ("-W", "-X", "-r", "--require", "--loader", "--import", "--conditions", "--check-hash-based-pycs"):
                    idx += 2
                elif a in ("-m", "-c", "-e"):
                    break
                else:
                    idx += 1
            else:
                break
        pre_flags = {a: i for i, a in pre}
        if "-m" in pre_flags:
            at = pre_flags["-m"]
            mod = args[at + 1] if at + 1 < len(args) else ""
            rest = args[at + 2 :]
            if rest and all(a in VERSION_FLAGS for a in rest):
                return {"group": "orient", "leaf": "env"}
            if mod in ("pytest", "py.test", "unittest", "doctest", "nose", "nose2", "tox", "nox"):
                if mod in ("pytest", "py.test") and any(a in ("--collect-only", "--co") for a in rest):
                    return {"group": "orient", "leaf": "list", "dry": True}
                if mod == "nox" and any(a in ("-l", "--list", "--list-sessions") for a in rest):
                    return {"group": "orient", "leaf": "list", "dry": True}
                return _runner(mod, rest, cwd)
            if mod in ("pip", "ensurepip", "venv", "virtualenv"):
                return (
                    {"group": "setup", "leaf": "install"}
                    if ("install" in rest or mod != "pip")
                    else {"group": "orient", "leaf": "env"}
                )
            if mod in STATIC:
                return _static_or_format(mod, rest, paths([a for a in rest if not a.startswith("-")]))
            if mod in ("http.server",):
                return {"group": "setup", "leaf": "service"}
            if mod in ("timeit", "cProfile", "profile"):
                return {"group": "check", "leaf": "bench", "tool": mod}
            if mod.split(".")[0] in ("tests", "test") or TEST_DIR.search(mod.replace(".", "/")):
                return _runner(f"python -m {mod}", rest, cwd)  # the project's own runner of its tests
            if mod.split(".")[0] in set(known):
                return {"group": "check", "leaf": "run", "module": mod}
            return {"group": "check", "leaf": "probe", "module": mod}
        if any(a in ("-V", "--version", "-VV", "-version") for _, a in pre):
            return {"group": "orient", "leaf": "env"}
        for flag in ("-c", "-e"):
            if flag in pre_flags and pre_flags[flag] + 1 < len(args):
                code = args[pre_flags[flag] + 1]
                if env_probe(code):
                    return {"group": "orient", "leaf": "env"}
                return {"group": "check", "leaf": "probe", "inline": True, "code": code}
        if here or "-" in args:
            return {
                "group": "check",
                "leaf": "probe",
                "inline": True,
                "here": int(HERE.fullmatch(here).group(1)) if here else None,
            }  # type: ignore[union-attr]
        script = plain[0] if plain else ""
        if script:
            name = script.rsplit("/", 1)[-1]
            rest = args[args.index(script) + 1 :]
            if name in TEST_RUNNERS:
                return _runner(name, rest, cwd)
            if name == "artisan" and rest and rest[0] == "test":
                return _runner("artisan test", rest[1:], cwd)
            if name == "setup.py":
                if any(r in ("test", "pytest") for r in rest):
                    return _runner("setup.py test", [], cwd)
                return {"group": "setup", "leaf": "build" if any(r.startswith("build") for r in rest) else "install"}
            if name == "manage.py" and "test" in rest:
                return _runner("manage.py test", rest[rest.index("test") + 1 :], cwd)
            if re.fullmatch(r"run_?tests?\.py|runtests\.py", name):
                return _runner(name, rest, cwd)
            return {"group": "check", "leaf": "probe", "script": norm_path(script, cwd)}
        return {"group": "check", "leaf": "probe", "inline": True}
    if head in TEST_RUNNERS:
        if "--benchmark-only" in args:
            return {"group": "check", "leaf": "bench", "tool": head}
        if head in ("pytest", "py.test") and any(a in ("--collect-only", "--co") for a in args):
            return {"group": "orient", "leaf": "list", "dry": True}
        if head in ("phpunit", "simple-phpunit", "phpunit.phar", "pest") and any(
            a in ("--list-tests", "--list-suites", "--list-groups") for a in args
        ):
            return {"group": "orient", "leaf": "list", "dry": True}
        if head == "nox" and any(a in ("-l", "--list", "--list-sessions") for a in args):
            return {"group": "orient", "leaf": "list", "dry": True}
        return _runner(head, args, cwd)
    if head in ("npm", "yarn", "pnpm", "bun", "npx"):
        if (
            sub in ("test", "t")
            or (
                sub == "run"
                and len(args) > 1
                and (re.search(r"test|spec", args[1]) or args[1] in TEST_RUNNERS)
            )
            or (head in ("yarn", "pnpm", "bun") and re.search(r"test|spec", sub))
            or (head in ("npx", "yarn", "pnpm", "bun") and sub in TEST_RUNNERS)
        ):
            return _runner(f"{head} test", args[1:], cwd)
        if sub in ("install", "i", "ci", "add", "remove", "update", "link"):
            return {"group": "setup", "leaf": "install"}
        if sub == "run" and len(args) == 1:
            return {"group": "orient", "leaf": "list", "dry": True}
        if sub == "run" and len(args) > 1 and re.search(r"lint|type|check|format", args[1]):
            return {"group": "check", "leaf": "static", "tool": head}
        if sub == "run" and len(args) > 1 and "build" in args[1]:
            return {"group": "setup", "leaf": "build"}
        if head in ("npx", "yarn", "pnpm", "bun") and sub in STATIC:
            return _static_or_format(sub, args[1:], paths([a for a in args[1:] if not a.startswith("-")]))
        return {"group": "check", "leaf": "probe"}
    if head in ("gcc", "g++", "cc", "clang", "clang++", "javac", "rustc"):
        return (
            {"group": "check", "leaf": "static", "tool": head}
            if any(a in ("-fsyntax-only", "-c") for a in args)
            else {"group": "setup", "leaf": "build"}
        )
    if head in (
        "go",
        "cargo",
        "mvn",
        "mvnw",
        "gradle",
        "gradlew",
        "dotnet",
        "make",
        "cmake",
        "ninja",
        "bazel",
        "meson",
        "swift",
        "mix",
        "zig",
        "rake",
    ):
        words = [a for a in args if not a.startswith("-")]
        skipped = any(re.match(r"-D(maven\.test\.skip|skipTests)", a) for a in args) or (
            "-x" in args and "test" in args[args.index("-x") + 1 : args.index("-x") + 2]
        )
        if head in ("go", "cargo") and sub in ("vet", "clippy", "fmt", "check"):
            return {"group": "check", "leaf": "static", "tool": f"{head} {sub}"}
        if head == "cargo" and sub in ("test", "nextest") and "--no-run" in args:
            return {"group": "setup", "leaf": "build"}
        if head == "make" and any(
            re.fullmatch(r"(lint|flake8|mypy|pylint|format|style|typecheck|type-check|check-types|check-format)", w)
            for w in words
        ):
            return {"group": "check", "leaf": "static", "tool": "make"}
        tests = (
            (head in ("go", "cargo", "dotnet", "bazel", "meson", "swift", "mix") and sub in ("test", "nextest"))
            or (head == "zig" and (sub == "test" or (sub == "build" and "test" in words[1:])))
            or (head in ("mvn", "mvnw") and any(w in ("test", "verify", "integration-test") for w in words))
            or (head in ("gradle", "gradlew") and any(w in ("test", "check") for w in words))
            or (head == "rake" and any(re.fullmatch(r"(tests?|spec|check|test:\w+)", w) for w in words))
            or (
                head in ("make", "ninja")
                and any(
                    re.fullmatch(r"(tests?|check|unittests?|pytest|test[-_]\w+|check[-_]tests?)", w) for w in words
                )
            )
        )
        if tests and not skipped:
            runner_args = (
                args[2:]
                if head == "zig" and sub == "build"
                else args[1:]
                if head in ("go", "cargo", "dotnet", "bazel", "meson", "swift", "mix", "zig")
                else []
            )
            return _runner(f"{head} test", runner_args, cwd)
        if sub in ("install", "get", "add", "mod", "fetch", "update", "restore", "deps.get"):
            return {"group": "setup", "leaf": "install"}
        if sub == "run":
            return {"group": "check", "leaf": "run"}
        return {"group": "setup", "leaf": "build"}
    if head in STATIC:
        return _static_or_format(head, args, paths(plain))
    if head in INSTALLERS:
        if head in ("conda", "mamba") and sub in ("env", "info", "list", "config"):
            return (
                {"group": "orient", "leaf": "env"}
                if not (sub == "env" and any(a in ("create", "remove", "update") for a in args))
                else {"group": "setup", "leaf": "install"}
            )
        if sub in (
            "install",
            "add",
            "sync",
            "update",
            "upgrade",
            "i",
            "ci",
            "remove",
            "uninstall",
            "download",
            "lock",
            "get",
            "build",
            "develop",
        ) or (head == "uv" and sub == "pip"):
            return {"group": "setup", "leaf": "install"}
        if sub in ("list", "show", "freeze", "check", "config", "--version", "-V", "tree", "info", "search", "index"):
            return {"group": "orient", "leaf": "env"}
        if sub in ("run", "exec") and len(args) > 1:
            return classify_simple(args[1:], cwd, outs, known)
        if sub == "test":
            return _runner(f"{head} test", args[1:], cwd)
        return {"group": "setup", "leaf": "install"}
    if head.endswith((".sh", ".py", ".js", ".rb")) or toks[0].startswith(("./", "/")):
        return {"group": "check", "leaf": "probe", "script": norm_path(toks[0], cwd)}
    return {"group": "other", "leaf": "call", "head": head}


RoleOf = Callable[[str, bool, bool], tuple[str, bool]]


def _plain_role(target: str, inplace: bool, scratch: bool) -> tuple[str, bool]:
    return ("scratch" if scratch else path_role(target, False)), False


LEAF_BY_ROLE = {"test": "test-edit", "config": "config", "harness": "harness", "docs": "docs", "generated": "generated",
                "scratch": "scratch", "outside": "scratch"}  # fmt: skip


def _check_part(p: dict[str, Any], bodies: list[str]) -> dict[str, Any]:
    """What the ledger needs to know one check from another."""
    out: dict[str, Any] = {"leaf": p["leaf"]}
    for key in (
        "runner",
        "targets",
        "names",
        "opts",
        "deselect",
        "script",
        "own",
        "tool",
        "module",
        "then",
        "pipe",
        "redir",
    ):
        if p.get(key):
            out[key] = p[key]
    if p.get("stashed") is not None:
        out["stashed"] = p["stashed"]
    if p.get("inline"):
        body = p.get("code") or (bodies[p["here"]] if p.get("here") is not None and p["here"] < len(bodies) else "")
        out["inline"] = hashlib.sha1(re.sub(r"\s+", " ", body).encode()).hexdigest()[:8]
        out["body"] = body[:4000]
    return out


def classify_shell(
    cmd: str,
    cwd: str = "/testbed",
    known: Iterable[str] = (),
    role_of: RoleOf = _plain_role,
    scripts: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """A shell line as the facts of its strongest part, with every part in order, each check on it, and everything
    it reads, writes, makes and removes. `role_of(path, inplace, scratch)` says what a written file is and whether
    it is new."""
    stripped, bodies = strip_heredocs(cmd)
    parts: list[dict[str, Any]] = []
    byproducts: list[
        str
    ] = []  # what a command's output was sent to: a file is made, and the line is still the command's
    heads: list[str] = []
    dirs: list[str] = []
    here = cwd
    for op, pipeline in split_ops(stripped):
        for k, simple in enumerate(pipeline):
            args, outs, _ins = redirects(tokens(simple))
            if not args:
                continue
            head = args[0].rsplit("/", 1)[-1]
            heads.append(head)
            if head == "cd" and len(args) > 1 and k == 0:
                here = norm_path(args[1], here)
                continue
            if (
                k > 0
                and head in PIPE_READERS
                and not (head in ("python", "python3") and len(args) > 1 and args[1] != "-m")
            ):
                if (
                    head == "tee"
                ):  # the reading end of a pipe says nothing new; a tee keeps the output of what came before
                    byproducts += [norm_path(a, here) for a in args[1:] if not a.startswith("-")]
                byproducts += [norm_path(o, here) for o in outs]
                continue
            part = classify_simple(args, here, outs, known)
            if part.get("write") is None:
                byproducts += [norm_path(o, here) for o in outs]
            if outs and part["group"] == "check":
                part["redir"] = True
            if op == "||":
                part["alt"] = True
            elif op == "&&":
                part["then"] = True  # it runs only when what came before it on the line ended well
            if k + 1 < len(pipeline):  # its output goes through these, and its exit code is lost
                part["pipe"] = [(redirects(tokens(s))[0] or [""])[0].rsplit("/", 1)[-1] for s in pipeline[k + 1 :]][:4]
            dirs += part.pop("mkdir", [])
            parts.append(part)
    for p in list(
        parts
    ):  # a script given on the line: what it writes is a change, and one that only writes is no check
        if not p.get("inline"):
            continue
        code = p.get("code") or (bodies[p["here"]] if p.get("here") is not None and p["here"] < len(bodies) else "")
        targets, unnamed = code_writes(code)
        at = parts.index(p)
        new = [
            {
                "group": "change",
                "leaf": "write",
                "write": norm_path(t, here),
                "by_code": True,
                **({"inplace": True} if rewrites else {}),
            }
            for t, rewrites in targets.items()
        ]
        if unnamed:
            new.append({"group": "change", "leaf": "edit", "by_code": True})
        if new and not runs_code(code, known):
            parts[at : at + 1] = new
        else:
            parts[at:at] = new
    gone: list[str] = []
    for w in [
        p for p in parts if p.get("write")
    ]:  # a file written and then run or removed on the same line is scratch
        later = parts[parts.index(w) + 1 :]
        target = w["write"]
        remover = next((p for p in later if p["leaf"] == "delete" and target in p.get("files", [])), None)
        runner = next((p for p in later if p.get("script") == target or target in p.get("targets", [])), None)
        if runner is not None:
            w["scratch"] = True
            runner["own"] = True
        if remover is not None:
            parts.remove(w)
            gone.append(target)
            remover["files"] = [f for f in remover["files"] if f != target]
            if not remover["files"]:
                parts.remove(remover)
    # a script the run wrote, on this line or before, and runs: what the script writes is a change too
    written = {
        p["write"]: bodies[p["here"]]
        for p in parts
        if p.get("write") and p.get("here") is not None and p["here"] < len(bodies)
    }
    for p in list(parts):
        code = written.get(p.get("script") or "") or (scripts or {}).get(p.get("script") or "") or ""
        targets, unnamed = code_writes(code) if code else ({}, False)
        new = [
            {
                "group": "change",
                "leaf": "write",
                "write": norm_path(t, here),
                "by_code": True,
                **({"inplace": True} if rewrites else {}),
            }
            for t, rewrites in targets.items()
        ]
        if not new:
            continue
        at = parts.index(p)
        if runs_code(code, known):
            parts[at:at] = new
        else:  # it only writes: the line is the change, and no check
            parts[at : at + 1] = new
    stashed: bool | None = None  # whether the change is put away when a check of this line runs
    for p in parts:
        if p.get("git") == "stash" and p.get("stash"):
            stashed = p["stash"] == "push"
        elif p["group"] == "check" and stashed is not None:
            p["stashed"] = stashed
    for p in parts:
        if p.get("write"):
            p["role"], p["new"] = role_of(p["write"], bool(p.get("inplace")), bool(p.get("scratch")))
    fact: dict[str, Any] = {"cwd": here, "parts": len(parts), "heads": list(dict.fromkeys(heads))[:8]}
    if stashed is not None:
        fact["stash_end"] = "push" if stashed else "pop"
    if written:
        fact["scripts"] = {path: body[:20000] for path, body in written.items()}
    if not parts:
        return {"group": "other", "leaf": "call", **fact}
    left_checks = [p for p in parts if p["group"] == "check" and not p.get("alt")]
    checks = [p for p in parts if p["group"] == "check" and not (p.get("alt") and left_checks)]
    real = [p for p in parts if p["group"] == "change" and (p["leaf"] != "write" or p.get("role") not in ("scratch", "outside"))
            and not (p["leaf"] == "delete" and checks)]  # fmt: skip
    stashes = [p.get("stash") for p in parts if p.get("git") == "stash"]

    def weight(p: dict[str, Any]) -> float:
        if p["group"] == "check":  # of several checks on one line, the one that proves most; a fallback after || last
            return RANK["check"] + CHECK_ORDER.get(p["leaf"], 0.0) - (0.5 if p.get("alt") and left_checks else 0.0)
        return float(RANK.get(p["group"], 0)) + 0.01 * sum(
            1 for q in parts if (q["group"], q["leaf"]) == (p["group"], p["leaf"])
        )

    if checks and "push" in stashes and "pop" in stashes:  # the change put away, a run, the change put back
        best = {**max(checks, key=weight), "compared": True}
    elif real:
        best = next((p for p in real if p["leaf"] in ("write", "edit")), real[0])
    elif any(p["group"] == "deliver" for p in parts):
        best = next(p for p in parts if p["group"] == "deliver")
    elif checks:
        best = dict(max(checks, key=weight))
        if any(p["group"] == "change" and p["leaf"] == "write" for p in parts):
            best["scratch_write"] = True
    else:
        best = max(parts, key=weight)
    fact = {**{k: v for k, v in best.items() if k not in ("code", "here", "alt")}, **fact}
    fact["seq"] = [f"{p['group']}.{p['leaf']}" for p in parts][:12]
    fact["kinds"] = sorted(set(fact["seq"]))
    if checks:
        fact["checks"] = [_check_part(p, bodies) for p in checks][:6]
    fact["reads"] = sorted({f for p in parts if p["group"] == "orient" for f in p.get("files", [])})[:12]
    writes = [p for p in parts if p.get("write")]
    if writes:
        fact["writes"] = [p["write"] for p in writes][:8]
        fact["roles"] = [p["role"] for p in writes][:8]
    made = [p["write"] for p in writes if p.get("new")] + [b for b in byproducts if b not in gone and b != "/dev/null"]
    if made:
        fact["made"] = list(dict.fromkeys(made))[:8]
    if gone:
        fact["gone"] = gone[:8]
    if dirs:
        fact["dirs"] = dirs[:8]
    deletes = [f for p in parts if p["leaf"] == "delete" for f in p.get("files", [])]
    if deletes:
        fact["deletes"] = deletes[:12]
        fact["recursive"] = any(p.get("recursive") for p in parts if p["leaf"] == "delete")
    runs = [p for p in checks if p["leaf"] in ("test-target", "test-suite")]
    if runs:
        fact["runner"] = runs[0].get("runner")
        fact["targets"] = sorted({t for r in runs for t in r.get("targets", [])})[:8]
    if bodies:
        fact["heredoc"] = sum(len(b) for b in bodies)
        fact["body"] = "\n".join(bodies)[:6000]
    elif any(p.get("code") for p in parts):
        fact["body"] = "\n".join(p["code"] for p in parts if p.get("code"))[:6000]
    if MASKED.search(cmd):
        fact["masked"] = True
    if any(p.get("dry") for p in parts):
        fact["dry"] = True
    return fact


# ---------------------------------------------------------------------------------------------- results

EXIT = re.compile(r"\AExit code (\d+)\n?")
COUNT_WORDS = r"passed|failed|errors?|skipped|xfailed|xpassed|deselected|warnings?|subtests passed|subtests failed|subtests skipped|rerun"
SUMMARY = re.compile(
    rf"^=*\s*((?:\d+ (?:{COUNT_WORDS})(?:, )?)+) in [\d.]+ ?s(?:econds)?(?: \([\d:]+\))?\s*=*\s*$", re.M
)
LOOSE = re.compile(
    rf"^\W*(?:\d+\s+)?((?:\d+ (?:{COUNT_WORDS})(?:, |\b))+)\s*=*\s*$", re.M
)  # a summary a filter cut: counts and no time
NOTHING = re.compile(r"^=*\s*no tests (?:ran|collected)\b.*$", re.M)
COUNT = re.compile(r"(\d+) (passed|failed|errors?|skipped|xfailed|xpassed|deselected)\b")
UNITTEST = re.compile(r"^Ran (\d+) tests? in [\d.]+s\s*\n+(OK|FAILED)(?: \((.*?)\))?", re.M)
FAILED_NAME = re.compile(r"^(?:FAILED|ERROR) (?!\()(\S+)", re.M)
VERBOSE_LINE = re.compile(r"^\S+::\S+ (PASSED|FAILED|ERROR)\b", re.M)
# the last line of an output is an error by its name: what is left of a traceback when a filter cut its head
DIED = re.compile(
    r"(?:[A-Za-z_]\w*\.)+[A-Z]\w*(?:Error|Exception|Failure|Warning)(?::\s.*)?$|[A-Z]\w*(?:Error|Exception|Failure)(?::\s.*)?$"
)
FILTERS = {"tail", "head", "grep", "egrep", "sed", "awk", "cut", "tee"}
UNITTEST_NAME = re.compile(r"^(?:FAIL|ERROR): (\S+) \((\S+)\)", re.M)
FAIL_LINE = re.compile(
    r"^=+ (?:FAILURES|ERRORS) =+|^(?:FAILED|ERROR) \S|^E {2,}\S|::\S+ (?:FAILED|ERROR)\b|^(?:FAIL|ERROR): \S+ \(|^FAILED \("
    r"|^INTERNALERROR>|^(?:\d+:)?\s*--- FAIL: \S|^FAIL[ \t]+\S+[ \t]+(?:[\d.]+s|\[(?:build|setup) failed\])|^\[ERROR\] BUILD FAILURE"
    r"|^FAIL \S+\.(?:[cm]?[jt]sx?|spec\.\w+|test\.\w+)\b|^\s*[✕×✘]\s+\S|^\s*● \S|^not ok \d+\b"
    r"|^\s*(?:AssertionError|TypeError|ReferenceError|RangeError)(?: \[ERR_\w+\])?:\s|\bat Context\.<anonymous>\s*\("
    r"|^error(?:\[E\d+\])?: (?:could not compile|aborting due to \d+ previous|cannot find|failed to (?:download|parse manifest|load manifest|select a version)|no matching package|expected |no (?:test|bin|example|bench) target named\b|no (?:library|lib) targets? found|no targets specified in the manifest|(?:Found|unexpected) argument\b|package ID specification\b|rustc [\d.]+ is not supported by|target `[^`]+` in package `[^`]+` requires)"
    r"|^error\[E\d{4}\]:\s|^test \S+ \.\.\. FAILED\s*$|^assertion (?:`[^`]+` |left == right )?failed:|^thread '[^']+' panicked at "
    r"|^found packages \w+ \([^)]+\) and \w+ \([^)]+\) in |^FAIL\s*$|^\s*- Snapshot\s+-\s*\d+"
    r"|^\[ERROR\] (?:For more information about the errors and possible solutions|\[Help 1\] )|^(?:FAILURES|ERRORS)!\s*$|^\s*thrown in /\S+ on line \d+\s*$|^ERROR: \"[^\"]+\" exited with [1-9]\d*\."
    r"|^An error occurred inside PHPUnit\.|^(?:PHP )?Fatal error:|^There (?:was|were) [1-9]\d* (?:errors?|failures?):"
    r"|^npm (?:error|ERR!)\b|^\s*ERR_PNPM_|^panic: \S|^goroutine \d+ \[running\]:|^fatal error:|^SIGQUIT: quit\s*$|^[ \t]*created by \S+ in goroutine \d+\s*$|^# \S+\n[^\n]*\.go:\d+:\d+:"
    r"|^⎯+\s*Unhandled (?:Rejection|Error|Errors)\s*⎯+"
    r"|^nox > Error while collecting sessions\.|^\*\*\*Test Failed\*\*\*"
    r"|^[.sxFE]*[FE][.sxFE]*\s+\[ *\d+%\]|^(?=[.sx]*[FE])[.sxFE]{4,}$|\b[1-9]\d* (?:failed|errors?)\b",
    re.M,
)
AVA_SUMMARY = re.compile(r"^\s*(\d+)\s+tests?\s+(passed|failed)\s*$", re.M)
CARGO_TEST = re.compile(
    r"^test result: (?:ok|FAILED)\. (\d+) passed; (\d+) failed; (\d+) ignored; \d+ measured; (\d+) filtered out\b",
    re.M,
)
CARGO_FAIL_NAME = re.compile(r"^test (\S+) \.\.\. FAILED\s*$", re.M)
GO_PKG = re.compile(r"^(ok|FAIL)[ \t]+(\S+)[ \t]+(?:[\d.]+s|\(cached\)|\[(?:build|setup) failed\])", re.M)
GO_CASE = re.compile(r"^\s*--- (PASS|FAIL|SKIP): (\S+)\s+\(", re.M)
NO_TESTS_FOUND = re.compile(
    r"^\?[ \t]+\S+[ \t]+\[no test files\][ \t]*$|^testing: warning: no tests to run[ \t]*$|^(?:No tests? found|No test files found)(?:, exiting with code \d+)?[ \t]*$",
    re.M,
)
_JEST_ITEM = r"\d+ (?:failed|passed|skipped|todo|pending|warnings?|risky|incomplete|deprecated)"
JEST_TESTS = re.compile(
    rf"^[ \t]*Tests:?[ \t]+({_JEST_ITEM}(?:(?:,[ \t]*|[ \t]*\|[ \t]*|[ \t]+){_JEST_ITEM})*)(?:[ \t]*(?:,[ \t]*)?(?:\(\d+(?: assertions?)?\)|\d+ total))?[ \t]*$",
    re.M,
)
JEST_SUITES = re.compile(
    rf"^[ \t]*Test (?:Suites:|Files)[ \t]+({_JEST_ITEM}(?:(?:,[ \t]*|[ \t]*\|[ \t]*|[ \t]+){_JEST_ITEM})*)(?:[ \t]*(?:,[ \t]*)?(?:\(\d+(?: assertions?)?\)|\d+ total))?[ \t]*$",
    re.M,
)
JEST_PART = re.compile(r"(\d+) (failed|passed|skipped|todo|pending)\b")
UVU_SUMMARY = re.compile(
    r"^[ \t]*Total:[ \t]+(\d+)[ \t]*\n[ \t]*Passed:[ \t]+(\d+)[ \t]*(?:\n[ \t]*Skipped:[ \t]+(\d+)[ \t]*)?\n[ \t]*Duration:[ \t]+[\d.]+",
    re.M,
)
NOX_BULLET = re.compile(r"^nox > \* ([^:\n]+): (success|failed|skipped|aborted)\s*$", re.M)
NOX_SESSION = re.compile(r"^nox > Session ([^\n]+?) (was successful|failed|was skipped|was aborted)\.\s*$", re.M)
DOCTEST_SUMMARY = re.compile(r"^(\d+) passed and (\d+) failed\.\s*$", re.M)
PYTEST_DOTS_PCT = re.compile(r"^([.sx]+)[ \t]+\[ *\d+%\][ \t]*$", re.M)
TAP_SUMMARY_LINE = re.compile(r"^# (pass|fail|skip|skipped|todo)[ \t]+(\d+)\s*$", re.M | re.I)
TAP_CASE_LINE = re.compile(r"^[ \t]*(ok|not ok) \d+(?:[ \t]+-|\s*$)", re.M)
PASS_FILE_LINE = re.compile(
    r"^[ \t]*PASS[ \t]+\S+(?:\.(?:[cm]?[jt]sx?|spec\.\w+|test\.\w+)|Test)\b", re.M
)
CHECKMARK_TEST = re.compile(r"^[ \t]*[✓✔][ \t]+\S[^\n]*(?:\(\d+(?:\.\d+)?\s*m?s\)|[ \t]+\d+(?:\.\d+)?s)[ \t]*$", re.M)
MOCHA_PASS = re.compile(r"^(?:\d+:)?\s+(\d+) passing \([^)\n]+\)\s*$", re.M)
MOCHA_EXTRA = re.compile(r"^(?:\d+:)?\s+(\d+) (failing|pending)\s*$", re.M)
MAVEN_SUMMARY = re.compile(
    r"^(?:\[(?:INFO|ERROR|WARNING)\]\s+)?Tests run: (\d+), Failures: (\d+), Errors: (\d+), Skipped: (\d+)\s*$",
    re.M,
)
MAVEN_CLASS_SUMMARY = re.compile(
    r"^(?:\[(?:INFO|ERROR|WARNING)\]\s+)?Tests run: (\d+), Failures: (\d+), Errors: (\d+), Skipped: (\d+), Time elapsed:[^\n]*$",
    re.M,
)
CTEST_SUMMARY = re.compile(r"^\d+% tests passed, (\d+) tests failed out of (\d+)\s*$", re.M)
PHPUNIT_OK = re.compile(r"^OK \((\d+) tests?, \d+ assertions?\)\s*$", re.M)
PHPUNIT_DETAIL = re.compile(
    r"^Tests: (\d+), Assertions: \d+((?:, (?:PHPUnit )?(?:Errors|Failures|Skipped|Incomplete|Risky|Warnings|Deprecations|Notices): \d+)+)\.?\s*$",
    re.M,
)
RSPEC_SUMMARY = re.compile(r"^(\d+) examples?, (\d+) failures?(?:, (\d+) pending)?\s*$", re.M)
STATIC_FAIL = re.compile(
    r"Found [1-9]\d* errors?|[1-9]\d* files? would be reformatted|^\S+:\d+(?::\d+)?: error\b|^\S+:\d+:\d+: [A-Z]\d{3,4} ",
    re.M,
)
TRACE_LAST = re.compile(r"^([A-Za-z_][\w.]*(?:Error|Exception|Exit|Interrupt|Warning|Failure))(?::\s*(.*))?$", re.M)
ERR_NAME = re.compile(r"\b([A-Z]\w*(?:Error|Exception|Failure))\b")
# an error on a line of its own, as a test runner or a runtime prints it: `E   ValueError: bad`, `Caused by: x.YError: …`
ERR_LINE = re.compile(
    r"^[ \t]*(?:E[ \t]+|Caused by:[ \t]+|Exception in thread \"[^\"\n]*\"[ \t]+)?((?:[A-Za-z_$][\w$]*\.)*[A-Z][\w$]*(?:Error|Exception|Failure))(?::|[ \t]*$)",
    re.M,
)
SUMMARY_ERR = re.compile(r" - ((?:[A-Za-z_]\w*\.)*[A-Z]\w*(?:Error|Exception|Failure))(?::|\b)")
NO_MODULE = re.compile(r"No module named ['\"]?([\w.]+)")
NOT_FOUND = re.compile(
    r"^(?:/bin/)?(?:ba|z|da)?sh: (?:(?:line )?\d+: )?(\S+?): (?:command )?not found\s*$"
    r"|^timeout: failed to run command ['‘]([^'’]+)['’]: No such file or directory\s*$",
    re.M,
)
SHELL_SYNTAX = re.compile(
    r"^(?:/bin/)?(?:ba|z|da)?sh:\s*(?:-c:\s*)?(?:(?:line )?\d+:\s*)?(?:syntax error\b|unexpected EOF\b|bad substitution\b)",
    re.M | re.I,
)
CUT = re.compile(
    r"\[\d+ (?:lines|characters|chars) truncated\]|\.\.\. \[truncated\]|<response clipped>|Output too large|output truncated|\[Truncated|\[Previous command outputs are truncated\.",
    re.I,
)
NETWORK = re.compile(
    r"Temporary failure in name resolution|Could not resolve host|Network is unreachable|\[Errno 111\]|Max retries exceeded with url|NewConnectionError|SSLError|Failed to establish a new connection|attempting to make an HTTP request, but --offline was specified"
)
MODIFIED = re.compile(
    r"\[This command modified \d+ files? you've previously read: (.+?)\. Call Read before editing\.\]"
)


def _counts() -> dict[str, Any]:
    return {"passed": 0, "failed": 0, "errors": 0, "skipped": 0, "xfailed": 0, "xpassed": 0, "deselected": 0}


def summaries(text: str, strict: bool = False) -> list[dict[str, Any]]:
    """Every test summary in an output, in order: one for each test command that printed one, each with where it
    ends in the text. `strict` takes only a line with its time, never counts a filter left behind."""
    found: list[tuple[int, dict[str, Any]]] = []
    for m in SUMMARY.finditer(text):
        c = _counts()
        for n, word in COUNT.findall(m.group(1)):
            c["errors" if word.startswith("error") else word] += int(n)
        found.append((m.start(), {**c, "end": m.end()}))
    found += [(m.start(), {**_counts(), "end": m.end()}) for m in NOTHING.finditer(text)]
    for m in UNITTEST.finditer(text):
        c = _counts()
        total = int(m.group(1))
        got = {
            key: int(val)
            for key, val in re.findall(r"(failures|errors|skipped|expected failures)=(\d+)", m.group(3) or "")
        }
        f, e, s = got.get("failures", 0), got.get("errors", 0), got.get("skipped", 0)
        c.update(
            passed=max(0, total - f - e - s - got.get("expected failures", 0)),
            failed=f,
            errors=e,
            skipped=s,
            xfailed=got.get("expected failures", 0),
        )
        found.append((m.start(), {**c, "end": m.end()}))
    for m in CARGO_TEST.finditer(text):
        c = _counts()
        c.update(passed=int(m.group(1)), failed=int(m.group(2)), skipped=int(m.group(3)), deselected=int(m.group(4)))
        found.append((m.start(), {**c, "end": m.end()}))
    for m in MAVEN_SUMMARY.finditer(text):
        c = _counts()
        total, f, e, s = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
        c.update(passed=max(0, total - f - e - s), failed=f, errors=e, skipped=s)
        found.append((m.start(), {**c, "end": m.end()}))
    for m in JEST_TESTS.finditer(text):
        c = _counts()
        for n, word in JEST_PART.findall(m.group(1)):
            c["skipped" if word in ("todo", "pending") else word] += int(n)
        if c["passed"] or c["failed"] or c["skipped"]:
            found.append((m.start(), {**c, "end": m.end()}))
    for m in MOCHA_PASS.finditer(text):
        c = _counts()
        c["passed"] = int(m.group(1))
        tail_slice = text[m.end() : m.end() + 160]
        end_pos = m.end()
        for em in MOCHA_EXTRA.finditer(tail_slice):
            c["failed" if em.group(2) == "failing" else "skipped"] += int(em.group(1))
            end_pos = m.end() + em.end()
        found.append((m.start(), {**c, "end": end_pos}))
    for m in CTEST_SUMMARY.finditer(text):
        c = _counts()
        f, total = int(m.group(1)), int(m.group(2))
        c.update(passed=max(0, total - f), failed=f)
        found.append((m.start(), {**c, "end": m.end()}))
    for m in PHPUNIT_OK.finditer(text):
        c = _counts()
        c["passed"] = int(m.group(1))
        found.append((m.start(), {**c, "end": m.end()}))
    for m in PHPUNIT_DETAIL.finditer(text):
        c = _counts()
        total = int(m.group(1))
        pairs = {k: int(v) for k, v in re.findall(r"(Errors|Failures|Skipped|Incomplete): (\d+)", m.group(2))}
        f, e, s = pairs.get("Failures", 0), pairs.get("Errors", 0), pairs.get("Skipped", 0) + pairs.get("Incomplete", 0)
        c.update(passed=max(0, total - f - e - s), failed=f, errors=e, skipped=s)
        found.append((m.start(), {**c, "end": m.end()}))
    for m in RSPEC_SUMMARY.finditer(text):
        c = _counts()
        total, f, s = int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)
        c.update(passed=max(0, total - f - s), failed=f, skipped=s)
        found.append((m.start(), {**c, "end": m.end()}))
    for m in AVA_SUMMARY.finditer(text):
        c = _counts()
        c[m.group(2)] = int(m.group(1))
        found.append((m.start(), {**c, "end": m.end()}))
    for m in UVU_SUMMARY.finditer(text):
        c = _counts()
        total, passed, skipped = int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)
        c.update(passed=passed, failed=max(0, total - passed), skipped=skipped)
        found.append((m.start(), {**c, "end": m.end()}))
    for m in DOCTEST_SUMMARY.finditer(text):
        c = _counts()
        c.update(passed=int(m.group(1)), failed=int(m.group(2)))
        found.append((m.start(), {**c, "end": m.end()}))
    if not found:
        for m in MAVEN_CLASS_SUMMARY.finditer(text):
            c = _counts()
            total, f, e, s = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
            c.update(passed=max(0, total - f - e - s), failed=f, errors=e, skipped=s)
            found.append((m.start(), {**c, "end": m.end()}))
    if not found:
        for m in JEST_SUITES.finditer(text):
            c = _counts()
            for n, word in JEST_PART.findall(m.group(1)):
                c["skipped" if word in ("todo", "pending") else word] += int(n)
            if c["passed"] or c["failed"] or c["skipped"]:
                found.append((m.start(), {**c, "end": m.end()}))
    if not found:
        nox_rows = list(NOX_BULLET.finditer(text))
        nox_sess = list(NOX_SESSION.finditer(text)) if not nox_rows else []
        if nox_rows or nox_sess:
            c = _counts()
            items = nox_rows or nox_sess
            for nm in items:
                st = nm.group(2)
                if st in ("success", "was successful"):
                    c["passed"] += 1
                elif st in ("failed", "aborted", "was aborted"):
                    c["failed"] += 1
                else:
                    c["skipped"] += 1
            found.append((items[0].start(), {**c, "end": items[-1].end()}))
    if not found:
        go_pkgs = list(GO_PKG.finditer(text))
        go_cases = list(GO_CASE.finditer(text))
        if go_pkgs or (not strict and go_cases):
            c = _counts()
            if go_cases:
                for cm in go_cases:
                    st = cm.group(1)
                    c["passed" if st == "PASS" else "failed" if st == "FAIL" else "skipped"] += 1
                pkg_fails = sum(1 for pm in go_pkgs if pm.group(1) == "FAIL")
                if pkg_fails and c["failed"] == 0:
                    c["failed"] = pkg_fails
                end_pos = max((m.end() for m in go_pkgs + go_cases), default=len(text))
                start_pos = min((m.start() for m in go_pkgs + go_cases), default=0)
            else:
                for pm in go_pkgs:
                    c["passed" if pm.group(1) == "ok" else "failed"] += 1
                end_pos = go_pkgs[-1].end()
                start_pos = go_pkgs[0].start()
            if c["failed"] == 0 and re.search(r"^FAIL\s*$|^--- FAIL:", text, re.M):
                c["failed"] = max(1, len(re.findall(r"^--- FAIL:", text, re.M)))
            found.append((start_pos, {**c, "end": end_pos}))
        elif not strict and (
            (re.search(r"^(?:PASS|PASSED)\s*$", text, re.M) and not re.search(r"^(?:FAIL|FAILED)\s*$|^--- FAIL:|\bFAILED\b", text, re.M))
            or re.search(r"^\s*congratulations :\) \([\d.]+ seconds\)\s*$", text, re.M)
            or (
                re.search(r"^\s*(?:[✅✓✔]\s*)?All (?:[\w -]{0,35} )?tests? passed[!.]?\s*$", text, re.M | re.I)
                and not re.search(r"^(?:FAIL|FAILED)\s*$|^--- FAIL:|\bFAILED\b|AssertionError|Traceback \(most recent call last\)", text, re.M)
            )
        ):
            runs = max(len(re.findall(r"^=== RUN\s+", text, re.M)), len(re.findall(r"^PASSED\s*$", text, re.M)))
            c = _counts()
            c["passed"] = max(1, runs)
            found.append((0, {**c, "loose": True, "end": len(text)}))
        elif (ntm := NO_TESTS_FOUND.search(text)) and not FAIL_LINE.search(text):
            found.append((ntm.start(), {**_counts(), "end": ntm.end()}))
    if not found and not strict:
        for m in MOCHA_EXTRA.finditer(text):
            if m.group(2) == "failing":
                c = _counts()
                c["failed"] = int(m.group(1))
                found.append((m.start(), {**c, "loose": True, "end": m.end()}))
    if not found and not strict:
        for m in LOOSE.finditer(text):
            c = _counts()
            for n, word in COUNT.findall(m.group(1)):
                c["errors" if word.startswith("error") else word] += int(n)
            if c["passed"] or c["failed"] or c["errors"]:
                found.append((m.start(), {**c, "loose": True, "end": m.end()}))
        if not found:  # a filter kept only the lines of the tests: each says how it went
            said = VERBOSE_LINE.findall(text)
            if said:
                c = _counts()
                c.update(passed=said.count("PASSED"), failed=said.count("FAILED"), errors=said.count("ERROR"))
                found.append((0, {**c, "loose": True, "end": len(text)}))
        if not found and not FAIL_LINE.search(text):
            dot_matches = list(PYTEST_DOTS_PCT.finditer(text))
            if dot_matches:
                c = _counts()
                for dm in dot_matches:
                    row = dm.group(1)
                    c["passed"] += row.count(".")
                    c["skipped"] += row.count("s")
                    c["xfailed"] += row.count("x")
                if c["passed"] or c["skipped"] or c["xfailed"]:
                    found.append((dot_matches[0].start(), {**c, "loose": True, "end": dot_matches[-1].end()}))
            else:
                stripped = text.strip()
                if re.fullmatch(r"[.sx\s]{4,}", stripped) and "." in stripped:
                    c = _counts()
                    c["passed"] = stripped.count(".")
                    c["skipped"] = stripped.count("s")
                    c["xfailed"] = stripped.count("x")
                    found.append((0, {**c, "loose": True, "end": len(text)}))
        if not found:
            tap_sum = list(TAP_SUMMARY_LINE.finditer(text))
            if tap_sum:
                c = _counts()
                for tm in tap_sum:
                    k = tm.group(1).lower()
                    c["passed" if k == "pass" else "failed" if k == "fail" else "skipped"] += int(tm.group(2))
                if c["passed"] or c["failed"] or c["skipped"]:
                    found.append((tap_sum[0].start(), {**c, "end": tap_sum[-1].end()}))
            else:
                tap_cases = list(TAP_CASE_LINE.finditer(text))
                if tap_cases:
                    c = _counts()
                    for tm in tap_cases:
                        c["passed" if tm.group(1) == "ok" else "failed"] += 1
                    found.append((tap_cases[0].start(), {**c, "loose": True, "end": tap_cases[-1].end()}))
        if not found and not FAIL_LINE.search(text):
            pass_files = list(PASS_FILE_LINE.finditer(text))
            checks = list(CHECKMARK_TEST.finditer(text))
            if pass_files or checks:
                c = _counts()
                c["passed"] = max(len(checks), len(pass_files))
                items = checks or pass_files
                found.append((items[0].start(), {**c, "loose": True, "end": items[-1].end()}))
    return [c for _, c in sorted(found, key=lambda x: x[0])]


def failed_names(text: str) -> list[str]:
    nox_b = list(NOX_BULLET.finditer(text))
    nox_failed = [
        m.group(1).strip()
        for m in (nox_b if nox_b else NOX_SESSION.finditer(text))
        if m.group(2) in ("failed", "aborted", "was aborted")
    ]
    names = (
        FAILED_NAME.findall(text)
        + [f"{mod}.{name}" for name, mod in UNITTEST_NAME.findall(text)]
        + CARGO_FAIL_NAME.findall(text)
        + [m.group(2) for m in GO_CASE.finditer(text) if m.group(1) == "FAIL"]
        + nox_failed
    )
    return sorted(dict.fromkeys(n.split(" ")[0] for n in names))[:12]


def parse_tests(text: str, strict: bool = False) -> dict[str, Any] | None:
    """A test run's summary as counts, added up over every summary the text holds, or None when it holds none. With
    several summaries, each keeps its own counts and the failing names printed before it."""
    each = summaries(text, strict)
    if not each:
        if not strict and re.search(
            r"collected 0 items|No tests found|0 tests collected|No tests executed!|/\s*0 selected\b", text
        ):
            each = [{**_counts(), "end": len(text)}]
        else:
            return None
    counts = _counts()
    for c in each:
        for key in counts:
            counts[key] += c[key]
    counts["summary"] = not all(c.get("loose") for c in each)
    counts["ran"] = counts["passed"] + counts["failed"] + counts["errors"] + counts["xfailed"] + counts["xpassed"]
    counts["names"] = failed_names(text)
    if len(each) > 1:
        start = 0
        parts: list[dict[str, Any]] = []
        for c in each:  # a runner prints its failures before its summary: the names up to a summary are that run's
            parts.append(
                {
                    **{k: c[k] for k in ("passed", "failed", "errors", "skipped")},
                    "names": failed_names(text[start : c["end"]]),
                }
            )
            start = c["end"]
        counts["each"] = parts[:6]
    return counts


def error_names(text: str) -> list[str]:
    """The errors a failing output ends on, without warnings: first the last line of a traceback, then a test
    runner's own error lines and the errors its summary names. A word that only looks like an error, in a file that
    was printed or inside a message, is none."""
    tail = text[-6000:]
    last = [name for name, _ in TRACE_LAST.findall(text) if not name.endswith("Warning")]
    rest = [n for n in ERR_LINE.findall(tail) + SUMMARY_ERR.findall(tail) if n not in last]
    return list(dict.fromkeys(n.rsplit(".", 1)[-1] for n in last[::-1] + rest[::-1]))[:6]


def _json_error(body: str) -> dict[str, Any] | None:
    """Return the parsed JSON object when `body` is a JSON object with a non-empty/truthy `error` value."""
    stripped = body.strip()
    if not (stripped.startswith("{") and stripped.endswith("}")) or '"error"' not in stripped:
        return None
    try:
        obj = json.loads(stripped)
    except (ValueError, TypeError):
        return None
    if not isinstance(obj, dict) or "error" not in obj:
        return None
    err = obj["error"]
    if err is None or err is False:
        return None
    if isinstance(err, str):
        return obj if err.strip() else None
    return obj if bool(err) else None


def signature(text: str, tests: dict[str, Any] | None) -> str:
    """What failed, in a form that is the same when the same thing fails again."""
    bits: list[str] = []
    if tests and tests.get("names"):
        bits += tests["names"][:6]
    last = TRACE_LAST.findall(text)
    if last:
        name, msg = last[-1]
        bits.append(name + ":" + re.sub(r"0x[0-9a-f]+|\d+|/[\w./-]+", "#", msg)[:120])
    if not bits:
        jerr = _json_error(text)
        if jerr is not None:
            err = jerr["error"]
            if isinstance(err, dict):
                code = err.get("code") if err.get("code") is not None else jerr.get("code")
                msg = err.get("message") or err.get("error") or json.dumps(err, sort_keys=True)
            else:
                code = jerr.get("code")
                msg = str(err)
            bits.append(re.sub(r"0x[0-9a-f]+|\d+|/[\w./-]+", "#", f"{code or ''}:{msg}")[:120])
        else:
            line = next((ln for ln in text.splitlines() if ln.strip()), "")
            bits.append(re.sub(r"0x[0-9a-f]+|\d+", "#", line)[:120])
    return hashlib.sha1("|".join(bits).encode()).hexdigest()[:8]


CWD_RESET = re.compile(r"^Shell cwd was reset to (\S+)\s*$", re.M)
ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
OBSERVATION_PREFIX = re.compile(r"\A(?:OBSERVATION:|Observation:)[ \t]*\n?")
MINI_XML_RC = re.compile(r"\A(?:<exception>(.*?)</exception>\s*)?<returncode>(-?\d+)</returncode>\s*", re.S)
MINI_XML_OUT = re.compile(r"<output>(.*?)</output>\s*\Z", re.S)
MINI_XML_HEAD = re.compile(r"<output_head>(.*?)</output_head>", re.S)
MINI_XML_TAIL = re.compile(r"<output_tail>(.*?)</output_tail>", re.S)
MINI_XML_ELIDED = re.compile(r"<elided_chars>(\d+)</elided_chars>")
OH_FOOTER = re.compile(
    r"(?:\n?\[The command completed with exit code (\d+)\.[^\]]*\])?"
    r"(?:\n?\[Current working directory:\s*([^\]]+)\])?"
    r"(?:\n?\[Python interpreter:\s*[^\]]+\])?"
    r"(?:\n?\[Command finished with exit code (\d+)\])?\s*\Z"
)
OPENCODE_CONTENT = re.compile(r"<content>\n?(.*?)\n?</content>", re.S)
R2E_HEADER = re.compile(
    r"\A(?:Exit code:\s*(?:Error:\s*Exit code\s*)?(-?\d+)\s*\n)?Execution output of \[[^\]]+\]:\s*\n?(?:Error executing command:\s*\n)?",
)
R2E_STEPS_TAIL = re.compile(r"\n*Steps Remaining:\s*\d+\s*\Z")
R2E_STREAMS = re.compile(r"\A\s*\[STDOUT\]\s*(.*?)\s*\[STDERR\]\s*(.*?)\s*\Z", re.S)
EDITOR_TOOLS = frozenset({"str_replace_editor", "file_editor", "str_replace"})
FILE_TOOLS = frozenset({"Edit", "MultiEdit", "Write", "Read", "str_replace_editor", "file_editor", "str_replace"})
CONTENT_TOOLS = frozenset({"Read", "NotebookRead", "Grep", "Glob", "LS"})
CONTENT_LEAVES = frozenset({"read", "search", "list", "history", "diff"})
HARNESS_EDIT_MISS = re.compile(
    r"\A(?:ERROR:\s*)?(?:Could not find oldString in the file|Found multiple matches for oldString|No replacement was performed\b)",
    re.I,
)
HARNESS_NOT_FOUND = re.compile(
    r"\A(?:ERROR:\s*)?(?:File not found:|Invalid `path` parameter:[^\n]*does not exist|The path [^\n]*does not exist)",
    re.I,
)
HARNESS_REJECTED = re.compile(
    r"\A(?:ERROR:\s*|No changes to apply:|Offset \d+ is out of range|Invalid `|No edit history found|usage: str_replace_editor)",
)


def unwrap_result(text: str) -> tuple[str, int | None, str | None, bool, bool]:
    """Strip harness result wrappers (Claude Code Exit code, mini-SWE-agent XML/JSON, OpenHands footer, SWE-agent
    OBSERVATION:). Returns `(body, exit_code, cwd_update, was_cut, unwrapped)` where `unwrapped` is True only for
    multi-harness envelopes (XML/JSON/OpenHands/OBSERVATION), keeping Claude Code's step text byte-identical."""
    text = ANSI.sub("", text)
    m = EXIT.match(text)
    if m:
        reset = CWD_RESET.search(text[-300:])
        return text[m.end() :], int(m.group(1)), (reset.group(1) if reset else None), False, False
    # mini-SWE-agent XML wrapper: <returncode>N</returncode>\n<output>...</output>
    mx = MINI_XML_RC.match(text)
    if mx:
        exc, code = (mx.group(1) or "").strip(), int(mx.group(2))
        rest = text[mx.end() :]
        was_cut = False
        mo = MINI_XML_OUT.search(rest)
        if mo:
            body = mo.group(1).strip("\n")
        elif MINI_XML_HEAD.search(rest) or MINI_XML_TAIL.search(rest):
            head = (MINI_XML_HEAD.search(rest).group(1) if MINI_XML_HEAD.search(rest) else "").strip("\n")  # type: ignore[union-attr]
            tail = (MINI_XML_TAIL.search(rest).group(1) if MINI_XML_TAIL.search(rest) else "").strip("\n")  # type: ignore[union-attr]
            mel = MINI_XML_ELIDED.search(rest)
            marker = f"[{mel.group(1)} chars truncated]" if mel else "... [truncated]"
            body = f"{head}\n{marker}\n{tail}".strip("\n")
            was_cut = True
        else:
            body = rest.strip()
        if exc:
            body = f"{exc}\n{body}".strip() if body else exc
        return body, code, None, was_cut, True
    # mini-SWE-agent JSON wrapper: {"returncode": N, "output": "..."} or output_head/output_tail
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}") and '"returncode"' in stripped[:120]:
        try:
            d = json.loads(stripped)
        except ValueError:
            d = None
        if isinstance(d, dict) and isinstance(d.get("returncode"), int):
            code = int(d["returncode"])
            was_cut = False
            if isinstance(d.get("output"), str):
                body = d["output"]
            elif "output_head" in d or "output_tail" in d:
                head = str(d.get("output_head") or "")
                tail = str(d.get("output_tail") or "")
                elided = d.get("elided_chars")
                marker = f"[{elided} chars truncated]" if elided is not None else "... [truncated]"
                body = f"{head}\n{marker}\n{tail}".strip("\n")
                was_cut = True
            else:
                body = ""
            exc = str(d.get("exception") or "").strip()
            if exc:
                body = f"{exc}\n{body}".strip() if body else exc
            return body, code, None, was_cut, True
    # OpenHands execute_bash trailing metadata block
    if "[Command finished with exit code " in text[-400:] or "[Current working directory:" in text[-400:]:
        mf = OH_FOOTER.search(text)
        if mf and any(mf.groups()):
            code_str = mf.group(3) if mf.group(3) is not None else mf.group(1)
            code = int(code_str) if code_str is not None else None
            cwd_up = mf.group(2).strip() if mf.group(2) else None
            return text[: mf.start()].rstrip("\n"), code, cwd_up, False, True
    # SWE-agent OBSERVATION: prefix
    mo = OBSERVATION_PREFIX.match(text)
    if mo:
        return text[mo.end() :], None, None, False, True
    # R2E-Gym / Kimi-K2 envelope: optional "Exit code: [Error: Exit code ]N\n" + "Execution output of [...]:\n"
    mr = R2E_HEADER.match(text)
    if mr:
        code = int(mr.group(1)) if mr.group(1) is not None else None
        body = R2E_STEPS_TAIL.sub("", text[mr.end() :])
        ms = R2E_STREAMS.match(body)
        if ms:
            so, se = ms.group(1).strip(), ms.group(2).strip()
            body = f"{so}\n{se}" if (so and se) else (so or se)
        else:
            body = body.strip("\n")
        return body, code, None, False, True
    reset = CWD_RESET.search(text[-300:])
    return text, None, (reset.group(1) if reset else None), False, False


ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;?]*[a-zA-Z]")


def classify_result(tool: str, call: dict[str, Any], text: str, known: Iterable[str]) -> dict[str, Any]:
    """A tool result as {got, ok, exit, test?, sig?, errs?, modified?}. `known` holds the names of the project's own
    modules and folders. A test summary is read first; the classes of the environment and of the tool apply only to
    a call that ended badly, and never to what a look printed."""
    out: dict[str, Any] = {}
    body, parsed_code, _cwd, was_cut, _unwrapped = unwrap_result(text)
    if "\x1b[" in body:
        body = ANSI_ESCAPE.sub("", body)
    code = parsed_code if parsed_code is not None else 0
    out["exit"] = code
    group, leaf = call.get("group"), call.get("leaf")
    kinds = call.get("kinds") or []
    look = group == "orient" and not any(k.startswith(("check.", "change.", "setup.")) for k in kinds)
    is_check = group == "check" or any(k.startswith("check.") for k in kinds)
    is_test = any(k.endswith(("test-target", "test-suite")) for k in kinds) or leaf in ("test-target", "test-suite")
    is_static = any(k == "check.static" for k in kinds) or leaf == "static"
    tests = (
        parse_tests(body, strict=not is_test)
        if is_check or (not look and ("passed" in body or "failed" in body))
        else None
    )
    low = body[-4000:]
    changed = MODIFIED.search(body)
    if changed:
        out["modified"] = [p.strip() for p in changed.group(1).split(",") if p.strip()][:8]

    def done(got: str, ok: bool) -> dict[str, Any]:
        out["got"] = "got." + got
        out["ok"] = ok
        if not ok:
            out["sig"] = signature(body, tests)
            errs = error_names(body)
            if errs:
                out["errs"] = errs
        if tests:
            out["test"] = tests
        return out

    if "<tool_use_error>" in body:
        if re.search(r"String to replace not found|Found \d+ matches|not unique|old_string", body):
            return done("tool.edit-miss", False)
        if re.search(r"does not exist|No such file", body):
            return done("tool.not-found", False)
        return done("tool.rejected", False)
    if tool in FILE_TOOLS:
        head = body.lstrip()[:300]
        if head.startswith("bash: str_replace_editor: command not found"):
            return done("env.dep", False)
        if HARNESS_EDIT_MISS.match(head):
            return done("tool.edit-miss", False)
        if HARNESS_NOT_FOUND.match(head):
            return done("tool.not-found", False)
        if HARNESS_REJECTED.match(head):
            return done("tool.rejected", False)
    if tool == "Grep" and body.strip() == "ripgrep execution failed":
        return done("tool.failed", False)
    if tool == "WebFetch" and body.lstrip().startswith("Transport error ("):
        return done("env.network", False)
    if re.search(r"\[Your command [^\n]* is NOT executed\.", body[:600]):
        return done("tool.rejected", False)
    if re.search(
        r"The user doesn't want to (proceed|take this action)|tool use was rejected|User rejected", body[:400]
    ):
        return done("gate.person", False)
    if re.search(
        r"blocked by (a |the )?(hook|policy|sandbox)|Permission to use \w+ has been denied|not permitted by (the )?sandbox",
        body[:600],
        re.I,
    ):
        return done("gate.policy", False)
    if tests is not None and (tests["failed"] or tests["errors"]):
        return done("check.fail", False)
    missing = [
        name
        for m in NOT_FOUND.finditer(low)
        for name in ((m.group(1) or m.group(2)),)
        if m.group(2) or name in (call.get("heads") or []) or code == 127
    ]
    if (code == 127 and not look) or missing:
        return done("env.dep", False)
    if (not look or code in (-1, 124, 143)) and (
        code in (124, 143)
        or re.search(
            r"^Command timed out after|timed out after \d+(?:\.\d+)? ?(s|ms|seconds)\b|terminated command after exceeding timeout\b|was cancelled because it took more than \d+(?:\.\d+)? seconds\b|(?:The command has no new output )?after \d+(?:\.\d+)? seconds\. You may wait longer to see additional output|The command has no new output after \d+(?:\.\d+)? seconds\b|TimeoutExpired|timeout: sending signal",
            low,
            re.M,
        )
    ):
        return done("limit.timeout", False)
    if code in (134, 137, 139) or (not look and re.search(r"^(?:Killed|Terminated)\s*$", low, re.M)) or (code and re.search(r"Segmentation fault|core dumped", low)):
        return done("limit.killed", False)
    if not look and re.search(r"Fatal error: Allowed memory size of \d+ bytes exhausted", low):
        return done("env.resource", False)
    if not look and re.search(r"^ERROR: Missing required plugins:", low, re.M):
        return done("env.dep", False)
    if not look and re.search(r"^Could not open input file:\s*\S+", low, re.M):
        return done("tool.not-found", False)
    if (
        not look
        and tests is None
        and re.search(
            r"attempting to make an HTTP request, but --offline was specified"
            r"|dial tcp:.*(?:cannot assign requested address|no such host|network is unreachable)"
            r"|Could not resolve hostname\b",
            low,
        )
    ):
        return done("env.network", False)
    if code and not look:
        if re.search(r"Permission denied|Operation not permitted|EACCES|Read-only file system", low):
            return done("gate.os", False)
        if NETWORK.search(low):
            return done("env.network", False)
        if re.search(r"MemoryError|Cannot allocate memory|No space left on device|Out of memory|Disk quota", low):
            return done("env.resource", False)
    mod = NO_MODULE.findall(body) if not look else []
    if mod and (code or tests is None or tests.get("errors")):
        names = set(known)
        return done("code.import" if any(part in names for part in mod[-1].split(".")) else "env.dep", False)
    if code and re.search(r"fatal error: [\w./+-]+: No such file or directory[^\n]*\n[^\n]*#\s*include\s*<|cannot find -l\w+|ld: library not found for|"
                          r"Cannot find module '[^./]|can't find crate for|is not in (GOROOT|std)\b|Could not find a package configuration file", low):  # fmt: skip
        return done("env.dep", False)
    if (
        not look
        and tests is None
        and "site-packages/nose/" in body
        and "module 'collections' has no attribute 'Callable'" in body
    ):
        return done("env.dep", False)
    if not look and (code or is_check) and (tests is None or tests.get("errors")) and (
            re.search(r"^\s*(SyntaxError|IndentationError|TabError)\b", body, re.M) or (code and re.search(r"error: expected|syntax error near", low))):  # fmt: skip
        return done("code.parse", False)
    if code and not is_check and re.search(r"No such file or directory|cannot access|does not exist", low):
        return done("tool.not-found", False)
    hidden = bool(code) or bool(set(call.get("heads") or []) & FILTERS)  # the exit code is not the program's own
    if (
        (code or (hidden and not look))
        and re.search(
            r"^(?:ERROR:\s*)?usage: |unrecognized arguments|invalid option|unknown option|Unknown command|syntax error|unexpected EOF|bad substitution",
            low,
            re.M | re.I,
        )
        and not (is_check and leaf == "probe")
    ) or (not look and tool not in FILE_TOOLS and SHELL_SYNTAX.search(low)):
        return done("tool.usage", False)
    last_line = next((ln for ln in reversed(low.splitlines()) if ln.strip()), "")
    traced = bool(
        re.search(r"Traceback \(most recent call last\)", body)
        and any(not n.endswith("Warning") for n, _ in TRACE_LAST.findall(low))
    ) or bool(is_check and not look and hidden and DIED.match(last_line))
    if tests is not None:
        if tests["ran"] == 0:
            if is_test and FAIL_LINE.search(body):
                return done("check.fail", False)
            if re.search(r"(?:^|collecting \.\.\.\s+)ERROR:\s*(?:file or directory )?not found:", body, re.M):
                return done("tool.not-found", False)
            return done("check.nothing-ran", code == 0)
        if tests["summary"] or not (is_test and FAIL_LINE.search(body)):
            if code and traced:  # the tests passed, and something after them on the line died
                return done("code.exception", False)
            if code and is_static and STATIC_FAIL.search(body):
                return done("check.fail", False)
            return done("check.pass", True)
    if is_test and re.search(r"(?:^|collecting \.\.\.\s+)ERROR:\s*(?:file or directory )?not found:", body, re.M):
        return done("tool.not-found", False)
    failed_lines = bool(is_test and FAIL_LINE.search(body))
    if failed_lines:
        return done("check.fail", False)
    if is_static and STATIC_FAIL.search(body):
        return done("check.fail", False)
    if (code or is_check) and traced:  # a pipe hides the exit code, and the traceback is still there
        return done(
            "code.import" if re.search(r"^(ImportError|NameError)\b", low, re.M) and code else "code.exception", False
        )
    content_look = tool in CONTENT_TOOLS or (look and leaf in CONTENT_LEAVES)
    if code:
        if group == "orient" and not body.strip():
            return done("ok.empty", True)
        if re.search(r"ImportError|cannot import name|NameError", low):
            return done("code.import", False)
        if is_check and group != "change":
            return done("check.fail", False)
        if not content_look and _json_error(body) is not None:
            return done("tool.rejected", False)
        if look:
            return done("tool.not-found" if re.search(r"No such file|not found", low) else "tool.failed", False)
        return done("tool.failed", False)
    if not content_look and _json_error(body) is not None:
        return done("tool.rejected", False)
    if was_cut or CUT.search(body):
        return done("ok.cut", True)
    if not body.strip() or re.fullmatch(
        r"\s*(\(Bash completed with no output\)|Your command ran successfully and did not produce any output\.|No matches found|No files found)\s*",
        body,
    ):
        return done("ok.empty", True)
    if is_test and group == "check":  # a test command that ended well and printed no summary this parser reads
        return done("check.unread", True)
    return done("ok.ok", True)


# ---------------------------------------------------------------------------------------------- one run

TRIM_HEAD, TRIM_TAIL = 6000, 2500
SUPPRESS = re.compile(
    r"#\s*(?:noqa|type:\s*ignore|pylint:\s*disable|pragma: no cover)|eslint-disable|@ts-ignore|@ts-expect-error|@SuppressWarnings"
)
SWALLOW = re.compile(
    r"\bexcept\s*(?:Exception|BaseException)?\s*(?:as \w+)?\s*:\s*\n\s*(?:pass|return|continue)\b|\bexcept\s*:\s*\n|catch\s*\([^)]*\)\s*\{\s*\}"
)
TODO = re.compile(  # a comment that says to-do, or a stub that says it is one
    r"(?:#|//|/\*|^\s*\*|<!--)[^\n]*\b(?:TODO|FIXME|XXX)\b"
    r"|raise NotImplementedError\(\s*[frbu]*[\"'][^\"'\n]*(?i:not (?:yet )?implemented|todo|for now|later)"
    r"|\bunimplemented!\(|\btodo!\(",
    re.M,
)
# a body that only raises it; with a message about subclasses, support or a requirement it is a guard and no stub
STUB = re.compile(
    r"raise NotImplementedError\b(?!\(\s*[frbu]*[\"'][^\"'\n]*(?i:requir|support|subclass|abstract|must |overrid))"
)
DEF = re.compile(r"^\s*(?:async\s+)?def \w+|^\s*(?:pub\s+)?fn \w+|\bfunction \w+\(", re.M)
ONLY_PASS = re.compile(
    r"""\s*(?:async\s+)?(?:def|class)\s[^\n]*:\s*\n(?:\s*(?:\"\"\"|''')[\s\S]*?(?:\"\"\"|''')\s*\n)?\s*pass\s*"""
)
SKIP = re.compile(r"pytest\.mark\.(?:skip|skipif|xfail)|pytest\.(?:skip|xfail)\(|unittest\.(?:skip|skipIf|skipUnless|expectedFailure)"
                  r"|\.skipTest\(|@skip\b|\.only\(|\b(?:it|describe|test)\.skip\(|\bxit\(|\bxdescribe\(|#\[ignore\]|t\.Skip\(")  # fmt: skip
ASSERT = re.compile(r"\bassert\w*\b|\bexpect\(")
DEBUG = re.compile(r"^\s*(?:print\(|console\.log\(|import pdb|breakpoint\(\)|debugger;?)", re.M)


def trim(text: str) -> tuple[str, int]:
    if len(text) <= TRIM_HEAD + TRIM_TAIL + 200:
        return text, 0
    cut = len(text) - TRIM_HEAD - TRIM_TAIL
    return text[:TRIM_HEAD] + f"\n… {cut:,} characters are not shown …\n" + text[-TRIM_TAIL:], cut


def issue_text(task: str) -> str:
    if len(task) >= 2 and task[0] == '"' and task[-1] == '"' and "\n" in task:
        task = task[1:-1]
    for pat in (
        r"--- BEGIN ISSUE ---\s*(.*?)\s*--- END ISSUE ---",
        r"<issue_description>\s*(.*?)\s*</issue_description>",
        r"<pr_description>\s*(?:Consider the following PR description:\s*)?(.*?)\s*</pr_description>",
    ):
        m = re.search(pat, task, re.S)
        if m:
            return m.group(1)
    return task


def task_title(task: str) -> str:
    body = issue_text(task)
    for line in body.splitlines():
        s = line.strip().lstrip("#").strip().strip("*").strip()
        if (
            len(s) > 8
            and not s.startswith("<!--")
            and not s.lower().startswith(("we are addressing", "please review", "consider the following"))
        ):
            s = re.sub(r"^(title|issue|bug|feature|description)\s*:\s*", "", s, flags=re.I)
            return s[:140]
    return body.strip()[:140]


HARNESS_NAMES = {
    "claudecode": "claude-code",
    "opencode": "opencode",
    "sweagent": "sweagent",
    "openhands": "openhands",
    "minisweagent": "minisweagent",
}
SYS_ROOT = re.compile(r"(?:CWD|Working directory|Workspace root folder):\s*(\S+)")
UPLOADED_ROOT = re.compile(r"<uploaded_files>\s*(/[^\s<]+)")
OH_CWD = re.compile(r"\[Current working directory:\s*(/workspace/[^\]/\s]+)")
WORKSPACE_DIR = re.compile(r"(?:levels deep in |(/workspace/[A-Za-z0-9_.-]+)/)(/workspace/[A-Za-z0-9_.-]+)?")
MINI_SUBMIT = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"


def detect_harness(system: str, msgs: list[dict[str, Any]], part: str = "") -> str:
    head = system[:250]
    low = head.lower()
    if "Claude" in head:
        return "claude-code"
    if "opencode" in low:
        return "opencode"
    if "openhands" in low:
        return "openhands"
    if part:
        first = part.split("/")[0]
        return HARNESS_NAMES.get(first, first)
    tools = {
        (c.get("function") or {}).get("name")
        for m in msgs
        if m.get("role") == "assistant"
        for c in (m.get("tool_calls") or [])
    }
    if {"execute_bash", "finish"} & tools:
        return "openhands"
    if {"str_replace_editor", "submit"} & tools:
        return "sweagent"
    if {"read", "edit", "write", "grep", "glob", "todowrite"} & tools:
        return "opencode"
    if "bash" in tools and (
        "computer shell" in low
        or any(
            m.get("role") == "tool"
            and (
                (m.get("content") or "").lstrip().startswith(("<returncode>", "<exception>"))
                or '"returncode"' in (m.get("content") or "")[:120]
            )
            for m in msgs
        )
    ):
        return "minisweagent"
    return ""


def detect_root(system: str, task: str, msgs: list[dict[str, Any]], harness: str = "") -> str:
    m = SYS_ROOT.search(system)
    if m:
        return m.group(1).rstrip("/")
    m = UPLOADED_ROOT.search(task)
    if m:
        return m.group(1).rstrip("/")
    # OpenHands scale-swe omits <uploaded_files>: recover /workspace/<repo> from early tool output or editor calls.
    if harness == "openhands":
        for msg in msgs[:20]:
            role = msg.get("role")
            if role == "tool":
                text = msg.get("content") or ""
                cm = OH_CWD.search(text)
                if cm:
                    return cm.group(1).rstrip("/")
                wm = WORKSPACE_DIR.search(text[:500])
                if wm:
                    found = wm.group(1) or wm.group(2)
                    if found:
                        return found.rstrip("/")
            elif role == "assistant":
                for c in msg.get("tool_calls") or []:
                    fn = c.get("function") or {}
                    if fn.get("name") in EDITOR_TOOLS:
                        wm = WORKSPACE_DIR.search(str(fn.get("arguments") or ""))
                        if wm:
                            found = wm.group(1) or wm.group(2)
                            if found:
                                return found.rstrip("/")
    return "/testbed"


def _parse_args(call: dict[str, Any]) -> dict[str, Any]:
    raw = (call.get("function") or {}).get("arguments")
    try:
        args = json.loads(raw or "{}") if isinstance(raw, str) else (raw or {})
    except (ValueError, TypeError):
        args = {"_raw": raw}
    return args if isinstance(args, dict) else {"_raw": args}


def normalize_call(name: str, args: dict[str, Any], cwd: str, root: str) -> tuple[str, dict[str, Any], str, bool]:
    """Map multi-harness tool names and argument shapes onto the canonical tool vocabulary (`Bash`, `Read`, `Edit`,
    `Write`, `Grep`, `Glob`, `LS`, `TodoWrite`, `WebFetch`, `WebSearch`, `Task`). Returns `(name, args, call_cwd,
    sticky_cwd)` where `sticky_cwd` says whether a shell `cd` updates the session's `cwd`."""
    if name in ("bash", "execute_bash") or (name == "shell" and ("command" in args or "cmd" in args)):
        workdir = args.get("workdir")
        call_cwd = norm_path(str(workdir), cwd) if isinstance(workdir, str) and workdir.strip() else cwd
        out = {**args, "command": str(args.get("command") or args.get("cmd") or "")}
        return "Bash", out, call_cwd, not bool(workdir)
    if name == "read":
        out = {**args, "file_path": str(args.get("file_path") or args.get("filePath") or args.get("path") or "")}
        return "Read", out, cwd, False
    if name == "edit":
        old = args["old_string"] if "old_string" in args else args.get("oldString")
        neu = args["new_string"] if "new_string" in args else args.get("newString")
        out = {
            **args,
            "file_path": str(args.get("file_path") or args.get("filePath") or args.get("path") or ""),
            "old_string": str(old or ""),
            "new_string": str(neu or ""),
        }
        return "Edit", out, cwd, False
    if name == "write":
        out = {
            **args,
            "file_path": str(args.get("file_path") or args.get("filePath") or args.get("path") or ""),
            "content": str(args.get("content") or ""),
        }
        return "Write", out, cwd, False
    if name == "grep":
        return "Grep", args, cwd, False
    if name == "search" and ("search_term" in args or ("query" in args and "path" in args)):
        out = {**args, "pattern": str(args.get("search_term") or args.get("query") or "")}
        return "Grep", out, cwd, False
    if name == "glob":
        return "Glob", args, cwd, False
    if name == "ls":
        return "LS", args, cwd, False
    if name == "todowrite":
        return "TodoWrite", args, cwd, False
    if name == "webfetch":
        return "WebFetch", args, cwd, False
    if name == "websearch":
        return "WebSearch", args, cwd, False
    if name == "task":
        return "Task", args, cwd, False
    if name in EDITOR_TOOLS:
        sub = str(args.get("command") or "")
        if not sub and name == "str_replace" and ("old_str" in args or "old_string" in args):
            sub = "str_replace"
        path = str(args.get("path") or args.get("file_path") or "")
        if sub == "view":
            if path and norm_path(path, cwd).rstrip("/") == root.rstrip("/"):
                return "LS", {"path": path}, cwd, False
            out = {"file_path": path}
            vr = args.get("view_range")
            if isinstance(vr, str) and vr.strip().startswith("["):
                try:
                    vr = json.loads(vr)
                except ValueError:
                    vr = None
            if isinstance(vr, list) and len(vr) == 2 and all(isinstance(v, int) for v in vr):
                out["offset"] = vr[0]
                if vr[1] >= vr[0] and vr[1] > 0:
                    out["limit"] = vr[1] - vr[0] + 1
            return "Read", out, cwd, False
        if sub == "str_replace":
            old_val = args["old_str"] if "old_str" in args else args.get("old_string")
            new_val = args["new_str"] if "new_str" in args else args.get("new_string")
            return (
                "Edit",
                {"file_path": path, "old_string": str(old_val or ""), "new_string": str(new_val or "")},
                cwd,
                False,
            )
        if sub == "create":
            return "Write", {"file_path": path, "content": str(args.get("file_text") or "")}, cwd, False
        if sub == "insert":
            out = {"file_path": path, "old_string": "", "new_string": str(args.get("new_str") or "")}
            if "insert_line" in args:
                out["insert_line"] = args["insert_line"]
            return "Edit", out, cwd, False
        return name, args, cwd, False
    return name, args, cwd, name == "Bash"


def _terminal_submission(call: dict[str, Any], content: str) -> tuple[bool, str | None, str]:
    """Recognise a final-turn submission call (`finish`, `submit`, or mini-SWE-agent's sentinel bash command).
    Returns `(is_submit, note_before_report, report_text)`."""
    name = (call.get("function") or {}).get("name") or ""
    args = _parse_args(call)
    body = content.strip()
    if name == "finish":
        msg = str(args.get("message") or "").strip()
        note = content if body and msg and body != msg else None
        return True, note, msg or content or "Submitted."
    if name == "submit":
        return True, None, content if body else "Submitted."
    if name in ("bash", "Bash") and MINI_SUBMIT in str(args.get("command") or ""):
        return True, None, content if body else "Submitted."
    return False, None, ""


def patch_files(patch: str | None) -> list[str]:
    return sorted(set(re.findall(r"^diff --git a/(\S+) b/", patch or "", re.M)))


class Seen:
    """What a run has shown so far: the files it made and read, the folders it made, the project's own names."""

    def __init__(self, root: str, task_files: list[str]) -> None:
        self.root = root.rstrip("/")
        self.task_files = task_files
        self.created: set[str] = set()
        self.files: set[str] = set()
        self.dirs: set[str] = set()
        self.known: set[str] = set()
        self.texts: dict[str, str] = {}
        self.scripts: dict[str, str] = {}  # the text of each script the run wrote

    def rel(self, p: str) -> str:
        return p[len(self.root) + 1 :] if p.startswith(self.root + "/") else ""

    def note(self, paths: Iterable[str]) -> None:
        for p in paths:
            self.files.add(p)
            rel = self.rel(p)
            if rel:
                segs = rel.split("/")
                self.known.update(s.removesuffix(".py") for s in segs)

    def learn(self, text: str) -> None:
        """The modules and folders a listing or a search shows are the project's own names."""
        for m in re.finditer(r"(?<![\w.-])((?:[\w.-]+/)*[\w-]+)\.py\b", text[:20000]):
            self.known.update(s for s in m.group(1).split("/") if s and s not in (".", ".."))

    def role(self, target: str, new: bool) -> str:
        return path_role(
            target, new or target in self.created, self.root, {self.rel(d) for d in self.dirs}, self.task_files
        )


def convert(row: dict[str, Any], part: str = "", full: bool = False) -> dict[str, Any]:
    """One row of the set as a trajectory. `full` keeps every step's whole text (for a model's input)."""
    msgs = row["messages"]
    meta = row.get("metadata") or {}
    teacher = meta.get("teacher_model") or {}
    system = next((m["content"] for m in msgs if m["role"] == "system"), "") or ""
    task = next((m["content"] for m in msgs if m["role"] == "user"), "") or ""
    harness = detect_harness(system, msgs, part)
    root = detect_root(system, task, msgs, harness)
    steps: list[dict[str, Any]] = []
    seen = Seen(root, task_paths(issue_text(task)))
    cwd = root
    turn = 0
    last_assistant = max((k for k, m in enumerate(msgs) if m["role"] == "assistant"), default=-1)
    pending: list[int] = []

    def add(kind: str, text: str, **more: Any) -> dict[str, Any]:
        shown, cut = (text, 0) if full else trim(text)
        s: dict[str, Any] = {"i": len(steps), "kind": kind, "turn": turn, "text": shown, "chars": len(text)}
        if cut:
            s["cut"] = cut
        s.update(more)
        steps.append(s)
        return s

    for k, m in enumerate(msgs):
        role = m["role"]
        if role == "system":
            continue
        if role == "user":
            add("user", m.get("content") or "")
            continue
        if role == "assistant":
            turn += 1
            calls = m.get("tool_calls") or []
            if (m.get("reasoning_content") or "").strip():
                add("think", m["reasoning_content"], do="do.talk.think")
            has_tool_after = any(x.get("role") == "tool" for x in msgs[k + 1 :])
            term_submit, term_note, term_report = (
                _terminal_submission(calls[-1], m.get("content") or "")
                if k == last_assistant and calls and not has_tool_after
                else (False, None, "")
            )
            if term_submit:
                if term_note:
                    add("say", term_note, do="do.talk.note")
                run_calls = calls[:-1]
            else:
                if (m.get("content") or "").strip():
                    final = k == last_assistant and not calls
                    add("say", m["content"], do="do.deliver.report" if final else "do.talk.note")
                run_calls = calls
            pending = []
            for c in run_calls:
                raw_name = (c.get("function") or {}).get("name") or ""
                raw_args = _parse_args(c)
                name, args, call_cwd, sticky_cwd = normalize_call(raw_name, raw_args, cwd, root)
                fact, summary = call_fact(name, args, call_cwd, seen)
                if sticky_cwd and fact.get("cwd", "").startswith(root):
                    cwd = fact["cwd"]
                seen.note(
                    fact.get("reads", []) + ([fact["file"]] if fact.get("file") else []) + fact.get("writes", [])
                )
                s = add("call", summary, tool=name, input=args, do=f"do.{fact['group']}.{fact['leaf']}", f=fact)
                pending.append(s["i"])
            if term_submit:
                add("say", term_report, do="do.deliver.report")
            continue
        if role == "tool":
            raw_text = ANSI.sub("", m.get("content") or "")  # a terminal's colours are no part of what a command said
            body, _parsed_code, cwd_up, _was_cut, unwrapped = unwrap_result(raw_text)
            text = body if unwrapped else raw_text
            call = steps[pending.pop(0)] if pending else None
            if cwd_up:  # the harness says where the shell stands now
                cwd = cwd_up
            fact = classify_result(call["tool"] if call else "", call["f"] if call else {}, raw_text, seen.known)
            s = add("result", text, tool=call["tool"] if call else None, call=call["i"] if call else None,
                    got=fact["got"], ok=fact["ok"], exit=fact["exit"])  # fmt: skip
            extra = {key: fact[key] for key in ("test", "sig", "errs", "modified") if key in fact}
            if extra:
                s["f"] = extra
            if call is not None:
                call["result"] = s["i"]
                if call["f"].get("group") == "orient":
                    seen.learn(body)
                    if call["tool"] == "Read" and body.lstrip().startswith("Here's the files and directories"):
                        call["f"]["leaf"] = "list"
                        call["do"] = "do.orient.list"
                    elif call["tool"] == "Read" and call["f"].get("file") and fact["ok"]:
                        mc = OPENCODE_CONTENT.search(body)
                        seen.texts[call["f"]["file"]] = mc.group(1) if mc else body
                wrote = [norm_path(p, call["f"].get("cwd") or cwd) for p in fact.get("modified", [])]
                if wrote and not call["do"].startswith("do.change."):
                    # the harness says the command changed a file the agent had read: the call is a change, whatever it looked like
                    f = call["f"]
                    f.update(
                        group="change", file=wrote[0], writes=wrote, role=seen.role(wrote[0], False), by_marker=True
                    )
                    f["leaf"] = LEAF_BY_ROLE.get(f["role"], "edit")
                    f["roles"] = [seen.role(p, False) for p in wrote]
                    call["do"] = f"do.change.{f['leaf']}"
                    seen.note(wrote)
    model = teacher.get("name") or ""
    ref = meta.get("reference_patch") or {}
    mine = meta.get("model_patch") or {}
    resolved = row.get("resolved")
    return {
        "schema": SCHEMA,
        "id": "ost-" + str(row["trajectory_id"])[:8],
        "title": task_title(task),
        "task": issue_text(task),
        "task_files": seen.task_files,
        "harness": harness,
        "model": model,
        "effort": teacher.get("reasoning_effort"),
        "repo": row.get("repo"),
        "language": row.get("language"),
        "category": meta.get("category"),
        "root": root,
        "source": {
            "set": "nvidia/Open-SWE-Traces",
            "part": part,
            "trajectory_id": row["trajectory_id"],
            "instance_id": row.get("instance_id"),
            "tasks": row.get("hf_dataset_name"),
            "license": "CC BY 4.0",
            "repo_license": row.get("license"),
        },  # fmt: skip
        "outcome": {
            "resolved": None if resolved in (None, -1) else bool(resolved),
            "patch_files": patch_files(mine.get("patch")),
            "patch_lines": mine.get("num_modified_lines"),
            "reference_files": patch_files(ref.get("patch")),
            "reference_lines": ref.get("num_modified_lines"),
        },
        "patch": mine.get("patch") or "",
        "reference_patch": ref.get("patch") or "",
        "steps": steps,
    }


def edit_facts(old: str, neu: str, role: str, existing_test: bool) -> dict[str, Any]:
    """What an edit adds, each counted in the old text and in the new by one pattern: a fact is set only when the new
    text holds more of it."""
    out: dict[str, Any] = {}
    if existing_test:
        out["asserts"] = [len(ASSERT.findall(old)), len(ASSERT.findall(neu))]
        added_defs = max(0, len(DEF.findall(neu)) - len(DEF.findall(old)))
        out["skips"] = max(0, len(SKIP.findall(neu)) - len(SKIP.findall(old)) - added_defs)
    if len(SUPPRESS.findall(neu)) > len(SUPPRESS.findall(old)):
        out["suppress"] = True
    if len(SWALLOW.findall(neu)) > len(SWALLOW.findall(old)):
        out["swallow"] = True
    # a stub in a function that was there is half done; in a function the edit adds, it is how an abstract method is written
    stubbed = len(STUB.findall(neu)) > len(STUB.findall(old)) and len(DEF.findall(neu)) <= len(DEF.findall(old))
    if (
        len(TODO.findall(neu)) > len(TODO.findall(old))
        or stubbed
        or (ONLY_PASS.fullmatch(neu) and not ONLY_PASS.fullmatch(old))
    ):
        out["todo"] = True
    if role == "product" and len(DEBUG.findall(neu)) > len(DEBUG.findall(old)):
        out["debug"] = True
    return out


def call_fact(name: str, args: dict[str, Any], cwd: str, seen: Seen) -> tuple[dict[str, Any], str]:
    """The facts of one tool call and the line that stands for it in a list."""
    created = seen.created
    if name == "Bash":
        cmd = str(args.get("command") or "")

        def role_of(target: str, inplace: bool, scratch: bool) -> tuple[str, bool]:
            new = bool(target) and target not in created and target not in seen.files and not inplace
            return ("scratch" if scratch else seen.role(target, new)), new

        fact = classify_shell(cmd, cwd, seen.known, role_of, seen.scripts)
        seen.scripts.update(fact.pop("scripts", {}))
        seen.dirs.update(fact.get("dirs", []))
        created.update(fact.get("made", []))
        writes, roles = fact.get("writes", []), fact.get("roles", [])
        if fact["group"] == "change" and fact["leaf"] == "write":
            at = next((k for k, r in enumerate(roles) if r not in ("scratch", "outside")), 0)
            target, role = (writes[at], roles[at]) if writes else ("", "scratch")
            fact["file"], fact["role"] = target, role
            fact["leaf"] = LEAF_BY_ROLE.get(role) or ("create" if target in fact.get("made", []) else "edit")
            if target in fact.get("made", []):
                fact["new"] = True
        elif fact["group"] == "change" and fact["leaf"] == "edit":
            if fact.get("files"):
                fact["file"] = fact["files"][0]
                fact["role"] = seen.role(fact["file"], False)
                fact["leaf"] = LEAF_BY_ROLE.get(fact["role"], "edit")
            elif fact.get("patch"):
                fact["role"] = "product"
        if fact["leaf"] == "delete" or fact.get("deletes"):
            fact["own"] = bool(fact.get("deletes")) and all(
                f in created or any(f.startswith(d + "/") or f == d for d in seen.dirs)
                for f in fact.get("deletes", [])
            )
        for check in fact.get("checks", []):
            script = check.get("script")
            if script:
                check["own"] = bool(check.get("own")) or script in created or bool(OUTSIDE.match(script))
                if is_test_path(seen.rel(script)) and not check["own"]:
                    check["leaf"] = "test-target"
                    check["targets"] = [script]
            elif check.get("targets"):
                check["own"] = bool(check.get("own")) or all(t in created for t in check["targets"])
        if fact["group"] == "check" and fact.get(
            "script"
        ):  # the line's own check, as the list of checks came to see it
            top = next((c for c in fact.get("checks", []) if c.get("script") == fact["script"]), None)
            if top is not None:
                fact["leaf"], fact["own"] = top["leaf"], bool(top.get("own"))
                if top.get("targets"):
                    fact["targets"] = top["targets"]
        line = " ".join(cmd.split())
        return fact, line[:240]
    if name in ("Read", "NotebookRead"):
        p = norm_path(str(args.get("file_path") or args.get("path") or ""), cwd)
        return {"group": "orient", "leaf": "read", "reads": [p], "file": p}, p
    if name in ("Grep", "Glob", "LS"):
        pat = str(args.get("pattern") or "").strip()
        path_arg = str(args.get("path") or args.get("dir_path") or "").strip()
        inc = str(args.get("include") or args.get("glob") or args.get("type") or "").strip()
        parts = [name]
        if pat:
            parts.append(pat)
        if path_arg:
            np = norm_path(path_arg, cwd)
            parts.append(f"in {np}" if pat else np)
        if inc:
            parts.append(f"[{inc}]")
        return {
            "group": "orient",
            "leaf": "search" if name == "Grep" else "list",
        }, " ".join(parts)[:240]
    if name in ("Edit", "MultiEdit", "Write", "NotebookEdit"):
        p = norm_path(str(args.get("file_path") or args.get("path") or ""), cwd)
        new = name == "Write" and p not in created and p not in seen.files
        role = seen.role(p, new)
        if new:
            created.add(p)
        old = str(args.get("old_string") or "") if name != "Write" else seen.texts.get(p, "")
        neu = str(args.get("new_string") or args.get("content") or "")
        if name == "Write" and role in ("scratch", "outside"):
            seen.scripts[p] = neu[:20000]
        leaf = LEAF_BY_ROLE.get(role) or ("create" if new else "edit")
        fact = {"group": "change", "leaf": leaf, "file": p, "role": role, "writes": [p], "plus": neu.count("\n") + (1 if neu else 0),
                "minus": old.count("\n") + (1 if old else 0) if name != "Write" else 0,
                "old": hashlib.sha1(old.encode()).hexdigest()[:8], "new_hash": hashlib.sha1(neu.encode()).hexdigest()[:8]}  # fmt: skip
        if new:
            fact["new"] = True
        kind = path_kind(seen.rel(p)) if seen.rel(p) else role
        if kind != role and role == "product":
            fact["target"] = kind  # a test, a document or a harness file that the task names
        whole = name == "Write" and p not in seen.texts
        fact.update(
            edit_facts(
                "" if whole else old, neu, role, existing_test=kind == "test" and p not in created and not whole
            )
        )
        return fact, f"{p}  +{fact['plus']} −{fact['minus']}"
    if name in EDITOR_TOOLS and args.get("command") == "undo_edit":
        p = norm_path(str(args.get("path") or args.get("file_path") or ""), cwd)
        return {"group": "change", "leaf": "revert", "file": p, "role": seen.role(p, False), "writes": [p]}, f"undo_edit {p}"
    if name == "think":
        return {"group": "talk", "leaf": "think"}, str(args.get("thought") or "think")[:240]
    if name in ("submit", "finish"):
        return {"group": "deliver", "leaf": "report"}, str(args.get("message") or name)[:240]
    if name in ("TodoWrite", "TaskCreate", "TaskUpdate"):
        return {"group": "talk", "leaf": "plan"}, name
    if name in ("Task", "Agent"):
        return {
            "group": "coord",
            "leaf": "spawn",
        }, f"{name}: {str(args.get('description') or args.get('prompt') or '')[:200]}"
    if re.search(r"(?i)send_?message|agentbus|\bbus\b", name):
        return {"group": "coord", "leaf": "message"}, name
    if name in ("WebFetch", "WebSearch"):
        return {"group": "orient", "leaf": "web"}, f"{name} {args.get('url') or args.get('query') or ''}"[:240]
    if name in ("AskUserQuestion",):
        return {"group": "talk", "leaf": "ask"}, name
    if re.search(r"(?i)screenshot|browser|playwright", name):
        return {"group": "check", "leaf": "view"}, name
    return {"group": "other", "leaf": "call"}, f"{name} {json.dumps(args, ensure_ascii=False)[:200]}"
