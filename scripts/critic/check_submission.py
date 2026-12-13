"""Validate ``competition/submission.yaml`` and scan tracked files for private/forbidden material.

Checks:
1. ``competition/submission.yaml`` YAML 1.2 structure, exact allowed keys (unknown keys outside ``extra`` refused),
   and scalar/container types (including rejecting quoted numbers).
2. ``base_commit`` format (40 lowercase hex chars) and git ancestry when run inside a git checkout.
3. Referenced repo paths: ``finetune.recipe``, ``finetune.dataset_code``, ``run.config``, and scripts invoked by
   ``finetune.eval_command`` (as well as ``run.command`` / ``finetune.command`` when set).
4. Tracked-file hygiene scan for forbidden private material (``data/sessions``, local ``/ws/`` or ``/Users/`` paths,
   ``.ts.net`` domains, API keys/tokens, tracked ``.env`` / ``.modal.toml``) and H49 pre-publish checklist flagging of
   ``scripts/critic/sessions.py`` (promoted to a hard error under ``--strict-final`` or ``final_review: true``).

Examples::

    python scripts/critic/check_submission.py
    python scripts/critic/check_submission.py --json
    python scripts/critic/check_submission.py --strict-final
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError

TOP_LEVEL_KEYS = frozenset(
    {
        "schema",
        "track",
        "partner_tracks",
        "title",
        "description",
        "base_commit",
        "run",
        "result",
        "optimization",
        "finetune",
        "partner",
        "final_review",
        "trajectories",
        "builds_on",
        "writeup",
        "artifacts",
        "agents",
        "notes",
        "limitations",
        "extra",
    }
)

SECTION_KEYS: dict[str, frozenset[str]] = {
    "run": frozenset({"command", "config", "gpus", "hardware", "minutes"}),
    "result": frozenset({"metric", "unit", "baseline", "value", "repeats", "seed", "conditions", "points"}),
    "optimization": frozenset({"category", "dataset", "subset", "dataset_reason", "post"}),
    "finetune": frozenset(
        {
            "checkpoint",
            "recipe",
            "command",
            "dataset",
            "dataset_code",
            "generated_with",
            "eval_command",
            "eval_data",
            "post",
        }
    ),
    "partner": frozenset({"used", "url", "video"}),
}

VALID_PARTNER_TRACKS = frozenset({"modal", "baseten", "nebius", "openrouter", "firecrawl", "lovable", "white-circle"})
VALID_HARDWARE = frozenset({"H100", "H200", "B200", "B300", "RTX 6000 PRO"})
TRACK_RE = re.compile(r"^(?:opt|ft)-(?:gpt-oss|gemma|mistral|inkling|nemotron|hf|meta)$")
COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")

# Files that define or test these scan patterns; exempt from content regex matching only.
SELF_EXEMPT_PATHS = frozenset(
    {
        "scripts/critic/check_submission.py",
        "scripts/critic/test_check_submission.py",
    }
)

PREPUBLISH_H49_PATHS = frozenset(
    {
        "scripts/critic/sessions.py",
        "scripts/critic/test_sessions.py",
    }
)

# Strictly private / credential patterns scanned on BOTH tracked repo files AND published dataset rows.
PRIVATE_DATA_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("data/sessions", re.compile(r"data/sessions", re.IGNORECASE)),
    ("local /ws/ path", re.compile(r"(?:^|[\s\"'=(])/ws/", re.MULTILINE)),
    ("local /Users/ path", re.compile(r"(?:^|[\s\"'=(])/Users/", re.MULTILINE)),
    ("AWS account ARN", re.compile(r"\barn:aws:[a-z0-9-]+:[a-z0-9-]*:\d{12}:")),
    ("Tailscale domain", re.compile(r"\.ts\.net\b", re.IGNORECASE)),
    ("WhiteCircle API key", re.compile(r"\bw(?:cus|ceu)-(?!test-)[A-Za-z0-9_-]{16,}\b")),
    ("Modal API token", re.compile(r"\bak-[A-Za-z0-9]{16,}\b")),
)

# Full repo-hygiene pattern set (adds HF tokens for OUR tracked code/configs).
FORBIDDEN_CONTENT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = PRIVATE_DATA_PATTERNS + (
    ("HuggingFace token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
)

_MAX_TRACKED_FILE_BYTES = 10 * 1024 * 1024
UPSTREAM_ALLOWED_SYMLINKS = frozenset({".agents/skills", ".claude/skills"})
_URL_RE = re.compile(r"^https://[^\s]+$")
_X_POST_RE = re.compile(r"^https://(?:x\.com|twitter\.com)/[^\s]+/status/\d+")

_SCRIPT_PREFIXES = ("scripts/", "configs/", "competition/", "halo/")
_SCRIPT_SUFFIXES = (".py", ".sh", ".yaml", ".yml")
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_SHELL_SEPARATORS = frozenset({"&&", "||", ";", "|"})
_MAX_SCAN_BYTES = 5 * 1024 * 1024
_PLACEHOLDER_RE = re.compile(r"<[A-Z][A-Z0-9_-]{2,}>")


@dataclass
class ValidationReport:
    repo_root: str
    submission_path: str
    base_commit: str | None = None
    track: str = ""
    final_review: bool = False
    strict_final: bool = False
    scanned_files: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    checklist: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["ok"] = self.ok
        return data


def default_repo_root() -> Path:
    """Resolve the Halo checkout root containing this script."""
    return Path(__file__).resolve().parents[2]


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_repo_relative_path(
    repo_root: Path, raw_path: str, field_name: str, errors: list[str], *, allow_dir: bool = False
) -> None:
    p = Path(raw_path)
    if p.is_absolute() or ".." in p.parts:
        errors.append(f"{field_name}: must be a repo-relative path without '..', got {raw_path!r}")
        return
    resolved = repo_root / p
    exists = resolved.exists() if allow_dir else resolved.is_file()
    if not exists:
        kind = "path" if allow_dir else "file"
        errors.append(f"{field_name}: referenced {kind} does not exist: {raw_path!r}")


def extract_command_script_refs(command: str) -> list[str]:
    """Extract repo-relative script or config paths referenced in a shell command line."""
    tokens = shlex.split(command)
    refs: list[str] = []
    for tok in tokens:
        if tok in _SHELL_SEPARATORS or _ENV_ASSIGN_RE.match(tok):
            continue
        candidate = tok
        if tok.startswith("-"):
            if "=" not in tok:
                continue
            _, _, candidate = tok.partition("=")
        if not candidate or "://" in candidate or candidate.startswith(("/", "~", "$")):
            continue
        if candidate.startswith(_SCRIPT_PREFIXES) or candidate.endswith(_SCRIPT_SUFFIXES):
            # Ignore placeholders like <path> or obvious output temp targets under /tmp (already filtered)
            if "<" in candidate or ">" in candidate:
                continue
            refs.append(candidate)
    return refs


def _validate_command_scripts(
    repo_root: Path, command: str, field_name: str, errors: list[str], *, require_script_ref: bool = False
) -> None:
    try:
        refs = extract_command_script_refs(command)
    except ValueError as exc:
        errors.append(f"{field_name}: invalid shell syntax ({exc})")
        return
    if require_script_ref and not refs:
        errors.append(f"{field_name}: does not reference any repository script ({command!r})")
        return
    for ref in refs:
        # Data/output arguments like fresh.jsonl or results.json are not scripts; check .py/.sh/.yaml/.yml and known dirs
        if ref.endswith((".py", ".sh", ".yaml", ".yml")):
            _check_repo_relative_path(repo_root, ref, f"{field_name} ({ref})", errors)
        elif ref.startswith(_SCRIPT_PREFIXES):
            _check_repo_relative_path(repo_root, ref, f"{field_name} ({ref})", errors, allow_dir=True)


def _check_git_base_commit(repo_root: Path, base_commit: str, errors: list[str], warnings: list[str]) -> None:
    probe = subprocess.run(
        ["git", "-C", str(repo_root), "cat-file", "-t", base_commit],
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode != 0 or probe.stdout.strip() != "commit":
        errors.append(f"base_commit {base_commit!r} is not a commit in git history")
        return
    anc = subprocess.run(
        ["git", "-C", str(repo_root), "merge-base", "--is-ancestor", base_commit, "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if anc.returncode != 0:
        errors.append(f"base_commit {base_commit!r} is not an ancestor of HEAD")
    head = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if head.returncode == 0 and head.stdout.strip() == base_commit:
        warnings.append("HEAD equals base_commit (no submission commits on top of base_commit yet)")


def _list_tracked_files(repo_root: Path, *, use_git: bool) -> list[str]:
    if use_git:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "ls-files", "-z"],
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0:
            raw = proc.stdout.decode("utf-8", errors="surrogateescape")
            return [entry for entry in raw.split("\0") if entry]
    files: list[str] = []
    for path in sorted(repo_root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(repo_root).as_posix()
        if rel.startswith(".git/") or "/__pycache__/" in f"/{rel}" or rel.endswith(".pyc"):
            continue
        files.append(rel)
    return files


def scan_tracked_files(
    repo_root: Path,
    *,
    use_git: bool = True,
    strict_final: bool = False,
) -> tuple[int, list[str], list[str]]:
    """Scan tracked repository files for forbidden private material and H49 pre-publish exclusions.

    Returns ``(scanned_count, errors, checklist_items)``.
    """
    tracked = _list_tracked_files(repo_root, use_git=use_git)
    errors: list[str] = []
    checklist: list[str] = []
    scanned = 0

    for rel in tracked:
        posix_rel = rel.replace("\\", "/")
        parts = Path(posix_rel).parts
        name = parts[-1] if parts else posix_rel

        # Forbidden tracked paths
        if posix_rel == "data/sessions" or posix_rel.startswith("data/sessions/"):
            errors.append(f"tracked forbidden private path: {posix_rel}")
        if name in (".env", ".modal.toml", "modal.toml"):
            errors.append(f"tracked secret/credential file: {posix_rel}")

        # H49 pre-publish checklist items
        if posix_rel in PREPUBLISH_H49_PATHS:
            msg = (
                f"H49 pre-publish checklist: exclude private-session file {posix_rel!r} "
                "before pushing to the public competition fork."
            )
            checklist.append(msg)
            if strict_final:
                errors.append(msg)

        full_path = repo_root / posix_rel
        if full_path.is_symlink():
            if posix_rel not in UPSTREAM_ALLOWED_SYMLINKS:
                errors.append(f"tracked symlink is not allowed in submission: {posix_rel}")
            continue
        if not full_path.is_file():
            continue
        scanned += 1
        try:
            fsize = full_path.stat().st_size
        except OSError:
            continue
        if fsize > _MAX_TRACKED_FILE_BYTES:
            errors.append(
                f"{posix_rel}: tracked file size {fsize / (1024 * 1024):.1f} MB exceeds 10 MB submission limit"
            )
            continue
        if posix_rel in SELF_EXEMPT_PATHS:
            continue
        try:
            if fsize > _MAX_SCAN_BYTES:
                continue
            raw_bytes = full_path.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw_bytes:
            continue

        text = raw_bytes.decode("utf-8", errors="replace")
        for line_no, line in enumerate(text.splitlines(), 1):
            for label, pattern in FORBIDDEN_CONTENT_PATTERNS:
                if pattern.search(line):
                    errors.append(f"{posix_rel}:{line_no}: forbidden private material matched {label!r}")

    return scanned, errors, checklist


def scan_git_history(
    repo_root: Path,
    base_commit: str,
    *,
    strict_final: bool = False,
) -> list[str]:
    """Scan `git log base_commit..HEAD` for forbidden private paths/content that could leak when pushing a public fork."""
    errors: list[str] = []
    if not base_commit or not COMMIT_SHA_RE.match(base_commit):
        return errors
    names_proc = subprocess.run(
        ["git", "-C", str(repo_root), "log", "--name-only", "--pretty=format:", f"{base_commit}..HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if names_proc.returncode != 0:
        return errors
    touched = {ln.strip() for ln in names_proc.stdout.splitlines() if ln.strip()}
    for rel in sorted(touched & PREPUBLISH_H49_PATHS):
        if strict_final:
            errors.append(
                f"git history {base_commit[:8]}..HEAD touches H49 excluded file {rel!r} "
                "(squash onto base_commit without private files before pushing public fork)"
            )
    diff_proc = subprocess.run(
        ["git", "-C", str(repo_root), "log", "-p", "--unified=0", "--no-color", f"{base_commit}..HEAD"],
        capture_output=True,
        text=True,
        errors="replace",
        check=False,
    )
    if diff_proc.returncode != 0:
        return errors
    cur_file = ""
    reported: set[tuple[str, str]] = set()
    for line in diff_proc.stdout.splitlines():
        if line.startswith("+++ b/"):
            cur_file = line[6:].strip()
            continue
        if not line.startswith("+") or line.startswith("+++"):
            continue
        if cur_file in SELF_EXEMPT_PATHS or cur_file in PREPUBLISH_H49_PATHS:
            continue
        added = line[1:]
        for label, pat in FORBIDDEN_CONTENT_PATTERNS:
            if pat.search(added) and (cur_file, label) not in reported:
                reported.add((cur_file, label))
                errors.append(
                    f"git history {base_commit[:8]}..HEAD adds forbidden private pattern {label!r} in {cur_file!r} "
                    "(squash/rewrite history before pushing public fork)"
                )
    return errors


def validate_submission(
    repo_root: Path,
    *,
    submission_path: Path | None = None,
    use_git: bool = True,
    strict_final: bool = False,
    check_history: bool = False,
) -> ValidationReport:
    """Validate ``competition/submission.yaml`` and tracked repository hygiene."""
    root = repo_root.resolve()
    sub_path = (submission_path or (root / "competition" / "submission.yaml")).resolve()
    report = ValidationReport(
        repo_root=str(root),
        submission_path=str(sub_path),
        strict_final=strict_final,
    )

    if not sub_path.is_file():
        report.errors.append(f"submission manifest not found: {sub_path}")
        return report

    try:
        doc = YAML(typ="safe").load(sub_path)
    except YAMLError as exc:
        report.errors.append(f"YAML parse error in {sub_path.name}: {exc}")
        return report

    if not isinstance(doc, dict):
        report.errors.append("submission.yaml must parse to a YAML mapping")
        return report

    # Top-level key validation
    unknown_top = sorted(set(doc) - TOP_LEVEL_KEYS)
    missing_top = sorted(TOP_LEVEL_KEYS - set(doc))
    if unknown_top:
        report.errors.append(f"unknown top-level key(s) in submission.yaml: {unknown_top}")
    if missing_top:
        report.errors.append(f"missing top-level key(s) in submission.yaml: {missing_top}")

    # Nested section key validation
    for section, allowed in SECTION_KEYS.items():
        val = doc.get(section)
        if val is None:
            continue
        if not isinstance(val, dict):
            report.errors.append(f"section {section!r} must be a mapping")
            continue
        unknown = sorted(set(val) - allowed)
        missing = sorted(allowed - set(val))
        if unknown:
            report.errors.append(f"unknown key(s) in {section}: {unknown}")
        if missing:
            report.errors.append(f"missing key(s) in {section}: {missing}")

    # Scalar & container types
    schema = doc.get("schema")
    if not _is_int(schema) or schema != 1:
        report.errors.append(f"schema must be integer 1, got {schema!r}")

    final_review = doc.get("final_review")
    if not isinstance(final_review, bool):
        report.errors.append(f"final_review must be boolean, got {final_review!r}")
    else:
        report.final_review = final_review

    effective_strict = strict_final or report.final_review
    report.strict_final = effective_strict

    track = doc.get("track")
    if not isinstance(track, str):
        report.errors.append(f"track must be a string, got {track!r}")
    else:
        report.track = track
        if track and not TRACK_RE.match(track):
            report.errors.append(f"invalid track {track!r}: expected opt-<model> or ft-<model>")

    partner_tracks = doc.get("partner_tracks")
    if not isinstance(partner_tracks, list) or not all(isinstance(p, str) for p in partner_tracks):
        report.errors.append("partner_tracks must be a list of strings")
    else:
        bad_partners = [p for p in partner_tracks if p not in VALID_PARTNER_TRACKS]
        if bad_partners:
            report.errors.append(f"unknown partner_tracks: {bad_partners}")

    base_commit = doc.get("base_commit")
    if not isinstance(base_commit, str) or not COMMIT_SHA_RE.match(base_commit):
        report.errors.append(f"base_commit must be 40 lowercase hex chars, got {base_commit!r}")
    else:
        report.base_commit = base_commit
        if use_git and (root / ".git").exists():
            _check_git_base_commit(root, base_commit, report.errors, report.warnings)

    for str_field in ("title", "description", "writeup", "notes", "limitations"):
        val = doc.get(str_field)
        if not isinstance(val, str):
            report.errors.append(f"{str_field} must be a string, got {type(val).__name__}")

    for list_field in ("trajectories", "builds_on", "artifacts", "agents"):
        val = doc.get(list_field)
        if not isinstance(val, list):
            report.errors.append(f"{list_field} must be a list, got {type(val).__name__}")

    extra = doc.get("extra")
    if not isinstance(extra, dict):
        report.errors.append("extra must be a mapping")
    else:
        for k, v in extra.items():
            if not isinstance(k, str) or not isinstance(v, str):
                report.errors.append(f"extra[{k!r}] must be a quoted string, got {v!r}")

    # Validate run section.
    run = doc.get("run")
    if isinstance(run, dict):
        gpus = run.get("gpus")
        if not _is_int(gpus) or not (1 <= gpus <= 8):
            report.errors.append(f"run.gpus must be an integer in 1..8, got {gpus!r}")
        minutes = run.get("minutes")
        if minutes is not None and (not _is_number(minutes) or minutes <= 0):
            report.errors.append(f"run.minutes must be null or a positive number, got {minutes!r}")
        hardware = run.get("hardware")
        if not isinstance(hardware, str) or (hardware and hardware not in VALID_HARDWARE):
            report.errors.append(f"run.hardware must be '' or one of {sorted(VALID_HARDWARE)}, got {hardware!r}")
        run_config = run.get("config")
        if not isinstance(run_config, str):
            report.errors.append(f"run.config must be a string, got {run_config!r}")
        elif run_config:
            _check_repo_relative_path(root, run_config, "run.config", report.errors)
        run_cmd = run.get("command")
        if not isinstance(run_cmd, str):
            report.errors.append(f"run.command must be a string, got {run_cmd!r}")
        elif run_cmd:
            _validate_command_scripts(root, run_cmd, "run.command", report.errors)

    # Validate result section.
    result = doc.get("result")
    if isinstance(result, dict):
        for num_field in ("baseline", "value"):
            val = result.get(num_field)
            if val is not None and not _is_number(val):
                report.errors.append(f"result.{num_field} must be null or an unquoted number, got {val!r}")
        for int_field in ("repeats", "seed"):
            val = result.get(int_field)
            if val is not None and not _is_int(val):
                report.errors.append(f"result.{int_field} must be null or an integer, got {val!r}")
        points = result.get("points")
        if not isinstance(points, list):
            report.errors.append("result.points must be a list")
        else:
            for idx, pt in enumerate(points):
                if not isinstance(pt, dict) or not isinstance(pt.get("label"), str):
                    report.errors.append(f"result.points[{idx}] must be a mapping with string 'label'")
                    continue
                for k in ("baseline", "value"):
                    if k not in pt or not _is_number(pt[k]):
                        report.errors.append(f"result.points[{idx}].{k} must be an unquoted number")

    # Validate finetune section.
    finetune = doc.get("finetune")
    if isinstance(finetune, dict):
        recipe = finetune.get("recipe")
        if not isinstance(recipe, str):
            report.errors.append(f"finetune.recipe must be a string, got {recipe!r}")
        elif recipe:
            _check_repo_relative_path(root, recipe, "finetune.recipe", report.errors)

        dataset_code = finetune.get("dataset_code")
        if not isinstance(dataset_code, str):
            report.errors.append(f"finetune.dataset_code must be a string, got {dataset_code!r}")
        elif dataset_code:
            _check_repo_relative_path(root, dataset_code, "finetune.dataset_code", report.errors, allow_dir=True)

        eval_cmd = finetune.get("eval_command")
        if not isinstance(eval_cmd, str):
            report.errors.append(f"finetune.eval_command must be a string, got {eval_cmd!r}")
        elif eval_cmd:
            _validate_command_scripts(root, eval_cmd, "finetune.eval_command", report.errors, require_script_ref=True)

        train_cmd = finetune.get("command")
        if not isinstance(train_cmd, str):
            report.errors.append(f"finetune.command must be a string, got {train_cmd!r}")
        elif train_cmd:
            _validate_command_scripts(root, train_cmd, "finetune.command", report.errors)

        gen_with = finetune.get("generated_with")
        if not isinstance(gen_with, list) or not all(isinstance(g, str) for g in gen_with):
            report.errors.append("finetune.generated_with must be a list of strings")

    # Final-review completeness checks
    if effective_strict:
        for req in ("track", "title", "description", "writeup"):
            if not (isinstance(doc.get(req), str) and doc[req].strip()):
                report.errors.append(f"final_review requires non-empty {req!r}")
        if isinstance(result, dict):
            if not (isinstance(result.get("metric"), str) and result["metric"].strip()):
                report.errors.append("final_review requires non-empty 'result.metric'")
            if result.get("baseline") is None or result.get("value") is None:
                report.errors.append("final_review requires measured numeric result.baseline and result.value")
            repeats = result.get("repeats")
            if not _is_int(repeats) or repeats < 3:
                report.errors.append("final_review requires result.repeats >= 3")
        if isinstance(extra, dict) and not extra.get("model"):
            report.errors.append("final_review requires extra.model (Hub ID)")
        if report.track.startswith("ft-") and isinstance(finetune, dict):
            for req in ("checkpoint", "recipe", "command", "dataset", "eval_command", "eval_data", "post"):
                if not (isinstance(finetune.get(req), str) and finetune[req].strip()):
                    report.errors.append(f"final_review for post-training requires non-empty 'finetune.{req}'")
        for field_name, cmd_val in (
            ("run.command", run.get("command") if isinstance(run, dict) else ""),
            ("finetune.command", finetune.get("command") if isinstance(finetune, dict) else ""),
            ("finetune.eval_command", finetune.get("eval_command") if isinstance(finetune, dict) else ""),
        ):
            if isinstance(cmd_val, str):
                if (m := _PLACEHOLDER_RE.search(cmd_val)) is not None:
                    report.errors.append(f"final_review refuses unresolved placeholder {m.group(0)!r} in {field_name}")
                if "/mnt/halo" in cmd_val:
                    report.errors.append(f"final_review refuses host-specific '/mnt/halo' mount in {field_name}")
        if isinstance(finetune, dict):
            recipe_rel = finetune.get("recipe")
            if isinstance(recipe_rel, str) and recipe_rel.strip():
                recipe_p = root / recipe_rel
                if recipe_p.is_file() and "/mnt/halo" in recipe_p.read_text(encoding="utf-8", errors="replace"):
                    report.errors.append(
                        f"final_review refuses host-specific '/mnt/halo' path inside finetune.recipe ({recipe_rel!r})"
                    )
            post_val = finetune.get("post")
            if isinstance(post_val, str) and post_val.strip() and not _X_POST_RE.match(post_val.strip()):
                report.errors.append(
                    f"final_review requires finetune.post to be a valid X/Twitter status URL, got {post_val!r}"
                )
        writeup_val = doc.get("writeup")
        if isinstance(writeup_val, str) and writeup_val.strip() and not _URL_RE.match(writeup_val.strip()):
            report.errors.append(f"final_review requires writeup to be an https:// URL, got {writeup_val!r}")
        agents_val = doc.get("agents")
        if not isinstance(agents_val, list) or len(agents_val) == 0:
            report.errors.append("final_review requires non-empty 'agents' list documenting coding agents used")

    scanned, scan_errors, checklist = scan_tracked_files(root, use_git=use_git, strict_final=effective_strict)
    report.scanned_files = scanned
    report.errors.extend(scan_errors)
    report.checklist.extend(checklist)
    if (effective_strict or check_history) and use_git and report.base_commit:
        report.errors.extend(scan_git_history(root, report.base_commit, strict_final=effective_strict))
    return report


def format_report(report: ValidationReport) -> str:
    status = "OK" if report.ok else "FAIL"
    lines = [
        f"Submission check: {status}",
        f"  manifest:     {report.submission_path}",
        f"  base_commit:  {report.base_commit or '(invalid/unset)'}",
        f"  track:        {report.track or '(draft/unset)'}",
        f"  final_review: {report.final_review} (strict_final={report.strict_final})",
        f"  scanned:      {report.scanned_files} tracked file(s)",
    ]
    if report.errors:
        lines.append(f"Errors ({len(report.errors)}):")
        lines.extend(f"  - {err}" for err in report.errors)
    if report.warnings:
        lines.append(f"Warnings ({len(report.warnings)}):")
        lines.extend(f"  - {warn}" for warn in report.warnings)
    if report.checklist:
        lines.append(f"Pre-publish checklist ({len(report.checklist)}):")
        lines.extend(f"  - {item}" for item in report.checklist)
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--repo-root", type=Path, default=None, help="Repository root (defaults to this checkout)")
    parser.add_argument(
        "--submission",
        type=Path,
        default=None,
        help="Path to submission.yaml (defaults to <repo-root>/competition/submission.yaml)",
    )
    parser.add_argument(
        "--strict-final",
        action="store_true",
        help="Enforce final-submission completeness, refuse placeholders, and scan git history for H49/private leaks",
    )
    parser.add_argument(
        "--check-history",
        action="store_true",
        help="Also scan git log base_commit..HEAD for forbidden private patterns",
    )
    parser.add_argument(
        "--no-git",
        action="store_true",
        help="Skip git ancestry checks and scan files by directory walk instead of git ls-files",
    )
    parser.add_argument("--json", action="store_true", help="Print the validation report as JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    root = args.repo_root or default_repo_root()
    report = validate_submission(
        root,
        submission_path=args.submission,
        use_git=not args.no_git,
        strict_final=args.strict_final,
        check_history=args.check_history,
    )
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(format_report(report))
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
