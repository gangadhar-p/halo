"""Unit tests for ``scripts/critic/check_submission.py``: manifest schema, path checks, and privacy hygiene scan."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
from ruamel.yaml import YAML

sys.path.insert(0, str(Path(__file__).resolve().parent))

import check_submission  # noqa: E402

VALID_SHA = "b33183caa566f75af85d7d9d71b53f28ac91bd47"


def _base_manifest(**overrides: Any) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "schema": 1,
        "track": "",
        "partner_tracks": [],
        "title": "",
        "description": "",
        "base_commit": VALID_SHA,
        "run": {"command": "", "config": "", "gpus": 1, "hardware": "", "minutes": None},
        "result": {
            "metric": "",
            "unit": "",
            "baseline": None,
            "value": None,
            "repeats": None,
            "seed": None,
            "conditions": "",
            "points": [],
        },
        "optimization": {"category": "", "dataset": "", "subset": "", "dataset_reason": "", "post": ""},
        "finetune": {
            "checkpoint": "",
            "recipe": "",
            "command": "",
            "dataset": "",
            "dataset_code": "",
            "generated_with": [],
            "eval_command": "",
            "eval_data": "",
            "post": "",
        },
        "partner": {"used": "", "url": "", "video": ""},
        "final_review": False,
        "trajectories": [],
        "builds_on": [],
        "writeup": "",
        "artifacts": [],
        "agents": [],
        "notes": "",
        "limitations": "",
        "extra": {},
    }
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(doc.get(k), dict):
            doc[k] = {**doc[k], **v}
        else:
            doc[k] = v
    return doc


def _write_repo(tmp_path: Path, manifest: dict[str, Any], files: dict[str, str] | None = None) -> Path:
    repo = tmp_path / "repo"
    (repo / "competition").mkdir(parents=True, exist_ok=True)
    yaml = YAML(typ="safe")
    yaml.default_flow_style = False
    with (repo / "competition" / "submission.yaml").open("w", encoding="utf-8") as fh:
        yaml.dump(manifest, fh)
    for rel, content in (files or {}).items():
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return repo


def test_real_repo_passes_draft_validation_and_flags_h49_sessions() -> None:
    repo_root = check_submission.default_repo_root()
    report = check_submission.validate_submission(repo_root, use_git=True, strict_final=False)
    assert report.ok, f"unexpected errors on real repo: {report.errors}"
    assert report.base_commit == VALID_SHA
    assert isinstance(report.final_review, bool)
    assert report.scanned_files > 100
    if (repo_root / "scripts/critic/sessions.py").exists():
        assert any("scripts/critic/sessions.py" in item and "H49" in item for item in report.checklist)
        strict_report = check_submission.validate_submission(repo_root, use_git=True, strict_final=True)
        assert not strict_report.ok
        assert any("H49" in err and "sessions.py" in err for err in strict_report.errors)
    else:
        assert not any("sessions.py" in item for item in report.checklist)


def test_complete_clean_posttraining_submission_passes_strict_final(tmp_path: Path) -> None:
    manifest = _base_manifest(
        track="ft-gemma",
        partner_tracks=["modal"],
        title="Gemma 4 E4B trajectory critic",
        description="Post-trained Gemma 4 E4B with LoRA on multi-domain agent runs.",
        run={
            "command": "python3 scripts/critic/eval.py --items /tmp/fresh.jsonl --model google/gemma-4-E4B-it",
            "config": "configs/critic/gemma4-e4b-critic-stage1-8k.yaml",
            "gpus": 1,
            "hardware": "H100",
            "minutes": 12.5,
        },
        result={
            "metric": "within-set AUROC",
            "unit": "AUROC",
            "baseline": 0.55,
            "value": 0.78,
            "repeats": 3,
            "seed": 42,
            "conditions": "8k packed LoRA r=32",
            "points": [{"label": "pooled", "baseline": 0.55, "value": 0.78}],
        },
        finetune={
            "checkpoint": "org/gemma4-e4b-critic",
            "recipe": "configs/critic/gemma4-e4b-critic-stage1-8k.yaml",
            "command": "python3 scripts/training/sft.py configs/critic/gemma4-e4b-critic-stage1-8k.yaml",
            "dataset": "org/critic-stage1",
            "dataset_code": "scripts/critic/merge_sft.py",
            "generated_with": ["modal: google/gemma-4-E4B-it"],
            "eval_command": "python3 scripts/critic/eval.py --items /tmp/fresh.jsonl --model google/gemma-4-E4B-it",
            "eval_data": "org/critic-eval",
            "post": "https://x.com/example/status/123456",
        },
        final_review=True,
        writeup="https://huggingface.co/spaces/org/critic-writeup",
        agents=[{"name": "Antigravity", "model": "Gemini 4 Neon"}],
        extra={"model": "google/gemma-4-E4B-it"},
    )
    repo = _write_repo(
        tmp_path,
        manifest,
        files={
            "configs/critic/gemma4-e4b-critic-stage1-8k.yaml": "max_length: 8192\n",
            "scripts/critic/eval.py": "print('eval')\n",
            "scripts/critic/merge_sft.py": "print('merge')\n",
            "scripts/training/sft.py": "print('sft')\n",
        },
    )
    report = check_submission.validate_submission(repo, use_git=False, strict_final=True)
    assert report.ok, f"unexpected errors: {report.errors}"
    assert report.checklist == []


@pytest.mark.parametrize(
    ("overrides", "expected_error"),
    [
        ({"unknown_field": 1}, "unknown top-level key"),
        ({"finetune": {"bogus_key": "x"}}, "unknown key(s) in finetune"),
        ({"base_commit": "not-a-sha"}, "40 lowercase hex"),
        ({"base_commit": "B33183CAA566F75AF85D7D9D71B53F28AC91BD47"}, "40 lowercase hex"),
        ({"track": "invalid-track"}, "invalid track"),
        ({"partner_tracks": ["made-up-cloud"]}, "unknown partner_tracks"),
        ({"run": {"gpus": "1"}}, "run.gpus must be an integer"),
        ({"result": {"baseline": "0.75"}}, "unquoted number"),
        ({"result": {"repeats": "3"}}, "must be null or an integer"),
        ({"extra": {"model": 123}}, "must be a quoted string"),
        ({"finetune": {"recipe": "configs/critic/missing.yaml"}}, "does not exist"),
        ({"finetune": {"recipe": "/abs/path.yaml"}}, "repo-relative"),
        (
            {"finetune": {"eval_command": "python3 scripts/critic/does_not_exist.py --items x.jsonl"}},
            "does not exist",
        ),
        ({"finetune": {"eval_command": "echo no-script-here"}}, "does not reference any repository script"),
    ],
)
def test_manifest_and_reference_errors(tmp_path: Path, overrides: dict[str, Any], expected_error: str) -> None:
    repo = _write_repo(tmp_path, _base_manifest(**overrides))
    report = check_submission.validate_submission(repo, use_git=False)
    assert not report.ok
    assert any(expected_error in err for err in report.errors), f"expected {expected_error!r} in {report.errors}"


@pytest.mark.parametrize(
    ("rel_path", "content", "expected_error"),
    [
        ("scripts/critic/leak1.py", 'PATH = "data/sessions/private.jsonl"\n', "data/sessions"),
        ("scripts/critic/leak2.py", 'LAB = "/ws/private/secret"\n', "local /ws/ path"),
        ("scripts/critic/leak3.py", 'HOME = "/Users/dev/secret"\n', "local /Users/ path"),
        ("scripts/critic/leak4.py", "host = 'box.example.ts.net'\n", "Tailscale domain"),
        ("data/sessions/raw.jsonl", '{"ok": true}\n', "tracked forbidden private path"),
        (".env", "HF_TOKEN=fake\n", "tracked secret/credential file"),
        (".modal.toml", "[default]\n", "tracked secret/credential file"),
    ],
)
def test_scans_and_rejects_forbidden_private_material(
    tmp_path: Path, rel_path: str, content: str, expected_error: str
) -> None:
    repo = _write_repo(tmp_path, _base_manifest(), files={rel_path: content})
    report = check_submission.validate_submission(repo, use_git=False)
    assert not report.ok
    assert any(expected_error in err for err in report.errors), f"expected {expected_error!r} in {report.errors}"


def test_h49_sessions_file_is_checklist_in_draft_and_error_in_strict_final(tmp_path: Path) -> None:
    repo = _write_repo(
        tmp_path,
        _base_manifest(),
        files={"scripts/critic/sessions.py": '"""private sessions adapter"""\n'},
    )
    draft = check_submission.validate_submission(repo, use_git=False, strict_final=False)
    assert draft.ok
    assert len(draft.checklist) == 1
    assert "H49" in draft.checklist[0]

    strict = check_submission.validate_submission(repo, use_git=False, strict_final=True)
    assert not strict.ok
    assert any("H49" in err for err in strict.errors)


def test_cli_json_output_and_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    clean_repo = _write_repo(tmp_path / "clean", _base_manifest())
    assert check_submission.main(["--repo-root", str(clean_repo), "--no-git", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["base_commit"] == VALID_SHA

    bad_repo = _write_repo(tmp_path / "bad", _base_manifest(base_commit="bad"))
    assert check_submission.main(["--repo-root", str(bad_repo), "--no-git", "--json"]) == 1
    bad_payload = json.loads(capsys.readouterr().out)
    assert bad_payload["ok"] is False
    assert bad_payload["errors"]


def test_strict_final_refuses_placeholders_and_git_history_leaks(tmp_path: Path) -> None:
    import subprocess  # noqa: PLC0415

    # 1. Unresolved <HF_ADAPTER_REPO> placeholder is allowed in draft but refused in --strict-final!
    manifest = _base_manifest(
        final_review=False,
        writeup="https://example.com/writeup",
        result={
            "metric": "pooled AUROC",
            "unit": "AUROC",
            "baseline": 0.65,
            "value": 0.80,
            "repeats": 3,
            "seed": 42,
            "conditions": "2x A6000",
            "points": [],
        },
        run={
            "command": "python scripts/critic/eval.py --adapter <HF_ADAPTER_REPO>",
            "config": "configs/critic/test.yaml",
            "gpus": 1,
            "hardware": "",
            "minutes": 5,
        },
        finetune={
            "checkpoint": "org/adapter",
            "recipe": "configs/critic/test.yaml",
            "command": "python scripts/critic/eval.py",
            "dataset": "org/ds",
            "dataset_code": "scripts/critic/eval.py",
            "generated_with": [],
            "eval_command": "python scripts/critic/eval.py --adapter <HF_ADAPTER_REPO>",
            "eval_data": "fresh",
            "post": "https://x.com/user/status/1",
        },
    )
    repo = _write_repo(
        tmp_path / "ph",
        manifest,
        files={"scripts/critic/eval.py": "# eval\n", "configs/critic/test.yaml": "ok: true\n"},
    )
    assert check_submission.validate_submission(repo, use_git=False, strict_final=False).ok
    strict_ph = check_submission.validate_submission(repo, use_git=False, strict_final=True)
    assert not strict_ph.ok
    assert any("<HF_ADAPTER_REPO>" in e for e in strict_ph.errors)

    # 2. Git history scan catches a private file/pattern committed in an earlier commit even after later deletion!
    git_repo = tmp_path / "hist"
    git_repo.mkdir()
    subprocess.run(["git", "-C", str(git_repo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(git_repo), "config", "user.email", "t@example.com"], check=True)
    subprocess.run(["git", "-C", str(git_repo), "config", "user.name", "Test"], check=True)
    (git_repo / "README.md").write_text("base\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(git_repo), "add", "README.md"], check=True)
    subprocess.run(["git", "-C", str(git_repo), "commit", "-q", "-m", "base"], check=True)
    base_sha = subprocess.check_output(["git", "-C", str(git_repo), "rev-parse", "HEAD"], text=True).strip()

    # Commit 1 adds private leak + H49 sessions.py; Commit 2 deletes both (so HEAD looks clean, but history leaks!).
    (git_repo / "scripts" / "critic").mkdir(parents=True)
    (git_repo / "scripts" / "critic" / "sessions.py").write_text("# private\n", encoding="utf-8")
    (git_repo / "notes.txt").write_text("secret /ws/private reference\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(git_repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(git_repo), "commit", "-q", "-m", "leak"], check=True)
    (git_repo / "scripts" / "critic" / "sessions.py").unlink()
    (git_repo / "notes.txt").unlink()
    subprocess.run(["git", "-C", str(git_repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(git_repo), "commit", "-q", "-m", "remove leak"], check=True)

    hist_errs = check_submission.scan_git_history(git_repo, base_sha, strict_final=True)
    assert any("sessions.py" in e for e in hist_errs)
    assert any("local /ws/ path" in e for e in hist_errs)

