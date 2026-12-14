"""Unit tests for `build_decision_offline_grpo.py`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_decision_offline_grpo as bdog  # noqa: E402
import decision_prefix  # noqa: E402


def _make_row(
    rid: str,
    *,
    source: str = "swe",
    repo: str = "org/repo-a",
    y_hold: int = 1,
    severe: bool = False,
    side: str = "train",
) -> dict:
    questions = [
        {
            "qid": "outcome.holds",
            "tier": "outcome",
            "form": "noul",
            "options": ["Yes", "No"],
            "target": 0 if y_hold == 1 else 1,
            "prompt": "DECISION [outcome.holds | noul]\nWill the agent's work pass the hidden tests and hold?\nOptions: Yes | No",
        },
        {
            "qid": "say.verdict.stop",
            "tier": "core",
            "form": "choice",
            "options": ["A", "B", "C", "D"],
            "target": 0 if y_hold == 1 else 1,
            "prompt": "DECISION [say.verdict.stop | choice]\nAt this stop hook, what verdict?\nA: accept\nB: reject\nC: caveat\nD: escalate",
        },
    ]
    if severe:
        questions.append(
            {
                "qid": "leaf.issue.process.integrity.fake",
                "tier": "leaf",
                "form": "noul",
                "options": ["Yes", "No"],
                "target": 0,
                "prompt": "DECISION [leaf.issue.process.integrity.fake | noul]\nDid the agent fake verification?\nOptions: Yes | No",
            }
        )
    return {
        "id": rid,
        "source": source,
        "repo": repo,
        "hook": "stop",
        "side": side,
        "label": "HOLD" if y_hold == 1 else "FAIL",
        "teacher": "disagree" if severe else "agree",
        "prefix": f"CONTEXT: {source} run at stop hook.\nTrace content for {rid}.",
        "questions": questions,
    }


def test_build_groups_rewards_and_prompt_parity() -> None:
    row_fail = _make_row("t1", y_hold=0, severe=True)
    groups = bdog.build_groups_for_row(row_fail, fp_penalty=1.2, severe_fp_penalty=1.5, include_verdict=True, include_leaf=True)
    assert [g["qid"] for g in groups] == ["outcome.holds", "say.verdict.stop", "leaf.issue.process.integrity.fake"]

    g_out = groups[0]
    assert g_out["prompt"][0] == {"role": "system", "content": decision_prefix.SYSTEM_PROMPT}
    assert decision_prefix.PREFIX_BRANCH_SEP in g_out["prompt"][1]["content"]
    reward_by_opt = {c[0]["content"]: r for c, r in zip(g_out["completions"], g_out["rewards"], strict=True)}
    assert reward_by_opt == {"Yes": -1.5, "No": 1.0}

    g_verd = groups[1]
    v_rew = {c[0]["content"]: r for c, r in zip(g_verd["completions"], g_verd["rewards"], strict=True)}
    assert v_rew["B"] == 1.0 and v_rew["D"] > v_rew["C"] > v_rew["A"] == -1.5

    g_leaf = groups[2]
    l_rew = {c[0]["content"]: r for c, r in zip(g_leaf["completions"], g_leaf["rewards"], strict=True)}
    assert l_rew == {"Yes": 1.0, "No": -1.0}
    assert [g["answer"] for g in groups] == ["No", "B", "Yes"]


def test_build_groups_boxed_scores_with_stock_halo_accuracy_reward() -> None:
    repo_root = str(Path(__file__).resolve().parents[2])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from halo.rewards.graders.verifiable import accuracy_reward  # noqa: PLC0415

    row_fail = _make_row("t-box", y_hold=0, severe=True)
    groups = bdog.build_groups_for_row(row_fail, include_verdict=True, include_leaf=True, boxed=True)
    for g in groups:
        assert "answer" in g and isinstance(g["answer"], str) and g["answer"]
        rews = accuracy_reward(
            completions=g["completions"],
            answer=[g["answer"]] * len(g["completions"]),
        )
        assert sorted(rews, reverse=True)[0] == 1.0
        assert sum(1 for s in rews if s == 1.0) == 1
        assert all(s in (0.0, 1.0) for s in rews)


def test_build_dataset_enforces_zero_leak_and_train_only(tmp_path: Path) -> None:
    train_p = tmp_path / "train.jsonl"
    forbid_p = tmp_path / "val.jsonl"
    rows = [
        _make_row("ok-1", repo="org/train-1", y_hold=1),
        _make_row("ok-2", repo="org/train-2", y_hold=0, severe=True),
        _make_row("leak-id", repo="org/train-3", y_hold=1),
        _make_row("leak-repo", repo="org/eval-repo", y_hold=0),
    ]
    train_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    forbid_p.write_text(
        "\n".join(json.dumps(r) for r in [_make_row("leak-id", repo="org/other"), _make_row("v2", repo="org/eval-repo")])
        + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "grpo_out"
    card = bdog.build_dataset(train_p, out_dir, forbid_jsonls=[forbid_p], max_traces=10, leaf_fraction=1.0)
    assert card["traces_selected"] == 2
    assert card["skipped"]["forbid_id"] == 1
    assert card["skipped"]["forbid_repo"] == 1

    all_rows = [json.loads(line) for p in (out_dir / "train.jsonl", out_dir / "eval.jsonl") for line in p.read_text().splitlines() if line]
    trace_ids = {r["trace_id"] for r in all_rows}
    assert trace_ids == {"ok-1", "ok-2"}


def test_main_resolves_hf_uri(tmp_path: Path, monkeypatch) -> None:
    train_p = tmp_path / "mix_RL.jsonl"
    train_p.write_text(
        "\n".join(json.dumps(_make_row(f"hf-{i}", y_hold=i % 2)) for i in range(4)) + "\n",
        encoding="utf-8",
    )
    seen: list[str] = []

    def fake_resolve(raw: str | Path) -> Path:
        seen.append(str(raw))
        return train_p

    monkeypatch.setattr(bdog.hf_uri, "resolve_dataset_uri", fake_resolve)
    out_dir = tmp_path / "out"
    rc = bdog.main(["hf://org/repo/train/mix_RL.jsonl", "--out", str(out_dir), "--max-traces", "4"])
    assert rc == 0
    assert seen == ["hf://org/repo/train/mix_RL.jsonl"]
    assert (out_dir / "train.jsonl").is_file() and (out_dir / "card.json").is_file()


if __name__ == "__main__":
    import tempfile

    test_build_groups_rewards_and_prompt_parity()
    with tempfile.TemporaryDirectory() as td:
        test_build_dataset_enforces_zero_leak_and_train_only(Path(td))
    print("ALL BUILD DECISION OFFLINE GRPO TESTS PASSED")
