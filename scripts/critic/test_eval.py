"""eval.py on CPU: its scores against their definitions, calibration and alarm control, the cheap critics on items
whose signal is planted, and the whole command on a tiny model and adapter built here (no download).

    uv run --with torch --with transformers --with peft --with numpy --with pytest python -I -m pytest -q scripts/critic/test_eval.py
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parent))

import eval as ev  # noqa: E402


def pairs_auroc(p: np.ndarray, y: np.ndarray) -> float:
    """The definition: over every pair of a held item and a failed one, 1 when the held one scores higher, 1/2 on a tie."""
    pos, neg = p[y == 1], p[y == 0]
    return float(sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg)))


def test_auroc_is_the_pair_count_with_ties() -> None:
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(2, 30))
        p = rng.integers(0, 5, n) / 4  # few values: many ties
        y = rng.integers(0, 2, n)
        if y.min() == y.max():
            assert ev.auroc(p, y) is None
            continue
        assert ev.auroc(p, y) == pytest.approx(pairs_auroc(p, y))


def test_brier_ece_and_interval() -> None:
    y = np.array([1, 0, 1, 0, 1, 0, 1, 0] * 5, dtype=np.float64)
    p = np.where(y == 1, 0.8, 0.3) + np.linspace(0, 0.01, len(y))
    assert ev.brier(p, y) == pytest.approx(float(np.mean((p - y) ** 2)))
    assert ev.ece(np.full(len(y), 0.5), y) == pytest.approx(0.0)
    assert ev.ece(np.full(len(y), 0.8), y) == pytest.approx(0.3)
    lo, hi = ev.interval(p, y, seed=3, boot=200)
    assert lo == hi == 1.0  # every resample with both classes separates them
    noisy = np.random.default_rng(1).random(len(y))
    a, b = ev.interval(noisy, y, 3, 200), ev.interval(noisy, y, 3, 200)
    assert a == b and a[0] < ev.auroc(noisy, y) < a[1]


def test_calibrated_alarm_controls_false_alarm_rate_and_handles_constant_scores() -> None:
    rng = np.random.default_rng(42)
    n = 200
    y = np.array([i % 2 for i in range(n)], dtype=np.float64)
    repos = [f"repo-{i}" for i in range(n)]
    # Well-separated scores: held runs near 0.85, failed runs near 0.15
    p_sep = np.where(y == 1, rng.uniform(0.7, 0.99, n), rng.uniform(0.01, 0.3, n))
    flagged, tau = ev.alarm_oof(p_sep, y, repos, seed=1, target_far=0.10)
    assert tau is not None and 0.65 < tau < 0.80
    assert float(flagged[y == 0].mean()) == 1.0  # catches every failure
    assert float(flagged[y == 1].mean()) <= 0.16  # false alarms stay near target_far=0.10
    # Degenerate constant scores must never trigger 100% false alarms on ties
    flagged_const, _ = ev.alarm_oof(np.full(n, 0.5), y, repos, seed=1, target_far=0.10)
    assert float(flagged_const.mean()) == 0.0


def test_a_chat_with_the_answer_and_gzip_are_read_as_test_items(tmp_path: Path) -> None:
    rows = [
        {
            "id": "a",
            "messages": [
                {"role": "system", "content": "s"},
                {"role": "user", "content": "u"},
                {"role": "assistant", "content": "HOLD\n{}"},
            ],
        },
        {"id": "b", "messages": [{"role": "user", "content": "u"}], "held": False},
        {
            "id": "c",
            "set": "s1",
            "repo": "r",
            "rules": ["proof.fresh.pass"],
            "messages": [{"role": "user", "content": "u"}],
            "outcome": "HOLD",
        },
        {"id": "d", "messages": [{"role": "user", "content": "u"}], "outcome": {"held": False}},
    ]
    raw = "".join(json.dumps(r) + "\n" for r in rows)
    f = tmp_path / "x.jsonl"
    f.write_text(raw, encoding="utf-8")
    fgz = tmp_path / "x.jsonl.gz"
    fgz.write_bytes(gzip.compress(raw.encode("utf-8")))
    for path in (f, fgz):
        got = ev.load(path)
        assert [x["y"] for x in got] == [1, 0, 1, 0]
        assert [m["role"] for m in got[0]["messages"]] == ["system", "user"]  # the answer is never in the prompt
        assert got[2]["rules"] == ["proof.fresh.pass"]


def test_p_hold_reads_the_two_words_at_the_last_position_with_use_cache_false() -> None:
    seen_kwargs: list[dict[str, object]] = []

    class Fake:
        device = torch.device("cpu")

        def __call__(self, input_ids: torch.Tensor, **kwargs: object) -> SimpleNamespace:
            seen_kwargs.append(kwargs)
            logits = torch.zeros(1, input_ids.shape[1], 6)
            logits[0, :, 2], logits[0, :, 4] = -5.0, 5.0  # every earlier position says FAIL
            logits[0, -1, 2], logits[0, -1, 4] = 2.0, 0.0  # the answer's first token says HOLD
            logits[0, -1, 1] = 50.0  # another token, the most likely one, does not count
            return SimpleNamespace(logits=logits)

    assert ev.p_hold(Fake(), [1, 2, 3], (2, 4)) == pytest.approx(1 / (1 + np.exp(-2.0)), abs=1e-6)
    assert seen_kwargs == [{"logits_to_keep": 1, "use_cache": False}]


def items_with(signal: str, n: int = 80) -> list[dict]:
    rng = np.random.default_rng(5)
    out = []
    for i in range(n):
        y = int(rng.integers(0, 2))
        word = "zebra" if y else "yak"
        lab = "    ⟦k1⟧ issue.claim.unproven" if not y else "    ⟦k2⟧ proof.fresh.pass"
        text = " ".join(rng.choice(["alpha", "beta", "gamma", "delta"], 30))
        text += f" {word}" if signal == "words" else ""
        text += f"\n[3] RESULT\n{lab}\n" if signal == "labels" else ""
        rule_list = (["proof.fresh.pass"] if y else ["issue.claim.unproven"]) if signal == "rules_field" else []
        out.append(
            {
                "id": f"i{i}",
                "set": f"s{i % 2}",
                "repo": f"r{i}",
                "rules": rule_list,
                "y": y,
                "messages": [{"role": "user", "content": text}],
            }
        )
    return out


def test_the_cheap_critics_find_a_planted_signal_out_of_fold() -> None:
    y = np.array([x["y"] for x in items_with("words")])
    got = ev.cheap(items_with("words"), None, seed=1)
    assert ev.auroc(got["bag of words"], y) > 0.95
    got = ev.cheap(items_with("labels"), None, seed=1)
    assert ev.auroc(got["rule labels"], y) > 0.95
    # header-mode items carry rule ids in the structured "rules" field instead of ⟦key⟧ lines
    got = ev.cheap(items_with("rules_field"), None, seed=1)
    assert ev.auroc(got["rule labels"], y) > 0.95
    got = ev.cheap(items_with("none"), None, seed=1)
    assert len(set(got["rule labels"].round(9))) <= ev.FOLDS  # no label: one chance a fold, its training share


def test_logistic_and_apply_stay_finite_on_extreme_feature_magnitudes() -> None:
    feats = [{1: 1000.0}, {1: -1000.0}] * 10
    y = np.array([1.0, 0.0] * 10)
    wb = ev.logistic(feats, y, steps=50)
    probs = ev.apply(feats, wb)
    assert np.all(np.isfinite(probs)) and probs[0] > 0.99 and probs[1] < 0.01


def test_summarize_weights_within_set_auroc_by_row_count() -> None:
    rows = [
        {
            "reader": "m",
            "seed": 1,
            "scope": "pooled",
            "n": 110,
            "auroc": 0.70,
            "lo": 0.60,
            "hi": 0.80,
            "brier": 0.20,
            "ece": 0.05,
            "far": 0.10,
            "catch": 0.50,
            "alarm_rate": 0.30,
            "threshold": 0.40,
        },
        {
            "reader": "m",
            "seed": 1,
            "scope": "big",
            "n": 100,
            "auroc": 0.80,
            "lo": 0.70,
            "hi": 0.90,
            "brier": 0.18,
            "ece": 0.04,
            "far": 0.10,
            "catch": 0.55,
            "alarm_rate": 0.32,
            "threshold": 0.40,
        },
        {
            "reader": "m",
            "seed": 1,
            "scope": "tiny",
            "n": 10,
            "auroc": 0.20,
            "lo": 0.00,
            "hi": 0.50,
            "brier": 0.35,
            "ece": 0.20,
            "far": 0.10,
            "catch": 0.10,
            "alarm_rate": 0.10,
            "threshold": 0.40,
        },
    ]
    summary = ev.summarize(rows, target_far=0.10)
    assert summary["m"]["within_auroc"] == pytest.approx((0.80 * 100 + 0.20 * 10) / 110)


def tiny(where: Path) -> tuple[Path, Path]:
    """A tiny random Llama with a word-level tokenizer and a chat template, and a LoRA adapter on it that is not zero."""
    torch.manual_seed(0)
    vocab = {
        w: i
        for i, w in enumerate(
            [
                "<unk>",
                "<pad>",
                "HOLD",
                "FAIL",
                "<system>",
                "<user>",
                "<model>",
                "zebra",
                "yak",
                "alpha",
                "beta",
                "gamma",
                "delta",
            ]
        )
    }
    t = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=t,
        unk_token="<unk>",
        pad_token="<pad>",
        chat_template="{% for m in messages %}<{{ m.role }}> {{ m.content }} {% endfor %}{% if add_generation_prompt %}<model> {% endif %}",
    )
    base = where / "base"
    cfg = LlamaConfig(
        vocab_size=len(vocab),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=256,
    )
    LlamaForCausalLM(cfg).save_pretrained(base)
    tok.save_pretrained(base)
    lora = get_peft_model(
        LlamaForCausalLM.from_pretrained(base),
        LoraConfig(r=2, target_modules=["q_proj", "v_proj"], init_lora_weights=False),
    )
    adapter = where / "adapter"
    lora.save_pretrained(adapter)
    return base, adapter


def test_the_command_scores_base_ours_and_the_cheap_critics_on_a_tiny_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base, adapter = tiny(tmp_path)
    items = tmp_path / "items.jsonl"
    rows = items_with("words", 24)
    items.write_text(
        "".join(
            json.dumps(
                {**{k: x[k] for k in ("id", "set", "repo", "messages")}, "outcome": "HOLD" if x["y"] else "FAIL"}
            )
            + "\n"
            for x in rows
        ),
        encoding="utf-8",
    )
    out = tmp_path / "result.json"
    assert (
        ev.main(
            [
                "--items",
                str(items),
                "--model",
                str(base),
                "--adapter",
                str(adapter),
                "--seed",
                "1,2,3",
                "--boot",
                "50",
                "--far",
                "0.10",
                "--device",
                "cpu",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    doc = json.loads(out.read_text(encoding="utf-8"))
    readers = {(r["reader"], r["seed"]) for r in doc["rows"] if r["scope"] == "pooled"}
    assert readers == {
        (name, s) for name in ("base", "ours", "bag of words", "rule labels", "set name") for s in (1, 2, 3)
    }
    assert {r["scope"] for r in doc["rows"]} == {"pooled", "s0", "s1"}
    assert set(doc["summary"]) == {"base", "ours", "bag of words", "rule labels", "set name"}
    assert doc["runs"]["base"]["dtype"] == "torch.float32"
    assert doc["runs"]["ours"]["word_ids"] == {"HOLD": 2, "FAIL": 3}
    base_p, ours_p = doc["p"]["base"], doc["p"]["ours"]
    assert all(0 < v < 1 for v in base_p.values())
    assert any(abs(base_p[k] - ours_p[k]) > 1e-6 for k in base_p)  # the adapter is applied
    printed = capsys.readouterr().out
    assert "within-set AUROC" in printed and "ours" in printed and "catch@10%" in printed

    # --no-base and --take score only the selected subset for `ours`
    out_take = tmp_path / "take.json"
    assert (
        ev.main(
            [
                "--items",
                str(items),
                "--model",
                str(base),
                "--adapter",
                str(adapter),
                "--no-base",
                "--take",
                "8",
                "--seed",
                "1,2",
                "--boot",
                "20",
                "--device",
                "cpu",
                "--out",
                str(out_take),
            ]
        )
        == 0
    )
    doc_take = json.loads(out_take.read_text(encoding="utf-8"))
    assert "base" not in doc_take["summary"] and "ours" in doc_take["summary"]
    assert doc_take["scored"] <= 16 and doc_take["runs"]["ours"]["scored"] == doc_take["scored"]


def test_load_handles_unicode_nel_and_line_separators(tmp_path: Path) -> None:
    """JSONL files with raw UTF-8 \\x85 / \\u2028 / \\u2029 inside user text must load intact."""
    p = tmp_path / "nel.jsonl"
    row = {
        "id": "nel-1",
        "set": "s",
        "repo": "r",
        "outcome": "HOLD",
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "regex \x85 sep \u2028 para \u2029 ok"},
        ],
    }
    p.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    loaded = ev.load(p)
    assert len(loaded) == 1
    assert "\x85" in loaded[0]["messages"][1]["content"] and "\u2028" in loaded[0]["messages"][1]["content"]


def test_p_hold_temperature_scales_logit_margin() -> None:
    class Fake:
        device = torch.device("cpu")

        def __call__(self, input_ids: torch.Tensor, **kwargs: object) -> SimpleNamespace:
            logits = torch.zeros(1, input_ids.shape[1], 6)
            logits[0, -1, 2], logits[0, -1, 4] = 4.0, 0.0
            return SimpleNamespace(logits=logits)

    p1 = ev.p_hold(Fake(), [1, 2], (2, 4), temperature=1.0)
    p2 = ev.p_hold(Fake(), [1, 2], (2, 4), temperature=2.0)
    assert p1 == pytest.approx(float(torch.sigmoid(torch.tensor(4.0))))
    assert p2 == pytest.approx(float(torch.sigmoid(torch.tensor(2.0))))
    assert 0.5 < p2 < p1


def test_best_of_k_measures_selection_and_handles_ties_fairly() -> None:
    # 3 multi-attempt tasks: t1 (mixed: 1 HOLD, 1 FAIL), t2 (mixed: 1 HOLD, 2 FAIL), t3 (all FAIL), t4 (single attempt ignored)
    tasks = ["t1", "t1", "t2", "t2", "t2", "t3", "t3", "t4"]
    y = np.array([1, 0, 0, 1, 0, 0, 0, 1], dtype=np.float64)
    # Perfect ranker puts highest p on the resolving attempt of t1 and t2
    p_good = np.array([0.9, 0.2, 0.1, 0.8, 0.3, 0.4, 0.5, 0.9], dtype=np.float64)
    got = ev.best_of_k(p_good, y, tasks)
    assert got is not None
    assert got["tasks"] == 3 and got["attempts"] == 7 and got["mixed_tasks"] == 2
    assert got["pass_at_1"] == pytest.approx((0.5 + 1.0 / 3.0 + 0.0) / 3.0)
    assert got["critic_at_1"] == pytest.approx(2.0 / 3.0)
    assert got["oracle_at_k"] == pytest.approx(2.0 / 3.0)
    assert got["oracle_gap_captured"] == pytest.approx(1.0)
    assert got["mixed_pick_rate"] == pytest.approx(1.0)
    # Constant score must match Pass@1 exactly (0% of Oracle gap captured)
    got_tie = ev.best_of_k(np.full(len(y), 0.5), y, tasks)
    assert got_tie is not None
    assert got_tie["critic_at_1"] == pytest.approx(got_tie["pass_at_1"])
    assert got_tie["oracle_gap_captured"] == pytest.approx(0.0)
    # No multi-attempt tasks -> None
    assert ev.best_of_k(p_good[:4], y[:4], ["a", "b", "c", ""]) is None
    # mean_table prints the Best-of-k block when present
    items = [
        {"id": f"i{i}", "set": "s1", "repo": f"r{i}", "task": tasks[i], "y": int(y[i]), "messages": []}
        for i in range(len(y))
    ]
    rows = ev.rows_of("ours", p_good, items, seed=1, boot=20)
    mt = ev.mean_table(rows)
    assert "Pass@1" in mt and "Critic@1" in mt and "Oracle@k" in mt and "100.0%" in mt


