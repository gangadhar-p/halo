"""Unit tests for `scripts/critic/hf_uri.py` (GPU-free)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hf_uri  # noqa: E402


def test_parse_hf_dataset_uri_variants() -> None:
    assert hf_uri.parse_hf_dataset_uri("hf://org/ds/eval/test512_v3.jsonl") == (
        "org/ds",
        "eval/test512_v3.jsonl",
        None,
    )
    assert hf_uri.parse_hf_dataset_uri("hf://datasets/org/ds/train/mix_A.jsonl") == (
        "org/ds",
        "train/mix_A.jsonl",
        None,
    )
    assert hf_uri.parse_hf_dataset_uri("hf://org/ds@v1.0/priors.json") == (
        "org/ds",
        "priors.json",
        "v1.0",
    )
    with pytest.raises(ValueError):
        hf_uri.parse_hf_dataset_uri("hf://only-org/no-file")
    with pytest.raises(ValueError):
        hf_uri.parse_hf_dataset_uri("/local/path.jsonl")


def test_derive_sibling_uri() -> None:
    assert hf_uri.derive_sibling_uri("hf://org/ds/train/mix_A.jsonl", "priors.json") == "hf://org/ds/priors.json"
    assert (
        hf_uri.derive_sibling_uri("hf://org/ds@rev1/train/mix_A.jsonl", "priors.json")
        == "hf://org/ds@rev1/priors.json"
    )
    assert hf_uri.derive_sibling_uri(Path("/tmp/data/train.jsonl"), "priors.json") == Path("/tmp/data/priors.json")


def test_resolve_local_paths_passthrough(tmp_path: Path) -> None:
    f = tmp_path / "x.jsonl"
    f.write_text("{}\n", encoding="utf-8")
    assert hf_uri.resolve_dataset_uri(f) == f
    assert hf_uri.resolve_dataset_uri(str(f)) == f
    d = tmp_path / "adapter"
    d.mkdir()
    assert hf_uri.resolve_adapter_uri(str(d)) == str(d)
    assert hf_uri.looks_like_hf_repo_id("gangadhar-payyavula/trace-critic-26b")
    assert hf_uri.looks_like_hf_repo_id("hf://gangadhar-payyavula/trace-critic-26b@w2a-svd-679")
    assert not hf_uri.looks_like_hf_repo_id("/tmp/local-adapter")


def test_resolve_adapter_uri_with_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    calls: list[tuple[str, str | None]] = []

    def fake_snapshot_download(*, repo_id: str, revision: str | None = None) -> str:
        calls.append((repo_id, revision))
        return f"/cache/{repo_id}@{revision or 'main'}"

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=fake_snapshot_download))
    out1 = hf_uri.resolve_adapter_uri("hf://gangadhar-payyavula/trace-critic-26b@w2a-svd-679")
    out2 = hf_uri.resolve_adapter_uri("gangadhar-payyavula/trace-critic-26b@w2a-svd-679")
    assert out1 == "/cache/gangadhar-payyavula/trace-critic-26b@w2a-svd-679"
    assert out2 == out1
    assert calls == [
        ("gangadhar-payyavula/trace-critic-26b", "w2a-svd-679"),
        ("gangadhar-payyavula/trace-critic-26b", "w2a-svd-679"),
    ]


def test_sft_decision_resolves_init_and_ref_adapter_uris() -> None:
    src = (Path(__file__).resolve().parent / "sft_decision.py").read_text(encoding="utf-8")
    assert "hf_uri.resolve_adapter_uri(str(m_path))" in src
    assert "hf_uri.resolve_adapter_uri(str(init_adapter))" in src
    assert "hf_uri.resolve_adapter_uri(str(ref_adapter))" in src


def test_eval_decision_resolves_adapter_and_merge_adapter_uris() -> None:
    src = (Path(__file__).resolve().parent / "eval_decision.py").read_text(encoding="utf-8")
    assert "hf_uri.resolve_adapter_uri(str(args.merge_adapter))" in src
    assert "hf_uri.resolve_adapter_uri(str(args.adapter))" in src


def test_soup_lora_resolves_hf_adapter_uris(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import json

    import torch
    from safetensors.torch import save_file

    import soup_lora  # noqa: PLC0415

    d1 = tmp_path / "a1"
    d2 = tmp_path / "a2"
    for d, val in ((d1, 1.0), (d2, 3.0)):
        d.mkdir()
        (d / "adapter_config.json").write_text(json.dumps({"r": 2, "lora_alpha": 4}), encoding="utf-8")
        save_file(
            {
                "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.full((2, 4), val),
                "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.ones((4, 2)),
            },
            str(d / "adapter_model.safetensors"),
        )

    uri_map = {
        "hf://org/model@tag-a": str(d1),
        "hf://org/model@tag-b": str(d2),
    }
    seen: list[str] = []

    def fake_resolve(spec: str) -> str:
        seen.append(spec)
        return uri_map[spec]

    monkeypatch.setattr(hf_uri, "resolve_adapter_uri", fake_resolve)
    out_dir = tmp_path / "soup"
    meta = soup_lora.concat_lora_adapters(
        ["hf://org/model@tag-a", "hf://org/model@tag-b"],
        out_dir,
        weights=[0.5, 0.5],
        svd_rank=2,
    )
    assert seen == ["hf://org/model@tag-a", "hf://org/model@tag-b"]
    assert meta["sources"] == ["hf://org/model@tag-a", "hf://org/model@tag-b"]
    assert (out_dir / "adapter_model.safetensors").is_file()
    assert (out_dir / "adapter_config.json").is_file()
