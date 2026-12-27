"""Check the offline fixture and optionally exercise the pinned conversion tool."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import load_file

from hie_ref.golden import convert, dump
from hie_ref.registry import REPO_ROOT, cache_dir, load_registry
from hie_ref.tiny import NAME, VOCAB, build_tiny


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    source = tmp_path_factory.mktemp("checkpoint") / NAME
    build_tiny(source)
    return source


def test_golden(tiny: Path, tmp_path: Path):
    dump(tiny, tmp_path)
    expected = REPO_ROOT / "tests" / "golden" / NAME
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest == json.loads((expected / "manifest.json").read_text())
    data = np.fromfile(tmp_path / "tensors.f32", dtype="<f4")
    assert np.isfinite(data).all()
    # CPU kernels can round differently on arm64 and x86.
    np.testing.assert_allclose(
        data, np.fromfile(expected / "tensors.f32", dtype="<f4"), atol=1e-5, rtol=0
    )
    offset = 0
    for case in manifest["cases"]:
        tensors = case["tensors"]
        assert list(tensors) == ["embedding", "layer.0", "layer.1", "norm", "logits"]
        for name, info in tensors.items():
            assert info["offset"] == offset
            assert info["shape"] == [len(case["input_ids"]), VOCAB if name == "logits" else 32]
            offset += 4 * np.prod(info["shape"])
        assert data[offset // 4 - VOCAB : offset // 4].argmax() == case["greedy_ids"][0]
    assert offset == data.nbytes


@pytest.mark.skipif(not os.getenv("HIE_TEST_CONVERSION"), reason="requires pinned llama.cpp")
def test_conversion(tiny: Path, tmp_path: Path, monkeypatch):
    from hie_ref.fetch import fetch_converter

    checkout = fetch_converter(load_registry().converter, cache_dir())
    monkeypatch.syspath_prepend(str(checkout / "gguf-py"))
    import gguf

    target = tmp_path / "tiny.gguf"
    convert(checkout, tiny, target)
    reader = gguf.GGUFReader(target)
    weights = {t.name: t.data for t in reader.tensors}
    assert len(weights) == 21
    assert all(w.dtype == np.float32 for w in weights.values())
    hf = load_file(tiny / "model.safetensors")
    np.testing.assert_array_equal(weights["token_embd.weight"], hf["model.embed_tokens.weight"])
    for proj, heads in [("q", 4), ("k", 2)]:
        original = hf[f"model.layers.0.self_attn.{proj}_proj.weight"]
        interleaved = original.reshape(heads, 2, 4, 32).swapaxes(1, 2).reshape(original.shape)
        np.testing.assert_array_equal(weights[f"blk.0.attn_{proj}.weight"], interleaved)
