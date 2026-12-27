import json
import math
import struct
from pathlib import Path

from hie_ref.checkpoint import describe_model, summarize_safetensors


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int]]]) -> None:
    header: dict = {"__metadata__": {"format": "pt"}}
    offset = 0
    for name, (dtype, shape) in tensors.items():
        size = 2 * math.prod(shape)  # every dtype used here is 2 bytes wide
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size
    blob = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + b"\0" * offset)


def test_summarize_counts_params_and_dtypes(tmp_path: Path):
    path = tmp_path / "model.safetensors"
    _write_safetensors(path, {"a": ("BF16", [4, 8]), "b": ("BF16", [8]), "c": ("F16", [2, 2])})

    s = summarize_safetensors(path)

    assert s.num_tensors == 3  # __metadata__ is not a tensor
    assert s.num_params == 32 + 8 + 4
    assert s.dtypes == {"BF16": 2, "F16": 1}


def test_describe_reports_gqa_geometry(tmp_path: Path):
    config = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "num_hidden_layers": 2,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 512,
        "tie_word_embeddings": True,
    }
    (tmp_path / "config.json").write_text(json.dumps(config))

    text = describe_model(tmp_path, "tiny")

    assert "4 (head dim 16)" in text
    assert "2 (GQA group size 2)" in text
    assert "tied embeddings  yes" in text
