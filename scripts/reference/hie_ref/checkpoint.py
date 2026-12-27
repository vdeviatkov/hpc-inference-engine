"""Human-readable summary of a downloaded HF checkpoint, without torch."""

from __future__ import annotations

import json
import math
import struct
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SafetensorsSummary:
    num_tensors: int
    num_params: int
    dtypes: dict[str, int]  # dtype -> number of tensors


def read_safetensors_header(path: Path) -> dict[str, dict]:
    """Return the tensor table of a safetensors file (excluding __metadata__).

    Layout: u64 little-endian header length N, then N bytes of JSON, then data.
    """
    with path.open("rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(length))
    header.pop("__metadata__", None)
    return header


def summarize_safetensors(path: Path) -> SafetensorsSummary:
    tensors = read_safetensors_header(path)
    return SafetensorsSummary(
        num_tensors=len(tensors),
        num_params=sum(math.prod(t["shape"]) for t in tensors.values()),
        dtypes=dict(Counter(t["dtype"] for t in tensors.values())),
    )


def describe_model(model_dir: Path, title: str) -> str:
    config = json.loads((model_dir / "config.json").read_text())
    heads = config["num_attention_heads"]
    kv_heads = config.get("num_key_value_heads", heads)
    head_dim = config.get("head_dim") or config["hidden_size"] // heads

    rows = [
        ("architecture", f"{', '.join(config['architectures'])} ({config['model_type']})"),
        ("layers", config["num_hidden_layers"]),
        ("hidden size", config["hidden_size"]),
        ("ffn size", config["intermediate_size"]),
        ("attention heads", f"{heads} (head dim {head_dim})"),
        ("kv heads", f"{kv_heads} (GQA group size {heads // kv_heads})"),
        ("vocab", config["vocab_size"]),
        ("rope theta", config.get("rope_theta", "n/a")),
        ("rope scaling", config.get("rope_scaling") or "none"),
        ("context", config.get("max_position_embeddings", "n/a")),
        ("norm eps", config.get("rms_norm_eps", "n/a")),
        ("tied embeddings", "yes" if config.get("tie_word_embeddings") else "no"),
    ]

    weights = model_dir / "model.safetensors"
    if weights.exists():
        s = summarize_safetensors(weights)
        dtypes = ", ".join(f"{d} x{n}" for d, n in sorted(s.dtypes.items()))
        rows.append(("parameters", f"{s.num_params / 1e6:.1f}M in {s.num_tensors} tensors"))
        rows.append(("weight dtypes", dtypes))

    width = max(len(k) for k, _ in rows)
    lines = [title] + [f"  {k.ljust(width)}  {v}" for k, v in rows]
    return "\n".join(lines)
