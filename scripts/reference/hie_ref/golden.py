"""Export FP32 reference tensors in execution order for the scalar C++ tests."""

import json
import os
import subprocess
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer, LlamaForCausalLM

from hie_ref.fetch import fetch_converter, fetch_model, sha256_file
from hie_ref.registry import cache_dir, load_registry, models_dir
from hie_ref.tiny import NAME, build_tiny

PROMPTS = ("Hello world!", "The quick fox")
DECODE_STEPS = 4


def convert(checkout: Path, source: Path, target: Path) -> None:
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    env.pop("NO_LOCAL_GGUF", None)
    subprocess.run(
        [
            sys.executable,
            "-B",
            str(checkout / "convert_hf_to_gguf.py"),
            str(source),
            "--outtype",
            "f32",
            "--outfile",
            str(target),
        ],
        env=env,
        check=True,
    )


@torch.inference_mode()
def dump(source: Path, dest: Path) -> None:
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    model = LlamaForCausalLM.from_pretrained(
        source, local_files_only=True, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    dest.mkdir(parents=True, exist_ok=True)
    cases = []
    with (dest / "tensors.f32").open("wb") as stream:

        def record(name, tensor):
            data = tensor[0].numpy().astype("<f4", copy=False)
            tensors[name] = {"offset": stream.tell(), "shape": list(data.shape)}
            stream.write(data.tobytes())

        # HF's final hidden state includes RMSNorm. Capture each raw residual separately.
        def capture(name):
            def hook(module, inputs, output):
                record(name, output)

            return hook

        for prompt in PROMPTS:
            ids = tokenizer(prompt, return_tensors="pt").input_ids
            tensors = {}
            handles = [model.model.embed_tokens.register_forward_hook(capture("embedding"))]
            for i, layer in enumerate(model.model.layers):
                handles.append(layer.register_forward_hook(capture(f"layer.{i}")))
            handles.append(model.model.norm.register_forward_hook(capture("norm")))
            result = model(ids, use_cache=False)
            for handle in handles:
                handle.remove()
            record("logits", result.logits)

            # Recompute the full prefix so cache implementations have an independent oracle.
            prefix = ids
            for step in range(DECODE_STEPS):
                if step:
                    result = model(prefix, use_cache=False)
                token = result.logits[:, -1].argmax(dim=-1, keepdim=True)
                prefix = torch.cat((prefix, token), dim=1)
            cases.append(
                {
                    "prompt": prompt,
                    "input_ids": ids[0].tolist(),
                    "greedy_ids": prefix[0, ids.shape[1] :].tolist(),
                    "tensors": tensors,
                }
            )

    manifest = {
        "model": source.name,
        "weights_sha256": sha256_file(source / "model.safetensors"),
        "cases": cases,
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def prepare(name: str) -> None:
    registry = load_registry()
    root = models_dir()
    if name == NAME:
        source = root / NAME
        build_tiny(source)
    else:
        source = fetch_model(registry.models[name], root)
    checkout = fetch_converter(registry.converter, cache_dir())
    convert(checkout, source, root / f"{name}.gguf")
    dest = root / "golden" / name
    dump(source, dest)
    print(f"Reference outputs written to {dest}")
