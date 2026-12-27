# 0003. Reference harness inputs: pinned models and llama.cpp's converter as the oracle

- **Status:** Accepted
- **Date:** 2026-11-02

## Context

Every correctness test compares the engine against golden data produced by a Python harness
(PyTorch / HF `transformers`). Golden data is only meaningful if its inputs are reproducible:
"the same model" must mean byte-identical weights, tokenizer files and conversion code.

The engine also has to load the GGUF files people actually use, and nearly all of those are
produced by llama.cpp's `convert_hf_to_gguf.py`. Its conventions (tensor names, metadata keys,
and the Q/K row permutation for Llama-family RoPE) define what "a GGUF model" means in practice.

## Options considered

1. **Write our own HF → GGUF converter.** Full control, but we could produce files that differ
   subtly from real-world GGUFs, and our tests would then validate the wrong conventions.
2. **Use llama.cpp's converter, pinned to one commit.** Matches the ecosystem exactly; adds a
   test-time tool dependency (never a dependency of the engine itself).

## Decision

- Use llama.cpp's converter (option 2), fetched as a sparse, blobless git checkout of a single
  pinned commit into `.cache/`. Git's content addressing guarantees integrity.
- Pin every HF checkpoint to an exact commit and verify every file against a sha256 listed in
  `scripts/reference/models.toml`. Downloads are atomic (`.part` + rename) and idempotent.
- Primary real model: **SmolLM2-135M** (Llama architecture, GQA, tied embeddings, Apache-2.0):
  small enough for laptops and CI caches, with no licence gate.
- Weights stay out of git (`models/`, git-ignored); only small golden fixtures are committed.

## Consequences

- Bumping the converter or a model revision is an explicit, reviewable change to
  `models.toml`, and must regenerate golden data in the same PR.
- The harness needs network access once; afterwards it runs offline.
- If llama.cpp changes a convention, we see it as a diff when we bump the pin, not as a
  silent change.
