# Project: hie — a high-performance LLM inference engine in modern C++

> `hie` is a working name (namespace `hie::`, CLI `hie`). Renaming is a mechanical find/replace.

## Goal
Build a from-scratch, general-purpose LLM inference engine (in the spirit of llama.cpp) that can
run the major open-weight model families from GGUF files. Architecture-agnostic by design:
models are expressed as computation graphs built from a shared op library, and adding a new
architecture should be a single builder file + golden test. Prioritize correctness, measurable
performance, and extensibility; grow model coverage in tiers (dense → MoE → SSM/hybrid → multimodal).

This is a flagship portfolio project: every line must be understandable and defensible by its
author in an interview.

## Non-negotiable principles
1. **Correctness first.** Every op and every layer is validated against a PyTorch/HF reference
   (golden activations in `tests/golden/`). No optimization is merged without passing golden tests.
2. **Measure, don't guess.** Every performance change includes before/after numbers from `bench/`,
   recording hardware, model, quantization, threads, and prompt/gen lengths.
3. **No third-party ML libraries** (no ggml, BLAS, Eigen, ONNX). Allowed deps: GoogleTest,
   Google Benchmark, a JSON lib, an HTTP lib (phase 9). The engine library itself has zero deps.
4. **Explain decisions.** Non-trivial design choices get an ADR in `docs/adr/NNNN-title.md`.
5. **Architecture-agnostic core.** No model-specific logic outside `src/models/<arch>.cpp`. Shared
   variation (norm type, RoPE scaling, attention variant, FFN type, MoE) is expressed via ops and
   hyperparameters read from GGUF metadata — never `if (arch == ...)` in core code.
6. **Every supported architecture** has a golden test on its smallest public model, run in CI,
   and a row in the README coverage matrix.

## Tech standards
- C++20, CMake >= 3.25, Ninja, presets in `CMakePresets.json`.
- Strict warnings + `-Werror` (`cmake/CompilerWarnings.cmake`); every first-party target calls
  `hie_configure_target()`.
- clang-format and clang-tidy pinned to 18.1.8 (`requirements-dev.txt`); both enforced in CI.
- RAII everywhere; no raw owning pointers; `std::span` for views; no exceptions or allocations in
  hot paths; 64-byte aligned buffers.
- SIMD via intrinsics behind a dispatch layer; a scalar reference implementation of every kernel
  is always kept and used by tests.
- Naming: `snake_case` functions/variables, `CamelCase` types, `kCamelCase` constants,
  `member_` private members (enforced by clang-tidy).

## Layout
```
include/hie/     public API
src/core/        tensors, allocators, threading, utilities
src/ops/         op library (scalar reference + SIMD)          [phase 2+]
src/graph/       computation graph, memory planner, scheduler   [phase 4.5]
src/models/      one builder per architecture                   [phase 4.5]
src/backends/    cpu/, metal/                                   [phase 6/8]
tools/           cli/, bench/, server/
tests/           unit/, golden/
scripts/         python reference harness, dev scripts
docs/            ROADMAP.md, adr/
```

## Commands
```sh
cmake --workflow --preset debug     # configure + build + test
cmake --workflow --preset asan      # ASan + UBSan
cmake --workflow --preset release
cmake --preset tidy && cmake --build --preset tidy   # clang-tidy on every compile
scripts/format.sh [--check]
ruff check . && ruff format --check .       # python lint
.venv/bin/python -m hie_ref fetch            # pinned models + converter
(cd scripts/reference && ../../.venv/bin/pytest -q)
```

## How to work with me
- Before coding a phase, propose a short design (data structures, interfaces, test plan) and wait
  for approval.
- Small, reviewable commits (conventional commits). One concern per PR.
- Explain the *why* behind non-obvious code (memory layout, SIMD tricks, numerics).
- When something is a trade-off, state the options and recommend one.

## Roadmap
See `docs/ROADMAP.md`. Work strictly phase by phase; a phase starts only when the previous
phase's exit criteria pass.

## Current phase
Phase 1 — Reference harness. Tiny and SmolLM2 GGUF conversion and FP32 fixtures implemented. Verify CI before Phase 2.
