# hpc-inference-engine

A from-scratch, architecture-agnostic LLM inference engine in modern C++ — in the spirit of
[llama.cpp](https://github.com/ggml-org/llama.cpp), built to be read, measured, and understood.

> **Status: GGUF loading in progress.** The C++ reader exposes metadata and zero-copy dense weights from little-endian GGUF v3 files. C++ inference is still ahead. See the [roadmap](docs/ROADMAP.md).

## Goals

- **Correct:** every op and layer is validated against a PyTorch reference.
- **Fast:** hand-written SIMD (NEON, AVX2) and Metal kernels, quantized inference, measured
  against the memory-bandwidth roofline and benchmarked against llama.cpp.
- **General:** models are computation graphs built from a shared op library; adding an
  architecture is one builder file plus a golden test.
- **Dependency-free core:** no BLAS, no ggml — everything from scratch.

## Building

Requirements: CMake ≥ 3.25, Ninja, a C++20 compiler (AppleClang 15+, Clang 17+, GCC 13+).

```sh
cmake --workflow --preset release      # configure, build, test
./build/release/tools/cli/hie --version
```

Other presets: `debug`, `relwithdebinfo`, `native`, `asan`, `tsan`, `tidy` (see
[CMakePresets.json](CMakePresets.json)).

## Reading model weights

```cpp
#include "hie/gguf.hpp"
#include "hie/mapped_file.hpp"

void inspect_embeddings() {
  const hie::MappedFile file("models/tiny-llama.gguf");
  const auto model = hie::read_gguf(file.bytes());
  const auto& embeddings = model.tensors.at("token_embd.weight");
  // embeddings.shape() is [vocabulary size, embedding width].
  // Use embeddings here while file and model are alive.
  (void)embeddings;
}
```

Keep the mapping alive and unchanged while using borrowed strings or tensors.
The reader supports F32, F16, BF16 and I32. For metadata alone, use
`hie::read_gguf_header`, which skips the tensor directory and data.

## Looking up token IDs

Construct `hie::Vocabulary` from `model.header` or directly from
`hie::read_gguf_header(file.bytes())`. Include `hie/vocabulary.hpp` and keep
the mapping alive. Use `vocab.at(id)` for a token and `vocab.find(piece)` for
an exact match. A missing piece returns `std::nullopt`. Call
`vocab.with_boundaries(ids)` once on an unframed sequence to apply configured
BOS and EOS markers. Text segmentation is still pending.

## Development

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt  # pinned clang-format/tidy
scripts/format.sh                                                        # format sources
cmake --workflow --preset asan                                           # sanitizer build + tests
export PATH="$PWD/.venv/bin:$PATH"
cmake --preset tidy && cmake --build --preset tidy                       # clang-tidy
```

### Reference harness

Golden data for tests comes from a Python harness in [scripts/reference](scripts/reference).
The harness verifies downloaded checkpoint files by SHA-256 and checks the llama.cpp
converter against its pinned Git commit in [models.toml](scripts/reference/models.toml).

```sh
.venv/bin/pip install -r scripts/reference/requirements.txt -e scripts/reference
.venv/bin/python -m hie_ref prepare                      # synthetic two-layer Llama
.venv/bin/python -m hie_ref prepare --model smollm2-135m # real checkpoint
HIE_TEST_CONVERSION=1 .venv/bin/python -m pytest -q scripts/reference
```

Each command to `prepare` fetches missing inputs and writes `models/<name>.gguf` and
`models/golden/<name>/`. Set `HIE_MODELS_DIR` to override the output root. The first run
needs network access for the converter. To prefetch all inputs, use `python -m hie_ref fetch`.

The [tiny fixture](tests/golden/tiny-llama) is the regression baseline. Running
`prepare` leaves it untouched. To intentionally refresh it, review and copy both files
from `models/golden/tiny-llama/`. Omit `HIE_TEST_CONVERSION` to test offline without
a converter checkout. See [the fixture format](docs/adr/0004-reference-fixtures.md).

Design decisions are recorded in [docs/adr](docs/adr).

## Model coverage

| Architecture | CPU | Metal | Quantizations | Golden test |
|---|---|---|---|---|
| _coming in phase 4_ | | | | |

## Benchmarks

_Coming in phase 6._

## License

[MIT](LICENSE)
