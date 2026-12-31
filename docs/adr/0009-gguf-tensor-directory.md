# 0009. Borrow dense weights from the GGUF data region

## Context

The [GGUF directory](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md#file-structure)
stores byte offsets relative to the aligned data region. Its start depends on
the length of every descriptor. The engine uses row-major views.

## Decision

Read descriptors into a temporary map ordered by relative offset. After the
last descriptor, skip and validate zero padding using the declared alignment
(default 32 bytes). Require a positive multiple of eight and use modulo so
non-power-of-two alignments work.

Reverse the fastest-axis-first extents when constructing the row-major shape.
The bytes stay in place. Bound each view by the remaining file span and check
its start against the preceding view's end in storage order. Index the resulting
views by unique name.

## Consequences

The reader accepts gaps and out-of-order descriptors, rejects overlaps, and
checks bounds without reading weight payloads. The temporary map costs space
proportional to the tensor count. All views borrow the input. Packed quantized
weights need separate block layout rules before they can be exposed safely.
