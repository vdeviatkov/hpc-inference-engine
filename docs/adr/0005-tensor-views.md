# 0005. Non-owning tensor views with inline layout metadata

## Context

Model weights will come from read-only file mappings and activations from an arena.
Both need cheap shape changes and shared indexing rules without extending the lifetime
of the underlying memory.

## Decision

Use `ConstTensorView` for read-only bytes and `TensorView` for writable bytes.
Store up to four extents and byte strides inline, enough for batch, head, sequence,
and feature axes. Byte strides work directly with offsets in mapped files.

Construct row-major views over a bounded span and reject invalid extents, overflow,
or insufficient storage. Rank zero denotes a scalar. Transpose permutes metadata,
preserving the original span and the bounds established during construction.

## Consequences

Views allocate nothing. The buffer owner must outlive every view and supply alignment
appropriate for typed kernels. A const handle to a writable view still permits writes
through its span. Empty axes, arbitrary strided layouts, ranks above four, and packed
quantized blocks would need additional layout rules.
