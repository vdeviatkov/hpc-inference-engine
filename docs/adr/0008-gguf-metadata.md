# 0008. GGUF header and metadata reader

## Context

The tokenizer needs vocabulary strings and scores. Model builders need typed
hyperparameters. Both can share one reader for the
[GGUF v3 file structure](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md#file-structure).

## Decision

Read little-endian v3 from a bounded byte span. Copy unaligned scalar fields
into native values. Borrow keys and strings from the input, including tokenizer
tokens. Preserve the declared element type even for an empty array.

Return the byte offset immediately after the metadata. The tensor directory
starts there without padding. Tensor descriptors, data alignment and storage
ranges belong to the next parsing step.

## Consequences

The input must remain alive and unchanged while metadata is in use. Malformed
input fails during setup with a byte offset. Limit array nesting to 16 levels
to bound recursion, and avoid allocating from unchecked file counts.
