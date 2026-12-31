# 0010. Shared GGUF vocabulary and sequence markers

## Context

The two reference models use different tokenization algorithms. Both store
pieces in ID order in [GGUF tokenizer metadata](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md#tokenizer).
TinyLlama requests a beginning marker. SmolLM2 assigns ID zero to several
roles and disables automatic insertion.

## Decision

Keep one entry per ID and a reverse index for exact piece lookup. Both borrow
strings from the mapped file. Absent scores default to equal weights (zero)
and absent types to normal. Reject duplicate pieces because reverse lookup
would be ambiguous.

Represent each special role with an optional ID. Never infer a role from the
spelling of a piece. Require a valid ID for each enabled boundary marker.
Accept both spellings of the separator key used by the specification and the
pinned converter. Reject conflicting values.

## Consequences

The parsed header can be released once the vocabulary is built. The mapping
must outlive the vocabulary. Encoders supply an unframed sequence and call
`with_boundaries` once. Unknown-piece fallback, segmentation, and recognition
of special strings in raw text belong to the encoder.
