# 0004. Reference fixtures for scalar inference

## Context

A C++ test needs to find the first diverging layer without loading Python or a large
checkpoint. A real checkpoint also helps expose conversion errors that synthetic
weights may miss.

## Decision

Generate a two-layer Llama with four query heads, two KV heads, separate input and
output weights, and a 320-token SentencePiece vocabulary. Use fixed-seed integer
samples scaled by a power of two so FP32 weights are reproducible. SmolLM2 covers
tied weights and a real tokenizer. Keep only the tiny reference outputs in Git.

Run Hugging Face on CPU with eager FP32 attention. For each prompt, record the
embedding, each decoder block's output before final normalization, the final
normalized states, and logits. Compute four greedy tokens by recomputing the full
prefix without a KV cache, even if a token is EOS.

## Format and consequences

- `manifest.json` records the checkpoint weight digest, prompt text, exact input and
  continuation IDs, and the shape and absolute byte offset of every tensor.
- `tensors.f32` contains contiguous little-endian FP32 rows in prompt token order.
  The batch dimension is omitted. Each row has hidden width or vocabulary width.
- Tests compare IDs and metadata exactly and allow absolute error up to 1e-5 for
  regenerated floats across CPU implementations. The raw format requires a matching
  manifest, so always regenerate the pair together.
