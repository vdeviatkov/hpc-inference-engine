"""Build a small offline Llama checkpoint with an actual byte-fallback tokenizer."""

from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
from transformers import LlamaConfig, LlamaForCausalLM, LlamaTokenizer

NAME = "tiny-llama"
SEED = 42
VOCAB = 320


def build_tiny(dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    corpus = ["The quick brown fox jumps over the lazy dog.", "Hello world! 0123456789"]
    vocab = dest / "tokenizer.model"
    with vocab.open("wb") as writer:
        spm.SentencePieceTrainer.train(
            sentence_iterator=iter(corpus),
            model_writer=writer,
            vocab_size=VOCAB,
            model_type="bpe",
            byte_fallback=True,
            num_threads=1,
            shuffle_input_sentence=False,
            normalization_rule_name="identity",
            remove_extra_whitespaces=False,
            minloglevel=2,
        )
    LlamaTokenizer(vocab_file=str(vocab), legacy=True).save_pretrained(dest)

    config = LlamaConfig(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=False,
        rms_norm_eps=1e-5,
    )
    model = LlamaForCausalLM(config)
    # Exact binary fractions avoid platform-specific normal sampling differences.
    rng = np.random.Generator(np.random.PCG64(SEED))
    with torch.no_grad():
        for _, weight in sorted(model.named_parameters()):
            if weight.ndim == 1:
                weight.fill_(1)
            else:
                values = rng.integers(-128, 128, size=tuple(weight.shape), dtype=np.int32)
                weight.copy_(torch.from_numpy(values.astype(np.float32) / 1024))
    model.save_pretrained(dest)
