from __future__ import annotations

import torch

from scripts.training.fastmem.alpm.train_source_text_prefix_writer import batch_loss
from src.training.fastmem.alpm.source_writer import (
    ChunkPrefixWriter,
    chunk_token_ids,
    sequence_chunk_means,
    source_chunk_means,
)


def test_chunk_token_ids_keeps_order_and_repeats_empty() -> None:
    assert chunk_token_ids([1, 2, 3, 4, 5], prefix_tokens=3, max_source_tokens=10) == [[1], [2, 3], [4, 5]]
    assert chunk_token_ids([], prefix_tokens=2, max_source_tokens=10) == [[], []]
    assert chunk_token_ids([1, 2, 3, 4], prefix_tokens=2, max_source_tokens=3) == [[1], [2, 3]]


def test_source_chunk_means_uses_embedding_chunks() -> None:
    emb = torch.arange(6 * 2, dtype=torch.float32).reshape(6, 2)
    out = source_chunk_means(
        embedding_weight=emb,
        batch_token_ids=[[1, 2, 3, 4], []],
        prefix_tokens=2,
        max_source_tokens=4,
        device="cpu",
    )
    assert out.shape == (2, 2, 2)
    assert torch.allclose(out[0, 0], emb[[1, 2]].mean(dim=0))
    assert torch.allclose(out[0, 1], emb[[3, 4]].mean(dim=0))
    assert torch.allclose(out[1], torch.zeros_like(out[1]))


def test_sequence_chunk_means_respects_attention_mask() -> None:
    states = torch.arange(2 * 4 * 2, dtype=torch.float32).reshape(2, 4, 2)
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.long)
    out = sequence_chunk_means(sequence_states=states, attention_mask=mask, prefix_tokens=2)
    assert out.shape == (2, 2, 2)
    assert torch.allclose(out[0, 0], states[0, [0, 1]].mean(dim=0))
    assert torch.allclose(out[0, 1], states[0, [2, 3]].mean(dim=0))
    assert torch.allclose(out[1, 0], states[1, [0]].mean(dim=0))
    assert torch.allclose(out[1, 1], states[1, [1]].mean(dim=0))


def test_chunk_prefix_writer_is_residual_initialized() -> None:
    writer = ChunkPrefixWriter(hidden_size=4, bottleneck=3, residual_init=True)
    x = torch.randn(2, 5, 4)
    assert torch.allclose(writer(x), x)


def test_batch_loss_indexes_cpu_teacher_from_cuda_batch() -> None:
    if not torch.cuda.is_available():
        return

    class DummyTokenizer:
        def __call__(self, text: str, add_special_tokens: bool = False):
            del add_special_tokens

            class Encoded:
                input_ids = [int(x) for x in text.split()]

            return Encoded()

    writer = ChunkPrefixWriter(hidden_size=4, bottleneck=3, residual_init=True).to("cuda:0")
    embedding_weight = torch.arange(8 * 4, dtype=torch.float32).reshape(8, 4)
    teacher_z = torch.zeros((3, 2, 4), dtype=torch.float32)
    rows = [{"alpm_slot_index": 1, "source_text_for_writer": "1 2 3 4"}]
    loss = batch_loss(
        writer=writer,
        embedding_weight=embedding_weight,
        tokenizer=DummyTokenizer(),
        rows=rows,
        teacher_z=teacher_z,
        source_field="source_text_for_writer",
        prefix_tokens=2,
        max_source_tokens=4,
        device="cuda:0",
    )
    assert loss.is_cuda
