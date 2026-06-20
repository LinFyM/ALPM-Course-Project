"""Source-text writer helpers for ALPM soft-prefix states."""

from __future__ import annotations

from typing import Sequence

import torch


def chunk_token_ids(token_ids: Sequence[int], *, prefix_tokens: int, max_source_tokens: int) -> list[list[int]]:
    ids = [int(x) for x in token_ids[: int(max_source_tokens)]]
    if not ids:
        return [[] for _ in range(int(prefix_tokens))]
    chunks: list[list[int]] = []
    for idx in range(int(prefix_tokens)):
        start = int(idx * len(ids) / int(prefix_tokens))
        end = int((idx + 1) * len(ids) / int(prefix_tokens))
        chunks.append(ids[start : max(end, start + 1)])
    return chunks


def source_chunk_means(
    *,
    embedding_weight: torch.Tensor,
    batch_token_ids: Sequence[Sequence[int]],
    prefix_tokens: int,
    max_source_tokens: int,
    device: str | torch.device,
) -> torch.Tensor:
    rows: list[torch.Tensor] = []
    emb = embedding_weight.detach().to(device=device)
    hidden = int(emb.shape[1])
    for token_ids in batch_token_ids:
        chunk_vecs: list[torch.Tensor] = []
        for chunk in chunk_token_ids(token_ids, prefix_tokens=prefix_tokens, max_source_tokens=max_source_tokens):
            if not chunk:
                chunk_vecs.append(torch.zeros(hidden, device=device, dtype=emb.dtype))
                continue
            ids = torch.tensor(chunk, dtype=torch.long, device=device)
            chunk_vecs.append(emb.index_select(0, ids).float().mean(dim=0))
        rows.append(torch.stack(chunk_vecs, dim=0))
    if not rows:
        return torch.empty((0, int(prefix_tokens), hidden), device=device, dtype=torch.float32)
    return torch.stack(rows, dim=0).float()


def sequence_chunk_means(
    *,
    sequence_states: torch.Tensor,
    attention_mask: torch.Tensor,
    prefix_tokens: int,
) -> torch.Tensor:
    """Mean-pool variable-length sequence states into prefix-token chunks."""

    rows: list[torch.Tensor] = []
    batch, _seq_len, hidden = sequence_states.shape
    for row_idx in range(int(batch)):
        valid_len = int(attention_mask[row_idx].sum().item())
        states = sequence_states[row_idx, :valid_len].float()
        if valid_len <= 0:
            rows.append(torch.zeros((int(prefix_tokens), int(hidden)), device=sequence_states.device))
            continue
        chunk_vecs: list[torch.Tensor] = []
        for idx in range(int(prefix_tokens)):
            start = int(idx * valid_len / int(prefix_tokens))
            end = int((idx + 1) * valid_len / int(prefix_tokens))
            chunk_vecs.append(states[start : max(end, start + 1)].mean(dim=0))
        rows.append(torch.stack(chunk_vecs, dim=0))
    if not rows:
        return torch.empty((0, int(prefix_tokens), int(hidden)), device=sequence_states.device, dtype=torch.float32)
    return torch.stack(rows, dim=0).float()


class ChunkPrefixWriter(torch.nn.Module):
    """Shared MLP mapping source chunk embeddings to ALPM prefix vectors."""

    def __init__(self, hidden_size: int, bottleneck: int, *, residual_init: bool = True) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.bottleneck = int(bottleneck)
        self.down = torch.nn.Linear(self.hidden_size, self.bottleneck)
        self.up = torch.nn.Linear(self.bottleneck, self.hidden_size)
        if residual_init:
            torch.nn.init.zeros_(self.up.weight)
            torch.nn.init.zeros_(self.up.bias)

    def forward(self, source_chunks: torch.Tensor) -> torch.Tensor:
        delta = self.up(torch.nn.functional.gelu(self.down(source_chunks.float())))
        return source_chunks.float() + delta


def writer_state_dict_payload(writer: ChunkPrefixWriter) -> dict[str, torch.Tensor | int]:
    return {
        "state_dict": {key: value.detach().cpu() for key, value in writer.state_dict().items()},
        "hidden_size": writer.hidden_size,
        "bottleneck": writer.bottleneck,
    }
