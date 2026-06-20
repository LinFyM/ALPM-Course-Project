from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from src.workspace_paths import resolve_shared_storage_path

BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


def _resolve_device(device: str | None = None) -> torch.device:
    if device:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def resolve_query_instruction(model_name_or_path: str | Path) -> str:
    model_name = Path(str(model_name_or_path)).name.lower()
    if model_name == "bge-m3":
        return ""
    return BGE_QUERY_INSTRUCTION


@dataclass
class HFTextEncoder:
    model_name_or_path: str | Path
    device: str | None = None
    max_length: int = 512

    def __post_init__(self) -> None:
        model_path = resolve_shared_storage_path(self.model_name_or_path)
        self.device_obj = _resolve_device(self.device)
        self.query_instruction = resolve_query_instruction(self.model_name_or_path)
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
        dtype = torch.bfloat16 if self.device_obj.type == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(str(model_path), trust_remote_code=True, torch_dtype=dtype)
        self.model.to(self.device_obj)
        self.model.eval()
        self.embedding_dim = int(getattr(self.model.config, "hidden_size", 0) or 0)

    def _encode(self, texts: list[str], *, batch_size: int) -> np.ndarray:
        outputs: list[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = [str(text or "").strip() for text in texts[start : start + batch_size]]
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=int(self.max_length),
                return_tensors="pt",
            )
            encoded = {key: value.to(self.device_obj) for key, value in encoded.items()}
            with torch.inference_mode():
                result = self.model(**encoded, return_dict=True)
                last_hidden = result.last_hidden_state
                pooled = last_hidden[:, 0]
                pooled = F.normalize(pooled.float(), p=2, dim=-1)
            outputs.append(pooled.cpu().numpy().astype(np.float32, copy=False))
        if not outputs:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)
        return np.concatenate(outputs, axis=0)

    def encode_passages(self, texts: list[str], *, batch_size: int) -> np.ndarray:
        return self._encode(texts, batch_size=batch_size)

    def encode_queries(self, queries: list[str], *, batch_size: int) -> np.ndarray:
        prompted = [
            f"{self.query_instruction}{str(query or '').strip()}".strip()
            for query in queries
        ]
        return self._encode(prompted, batch_size=batch_size)
