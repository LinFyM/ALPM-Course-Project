from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import torch


SYSTEM_PROMPT = "Answer with only the short factual answer. Do not explain."


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).open(encoding="utf-8") if line.strip()]


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def sha1_text(text: str) -> str:
    return hashlib.sha1(str(text).encode("utf-8")).hexdigest()


def normalize_text(text: str | None) -> str:
    value = (text or "").lower()
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return " ".join(value.split())


def format_prompt_text(tokenizer: Any, prompt_text: str, *, system_prompt: str = SYSTEM_PROMPT) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": str(prompt_text).strip()},
    ]
    kwargs = {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}
    try:
        rendered = tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError as exc:
        if "enable_thinking" not in str(exc):
            raise
        kwargs.pop("enable_thinking")
        rendered = tokenizer.apply_chat_template(messages, **kwargs)
    if not isinstance(rendered, str) or not rendered.strip():
        raise ValueError("empty_rendered_prompt")
    return rendered


def pad_token_id(tokenizer: Any) -> int:
    pad = getattr(tokenizer, "pad_token_id", None)
    if pad is None:
        pad = getattr(tokenizer, "eos_token_id", None)
    if pad is None:
        raise ValueError("pad_token_id")
    return int(pad)


def load_model_and_tokenizer(model_name_or_path: str, device: str, *, dtype: str) -> tuple[Any, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=False)
    torch_dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float16 if dtype == "float16" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype=torch_dtype,
        trust_remote_code=False,
    )
    model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return tokenizer, model


def encode_prompt_targets(
    tokenizer: Any,
    rows: list[dict[str, Any]],
    *,
    device: str,
    max_seq_len: int,
    prompt_field: str,
    target_field: str = "target_text",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[dict[str, Any]]]:
    pad = pad_token_id(tokenizer)
    encoded: list[dict[str, Any]] = []
    max_len = 0
    for row in rows:
        prompt_text = str(row.get(prompt_field) or "").strip()
        target_text = str(row.get(target_field) or "").strip()
        if not prompt_text or not target_text:
            continue
        prompt_ids = list(tokenizer(format_prompt_text(tokenizer, prompt_text), add_special_tokens=False).input_ids)
        target_ids = list(tokenizer(target_text, add_special_tokens=False).input_ids)
        if not prompt_ids or not target_ids:
            continue
        total_len = len(prompt_ids) + len(target_ids)
        if total_len > max_seq_len:
            keep_prompt = max(1, max_seq_len - len(target_ids))
            prompt_ids = prompt_ids[-keep_prompt:]
            total_len = len(prompt_ids) + len(target_ids)
        if total_len < 2 or total_len > max_seq_len:
            continue
        encoded.append({"ids": prompt_ids + target_ids, "prompt_len": len(prompt_ids), "row": row})
        max_len = max(max_len, total_len)
    if not encoded:
        raise ValueError("empty_encoded_batch")
    input_ids = torch.full((len(encoded), max_len), pad, dtype=torch.long)
    attention_mask = torch.zeros((len(encoded), max_len), dtype=torch.long)
    label_mask = torch.zeros((len(encoded), max_len), dtype=torch.bool)
    metas: list[dict[str, Any]] = []
    for idx, item in enumerate(encoded):
        ids = item["ids"]
        prompt_len = int(item["prompt_len"])
        input_ids[idx, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        attention_mask[idx, : len(ids)] = 1
        label_mask[idx, prompt_len : len(ids)] = True
        metas.append(item["row"])
    return input_ids.to(device), attention_mask.to(device), label_mask.to(device), metas


def rows_to_slots(rows: list[dict[str, Any]], *, field: str, device: str) -> torch.Tensor:
    return torch.tensor([int(row[field]) for row in rows], dtype=torch.long, device=device)
