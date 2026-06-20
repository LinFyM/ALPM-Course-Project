#!/usr/bin/env python3
"""Train a source-text ALPM writer by distilling source-derived prefix states."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from src.training.fastmem.alpm.common import read_jsonl, write_json
from src.training.fastmem.alpm.source_writer import (
    ChunkPrefixWriter,
    sequence_chunk_means,
    source_chunk_means,
    writer_state_dict_payload,
)


def load_model_and_tokenizer(model_name_or_path: str, device: str, *, dtype: str) -> tuple[Any, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    torch_dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float16 if dtype == "float16" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, torch_dtype=torch_dtype, trust_remote_code=False)
    model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return tokenizer, model


def tokenize_sources(tokenizer: Any, rows: list[dict[str, Any]], *, source_field: str) -> list[list[int]]:
    out: list[list[int]] = []
    for row in rows:
        text = str(row.get(source_field) or "").strip()
        out.append(list(tokenizer(text, add_special_tokens=False).input_ids) if text else [])
    return out


def row_slots(rows: list[dict[str, Any]]) -> torch.Tensor:
    return torch.tensor([int(row.get("alpm_slot_index", 0)) for row in rows], dtype=torch.long)


def train_dev_split(rows: list[dict[str, Any]], split_mod: int, dev_remainder: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train = [row for row in rows if int(row.get("alpm_slot_index", 0)) % int(split_mod) != int(dev_remainder)]
    dev = [row for row in rows if int(row.get("alpm_slot_index", 0)) % int(split_mod) == int(dev_remainder)]
    if not train or not dev:
        raise ValueError("empty train/dev split")
    return train, dev


@torch.no_grad()
def qwen_hidden_chunk_means(
    *,
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    source_field: str,
    prefix_tokens: int,
    max_source_tokens: int,
    source_hidden_layer: int,
    device: str,
) -> torch.Tensor:
    texts = [str(row.get(source_field) or "").strip() for row in rows]
    encoded = tokenizer(
        texts,
        add_special_tokens=False,
        padding=True,
        truncation=True,
        max_length=int(max_source_tokens),
        return_tensors="pt",
    )
    input_ids = encoded.input_ids.to(device)
    attention_mask = encoded.attention_mask.to(device)
    backbone = getattr(model, "model", model)
    output_hidden_states = int(source_hidden_layer) != -1
    outputs = backbone(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_hidden_states=output_hidden_states,
        use_cache=False,
        return_dict=True,
    )
    if int(source_hidden_layer) == -1:
        sequence_states = outputs.last_hidden_state
    else:
        sequence_states = outputs.hidden_states[int(source_hidden_layer)]
    return sequence_chunk_means(
        sequence_states=sequence_states,
        attention_mask=attention_mask,
        prefix_tokens=prefix_tokens,
    )


def source_feature_chunks(
    *,
    feature_mode: str,
    model: Any | None,
    embedding_weight: torch.Tensor,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    source_field: str,
    prefix_tokens: int,
    max_source_tokens: int,
    source_hidden_layer: int,
    device: str,
) -> torch.Tensor:
    if feature_mode == "embedding_chunks":
        token_ids = tokenize_sources(tokenizer, rows, source_field=source_field)
        return source_chunk_means(
            embedding_weight=embedding_weight,
            batch_token_ids=token_ids,
            prefix_tokens=prefix_tokens,
            max_source_tokens=max_source_tokens,
            device=device,
        )
    if feature_mode == "qwen_hidden_chunks":
        if model is None:
            raise ValueError("qwen_hidden_chunks requires a loaded model")
        return qwen_hidden_chunk_means(
            model=model,
            tokenizer=tokenizer,
            rows=rows,
            source_field=source_field,
            prefix_tokens=prefix_tokens,
            max_source_tokens=max_source_tokens,
            source_hidden_layer=source_hidden_layer,
            device=device,
        )
    raise ValueError(f"unknown feature_mode: {feature_mode}")


def batch_loss(
    *,
    writer: ChunkPrefixWriter,
    embedding_weight: torch.Tensor,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    teacher_z: torch.Tensor,
    source_field: str,
    prefix_tokens: int,
    max_source_tokens: int,
    device: str,
    model: Any | None = None,
    feature_mode: str = "embedding_chunks",
    source_hidden_layer: int = -1,
) -> torch.Tensor:
    chunks = source_feature_chunks(
        feature_mode=feature_mode,
        model=model,
        embedding_weight=embedding_weight,
        tokenizer=tokenizer,
        rows=rows,
        source_field=source_field,
        prefix_tokens=prefix_tokens,
        max_source_tokens=max_source_tokens,
        source_hidden_layer=source_hidden_layer,
        device=device,
    )
    slots = row_slots(rows).to(teacher_z.device)
    target = teacher_z.index_select(0, slots).to(device=device).float()
    pred = writer(chunks)
    return F.mse_loss(pred, target)


@torch.no_grad()
def evaluate_mse(
    *,
    writer: ChunkPrefixWriter,
    embedding_weight: torch.Tensor,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    teacher_z: torch.Tensor,
    source_field: str,
    prefix_tokens: int,
    max_source_tokens: int,
    feature_mode: str,
    source_hidden_layer: int,
    batch_size: int,
    device: str,
    model: Any | None = None,
) -> float:
    losses: list[float] = []
    for offset in range(0, len(rows), int(batch_size)):
        batch = rows[offset : offset + int(batch_size)]
        loss = batch_loss(
            writer=writer,
            model=model,
            embedding_weight=embedding_weight,
            tokenizer=tokenizer,
            rows=batch,
            teacher_z=teacher_z,
            source_field=source_field,
            prefix_tokens=prefix_tokens,
            max_source_tokens=max_source_tokens,
            feature_mode=feature_mode,
            source_hidden_layer=source_hidden_layer,
            device=device,
        )
        losses.append(float(loss.detach().cpu()))
    return sum(losses) / max(len(losses), 1)


@torch.no_grad()
def materialize_state(
    *,
    writer: ChunkPrefixWriter,
    embedding_weight: torch.Tensor,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    teacher_payload: dict[str, Any],
    source_field: str,
    max_source_tokens: int,
    feature_mode: str,
    source_hidden_layer: int,
    batch_size: int,
    device: str,
    model: Any | None = None,
) -> dict[str, Any]:
    prefix_tokens = int(teacher_payload["prefix_tokens"])
    hidden_size = int(teacher_payload["hidden_size"])
    num_slots = int(teacher_payload["num_slots"])
    z = torch.zeros((num_slots, prefix_tokens, hidden_size), dtype=torch.float32)
    for offset in range(0, len(rows), int(batch_size)):
        batch = rows[offset : offset + int(batch_size)]
        chunks = source_feature_chunks(
            feature_mode=feature_mode,
            model=model,
            embedding_weight=embedding_weight,
            tokenizer=tokenizer,
            rows=batch,
            source_field=source_field,
            prefix_tokens=prefix_tokens,
            max_source_tokens=max_source_tokens,
            source_hidden_layer=source_hidden_layer,
            device=device,
        )
        pred = writer(chunks).detach().cpu()
        slots = row_slots(batch)
        for local_idx, slot in enumerate(slots.tolist()):
            if 0 < int(slot) < num_slots:
                z[int(slot)] = pred[local_idx]
    z[0].zero_()
    return {
        "artifact_type": "soft_prefix_alpm_state_v1",
        "state_dict": {"z": z},
        "num_slots": num_slots,
        "prefix_tokens": prefix_tokens,
        "hidden_size": hidden_size,
        "memory_scale": float(teacher_payload.get("memory_scale", 1.0)),
        "training_objective": "source_text_writer_distill_source_derived_soft_prefix_state_mse",
        "source_writer_artifact_type": "alpm_source_text_prefix_writer_v1",
        "source_feature_mode": feature_mode,
        "source_hidden_layer": int(source_hidden_layer),
        "teacher_state_path": "",
        "source_visible_decode": False,
        "source_kv_used": False,
        "qa_answer_ce_used": False,
        "qa_answer_label_supervision_used": False,
        "final3610_used": False,
        "target_text_used_for_writer_input": False,
        "target_text_used_as_writer_target": False,
        "strict_source_writer_training_objective": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name-or-path", required=True)
    parser.add_argument("--alpm-facts-jsonl", required=True)
    parser.add_argument("--teacher-soft-prefix-state-pt", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--source-field", default="source_text_for_writer")
    parser.add_argument("--max-source-tokens", type=int, default=192)
    parser.add_argument("--feature-mode", choices=["embedding_chunks", "qwen_hidden_chunks"], default="embedding_chunks")
    parser.add_argument("--source-hidden-layer", type=int, default=-1)
    parser.add_argument("--bottleneck", type=int, default=512)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--split-mod", type=int, default=5)
    parser.add_argument("--dev-remainder", type=int, default=0)
    args = parser.parse_args()

    start = time.time()
    rng = random.Random(int(args.seed))
    rows_all = [row for row in read_jsonl(args.alpm_facts_jsonl) if str(row.get(args.source_field) or "").strip()]
    train_rows, dev_rows = train_dev_split(rows_all, int(args.split_mod), int(args.dev_remainder))
    teacher_payload = torch.load(args.teacher_soft_prefix_state_pt, map_location="cpu")
    teacher_z = teacher_payload["state_dict"]["z"].float()
    prefix_tokens = int(teacher_payload["prefix_tokens"])
    hidden_size = int(teacher_payload["hidden_size"])
    tokenizer, model = load_model_and_tokenizer(args.model_name_or_path, args.device, dtype=args.dtype)
    embedding_weight = model.get_input_embeddings().weight.detach()
    writer = ChunkPrefixWriter(hidden_size=hidden_size, bottleneck=int(args.bottleneck), residual_init=True).to(args.device)
    opt = torch.optim.AdamW(writer.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    logs: list[dict[str, Any]] = []
    for step in range(1, int(args.steps) + 1):
        batch = [train_rows[rng.randrange(len(train_rows))] for _ in range(int(args.batch_size))]
        loss = batch_loss(
            writer=writer,
            model=model if args.feature_mode == "qwen_hidden_chunks" else None,
            embedding_weight=embedding_weight,
            tokenizer=tokenizer,
            rows=batch,
            teacher_z=teacher_z,
            source_field=str(args.source_field),
            prefix_tokens=prefix_tokens,
            max_source_tokens=int(args.max_source_tokens),
            feature_mode=str(args.feature_mode),
            source_hidden_layer=int(args.source_hidden_layer),
            device=args.device,
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step == 1 or step % int(args.log_every) == 0 or step == int(args.steps):
            dev_mse = evaluate_mse(
                writer=writer,
                model=model if args.feature_mode == "qwen_hidden_chunks" else None,
                embedding_weight=embedding_weight,
                tokenizer=tokenizer,
                rows=dev_rows[: min(len(dev_rows), 512)],
                teacher_z=teacher_z,
                source_field=str(args.source_field),
                prefix_tokens=prefix_tokens,
                max_source_tokens=int(args.max_source_tokens),
                feature_mode=str(args.feature_mode),
                source_hidden_layer=int(args.source_hidden_layer),
                batch_size=int(args.eval_batch_size),
                device=args.device,
            )
            item = {
                "step": step,
                "train_mse": float(loss.detach().cpu()),
                "dev_mse_sample": dev_mse,
                "elapsed_sec": round(time.time() - start, 1),
            }
            logs.append(item)
            print(json.dumps(item, sort_keys=True), flush=True)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    state = materialize_state(
        writer=writer,
        model=model if args.feature_mode == "qwen_hidden_chunks" else None,
        embedding_weight=embedding_weight,
        tokenizer=tokenizer,
        rows=rows_all,
        teacher_payload=teacher_payload,
        source_field=str(args.source_field),
        max_source_tokens=int(args.max_source_tokens),
        feature_mode=str(args.feature_mode),
        source_hidden_layer=int(args.source_hidden_layer),
        batch_size=int(args.eval_batch_size),
        device=args.device,
    )
    state["teacher_state_path"] = str(args.teacher_soft_prefix_state_pt)
    torch.save(state, out / "soft_prefix_state.pt")
    writer_payload = {
        "artifact_type": "alpm_source_text_prefix_writer_v1",
        **writer_state_dict_payload(writer),
        "source_field": str(args.source_field),
        "source_feature_mode": str(args.feature_mode),
        "source_hidden_layer": int(args.source_hidden_layer),
        "max_source_tokens": int(args.max_source_tokens),
        "prefix_tokens": prefix_tokens,
        "teacher_state_path": str(args.teacher_soft_prefix_state_pt),
        "qa_answer_ce_used": False,
        "qa_answer_label_supervision_used": False,
        "source_visible_decode": False,
        "source_kv_used": False,
        "final3610_used": False,
        "target_text_used_for_writer_input": False,
        "target_text_used_as_writer_target": False,
    }
    torch.save(writer_payload, out / "writer_state.pt")
    write_json(
        out / "summary.json",
        {
            "artifact_type": "alpm_source_text_prefix_writer_summary_v1",
            "rows": len(rows_all),
            "train_rows": len(train_rows),
            "dev_rows": len(dev_rows),
            "source_field": str(args.source_field),
            "source_feature_mode": str(args.feature_mode),
            "source_hidden_layer": int(args.source_hidden_layer),
            "teacher_state_path": str(args.teacher_soft_prefix_state_pt),
            "soft_prefix_state_path": str(out / "soft_prefix_state.pt"),
            "writer_state_path": str(out / "writer_state.pt"),
            "steps": int(args.steps),
            "batch_size": int(args.batch_size),
            "bottleneck": int(args.bottleneck),
            "max_source_tokens": int(args.max_source_tokens),
            "logs": logs,
            "elapsed_sec": round(time.time() - start, 1),
            "qa_answer_ce_used": False,
            "qa_answer_label_supervision_used": False,
            "source_visible_decode": False,
            "source_kv_used": False,
            "final3610_used": False,
            "target_text_used_for_writer_input": False,
            "target_text_used_as_writer_target": False,
            "strict_source_writer_training_objective": True,
        },
    )


if __name__ == "__main__":
    main()
