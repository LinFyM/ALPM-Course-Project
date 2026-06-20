#!/usr/bin/env python3
"""LoRA consolidation smoke for source-hidden soft-prefix ALPM effects."""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from src.training.fastmem.alpm.common import (
    format_prompt_text,
    normalize_text,
    pad_token_id,
    read_jsonl,
    write_json,
    write_jsonl,
)
from src.training.fastmem.alpm.lora_merge import (
    install_lora_adapters,
    load_lora_state_dict,
    lora_enabled,
    lora_parameters,
    lora_state_dict,
    parse_int_list,
    parse_name_list,
)


def load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot_import:{path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def contains_any(prediction: str, answers: list[str]) -> bool:
    pred = normalize_text(prediction)
    return any((gold := normalize_text(str(ans))) and gold in pred for ans in answers)


def repetition_flag(text: str) -> bool:
    toks = normalize_text(text).split()
    if len(toks) < 8:
        return False
    grams = [" ".join(toks[i : i + 3]) for i in range(max(0, len(toks) - 2))]
    return len(grams) != len(set(grams))


def prompt_batch(alpm: Any, tokenizer: Any, rows: list[dict[str, Any]], device: str) -> dict[str, torch.Tensor]:
    tokenizer.padding_side = "left"
    prompts = [format_prompt_text(tokenizer, str(row.get("natural_question") or "")) for row in rows]
    enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
    return {k: v.to(device) for k, v in enc.items()}


def candidate_top1(rows: list[dict[str, Any]], device: str) -> torch.Tensor:
    slots: list[int] = []
    for row in rows:
        cands = list(row.get("qwen_cross_encoder_top_candidates") or [])
        if cands:
            slots.append(int(cands[0].get("alpm_slot_index", 0)))
        else:
            slots.append(int(row.get("alpm_slot_index") or 0))
    return torch.tensor(slots, dtype=torch.long, device=device)


def select_delta_indices(base_logits: torch.Tensor, teacher_logits: torch.Tensor, topk: int) -> torch.Tensor:
    delta = (teacher_logits - base_logits).abs()
    return torch.topk(delta, k=min(int(topk), delta.shape[-1]), dim=-1).indices


def delta_mse_loss(
    *,
    base_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    topk: int,
    preserve_weight: float,
    preserve_topk: int,
    tau: float,
) -> torch.Tensor:
    idx = select_delta_indices(base_logits, teacher_logits, topk)
    base_sel = torch.gather(base_logits, dim=-1, index=idx)
    teacher_sel = torch.gather(teacher_logits, dim=-1, index=idx)
    student_sel = torch.gather(student_logits, dim=-1, index=idx)
    teacher_delta = teacher_sel - base_sel
    student_delta = student_sel - base_sel
    teacher_delta = teacher_delta - teacher_delta.mean(dim=-1, keepdim=True)
    student_delta = student_delta - student_delta.mean(dim=-1, keepdim=True)
    loss = F.mse_loss(student_delta, teacher_delta)
    if preserve_weight > 0 and preserve_topk > 0:
        base_idx = torch.topk(base_logits, k=min(int(preserve_topk), base_logits.shape[-1]), dim=-1).indices
        base_preserve = torch.gather(base_logits, dim=-1, index=base_idx)
        student_preserve = torch.gather(student_logits, dim=-1, index=base_idx)
        preserve = F.kl_div(
            F.log_softmax(student_preserve / float(tau), dim=-1),
            F.softmax(base_preserve.detach() / float(tau), dim=-1),
            reduction="batchmean",
        ) * (float(tau) ** 2)
        loss = loss + float(preserve_weight) * preserve
    return loss


def split_rows(rows_all: list[dict[str, Any]], split_mod: int, dev_remainder: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train_rows = [row for idx, row in enumerate(rows_all) if idx % int(split_mod) != int(dev_remainder)]
    dev_rows = [row for idx, row in enumerate(rows_all) if idx % int(split_mod) == int(dev_remainder)]
    if not train_rows or not dev_rows:
        raise ValueError("empty train/dev split")
    return train_rows, dev_rows


def command_train(args: argparse.Namespace) -> None:
    start = time.time()
    rng = random.Random(int(args.seed))
    alpm = load_module(Path(args.alpm_module), "alpm_common_tmp")
    soft = load_module(Path(args.soft_module), "soft_prefix_tmp")
    rows_all = read_jsonl(args.routed_rows_jsonl)
    train_rows, dev_rows = split_rows(rows_all, int(args.split_mod), int(args.dev_remainder))
    tokenizer, model = alpm.load_model_and_tokenizer(args.model_name_or_path, args.device, dtype=args.dtype)
    if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    layers = parse_int_list(args.target_layers)
    targets = parse_name_list(args.target_modules)
    wrapped = install_lora_adapters(model, layers=layers, target_modules=targets, rank=int(args.rank), alpha=float(args.lora_alpha))
    for param in lora_parameters(wrapped):
        param.requires_grad_(True)
    memory = soft.load_state(Path(args.soft_prefix_state_pt), args.device, override_scale=float(args.memory_scale))
    opt = torch.optim.AdamW(lora_parameters(wrapped), lr=float(args.lr), weight_decay=float(args.weight_decay))
    logs: list[dict[str, Any]] = []
    for step in range(1, int(args.steps) + 1):
        batch = [train_rows[rng.randrange(len(train_rows))] for _ in range(int(args.batch_size))]
        enc = prompt_batch(alpm, tokenizer, batch, args.device)
        input_ids = enc["input_ids"]
        attention_mask = enc["attention_mask"]
        slots = candidate_top1(batch, args.device)[:, None]
        weights = torch.ones((len(batch), 1), device=args.device)
        losses: list[torch.Tensor] = []
        for _trace_idx in range(int(args.trace_steps)):
            with torch.no_grad(), lora_enabled(wrapped, False):
                base_out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
                base_logits = base_out.logits[:, -1, :].float().detach()
                teacher_logits, _aug_ids, _aug_mask = soft.augmented_forward(
                    model=model,
                    memory=memory,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    slot_ids=slots,
                    weights=weights,
                )
                teacher_last = teacher_logits[:, -1, :].float().detach()
            with lora_enabled(wrapped, True):
                student_out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
                student_logits = student_out.logits[:, -1, :].float()
            losses.append(
                delta_mse_loss(
                    base_logits=base_logits,
                    teacher_logits=teacher_last,
                    student_logits=student_logits,
                    topk=int(args.delta_topk),
                    preserve_weight=float(args.preserve_weight),
                    preserve_topk=int(args.preserve_topk),
                    tau=float(args.tau),
                )
            )
            next_ids = torch.argmax(teacher_last, dim=-1)
            input_ids = torch.cat([input_ids, next_ids[:, None]], dim=1)
            attention_mask = torch.cat([attention_mask, torch.ones_like(next_ids[:, None])], dim=1)
        loss = torch.stack(losses).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lora_parameters(wrapped), float(args.grad_clip))
        opt.step()
        if step == 1 or step % int(args.log_every) == 0 or step == int(args.steps):
            logs.append({"step": step, "loss": float(loss.detach().cpu()), "elapsed_sec": round(time.time() - start, 1)})
            print(json.dumps(logs[-1], sort_keys=True), flush=True)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    state = {
        "artifact_type": "soft_prefix_lora_merge_state_v1",
        "training_objective": "match_alpm_source_induced_logit_delta_no_answer_ce",
        "lora_state_dict": lora_state_dict(wrapped),
        "wrapped_module_names": [item.name for item in wrapped],
        "target_layers": list(layers),
        "target_modules": list(targets),
        "rank": int(args.rank),
        "lora_alpha": float(args.lora_alpha),
        "memory_scale": float(args.memory_scale),
        "trace_steps": int(args.trace_steps),
        "delta_topk": int(args.delta_topk),
        "preserve_weight": float(args.preserve_weight),
        "preserve_topk": int(args.preserve_topk),
        "train_rows": len(train_rows),
        "dev_rows": len(dev_rows),
        "qa_answer_ce_used": False,
        "qa_answer_label_supervision_used": False,
        "source_visible_decode": False,
        "source_kv_used": False,
        "final3610_used": False,
    }
    torch.save(state, out / "lora_state.pt")
    write_json(
        out / "summary.json",
        {
            **{k: v for k, v in state.items() if k != "lora_state_dict"},
            "state_path": str(out / "lora_state.pt"),
            "logs": logs,
            "elapsed_sec": round(time.time() - start, 1),
        },
    )


def load_lora_merge_state(model: torch.nn.Module, path: Path, device: str) -> tuple[Any, list[Any]]:
    payload = torch.load(path, map_location="cpu")
    wrapped = install_lora_adapters(
        model,
        layers=tuple(int(x) for x in payload["target_layers"]),
        target_modules=tuple(str(x) for x in payload["target_modules"]),
        rank=int(payload["rank"]),
        alpha=float(payload["lora_alpha"]),
    )
    load_lora_state_dict(wrapped, payload["lora_state_dict"])
    for item in wrapped:
        item.module.to(device)
        item.module.eval()
    return payload, wrapped


def command_generate(args: argparse.Namespace) -> None:
    start = time.time()
    alpm = load_module(Path(args.alpm_module), "alpm_common_tmp")
    rows_all = read_jsonl(args.routed_rows_jsonl)
    _train_rows, dev_rows = split_rows(rows_all, int(args.split_mod), int(args.dev_remainder))
    rows = [
        row
        for local_idx, row in enumerate(dev_rows)
        if int(args.row_shard_count) <= 1 or local_idx % int(args.row_shard_count) == int(args.row_shard_index)
    ]
    tokenizer, model = alpm.load_model_and_tokenizer(args.model_name_or_path, args.device, dtype=args.dtype)
    if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token
    _payload, wrapped = load_lora_merge_state(model, Path(args.lora_state_pt), args.device)
    model.eval()
    tokenizer.padding_side = "left"
    pad = pad_token_id(tokenizer)
    eos = getattr(tokenizer, "eos_token_id", None)
    out_rows: list[dict[str, Any]] = []
    with lora_enabled(wrapped, True):
        for off in range(0, len(rows), int(args.batch_size)):
            batch = rows[off : off + int(args.batch_size)]
            enc = prompt_batch(alpm, tokenizer, batch, args.device)
            input_ids = enc["input_ids"]
            mask = enc["attention_mask"]
            done = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=args.device)
            generated: list[torch.Tensor] = []
            for _ in range(int(args.max_new_tokens)):
                with torch.no_grad():
                    logits = model(input_ids=input_ids, attention_mask=mask, use_cache=False).logits[:, -1, :].float()
                next_ids = torch.argmax(logits, dim=-1)
                if eos is not None:
                    next_ids = torch.where(done, torch.full_like(next_ids, pad), next_ids)
                    done = done | (next_ids == int(eos))
                generated.append(next_ids.detach().clone())
                input_ids = torch.cat([input_ids, next_ids[:, None]], dim=1)
                mask = torch.cat([mask, torch.ones_like(next_ids[:, None])], dim=1)
                if eos is not None and bool(done.all()):
                    break
            gen = torch.stack(generated, dim=1) if generated else torch.empty((input_ids.shape[0], 0), device=args.device, dtype=torch.long)
            for bidx, row in enumerate(batch):
                pred = tokenizer.decode(gen[bidx].detach().cpu().tolist(), skip_special_tokens=True).strip()
                answers = [str(x) for x in row.get("answers", [])]
                out_rows.append(
                    {
                        "artifact_type": "soft_prefix_lora_merge_generation_row_v1",
                        "source_dataset": row.get("source_dataset") or row.get("dataset"),
                        "natural_question_hash": row.get("natural_question_hash"),
                        "prediction": pred,
                        "containment_hit": contains_any(pred, answers),
                        "repetition_flag": repetition_flag(pred),
                        "source_visible_decode": False,
                        "source_kv_used": False,
                        "teacher_trace_used_for_generation": False,
                        "qa_answer_ce_used": False,
                        "qa_answer_label_supervision_used": False,
                        "final3610_used": False,
                    }
                )
    out = Path(args.output_dir)
    write_jsonl(out / f"generation_rows_shard{int(args.row_shard_index):02d}.jsonl", out_rows)
    by: dict[str, dict[str, int]] = {}
    for row in out_rows:
        ds = str(row.get("source_dataset") or "unknown")
        bucket = by.setdefault(ds, {"rows": 0, "hits": 0, "repetition": 0})
        bucket["rows"] += 1
        bucket["hits"] += int(bool(row["containment_hit"]))
        bucket["repetition"] += int(bool(row["repetition_flag"]))
    summary = {
        "artifact_type": "soft_prefix_lora_merge_generation_summary_v1",
        "rows": len(out_rows),
        "hits": sum(int(bool(row["containment_hit"])) for row in out_rows),
        "repetition": sum(int(bool(row["repetition_flag"])) for row in out_rows),
        "dataset_counts": by,
        "row_shard_index": int(args.row_shard_index),
        "row_shard_count": int(args.row_shard_count),
        "dev_rows_total": len(dev_rows),
        "elapsed_sec": round(time.time() - start, 1),
        "source_visible_decode": False,
        "source_kv_used": False,
        "teacher_trace_used_for_generation": False,
        "qa_answer_ce_used": False,
        "qa_answer_label_supervision_used": False,
        "final3610_used": False,
    }
    write_json(out / f"summary_shard{int(args.row_shard_index):02d}.json", summary)
    print(json.dumps(summary, sort_keys=True), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--alpm-module", default="src/training/fastmem/alpm/common.py")
    parser.add_argument("--soft-module", default="scripts/training/fastmem/alpm/run_soft_prefix_alpm.py")
    sub = parser.add_subparsers(required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--model-name-or-path", required=True)
    tr.add_argument("--soft-prefix-state-pt", required=True)
    tr.add_argument("--routed-rows-jsonl", required=True)
    tr.add_argument("--output-dir", required=True)
    tr.add_argument("--device", default="cuda:0")
    tr.add_argument("--dtype", default="bfloat16")
    tr.add_argument("--memory-scale", type=float, default=1.5)
    tr.add_argument("--target-layers", default="32,35")
    tr.add_argument("--target-modules", default="q_proj,o_proj")
    tr.add_argument("--rank", type=int, default=8)
    tr.add_argument("--lora-alpha", type=float, default=16.0)
    tr.add_argument("--steps", type=int, default=200)
    tr.add_argument("--batch-size", type=int, default=8)
    tr.add_argument("--lr", type=float, default=3e-4)
    tr.add_argument("--weight-decay", type=float, default=0.0)
    tr.add_argument("--trace-steps", type=int, default=4)
    tr.add_argument("--delta-topk", type=int, default=128)
    tr.add_argument("--preserve-topk", type=int, default=128)
    tr.add_argument("--preserve-weight", type=float, default=0.05)
    tr.add_argument("--tau", type=float, default=2.0)
    tr.add_argument("--grad-clip", type=float, default=1.0)
    tr.add_argument("--log-every", type=int, default=25)
    tr.add_argument("--seed", type=int, default=1234)
    tr.add_argument("--split-mod", type=int, default=2)
    tr.add_argument("--dev-remainder", type=int, default=1)
    tr.set_defaults(func=command_train)
    ge = sub.add_parser("generate")
    ge.add_argument("--model-name-or-path", required=True)
    ge.add_argument("--lora-state-pt", required=True)
    ge.add_argument("--routed-rows-jsonl", required=True)
    ge.add_argument("--output-dir", required=True)
    ge.add_argument("--device", default="cuda:0")
    ge.add_argument("--dtype", default="bfloat16")
    ge.add_argument("--split-mod", type=int, default=2)
    ge.add_argument("--dev-remainder", type=int, default=1)
    ge.add_argument("--row-shard-index", type=int, default=0)
    ge.add_argument("--row-shard-count", type=int, default=1)
    ge.add_argument("--max-new-tokens", type=int, default=16)
    ge.add_argument("--batch-size", type=int, default=32)
    ge.set_defaults(func=command_generate)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
