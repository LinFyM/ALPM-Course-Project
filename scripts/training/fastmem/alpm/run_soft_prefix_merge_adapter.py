#!/usr/bin/env python3
"""Low-rank output-adapter consolidation smoke for soft-prefix ALPM."""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import re
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F


def load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot_import:{path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def normalize(text: str | None) -> str:
    value = (text or "").lower()
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return " ".join(value.split())


def contains_any(prediction: str, answers: list[str]) -> bool:
    pred = normalize(prediction)
    return any((gold := normalize(str(ans))) and gold in pred for ans in answers)


def repetition_flag(text: str) -> bool:
    toks = normalize(text).split()
    if len(toks) < 8:
        return False
    grams = [" ".join(toks[i : i + 3]) for i in range(max(0, len(toks) - 2))]
    return len(grams) != len(set(grams))


class OutputAdapter(torch.nn.Module):
    def __init__(self, hidden_size: int, vocab_size: int, rank: int, scale: float) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.vocab_size = int(vocab_size)
        self.rank = int(rank)
        self.scale = float(scale)
        self.a = torch.nn.Parameter(torch.randn(hidden_size, rank) * 0.01)
        self.b = torch.nn.Parameter(torch.zeros(rank, vocab_size))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return (hidden.float() @ self.a.float() @ self.b.float()) * self.scale


def candidate_top1(rows: list[dict[str, Any]], device: str) -> torch.Tensor:
    slots: list[int] = []
    for row in rows:
        cands = list(row.get("qwen_cross_encoder_top_candidates") or [])
        if cands:
            slots.append(int(cands[0].get("alpm_slot_index", 0)))
        else:
            slots.append(int(row.get("alpm_slot_index") or 0))
    return torch.tensor(slots, dtype=torch.long, device=device)


def prompt_batch(alpm: Any, tokenizer: Any, rows: list[dict[str, Any]], device: str) -> dict[str, torch.Tensor]:
    tokenizer.padding_side = "left"
    prompts = [alpm.format_prompt_text(tokenizer, str(row.get("natural_question") or "")) for row in rows]
    enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
    return {k: v.to(device) for k, v in enc.items()}


@torch.no_grad()
def teacher_and_base_logits(
    *,
    alpm: Any,
    soft: Any,
    model: Any,
    memory: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    inputs = prompt_batch(alpm, tokenizer, rows, device)
    base_out = model(**inputs, use_cache=False, output_hidden_states=True)
    base_logits = base_out.logits[:, -1, :].float()
    hidden = base_out.hidden_states[-1][:, -1, :].float()
    slots = candidate_top1(rows, device)
    weights = torch.ones((len(rows), 1), device=device)
    slot_ids = slots[:, None]
    teacher_logits, _aug_ids, _aug_mask = soft.augmented_forward(
        model=model,
        memory=memory,
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        slot_ids=slot_ids,
        weights=weights,
    )
    return hidden, base_logits, teacher_logits[:, -1, :].float()


@torch.no_grad()
def teacher_trace_and_base_logits(
    *,
    alpm: Any,
    soft: Any,
    model: Any,
    memory: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    device: str,
    trace_steps: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    inputs = prompt_batch(alpm, tokenizer, rows, device)
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]
    slots = candidate_top1(rows, device)[:, None]
    weights = torch.ones((len(rows), 1), device=device)
    hidden_parts: list[torch.Tensor] = []
    base_parts: list[torch.Tensor] = []
    teacher_parts: list[torch.Tensor] = []
    for _step in range(int(trace_steps)):
        base_out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, output_hidden_states=True)
        base_logits = base_out.logits[:, -1, :].float()
        hidden_parts.append(base_out.hidden_states[-1][:, -1, :].float())
        base_parts.append(base_logits)
        teacher_logits, _aug_ids, _aug_mask = soft.augmented_forward(
            model=model,
            memory=memory,
            input_ids=input_ids,
            attention_mask=attention_mask,
            slot_ids=slots,
            weights=weights,
        )
        last_teacher = teacher_logits[:, -1, :].float()
        teacher_parts.append(last_teacher)
        next_ids = torch.argmax(last_teacher, dim=-1)
        input_ids = torch.cat([input_ids, next_ids[:, None]], dim=1)
        attention_mask = torch.cat([attention_mask, torch.ones_like(next_ids[:, None])], dim=1)
    return torch.cat(hidden_parts, dim=0), torch.cat(base_parts, dim=0), torch.cat(teacher_parts, dim=0)


def command_train(args: argparse.Namespace) -> None:
    start = time.time()
    rng = random.Random(int(args.seed))
    alpm = load_module(Path(args.alpm_module), "alpm_tmp")
    soft = load_module(Path(args.soft_module), "soft_tmp")
    rows_all = read_jsonl(Path(args.routed_rows_jsonl))
    train_rows = [row for idx, row in enumerate(rows_all) if idx % int(args.split_mod) != int(args.dev_remainder)]
    dev_rows = [row for idx, row in enumerate(rows_all) if idx % int(args.split_mod) == int(args.dev_remainder)]
    tokenizer, model = alpm.load_model_and_tokenizer(args.model_name_or_path, args.device, dtype=args.dtype)
    if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    memory = soft.load_state(Path(args.soft_prefix_state_pt), args.device, override_scale=float(args.memory_scale))
    vocab = int(getattr(model.config, "vocab_size"))
    hidden = int(getattr(model.config, "hidden_size"))
    adapter = OutputAdapter(hidden, vocab, int(args.rank), float(args.adapter_scale)).to(args.device)
    opt = torch.optim.AdamW(adapter.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    logs: list[dict[str, Any]] = []
    for step in range(1, int(args.steps) + 1):
        batch = [train_rows[rng.randrange(len(train_rows))] for _ in range(int(args.batch_size))]
        if int(args.trace_steps) <= 1:
            hidden_t, base_logits, teacher_logits = teacher_and_base_logits(
                alpm=alpm, soft=soft, model=model, memory=memory, tokenizer=tokenizer, rows=batch, device=args.device
            )
        else:
            hidden_t, base_logits, teacher_logits = teacher_trace_and_base_logits(
                alpm=alpm,
                soft=soft,
                model=model,
                memory=memory,
                tokenizer=tokenizer,
                rows=batch,
                device=args.device,
                trace_steps=int(args.trace_steps),
            )
        student_logits = base_logits + adapter(hidden_t)
        _, idx = torch.topk(teacher_logits, k=min(int(args.topk), teacher_logits.shape[-1]), dim=-1)
        teacher_sel = torch.gather(teacher_logits, dim=-1, index=idx)
        student_sel = torch.gather(student_logits, dim=-1, index=idx)
        loss = F.kl_div(
            F.log_softmax(student_sel / float(args.tau), dim=-1),
            F.softmax(teacher_sel / float(args.tau), dim=-1),
            reduction="batchmean",
        ) * (float(args.tau) ** 2)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), float(args.grad_clip))
        opt.step()
        if step == 1 or step % int(args.log_every) == 0 or step == int(args.steps):
            logs.append({"step": step, "loss": float(loss.detach().cpu()), "elapsed_sec": round(time.time() - start, 1)})
            print(json.dumps(logs[-1], sort_keys=True), flush=True)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    objective = (
        "match_soft_prefix_memory_on_teacher_trajectory_topk_logits_no_answer_ce"
        if int(args.trace_steps) > 1
        else "match_soft_prefix_memory_on_first_step_topk_logits_no_answer_ce"
    )
    state = {
        "artifact_type": "soft_prefix_merge_output_adapter_state_v1",
        "state_dict": adapter.state_dict(),
        "hidden_size": hidden,
        "vocab_size": vocab,
        "rank": int(args.rank),
        "adapter_scale": float(args.adapter_scale),
        "training_objective": objective,
        "trace_steps": int(args.trace_steps),
        "train_rows": len(train_rows),
        "dev_rows": len(dev_rows),
        "qa_answer_ce_used": False,
        "qa_answer_label_supervision_used": False,
        "source_visible_decode": False,
        "source_kv_used": False,
        "final3610_used": False,
    }
    torch.save(state, out / "adapter_state.pt")
    write_json(
        out / "summary.json",
        {
            **{k: v for k, v in state.items() if k != "state_dict"},
            "state_path": str(out / "adapter_state.pt"),
            "logs": logs,
            "elapsed_sec": round(time.time() - start, 1),
        },
    )


def load_adapter(path: Path, device: str, override_scale: float | None = None) -> OutputAdapter:
    payload = torch.load(path, map_location="cpu")
    adapter = OutputAdapter(
        int(payload["hidden_size"]),
        int(payload["vocab_size"]),
        int(payload["rank"]),
        float(payload["adapter_scale"] if override_scale is None else override_scale),
    )
    adapter.load_state_dict(payload["state_dict"])
    adapter.to(device)
    adapter.eval()
    return adapter


def command_generate(args: argparse.Namespace) -> None:
    start = time.time()
    alpm = load_module(Path(args.alpm_module), "alpm_tmp")
    rows_all = read_jsonl(Path(args.routed_rows_jsonl))
    dev_rows = [
        row
        for idx, row in enumerate(rows_all)
        if idx % int(args.split_mod) == int(args.dev_remainder)
    ]
    rows = [
        row
        for local_idx, row in enumerate(dev_rows)
        if int(args.row_shard_count) <= 1 or local_idx % int(args.row_shard_count) == int(args.row_shard_index)
    ]
    tokenizer, model = alpm.load_model_and_tokenizer(args.model_name_or_path, args.device, dtype=args.dtype)
    if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    adapter = load_adapter(Path(args.adapter_state_pt), args.device, override_scale=float(args.adapter_scale))
    tokenizer.padding_side = "left"
    pad = alpm.pad_token_id(tokenizer)
    eos = getattr(tokenizer, "eos_token_id", None)
    out_rows: list[dict[str, Any]] = []
    for off in range(0, len(rows), int(args.batch_size)):
        batch = rows[off : off + int(args.batch_size)]
        enc = prompt_batch(alpm, tokenizer, batch, args.device)
        input_ids = enc["input_ids"]
        mask = enc["attention_mask"]
        done = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=args.device)
        generated: list[torch.Tensor] = []
        for _ in range(int(args.max_new_tokens)):
            with torch.no_grad():
                out = model(input_ids=input_ids, attention_mask=mask, use_cache=False, output_hidden_states=True)
                logits = out.logits[:, -1, :].float() + adapter(out.hidden_states[-1][:, -1, :].float())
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
                    "artifact_type": "soft_prefix_merge_adapter_generation_row_v1",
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
        b = by.setdefault(ds, {"rows": 0, "hits": 0, "repetition": 0})
        b["rows"] += 1
        b["hits"] += int(bool(row["containment_hit"]))
        b["repetition"] += int(bool(row["repetition_flag"]))
    summary = {
        "artifact_type": "soft_prefix_merge_adapter_generation_summary_v1",
        "rows": len(out_rows),
        "hits": sum(int(bool(r["containment_hit"])) for r in out_rows),
        "repetition": sum(int(bool(r["repetition_flag"])) for r in out_rows),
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
    p = argparse.ArgumentParser()
    p.add_argument("--alpm-module", default="src/training/fastmem/alpm/common.py")
    p.add_argument("--soft-module", default="scripts/training/fastmem/alpm/run_soft_prefix_alpm.py")
    sub = p.add_subparsers(required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--model-name-or-path", required=True)
    tr.add_argument("--soft-prefix-state-pt", required=True)
    tr.add_argument("--routed-rows-jsonl", required=True)
    tr.add_argument("--output-dir", required=True)
    tr.add_argument("--device", default="cuda:0")
    tr.add_argument("--dtype", default="bfloat16")
    tr.add_argument("--memory-scale", type=float, default=1.5)
    tr.add_argument("--rank", type=int, default=64)
    tr.add_argument("--adapter-scale", type=float, default=1.0)
    tr.add_argument("--steps", type=int, default=200)
    tr.add_argument("--batch-size", type=int, default=16)
    tr.add_argument("--lr", type=float, default=1e-3)
    tr.add_argument("--weight-decay", type=float, default=0.0)
    tr.add_argument("--topk", type=int, default=64)
    tr.add_argument("--tau", type=float, default=2.0)
    tr.add_argument("--trace-steps", type=int, default=1)
    tr.add_argument("--grad-clip", type=float, default=1.0)
    tr.add_argument("--log-every", type=int, default=25)
    tr.add_argument("--seed", type=int, default=1234)
    tr.add_argument("--split-mod", type=int, default=2)
    tr.add_argument("--dev-remainder", type=int, default=1)
    tr.set_defaults(func=command_train)
    ge = sub.add_parser("generate")
    ge.add_argument("--model-name-or-path", required=True)
    ge.add_argument("--adapter-state-pt", required=True)
    ge.add_argument("--routed-rows-jsonl", required=True)
    ge.add_argument("--output-dir", required=True)
    ge.add_argument("--device", default="cuda:0")
    ge.add_argument("--dtype", default="bfloat16")
    ge.add_argument("--adapter-scale", type=float, default=1.0)
    ge.add_argument("--split-mod", type=int, default=2)
    ge.add_argument("--dev-remainder", type=int, default=1)
    ge.add_argument("--row-shard-index", type=int, default=0)
    ge.add_argument("--row-shard-count", type=int, default=1)
    ge.add_argument("--max-new-tokens", type=int, default=16)
    ge.add_argument("--batch-size", type=int, default=32)
    ge.set_defaults(func=command_generate)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
