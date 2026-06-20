#!/usr/bin/env python3
"""Soft-prefix ALPM P0.

Each fact slot stores K continuous prefix vectors. Decode remains source-hidden:
no source text, no source KV, and no teacher trace is provided at generation.
"""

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


def load_module(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("alpm_tmp", path)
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


class SoftPrefixMemory(torch.nn.Module):
    def __init__(self, num_slots: int, prefix_tokens: int, hidden_size: int, scale: float) -> None:
        super().__init__()
        self.num_slots = int(num_slots)
        self.prefix_tokens = int(prefix_tokens)
        self.hidden_size = int(hidden_size)
        self.scale = float(scale)
        self.z = torch.nn.Parameter(torch.zeros(num_slots, prefix_tokens, hidden_size))

    def clamp_identity(self) -> None:
        with torch.no_grad():
            self.z[0].zero_()

    def prefix(self, slot_ids: torch.Tensor, weights: torch.Tensor | None = None) -> torch.Tensor:
        if slot_ids.dim() == 1:
            out = self.z.index_select(0, slot_ids.to(self.z.device))
            return out * self.scale
        flat = self.z.index_select(0, slot_ids.reshape(-1).to(self.z.device))
        flat = flat.reshape(slot_ids.shape[0], slot_ids.shape[1], self.prefix_tokens, self.hidden_size)
        if weights is None:
            weights = torch.ones(slot_ids.shape, device=slot_ids.device, dtype=torch.float32)
        weights = weights.to(device=flat.device, dtype=torch.float32)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        out = torch.einsum("bs,bskd->bkd", weights, flat)
        return out * self.scale


def init_from_targets(memory: SoftPrefixMemory, rows: list[dict[str, Any]], tokenizer: Any, model: Any, noise: float) -> None:
    init_from_token_positions_field(memory, rows, tokenizer, model, noise, text_field="target_text")


def init_from_writer_source_gap_token_positions(
    memory: SoftPrefixMemory, rows: list[dict[str, Any]], tokenizer: Any, model: Any, noise: float
) -> None:
    """Initialize like target-token control, but from raw-source extracted gaps."""
    init_from_token_positions_field(memory, rows, tokenizer, model, noise, text_field="writer_source_gap_text")


def init_from_token_positions_field(
    memory: SoftPrefixMemory,
    rows: list[dict[str, Any]],
    tokenizer: Any,
    model: Any,
    noise: float,
    *,
    text_field: str,
) -> None:
    emb = model.get_input_embeddings().weight.detach().float().cpu()
    with torch.no_grad():
        memory.z.zero_()
        for row in rows:
            slot = int(row.get("alpm_slot_index", 0))
            if slot <= 0 or slot >= memory.num_slots:
                continue
            ids = list(tokenizer(str(row.get(text_field) or ""), add_special_tokens=False).input_ids)
            if not ids:
                continue
            vecs = []
            for k in range(memory.prefix_tokens):
                vecs.append(emb[int(ids[min(k, len(ids) - 1)])])
            memory.z[slot].copy_(torch.stack(vecs, dim=0))
        if noise > 0:
            memory.z[1:].add_(torch.randn_like(memory.z[1:]) * float(noise))
        memory.clamp_identity()


def init_from_source_cues(memory: SoftPrefixMemory, rows: list[dict[str, Any]], tokenizer: Any, model: Any, noise: float) -> None:
    """Initialize slot prefixes from source-derived cue text, never target text."""
    init_from_text_field(memory, rows, tokenizer, model, noise, text_field="value_prompt_text")


def init_from_writer_sources(memory: SoftPrefixMemory, rows: list[dict[str, Any]], tokenizer: Any, model: Any, noise: float) -> None:
    """Initialize slot prefixes from unmasked writer source text, never target_text."""
    init_from_text_field(memory, rows, tokenizer, model, noise, text_field="source_text_for_writer")


def init_from_writer_source_gaps(memory: SoftPrefixMemory, rows: list[dict[str, Any]], tokenizer: Any, model: Any, noise: float) -> None:
    """Initialize slot prefixes from spans extracted from unmasked writer source."""
    init_from_text_field(memory, rows, tokenizer, model, noise, text_field="writer_source_gap_text")


def init_from_text_field(
    memory: SoftPrefixMemory,
    rows: list[dict[str, Any]],
    tokenizer: Any,
    model: Any,
    noise: float,
    *,
    text_field: str,
) -> None:
    emb = model.get_input_embeddings().weight.detach().float().cpu()
    with torch.no_grad():
        memory.z.zero_()
        for row in rows:
            slot = int(row.get("alpm_slot_index", 0))
            if slot <= 0 or slot >= memory.num_slots:
                continue
            ids = list(tokenizer(str(row.get(text_field) or ""), add_special_tokens=False).input_ids)
            if not ids:
                continue
            vecs = []
            for k in range(memory.prefix_tokens):
                start = int(k * len(ids) / memory.prefix_tokens)
                end = int((k + 1) * len(ids) / memory.prefix_tokens)
                chunk = ids[start : max(end, start + 1)]
                chunk_tensor = torch.tensor([int(x) for x in chunk], dtype=torch.long)
                vecs.append(emb.index_select(0, chunk_tensor).mean(dim=0))
            memory.z[slot].copy_(torch.stack(vecs, dim=0))
        if noise > 0:
            memory.z[1:].add_(torch.randn_like(memory.z[1:]) * float(noise))
        memory.clamp_identity()


def init_contract(init: str) -> dict[str, Any]:
    return {
        "memory_init": init,
        "target_text_used_for_init": init == "target_tokens",
        "source_cue_used_for_init": init == "source_cue_mean",
        "writer_source_used_for_init": init == "writer_source_mean",
        "writer_source_gap_used_for_init": init in {"writer_source_gap_tokens", "writer_source_gap_token_positions"},
        "target_text_used_for_training_loss": True,
        "strict_source_writer_training_objective": False,
        "strict_writer_stage": "writer_source_initialization_only"
        if init == "writer_source_mean"
        else (
            "writer_source_gap_token_position_initialization_only"
            if init == "writer_source_gap_token_positions"
            else "writer_source_gap_initialization_only"
            if init == "writer_source_gap_tokens"
            else ("source_cue_initialization_only" if init == "source_cue_mean" else "legacy_or_control_init")
        ),
    }


def train_hyperparameter_contract(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "steps": int(args.steps),
        "batch_size": int(args.batch_size),
        "max_seq_len": int(args.max_seq_len),
        "lr": float(args.lr),
        "margin": float(args.margin),
        "margin_weight": float(args.margin_weight),
        "z_l2_weight": float(args.z_l2_weight),
        "grad_clip": float(args.grad_clip),
        "log_every": int(args.log_every),
        "seed": int(args.seed),
    }


def augmented_forward(
    *,
    model: Any,
    memory: SoftPrefixMemory,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    slot_ids: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tok = model.get_input_embeddings()(input_ids)
    pref = memory.prefix(slot_ids, weights=weights).to(device=tok.device, dtype=tok.dtype)
    inputs_embeds = torch.cat([pref, tok], dim=1)
    pref_mask = torch.ones((input_ids.shape[0], pref.shape[1]), device=attention_mask.device, dtype=attention_mask.dtype)
    aug_mask = torch.cat([pref_mask, attention_mask], dim=1)
    dummy = torch.zeros((input_ids.shape[0], pref.shape[1]), device=input_ids.device, dtype=input_ids.dtype)
    aug_ids = torch.cat([dummy, input_ids], dim=1)
    return model(inputs_embeds=inputs_embeds, attention_mask=aug_mask, use_cache=False).logits, aug_ids, aug_mask


def target_nll(logits: torch.Tensor, aug_input_ids: torch.Tensor, aug_label_mask: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = aug_input_ids[:, 1:].contiguous()
    shift_mask = aug_label_mask[:, 1:].contiguous()
    losses = F.cross_entropy(shift_logits.reshape(-1, shift_logits.shape[-1]).float(), shift_labels.reshape(-1), reduction="none")
    losses = losses.reshape_as(shift_labels)
    return (losses * shift_mask.float()).sum(dim=1) / shift_mask.float().sum(dim=1).clamp_min(1.0)


def candidate_tensors(rows: list[dict[str, Any]], *, top_n: int, temperature: float, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    slots_all: list[list[int]] = []
    weights_all: list[list[float]] = []
    for row in rows:
        cands = list(row.get("qwen_cross_encoder_top_candidates") or [])[:top_n]
        if not cands:
            cands = [{"alpm_slot_index": int(row.get("alpm_slot_index") or 0), "qwen_cross_encoder_score": 0.0}]
        while len(cands) < top_n:
            cands.append(cands[-1])
        slots = [int(c.get("alpm_slot_index", 0)) for c in cands[:top_n]]
        scores = torch.tensor([float(c.get("qwen_cross_encoder_score", 0.0)) for c in cands[:top_n]], dtype=torch.float32)
        weights = torch.ones(1, dtype=torch.float32) if top_n <= 1 else torch.softmax((scores - scores.max()) / max(float(temperature), 1e-6), dim=0)
        slots_all.append(slots)
        weights_all.append([float(x) for x in weights.tolist()])
    return torch.tensor(slots_all, device=device, dtype=torch.long), torch.tensor(weights_all, device=device, dtype=torch.float32)


def save_state(path: Path, memory: SoftPrefixMemory, payload: dict[str, Any]) -> None:
    if not memory_state_is_finite(memory):
        raise ValueError("nonfinite_memory_state")
    path.parent.mkdir(parents=True, exist_ok=True)
    data = dict(payload)
    data.update(
        {
            "artifact_type": "soft_prefix_alpm_state_v1",
            "state_dict": memory.state_dict(),
            "num_slots": memory.num_slots,
            "prefix_tokens": memory.prefix_tokens,
            "hidden_size": memory.hidden_size,
            "memory_scale": memory.scale,
            "source_visible_decode": False,
            "source_kv_used": False,
            "qa_answer_ce_used": False,
            "qa_answer_label_supervision_used": False,
            "final3610_used": False,
        }
    )
    torch.save(data, path)


def memory_state_is_finite(memory: SoftPrefixMemory) -> bool:
    return bool(torch.isfinite(memory.z.detach()).all().item())


def clone_memory_state(memory: SoftPrefixMemory) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in memory.state_dict().items()}


def restore_memory_state(memory: SoftPrefixMemory, state: dict[str, torch.Tensor]) -> None:
    device = memory.z.device
    restored = {key: value.to(device=device) for key, value in state.items()}
    memory.load_state_dict(restored)


def load_state(path: Path, device: str, override_scale: float | None = None) -> SoftPrefixMemory:
    data = torch.load(path, map_location="cpu")
    memory = SoftPrefixMemory(
        num_slots=int(data["num_slots"]),
        prefix_tokens=int(data["prefix_tokens"]),
        hidden_size=int(data["hidden_size"]),
        scale=float(data["memory_scale"] if override_scale is None else override_scale),
    )
    memory.load_state_dict(data["state_dict"])
    memory.to(device)
    memory.eval()
    return memory


def command_train(args: argparse.Namespace) -> None:
    start = time.time()
    rng = random.Random(int(args.seed))
    alpm = load_module(Path(args.alpm_module))
    rows = read_jsonl(Path(args.alpm_facts_jsonl))
    tokenizer, model = alpm.load_model_and_tokenizer(args.model_name_or_path, args.device, dtype=args.dtype)
    if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    hidden = int(getattr(model.config, "hidden_size"))
    memory = SoftPrefixMemory(len(rows) + 1, int(args.prefix_tokens), hidden, float(args.memory_scale)).to(args.device)
    if args.init == "target_tokens":
        init_from_targets(memory, rows, tokenizer, model, float(args.init_noise))
    elif args.init == "source_cue_mean":
        init_from_source_cues(memory, rows, tokenizer, model, float(args.init_noise))
    elif args.init == "writer_source_mean":
        init_from_writer_sources(memory, rows, tokenizer, model, float(args.init_noise))
    elif args.init == "writer_source_gap_tokens":
        init_from_writer_source_gaps(memory, rows, tokenizer, model, float(args.init_noise))
    elif args.init == "writer_source_gap_token_positions":
        init_from_writer_source_gap_token_positions(memory, rows, tokenizer, model, float(args.init_noise))
    opt = torch.optim.AdamW([memory.z], lr=float(args.lr), weight_decay=0.0)
    logs: list[dict[str, Any]] = []
    training_status = "completed"
    stopped_step: int | None = None
    nonfinite_issue = ""
    last_finite_state = clone_memory_state(memory)
    for step in range(1, int(args.steps) + 1):
        batch = [rows[rng.randrange(len(rows))] for _ in range(int(args.batch_size))]
        ids, mask, labels, metas = alpm.encode_prompt_targets(
            tokenizer, batch, device=args.device, max_seq_len=int(args.max_seq_len), prompt_field="value_prompt_text"
        )
        own = alpm.rows_to_slots(metas, field="alpm_slot_index", device=args.device)
        wrong = alpm.rows_to_slots(metas, field="wrong_alpm_slot_index", device=args.device)
        pref_false = torch.zeros((labels.shape[0], memory.prefix_tokens), device=args.device, dtype=torch.bool)
        aug_labels = torch.cat([pref_false, labels], dim=1)
        opt.zero_grad(set_to_none=True)
        own_logits, own_ids, _ = augmented_forward(model=model, memory=memory, input_ids=ids, attention_mask=mask, slot_ids=own)
        own_nll = target_nll(own_logits, own_ids, aug_labels)
        wrong_logits, wrong_ids, _ = augmented_forward(model=model, memory=memory, input_ids=ids, attention_mask=mask, slot_ids=wrong)
        wrong_nll = target_nll(wrong_logits, wrong_ids, aug_labels)
        margin = torch.relu(float(args.margin) + own_nll - wrong_nll).mean()
        loss = own_nll.mean() + float(args.margin_weight) * margin + float(args.z_l2_weight) * memory.z.pow(2).mean()
        if not bool(torch.isfinite(loss.detach()).item()):
            training_status = "stopped_nonfinite_loss"
            stopped_step = step
            nonfinite_issue = "loss"
            restore_memory_state(memory, last_finite_state)
            logs.append(
                {
                    "step": step,
                    "loss": "nan",
                    "own_nll": "nan",
                    "wrong_nll": "nan",
                    "own_minus_wrong": "nan",
                    "elapsed_sec": round(time.time() - start, 1),
                    "nonfinite_issue": nonfinite_issue,
                }
            )
            break
        loss.backward()
        grads_finite = all(param.grad is None or bool(torch.isfinite(param.grad.detach()).all().item()) for param in [memory.z])
        if not grads_finite:
            training_status = "stopped_nonfinite_grad"
            stopped_step = step
            nonfinite_issue = "grad"
            restore_memory_state(memory, last_finite_state)
            logs.append(
                {
                    "step": step,
                    "loss": float(loss.detach().cpu()),
                    "own_nll": float(own_nll.mean().detach().cpu()),
                    "wrong_nll": float(wrong_nll.mean().detach().cpu()),
                    "own_minus_wrong": float((own_nll - wrong_nll).mean().detach().cpu()),
                    "elapsed_sec": round(time.time() - start, 1),
                    "nonfinite_issue": nonfinite_issue,
                }
            )
            break
        torch.nn.utils.clip_grad_norm_([memory.z], float(args.grad_clip))
        opt.step()
        memory.clamp_identity()
        if not memory_state_is_finite(memory):
            training_status = "stopped_nonfinite_state"
            stopped_step = step
            nonfinite_issue = "state"
            restore_memory_state(memory, last_finite_state)
            logs.append(
                {
                    "step": step,
                    "loss": float(loss.detach().cpu()),
                    "own_nll": float(own_nll.mean().detach().cpu()),
                    "wrong_nll": float(wrong_nll.mean().detach().cpu()),
                    "own_minus_wrong": float((own_nll - wrong_nll).mean().detach().cpu()),
                    "elapsed_sec": round(time.time() - start, 1),
                    "nonfinite_issue": nonfinite_issue,
                }
            )
            break
        last_finite_state = clone_memory_state(memory)
        if step == 1 or step % int(args.log_every) == 0 or step == int(args.steps):
            item = {
                "step": step,
                "loss": float(loss.detach().cpu()),
                "own_nll": float(own_nll.mean().detach().cpu()),
                "wrong_nll": float(wrong_nll.mean().detach().cpu()),
                "own_minus_wrong": float((own_nll - wrong_nll).mean().detach().cpu()),
                "elapsed_sec": round(time.time() - start, 1),
            }
            logs.append(item)
            print(json.dumps(item, sort_keys=True), flush=True)
    out = Path(args.output_dir)
    save_state(
        out / "soft_prefix_state.pt",
        memory,
        {
            "training_objective": "soft_prefix_fact_span_ce_with_wrong_slot_margin",
            "init": args.init,
            "init_contract": init_contract(str(args.init)),
            "train_hyperparameters": train_hyperparameter_contract(args),
            "steps": int(args.steps),
            "training_status": training_status,
            "stopped_step": stopped_step,
            "nonfinite_issue": nonfinite_issue,
            "state_finite": memory_state_is_finite(memory),
            "logs": logs,
            "alpm_facts_jsonl": str(args.alpm_facts_jsonl),
        },
    )
    write_json(
        out / "summary.json",
        {
            "artifact_type": "soft_prefix_alpm_train_summary_v1",
            "rows": len(rows),
            "state_path": str(out / "soft_prefix_state.pt"),
            "logs": logs,
            "elapsed_sec": round(time.time() - start, 1),
            **init_contract(str(args.init)),
            "train_hyperparameters": train_hyperparameter_contract(args),
            "training_status": training_status,
            "stopped_step": stopped_step,
            "nonfinite_issue": nonfinite_issue,
            "state_finite": memory_state_is_finite(memory),
            "qa_answer_ce_used": False,
            "qa_answer_label_supervision_used": False,
            "source_visible_decode": False,
            "source_kv_used": False,
            "final3610_used": False,
        },
    )


def greedy_generate(
    *,
    alpm: Any,
    model: Any,
    memory: SoftPrefixMemory,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    condition: str,
    top_n: int,
    temperature: float,
    max_new_tokens: int,
    batch_size: int,
    device: str,
) -> list[dict[str, Any]]:
    tokenizer.padding_side = "left"
    pad = alpm.pad_token_id(tokenizer)
    eos = getattr(tokenizer, "eos_token_id", None)
    out: list[dict[str, Any]] = []
    for offset in range(0, len(rows), batch_size):
        batch = rows[offset : offset + batch_size]
        rendered = [alpm.format_prompt_text(tokenizer, str(row.get("natural_question") or "")) for row in batch]
        encoded = tokenizer(rendered, return_tensors="pt", padding=True, add_special_tokens=False)
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)
        slot_ids, weights = candidate_tensors(batch, top_n=top_n, temperature=temperature, device=device)
        done = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=device)
        generated_steps: list[torch.Tensor] = []
        for _step in range(int(max_new_tokens)):
            with torch.no_grad():
                logits, _aug_ids, _aug_mask = augmented_forward(
                    model=model,
                    memory=memory,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    slot_ids=slot_ids,
                    weights=weights,
                )
            next_ids = torch.argmax(logits[:, -1, :].float(), dim=-1)
            if eos is not None:
                next_ids = torch.where(done, torch.full_like(next_ids, pad), next_ids)
                done = done | (next_ids == int(eos))
            generated_steps.append(next_ids.detach().clone())
            input_ids = torch.cat([input_ids, next_ids[:, None]], dim=1)
            attention_mask = torch.cat([attention_mask, torch.ones_like(next_ids[:, None])], dim=1)
            if eos is not None and bool(done.all()):
                break
        gen = torch.stack(generated_steps, dim=1) if generated_steps else torch.empty((input_ids.shape[0], 0), device=device, dtype=torch.long)
        for bidx, row in enumerate(batch):
            pred = tokenizer.decode(gen[bidx].detach().cpu().tolist(), skip_special_tokens=True).strip()
            answers = [str(x) for x in row.get("answers", [])]
            out.append(
                {
                    "artifact_type": "soft_prefix_alpm_multiqa_generation_row_v1",
                    "condition": condition,
                    "source_dataset": row.get("source_dataset") or row.get("dataset"),
                    "row_id": row.get("row_id"),
                    "natural_question_hash": row.get("natural_question_hash"),
                    "prediction": pred,
                    "answer_sha1s": [alpm.sha1_text(a) for a in answers],
                    "containment_hit": contains_any(pred, answers),
                    "generated_token_count": int(gen.shape[1]),
                    "repetition_flag": repetition_flag(pred),
                    "candidate_slot_indices": [int(v) for v in slot_ids[bidx].detach().cpu().tolist()],
                    "candidate_weights": [float(v) for v in weights[bidx].detach().cpu().tolist()],
                    "source_visible_decode": False,
                    "source_kv_used": False,
                    "teacher_trace_used_for_generation": False,
                    "qa_answer_ce_used": False,
                    "qa_answer_label_supervision_used": False,
                    "final3610_used": False,
                }
            )
    return out


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_cond: dict[str, dict[str, Any]] = {}
    for row in rows:
        cond = str(row["condition"])
        b = by_cond.setdefault(cond, {"rows": 0, "hits": 0, "repetition": 0, "dataset_counts": {}})
        b["rows"] += 1
        b["hits"] += int(bool(row["containment_hit"]))
        b["repetition"] += int(bool(row["repetition_flag"]))
        ds = str(row.get("source_dataset") or "unknown")
        d = b["dataset_counts"].setdefault(ds, {"rows": 0, "hits": 0, "repetition": 0})
        d["rows"] += 1
        d["hits"] += int(bool(row["containment_hit"]))
        d["repetition"] += int(bool(row["repetition_flag"]))
    return by_cond


def command_generate(args: argparse.Namespace) -> None:
    start = time.time()
    alpm = load_module(Path(args.alpm_module))
    rows_all = read_jsonl(Path(args.routed_rows_jsonl))
    rows = [r for i, r in enumerate(rows_all) if int(args.row_shard_count) <= 1 or i % int(args.row_shard_count) == int(args.row_shard_index)]
    tokenizer, model = alpm.load_model_and_tokenizer(args.model_name_or_path, args.device, dtype=args.dtype)
    if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    override = None if float(args.override_memory_scale) < 0 else float(args.override_memory_scale)
    memory = load_state(Path(args.soft_prefix_state_pt), args.device, override_scale=override)
    condition_rows: list[dict[str, Any]] = []
    for cond in [p.strip() for p in str(args.conditions).split(",") if p.strip()]:
        top_n = int(cond.replace("top", ""))
        condition_rows.extend(
            greedy_generate(
                alpm=alpm,
                model=model,
                memory=memory,
                tokenizer=tokenizer,
                rows=rows,
                condition=cond,
                top_n=top_n,
                temperature=float(args.temperature),
                max_new_tokens=int(args.max_new_tokens),
                batch_size=int(args.batch_size),
                device=args.device,
            )
        )
    out = Path(args.output_dir)
    write_jsonl(out / f"generation_rows_shard{int(args.row_shard_index):02d}.jsonl", condition_rows)
    summary = {
        "artifact_type": "soft_prefix_alpm_multiqa_generation_summary_v1",
        "condition_summaries": summarize(condition_rows),
        "rows": len(rows),
        "row_shard_index": int(args.row_shard_index),
        "row_shard_count": int(args.row_shard_count),
        "elapsed_sec": round(time.time() - start, 1),
        "override_memory_scale": override,
        "source_visible_decode": False,
        "source_kv_used": False,
        "teacher_trace_used_for_generation": False,
        "qa_answer_ce_used": False,
        "qa_answer_label_supervision_used": False,
        "final3610_used": False,
    }
    write_json(out / f"summary_shard{int(args.row_shard_index):02d}.json", summary)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--alpm-module", default="src/training/fastmem/alpm/common.py")
    sub = parser.add_subparsers(required=True)
    train = sub.add_parser("train")
    train.add_argument("--model-name-or-path", required=True)
    train.add_argument("--alpm-facts-jsonl", required=True)
    train.add_argument("--output-dir", required=True)
    train.add_argument("--device", default="cuda:0")
    train.add_argument("--dtype", default="bfloat16")
    train.add_argument("--prefix-tokens", type=int, default=4)
    train.add_argument("--memory-scale", type=float, default=1.0)
    train.add_argument(
        "--init",
        choices=[
            "zeros",
            "target_tokens",
            "source_cue_mean",
            "writer_source_mean",
            "writer_source_gap_tokens",
            "writer_source_gap_token_positions",
        ],
        default="target_tokens",
    )
    train.add_argument("--init-noise", type=float, default=0.0)
    train.add_argument("--steps", type=int, default=0)
    train.add_argument("--batch-size", type=int, default=16)
    train.add_argument("--max-seq-len", type=int, default=192)
    train.add_argument("--lr", type=float, default=1e-3)
    train.add_argument("--margin", type=float, default=0.2)
    train.add_argument("--margin-weight", type=float, default=0.25)
    train.add_argument("--z-l2-weight", type=float, default=0.0)
    train.add_argument("--grad-clip", type=float, default=1.0)
    train.add_argument("--log-every", type=int, default=50)
    train.add_argument("--seed", type=int, default=1234)
    train.set_defaults(func=command_train)
    gen = sub.add_parser("generate")
    gen.add_argument("--model-name-or-path", required=True)
    gen.add_argument("--soft-prefix-state-pt", required=True)
    gen.add_argument("--routed-rows-jsonl", required=True)
    gen.add_argument("--output-dir", required=True)
    gen.add_argument("--device", default="cuda:0")
    gen.add_argument("--dtype", default="bfloat16")
    gen.add_argument("--override-memory-scale", type=float, default=-1.0)
    gen.add_argument("--conditions", default="top1,top2")
    gen.add_argument("--temperature", type=float, default=1.0)
    gen.add_argument("--row-shard-index", type=int, default=0)
    gen.add_argument("--row-shard-count", type=int, default=1)
    gen.add_argument("--max-new-tokens", type=int, default=16)
    gen.add_argument("--batch-size", type=int, default=16)
    gen.set_defaults(func=command_generate)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
