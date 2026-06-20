#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_alpm(path: Path) -> Any:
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


def source_text(slot: dict[str, Any]) -> str:
    cue = str(slot.get("value_prompt_text") or "")
    target = str(slot.get("target_text") or "")
    if "[MASK]" in cue and target:
        return cue.replace("[MASK]", target, 1)
    return cue


def render_prompt(question: str, source: str | None) -> str:
    if source:
        return (
            "Use the source cue to answer the question.\n\n"
            f"Source cue:\n{source}\n\n"
            f"Question: {question}\n\n"
            "Answer with only the short factual answer."
        )
    return str(question)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--alpm-module", default="src/training/fastmem/alpm/common.py")
    parser.add_argument("--model-name-or-path", required=True)
    parser.add_argument("--slot-bank-jsonl", required=True)
    parser.add_argument("--routed-rows-jsonl", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--row-shard-index", type=int, default=0)
    parser.add_argument("--row-shard-count", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    start = time.time()
    alpm = load_alpm(Path(args.alpm_module))
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=False)
    if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, torch_dtype=dtype, trust_remote_code=False)
    model.to(args.device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    slots = {int(row["source_slot_id"]): row for row in read_jsonl(Path(args.slot_bank_jsonl))}
    all_rows = read_jsonl(Path(args.routed_rows_jsonl))
    rows = [
        row for idx, row in enumerate(all_rows)
        if int(args.row_shard_count) <= 1 or idx % int(args.row_shard_count) == int(args.row_shard_index)
    ]
    out_rows: list[dict[str, Any]] = []
    pad = alpm.pad_token_id(tokenizer)
    with torch.no_grad():
        for offset in range(0, len(rows), int(args.batch_size)):
            batch = rows[offset : offset + int(args.batch_size)]
            rendered: list[str] = []
            source_flags: list[bool] = []
            for row in batch:
                sid = int(row.get("source_slot_id") or 0)
                src = source_text(slots[sid]) if sid in slots else None
                source_flags.append(bool(src))
                rendered.append(alpm.format_prompt_text(tokenizer, render_prompt(str(row.get("natural_question") or ""), src)))
            encoded = tokenizer(rendered, return_tensors="pt", padding=True, add_special_tokens=False)
            inputs = {key: value.to(args.device) for key, value in encoded.items()}
            prompt_len = int(inputs["input_ids"].shape[-1])
            generated = model.generate(
                **inputs,
                max_new_tokens=int(args.max_new_tokens),
                do_sample=False,
                pad_token_id=pad,
                use_cache=True,
            )
            for bidx, row in enumerate(batch):
                gen_ids = generated[bidx, prompt_len:]
                prediction = tokenizer.decode(gen_ids.detach().cpu(), skip_special_tokens=True).strip()
                answers = [str(a) for a in row.get("answers", [])]
                out_rows.append(
                    {
                        "artifact_type": "alpm_source_visible_multiqa_generation_row_v1",
                        "condition": "true_source_visible_oracle",
                        "source_dataset": row.get("source_dataset") or row.get("dataset"),
                        "row_id": row.get("row_id"),
                        "natural_question_hash": row.get("natural_question_hash"),
                        "prediction": prediction,
                        "containment_hit": contains_any(prediction, answers),
                        "generated_token_count": int(gen_ids.numel()),
                        "repetition_flag": repetition_flag(prediction),
                        "source_slot_id": int(row.get("source_slot_id") or 0),
                        "source_visible_decode": bool(source_flags[bidx]),
                        "source_kv_used": False,
                        "qa_answer_ce_used": False,
                        "qa_answer_label_supervision_used": False,
                        "final3610_used": False,
                    }
                )

    summary: dict[str, Any] = {"rows": len(rows), "hits": 0, "repetition": 0, "dataset_counts": {}}
    for row in out_rows:
        summary["hits"] += int(bool(row["containment_hit"]))
        summary["repetition"] += int(bool(row["repetition_flag"]))
        ds = str(row.get("source_dataset") or "unknown")
        bucket = summary["dataset_counts"].setdefault(ds, {"rows": 0, "hits": 0, "repetition": 0})
        bucket["rows"] += 1
        bucket["hits"] += int(bool(row["containment_hit"]))
        bucket["repetition"] += int(bool(row["repetition_flag"]))
    out_dir = Path(args.output_dir)
    write_jsonl(out_dir / f"source_visible_generation_shard{int(args.row_shard_index):02d}.jsonl", out_rows)
    payload = {
        "artifact_type": "alpm_source_visible_multiqa_generation_summary_v1",
        "created_cst": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "elapsed_sec": round(time.time() - start, 2),
        "row_shard_index": int(args.row_shard_index),
        "row_shard_count": int(args.row_shard_count),
        "total_input_rows": len(all_rows),
        "max_new_tokens": int(args.max_new_tokens),
        "condition_summary": summary,
        "interpretation": "true-source visible oracle upper bound for coverage-first ALPM bank; not source-hidden memory.",
        "source_visible_decode": True,
        "source_kv_used": False,
        "qa_answer_ce_used": False,
        "qa_answer_label_supervision_used": False,
        "final3610_used": False,
    }
    write_json(out_dir / f"summary_shard{int(args.row_shard_index):02d}.json", payload)
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
