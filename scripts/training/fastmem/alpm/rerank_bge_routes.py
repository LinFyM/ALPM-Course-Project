#!/usr/bin/env python3
"""Rerank existing ALPM BGE candidate routes with a cross-encoder.

This is an addressing-only diagnostic for the ALPM/FastMem v3 line. It does
not train memory values, generate answers, read final3610, or expose source
text at decode time. It only rewrites the candidate order inside already-built
route rows.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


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


def key_text(row: dict[str, Any], mode: str) -> str:
    prompt = str(row.get("value_prompt_text") or "")
    target = str(row.get("target_text") or "")
    writer_gap = str(row.get("writer_source_gap_text") or "")
    writer_source = str(row.get("source_text_for_writer") or "")
    if mode == "masked":
        return prompt
    if mode == "unmasked":
        return prompt.replace("[MASK]", target, 1) if target else prompt
    if mode == "writer_gap_unmasked":
        return prompt.replace("[MASK]", writer_gap, 1) if writer_gap else prompt
    if mode == "writer_source_context":
        return writer_source or prompt
    if mode == "target_only":
        return target
    raise ValueError(f"unknown_key_mode:{mode}")


def score_pairs(
    *,
    tokenizer: Any,
    model: Any,
    pairs: list[tuple[str, str]],
    batch_size: int,
    max_length: int,
    device: str,
) -> list[float]:
    scores: list[float] = []
    for offset in range(0, len(pairs), batch_size):
        batch = pairs[offset : offset + batch_size]
        encoded = tokenizer(
            [q for q, _k in batch],
            [k for _q, k in batch],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad():
            logits = model(**encoded, return_dict=True).logits
        scores.extend(float(x) for x in logits.reshape(-1).detach().float().cpu().tolist())
    return scores


def rerank_row(
    row: dict[str, Any],
    *,
    facts_by_slot: dict[int, dict[str, Any]],
    key_mode: str,
    scores: list[float],
    model_name_or_path: str,
) -> dict[str, Any]:
    cands = list(row.get("qwen_cross_encoder_top_candidates") or [])
    if len(cands) != len(scores):
        raise ValueError("candidate_score_length_mismatch")
    reranked: list[dict[str, Any]] = []
    for cand, score in zip(cands, scores, strict=True):
        item = dict(cand)
        item["original_bge_biencoder_score"] = float(cand.get("qwen_cross_encoder_score", 0.0))
        item["qwen_cross_encoder_score"] = float(score)
        item["reranker_score"] = float(score)
        item["reranker_model_name_or_path"] = str(model_name_or_path)
        item["route_score_kind"] = f"bge_reranker_{key_mode}"
        reranked.append(item)
    reranked.sort(key=lambda item: float(item["reranker_score"]), reverse=True)
    for rank, item in enumerate(reranked, start=1):
        item["rank"] = rank
    new_row = dict(row)
    new_row["qwen_cross_encoder_top_candidates"] = reranked
    new_row["route_score_kind"] = f"bge_reranker_{key_mode}"
    new_row["route_key_mode"] = key_mode
    new_row["route_uses_embedding_model"] = str(model_name_or_path)
    new_row["route_uses_answer_text_in_memory_key"] = bool(key_mode in {"unmasked", "target_only"})
    new_row["route_uses_writer_source_gap_text_in_memory_key"] = bool(key_mode == "writer_gap_unmasked")
    new_row["route_uses_writer_source_context_in_memory_key"] = bool(key_mode == "writer_source_context")
    new_row["route_uses_eval_or_test_answer_for_reranking"] = False
    new_row["route_reranks_existing_candidates_only"] = True
    new_row["source_visible_decode"] = False
    new_row["source_kv_used"] = False
    new_row["teacher_trace_used_for_generation"] = False
    new_row["qa_answer_ce_used"] = False
    new_row["qa_answer_label_supervision_used"] = False
    new_row["final3610_used"] = False
    # Touch the fact map here so tests and runtime both catch stale candidates.
    for item in reranked:
        slot = int(item.get("alpm_slot_index") or 0)
        if slot not in facts_by_slot:
            raise ValueError(f"candidate_slot_missing_from_facts:{slot}")
    return new_row


def route_coverage(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = {"top1": 0, "top5": 0, "top20": 0, "top50": 0}
    for row in rows:
        true_slot = int(row.get("alpm_slot_index") or 0)
        slots = [int(c.get("alpm_slot_index") or 0) for c in list(row.get("qwen_cross_encoder_top_candidates") or [])]
        counts["top1"] += int(bool(slots[:1] and slots[0] == true_slot))
        counts["top5"] += int(true_slot in slots[:5])
        counts["top20"] += int(true_slot in slots[:20])
        counts["top50"] += int(true_slot in slots[:50])
    total = max(len(rows), 1)
    return {
        "true_slot_top1": counts["top1"],
        "true_slot_top5": counts["top5"],
        "true_slot_top20": counts["top20"],
        "true_slot_top50": counts["top50"],
        "true_slot_top1_rate": counts["top1"] / total,
        "true_slot_top5_rate": counts["top5"] / total,
        "true_slot_top20_rate": counts["top20"] / total,
        "true_slot_top50_rate": counts["top50"] / total,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--facts-jsonl", required=True)
    parser.add_argument("--routes-jsonl", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-name-or-path", default="models/BAAI/bge-reranker-base")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float16")
    parser.add_argument(
        "--key-mode",
        choices=["masked", "unmasked", "writer_gap_unmasked", "writer_source_context", "target_only"],
        default="writer_gap_unmasked",
    )
    parser.add_argument("--candidate-limit", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=256)
    args = parser.parse_args()

    start = time.time()
    facts = read_jsonl(Path(args.facts_jsonl))
    rows = read_jsonl(Path(args.routes_jsonl))
    facts_by_slot = {int(row.get("alpm_slot_index", idx + 1)): row for idx, row in enumerate(facts)}
    torch_dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name_or_path,
        torch_dtype=torch_dtype,
        trust_remote_code=False,
    )
    model.to(args.device)
    model.eval()

    out_rows: list[dict[str, Any]] = []
    for row in rows:
        question = str(row.get("natural_question") or "")
        cands = list(row.get("qwen_cross_encoder_top_candidates") or [])[: int(args.candidate_limit)]
        pairs: list[tuple[str, str]] = []
        for cand in cands:
            slot = int(cand.get("alpm_slot_index") or 0)
            fact = facts_by_slot.get(slot)
            if fact is None:
                raise ValueError(f"candidate_slot_missing_from_facts:{slot}")
            pairs.append((question, key_text(fact, args.key_mode)))
        scores = score_pairs(
            tokenizer=tokenizer,
            model=model,
            pairs=pairs,
            batch_size=int(args.batch_size),
            max_length=int(args.max_length),
            device=str(args.device),
        )
        limited_row = dict(row)
        limited_row["qwen_cross_encoder_top_candidates"] = cands
        new_row = rerank_row(
            limited_row,
            facts_by_slot=facts_by_slot,
            key_mode=str(args.key_mode),
            scores=scores,
            model_name_or_path=str(args.model_name_or_path),
        )
        out_rows.append(new_row)

    out_dir = Path(args.output_dir)
    route_path = out_dir / "bge_reranker_routes.jsonl"
    write_jsonl(route_path, out_rows)
    summary = {
        "artifact_type": "alpm_bge_reranker_route_summary_v1",
        "rows": len(out_rows),
        "facts": len(facts),
        "input_routes_jsonl": str(args.routes_jsonl),
        "route_path": str(route_path),
        "model_name_or_path": str(args.model_name_or_path),
        "key_mode": str(args.key_mode),
        "candidate_limit": int(args.candidate_limit),
        "elapsed_sec": round(time.time() - start, 1),
        "route_uses_answer_text_in_memory_key": bool(args.key_mode in {"unmasked", "target_only"}),
        "route_uses_writer_source_gap_text_in_memory_key": bool(args.key_mode == "writer_gap_unmasked"),
        "route_uses_writer_source_context_in_memory_key": bool(args.key_mode == "writer_source_context"),
        "route_uses_eval_or_test_answer_for_reranking": False,
        "route_reranks_existing_candidates_only": True,
        "source_visible_decode": False,
        "source_kv_used": False,
        "teacher_trace_used_for_generation": False,
        "qa_answer_ce_used": False,
        "qa_answer_label_supervision_used": False,
        "final3610_used": False,
        **route_coverage(out_rows),
    }
    write_json(out_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
