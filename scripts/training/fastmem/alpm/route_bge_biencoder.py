#!/usr/bin/env python3
"""Build BGE bi-encoder ALPM slot routes for source-hidden generation.

This is the retained route builder for the 2026-06-20 soft-prefix ALPM P0.
It only produces candidate slot IDs and scores; it does not train, generate,
read final3610, or expose source text at decode time.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.rag_baseline.encoder import HFTextEncoder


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


def topk_indices(scores: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    if scores.size == 0:
        return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.float32)
    top_k = min(int(k), int(scores.size))
    if top_k <= 0:
        raise ValueError("top_k_must_be_positive")
    part = np.argpartition(-scores, kth=top_k - 1)[:top_k]
    order = part[np.argsort(-scores[part])]
    return order.astype(np.int64, copy=False), scores[order].astype(np.float32, copy=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--facts-jsonl", required=True)
    parser.add_argument("--route-template-jsonl", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-name-or-path", default="models/BAAI/bge-base-en-v1.5")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--key-mode",
        choices=["masked", "unmasked", "writer_gap_unmasked", "writer_source_context", "target_only"],
        default="masked",
    )
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--doc-batch-size", type=int, default=128)
    parser.add_argument("--query-batch-size", type=int, default=128)
    parser.add_argument("--max-length", type=int, default=256)
    args = parser.parse_args()

    start = time.time()
    facts = read_jsonl(Path(args.facts_jsonl))
    routes = read_jsonl(Path(args.route_template_jsonl))
    encoder = HFTextEncoder(args.model_name_or_path, device=args.device, max_length=int(args.max_length))

    doc_texts = [key_text(row, args.key_mode) for row in facts]
    doc_slots = [int(row.get("alpm_slot_index", idx + 1)) for idx, row in enumerate(facts)]
    query_texts = [str(row.get("natural_question") or "") for row in routes]

    doc_emb = encoder.encode_passages(doc_texts, batch_size=int(args.doc_batch_size))
    query_emb = encoder.encode_queries(query_texts, batch_size=int(args.query_batch_size))
    scores = query_emb @ doc_emb.T

    out_rows: list[dict[str, Any]] = []
    true_top1 = 0
    true_top5 = 0
    true_top20 = 0
    true_top50 = 0
    for ridx, row in enumerate(routes):
        idxs, vals = topk_indices(scores[ridx], int(args.top_k))
        cands: list[dict[str, Any]] = []
        for rank, (idx, score) in enumerate(zip(idxs.tolist(), vals.tolist()), start=1):
            slot = int(doc_slots[int(idx)])
            cands.append(
                {
                    "alpm_slot_index": slot,
                    "source_slot_id": slot,
                    "qwen_cross_encoder_score": float(score),
                    "route_score_kind": f"bge_biencoder_{args.key_mode}",
                    "rank": rank,
                }
            )
        true_slot = int(row.get("alpm_slot_index") or 0)
        cand_slots = [int(c["alpm_slot_index"]) for c in cands]
        true_top1 += int(bool(cand_slots[:1] and cand_slots[0] == true_slot))
        true_top5 += int(true_slot in cand_slots[:5])
        true_top20 += int(true_slot in cand_slots[:20])
        true_top50 += int(true_slot in cand_slots[:50])
        new_row = dict(row)
        new_row["qwen_cross_encoder_top_candidates"] = cands
        new_row["route_score_kind"] = f"bge_biencoder_{args.key_mode}"
        new_row["route_uses_embedding_model"] = str(args.model_name_or_path)
        new_row["route_key_mode"] = args.key_mode
        new_row["route_uses_answer_text_in_memory_key"] = bool(args.key_mode in {"unmasked", "target_only"})
        new_row["route_uses_writer_source_gap_text_in_memory_key"] = bool(args.key_mode == "writer_gap_unmasked")
        new_row["route_uses_writer_source_context_in_memory_key"] = bool(args.key_mode == "writer_source_context")
        new_row["source_visible_decode"] = False
        new_row["source_kv_used"] = False
        new_row["teacher_trace_used_for_generation"] = False
        new_row["qa_answer_ce_used"] = False
        new_row["qa_answer_label_supervision_used"] = False
        new_row["final3610_used"] = False
        out_rows.append(new_row)

    out_dir = Path(args.output_dir)
    route_path = out_dir / "bge_biencoder_routes.jsonl"
    write_jsonl(route_path, out_rows)
    summary = {
        "artifact_type": "alpm_bge_biencoder_route_summary_v1",
        "rows": len(out_rows),
        "facts": len(facts),
        "route_path": str(route_path),
        "model_name_or_path": str(args.model_name_or_path),
        "key_mode": args.key_mode,
        "top_k": int(args.top_k),
        "true_slot_top1": true_top1,
        "true_slot_top5": true_top5,
        "true_slot_top20": true_top20,
        "true_slot_top50": true_top50,
        "true_slot_top1_rate": true_top1 / max(len(out_rows), 1),
        "true_slot_top5_rate": true_top5 / max(len(out_rows), 1),
        "true_slot_top20_rate": true_top20 / max(len(out_rows), 1),
        "true_slot_top50_rate": true_top50 / max(len(out_rows), 1),
        "route_uses_answer_text_in_memory_key": bool(args.key_mode in {"unmasked", "target_only"}),
        "route_uses_writer_source_gap_text_in_memory_key": bool(args.key_mode == "writer_gap_unmasked"),
        "route_uses_writer_source_context_in_memory_key": bool(args.key_mode == "writer_source_context"),
        "elapsed_sec": round(time.time() - start, 1),
        "source_visible_decode": False,
        "source_kv_used": False,
        "teacher_trace_used_for_generation": False,
        "qa_answer_ce_used": False,
        "qa_answer_label_supervision_used": False,
        "final3610_used": False,
    }
    write_json(out_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
