#!/usr/bin/env python3
"""Attach unmasked raw source text to ALPM fact rows for writer experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any


def sha1_text(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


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


def _cue_body(masked_prompt: str) -> str:
    body = str(masked_prompt or "")
    if "Passage cue:" in body:
        body = body.split("Passage cue:", 1)[1]
    if "\nMissing span:" in body:
        body = body.split("\nMissing span:", 1)[0]
    return body


def _clean_gap(text: str) -> str:
    return text.strip(" \t\r\n\"'`.,;:!?()[]{}")


def extract_mask_gap(masked_prompt: str, source_text: str) -> str | None:
    body = _cue_body(masked_prompt)
    if "[MASK]" not in body:
        return None
    left, right = body.split("[MASK]", 1)
    source = str(source_text or "")
    for left_len in (180, 120, 80, 50, 30, 15, 0):
        left_key = left[-left_len:] if left_len else ""
        left_pos = source.find(left_key) if left_key else 0
        if left_pos < 0:
            continue
        gap_start = left_pos + len(left_key)
        for right_len in (180, 120, 80, 50, 30, 15, 5, 0):
            right_key = right[:right_len] if right_len else ""
            right_pos = source.find(right_key, gap_start) if right_key else gap_start
            if right_pos < 0 or right_pos < gap_start:
                continue
            gap = _clean_gap(source[gap_start:right_pos])
            if gap:
                return gap
    return None


def _reject_unsafe_flags(rows: list[dict[str, Any]], label: str) -> None:
    for idx, row in enumerate(rows):
        if bool(row.get("qa_answer_ce_used")) or bool(row.get("qa_answer_label_supervision_used")):
            raise ValueError(f"{label}:{idx}:qa_answer_supervision_flag")
        if bool(row.get("final3610_used")):
            raise ValueError(f"{label}:{idx}:final3610_used")


def _source_by_sha(source_rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for row in source_rows:
        text = str(row.get("retrieved_context_text") or "")
        digest = str(row.get("retrieved_context_text_sha1") or sha1_text(text))
        if text and digest not in out:
            out[digest] = row
    return out


def enrich_rows(fact_rows: list[dict[str, Any]], source_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    _reject_unsafe_flags(fact_rows, "fact")
    _reject_unsafe_flags(source_rows, "source")
    sources = _source_by_sha(source_rows)
    enriched: list[dict[str, Any]] = []
    matched = 0
    target_contained = 0
    gap_extracted = 0
    for row in fact_rows:
        item = dict(row)
        source_sha = str(item.get("source_text_sha1") or "")
        source = sources.get(source_sha)
        if source is None:
            item["source_text_for_writer_missing"] = True
            item["writer_source_visible_at_decode"] = False
            item["writer_source_is_unmasked_context"] = False
            item["writer_source_may_contain_target_text"] = False
            item["writer_source_gap_extracted"] = False
            enriched.append(item)
            continue
        text = str(source.get("retrieved_context_text") or "")
        digest = str(source.get("retrieved_context_text_sha1") or sha1_text(text))
        target_norm = normalize(str(item.get("target_text") or ""))
        source_norm = normalize(text)
        contains_target = bool(target_norm and target_norm in source_norm)
        matched += 1
        target_contained += int(contains_target)
        gap = extract_mask_gap(str(item.get("value_prompt_text") or ""), text)
        gap_extracted += int(bool(gap))
        item.update(
            {
                "source_text_for_writer": text,
                "source_text_for_writer_sha1": digest,
                "source_text_for_writer_source": "coverage_source_manifest.retrieved_context_text",
                "source_text_for_writer_missing": False,
                "writer_source_visible_at_decode": False,
                "writer_source_is_unmasked_context": True,
                "writer_source_may_contain_target_text": contains_target,
                "writer_source_gap_extracted": bool(gap),
                "writer_source_gap_text": gap or "",
                "writer_source_gap_text_sha1": sha1_text(gap or ""),
                "qa_answer_ce_used": False,
                "qa_answer_label_supervision_used": False,
                "final3610_used": False,
            }
        )
        enriched.append(item)
    summary = {
        "artifact_type": "alpm_writer_source_enrichment_summary_v1",
        "rows": len(fact_rows),
        "source_rows": len(source_rows),
        "matched_rows": matched,
        "unmatched_rows": len(fact_rows) - matched,
        "writer_source_contains_target_rows": target_contained,
        "writer_source_gap_extracted_rows": gap_extracted,
        "qa_answer_ce_used": False,
        "qa_answer_label_supervision_used": False,
        "source_visible_decode": False,
        "source_kv_used": False,
        "final3610_used": False,
    }
    return enriched, summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--facts-jsonl", required=True)
    parser.add_argument("--source-manifest-jsonl", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--summary-json", required=True)
    args = parser.parse_args(argv)
    facts_path = Path(args.facts_jsonl)
    sources_path = Path(args.source_manifest_jsonl)
    rows, summary = enrich_rows(read_jsonl(facts_path), read_jsonl(sources_path))
    summary.update(
        {
            "facts_jsonl": str(facts_path),
            "facts_jsonl_sha1": sha1_text(facts_path.read_text(encoding="utf-8")),
            "source_manifest_jsonl": str(sources_path),
            "source_manifest_jsonl_sha1": sha1_text(sources_path.read_text(encoding="utf-8")),
            "output_jsonl": str(Path(args.output_jsonl)),
        }
    )
    write_jsonl(Path(args.output_jsonl), rows)
    write_json(Path(args.summary_json), summary)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
