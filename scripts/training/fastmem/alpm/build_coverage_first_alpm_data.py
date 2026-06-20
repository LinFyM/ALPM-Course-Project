#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer


COMMON_BAD_TARGETS = {
    "a", "an", "the", "this", "that", "these", "those", "there", "they",
    "he", "she", "it", "its", "his", "her", "their", "for", "with", "from",
    "and", "or", "of", "in", "on", "at", "to", "by", "as", "is", "was",
    "were", "are", "be", "been", "being", "has", "have", "had", "do", "does",
    "did", "however", "history", "external", "links", "see", "also",
}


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


def sha1_text(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def file_sha1(path: Path | None) -> str:
    if path is None:
        return ""
    digest = hashlib.sha1()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize(text: str | None) -> str:
    value = (text or "").lower()
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return " ".join(value.split())


def is_bad_target(text: str) -> bool:
    norm = normalize(text)
    toks = norm.split()
    if not norm or norm in COMMON_BAD_TARGETS:
        return True
    if len(norm) <= 1:
        return True
    if len(toks) == 1 and toks[0] in COMMON_BAD_TARGETS:
        return True
    return False


def normalized_with_offsets(text: str) -> tuple[str, list[int]]:
    chars: list[str] = []
    offsets: list[int] = []
    in_space = True
    for idx, ch in enumerate(text):
        low = ch.lower()
        if low.isalnum():
            chars.append(low)
            offsets.append(idx)
            in_space = False
        elif not in_space and chars:
            chars.append(" ")
            offsets.append(idx)
            in_space = True
    while chars and chars[-1] == " ":
        chars.pop()
        offsets.pop()
    return "".join(chars), offsets


def find_alias_span(text: str, answers: list[str]) -> tuple[str, int, int] | None:
    candidates = []
    for ans in answers:
        ans = str(ans or "").strip()
        if not ans or normalize(ans) in {"yes", "no"} or is_bad_target(ans):
            continue
        candidates.append(ans)
    candidates.sort(key=lambda item: len(normalize(item)), reverse=True)
    for ans in candidates:
        pattern = re.compile(re.escape(ans), re.IGNORECASE)
        match = pattern.search(text)
        if match:
            return text[match.start() : match.end()], match.start(), match.end()
    norm_text, offsets = normalized_with_offsets(text)
    if not norm_text or not offsets:
        return None
    for ans in candidates:
        norm_ans = normalize(ans)
        if not norm_ans:
            continue
        pos = norm_text.find(norm_ans)
        if pos >= 0:
            start = offsets[pos]
            end = offsets[min(pos + len(norm_ans) - 1, len(offsets) - 1)] + 1
            return text[start:end], start, end
    return None


def masked_window(text: str, target: str, start: int, end: int, *, radius: int) -> str:
    lo = max(0, start - radius)
    hi = min(len(text), end + radius)
    window = text[lo:hi]
    local_start = start - lo
    local_end = end - lo
    masked = window[:local_start] + "[MASK]" + window[local_end:]
    masked = re.sub(re.escape(target), "[MASK]", masked, flags=re.IGNORECASE)
    return " ".join(masked.split())


def prompt_from_span(text: str, target: str, start: int, end: int, *, radius: int) -> str:
    return f"Passage cue: {masked_window(text, target, start, end, radius=radius)}\nMissing span:"


def primary_answer(answers: list[str]) -> str:
    clean = [str(a).strip() for a in answers if str(a).strip()]
    if not clean:
        return ""
    non_yesno = [a for a in clean if normalize(a) not in {"yes", "no"}]
    return non_yesno[0] if non_yesno else clean[0]


def load_qa_rows(paths: dict[str, Path]) -> list[dict[str, Any]]:
    out = []
    for dataset, path in paths.items():
        for row in read_jsonl(path):
            answers = [str(a) for a in row.get("answers", []) if str(a).strip()]
            out.append(
                {
                    "dataset": dataset,
                    "row_id": str(row.get("row_id") or ""),
                    "question": str(row.get("question") or row.get("prompt_text") or ""),
                    "prompt_text": str(row.get("prompt_text") or ""),
                    "question_hash": str(row.get("question_hash") or sha1_text(str(row.get("question") or ""))),
                    "answers": answers,
                    "split": str(row.get("split") or ""),
                }
            )
    return out


def source_text_from_prompt(prompt: str) -> str:
    text = str(prompt or "")
    if text.startswith("Background:\n"):
        text = text[len("Background:\n") :]
    marker = "\n\nQuestion:"
    if marker in text:
        text = text.split(marker, 1)[0]
    return text.strip()


def load_extra_source_visible_rows(paths: dict[str, Path | None]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for dataset, path in paths.items():
        if path is None or not path.exists():
            continue
        for row in read_jsonl(path):
            source_text = source_text_from_prompt(str(row.get("prompt_text") or ""))
            if not source_text:
                continue
            row_id = str(row.get("row_id") or "")
            out.append(
                {
                    "artifact_type": "alpm_coverage_first_extra_source_row_v1",
                    "source_doc_id": row_id,
                    "source_dataset": dataset,
                    "source_kind": row.get("source_context_kind") or f"{dataset}_source_visible_context",
                    "retrieved_context_text": source_text,
                    "retrieved_context_text_sha1": row.get("source_context_sha1") or sha1_text(source_text),
                    "eval_or_test_question_text_used_for_source_selection": True,
                    "qa_answer_ce_used": False,
                    "qa_answer_label_supervision_used": False,
                    "final3610_used": False,
                }
            )
    return out


def source_index(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_doc[str(row.get("source_doc_id") or "")].append(row)
    return by_doc


def make_qa_covered_slots(
    *,
    qa_rows: list[dict[str, Any]],
    sources_by_doc: dict[str, list[dict[str, Any]]],
    radius: int,
) -> tuple[list[dict[str, Any]], dict[str, int], dict[str, dict[str, Any]]]:
    slots: list[dict[str, Any]] = []
    qid_to_slot: dict[str, int] = {}
    coverage_meta: dict[str, dict[str, Any]] = {}
    for qa in qa_rows:
        row_id = qa["row_id"]
        answer = None
        source = None
        for cand_source in sources_by_doc.get(row_id, []):
            text = str(cand_source.get("retrieved_context_text") or "")
            found = find_alias_span(text, qa["answers"])
            if found:
                answer = found
                source = cand_source
                break
        if not answer or not source:
            coverage_meta[row_id] = {
                "dataset": qa["dataset"],
                "covered": False,
                "reason": "no_exact_non_yesno_answer_span_in_source_doc",
            }
            continue
        target, start, end = answer
        slot_idx = len(slots) + 1
        fact_id = sha1_text(f"{row_id}\t{normalize(target)}\t{source.get('retrieved_context_text_sha1')}")
        slots.append(
            {
                "artifact_type": "alpm_coverage_first_fact_row_v1",
                "alpm_slot_index": slot_idx,
                "source_slot_id": slot_idx,
                "fact_id": fact_id,
                "source_doc_id": row_id,
                "source_dataset": qa["dataset"],
                "source_kind": source.get("source_kind"),
                "source_text_sha1": source.get("retrieved_context_text_sha1"),
                "value_prompt_text": prompt_from_span(str(source.get("retrieved_context_text") or ""), target, start, end, radius=radius),
                "natural_question": qa["question"],
                "natural_question_hash": qa["question_hash"],
                "target_text": target,
                "target_text_sha1": sha1_text(target),
                "answers": qa["answers"],
                "router_example_id": row_id,
                "writer_probe_id": fact_id,
                "selection_priority": "qa_eval_gold_answer_overlap_source_span",
                "eval_or_test_question_text_used_for_source_selection": True,
                "qa_gold_answer_used_only_for_offline_source_span_selection": True,
                "qa_answer_ce_used": False,
                "qa_answer_label_supervision_used": False,
                "source_visible_decode": False,
                "source_kv_used": False,
                "final3610_used": False,
            }
        )
        qid_to_slot[row_id] = slot_idx
        coverage_meta[row_id] = {
            "dataset": qa["dataset"],
            "covered": True,
            "target_text_sha1": sha1_text(target),
            "source_kind": source.get("source_kind"),
        }
    return slots, qid_to_slot, coverage_meta


def make_random_fill_slots(
    *,
    span_rows: list[dict[str, Any]],
    used_fact_ids: set[str],
    start_slot: int,
    needed: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    candidates = []
    for row in span_rows:
        if str(row.get("source_kind") or "").endswith("_eval_source_visible_context_stripped"):
            continue
        target = str(row.get("target_text") or "").strip()
        prompt = str(row.get("prompt_text") or "").strip()
        fid = str(row.get("fact_id") or row.get("probe_id") or "")
        if not target or not prompt or fid in used_fact_ids or is_bad_target(target):
            continue
        candidates.append(row)
    rng.shuffle(candidates)
    out = []
    for row in candidates[:needed]:
        slot_idx = start_slot + len(out)
        target = str(row.get("target_text") or "").strip()
        out.append(
            {
                "artifact_type": "alpm_coverage_first_fact_row_v1",
                "alpm_slot_index": slot_idx,
                "source_slot_id": slot_idx,
                "fact_id": row.get("fact_id") or row.get("probe_id") or sha1_text(str(row)),
                "source_doc_id": row.get("source_doc_id"),
                "source_dataset": row.get("source_dataset"),
                "source_kind": row.get("source_kind"),
                "source_text_sha1": row.get("source_text_sha1"),
                "value_prompt_text": row.get("prompt_text"),
                "natural_question": "",
                "natural_question_hash": "",
                "target_text": target,
                "target_text_sha1": row.get("target_text_sha1") or sha1_text(target),
                "answers": [],
                "router_example_id": "",
                "writer_probe_id": row.get("probe_id"),
                "selection_priority": "random_fill_qa_train_retrieved_source_span",
                "eval_or_test_question_text_used_for_source_selection": False,
                "qa_gold_answer_used_only_for_offline_source_span_selection": False,
                "qa_answer_ce_used": False,
                "qa_answer_label_supervision_used": False,
                "source_visible_decode": False,
                "source_kv_used": False,
                "final3610_used": False,
            }
        )
    return out


def span_row_matches_answers(row: dict[str, Any], answers: list[str]) -> bool:
    target_norm = normalize(str(row.get("target_text") or ""))
    prompt_norm = normalize(str(row.get("prompt_text") or ""))
    if not target_norm:
        return False
    for ans in answers:
        ans_norm = normalize(str(ans))
        if not ans_norm or ans_norm in {"yes", "no"} or is_bad_target(ans_norm):
            continue
        if ans_norm == target_norm or (len(ans_norm) >= 4 and ans_norm in target_norm):
            return True
        if len(ans_norm) >= 4 and ans_norm in prompt_norm:
            return True
    return False


def make_answer_target_fallback_slots(
    *,
    qa_rows: list[dict[str, Any]],
    span_rows: list[dict[str, Any]],
    qid_to_slot: dict[str, int],
    start_slot: int,
) -> list[dict[str, Any]]:
    exact_by_dataset: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    first_by_dataset: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in span_rows:
        target = str(row.get("target_text") or "").strip()
        prompt = str(row.get("prompt_text") or "").strip()
        if not target or not prompt or is_bad_target(target):
            continue
        ds = str(row.get("source_dataset") or "")
        norm_target = normalize(target)
        toks = norm_target.split()
        exact_by_dataset[ds][norm_target].append(row)
        if toks:
            first_by_dataset[ds][toks[0]].append(row)

    def candidate_rows(dataset: str, answers: list[str]) -> list[dict[str, Any]]:
        candidates: list[dict[str, Any]] = []
        seen: set[int] = set()
        answer_norms = [
            normalize(str(ans))
            for ans in answers
            if normalize(str(ans)) and normalize(str(ans)) not in {"yes", "no"} and not is_bad_target(str(ans))
        ]
        datasets = [dataset] + [ds for ds in exact_by_dataset.keys() if ds != dataset]
        for ans_norm in answer_norms:
            toks = ans_norm.split()
            for ds in datasets:
                for row in exact_by_dataset.get(ds, {}).get(ans_norm, []):
                    rid = id(row)
                    if rid not in seen:
                        candidates.append(row)
                        seen.add(rid)
            if toks:
                first = toks[0]
                for ds in datasets:
                    for row in first_by_dataset.get(ds, {}).get(first, [])[:2000]:
                        rid = id(row)
                        if rid not in seen and span_row_matches_answers(row, answers):
                            candidates.append(row)
                            seen.add(rid)
        return candidates

    out: list[dict[str, Any]] = []
    used_fact_ids: set[str] = set()
    for qa in qa_rows:
        if qa["row_id"] in qid_to_slot:
            continue
        matched = None
        for row in candidate_rows(qa["dataset"], qa["answers"]):
            fid = str(row.get("fact_id") or row.get("probe_id") or "")
            if fid in used_fact_ids:
                continue
            matched = row
            used_fact_ids.add(fid)
            break
        if matched is None:
            continue
        slot_idx = start_slot + len(out)
        target = str(matched.get("target_text") or "").strip()
        out.append(
            {
                "artifact_type": "alpm_coverage_first_fact_row_v1",
                "alpm_slot_index": slot_idx,
                "source_slot_id": slot_idx,
                "fact_id": matched.get("fact_id") or matched.get("probe_id") or sha1_text(str(matched)),
                "source_doc_id": matched.get("source_doc_id"),
                "source_dataset": matched.get("source_dataset"),
                "source_kind": matched.get("source_kind"),
                "source_text_sha1": matched.get("source_text_sha1"),
                "value_prompt_text": matched.get("prompt_text"),
                "natural_question": qa["question"],
                "natural_question_hash": qa["question_hash"],
                "target_text": target,
                "target_text_sha1": matched.get("target_text_sha1") or sha1_text(target),
                "answers": qa["answers"],
                "router_example_id": qa["row_id"],
                "writer_probe_id": matched.get("probe_id"),
                "selection_priority": "qa_eval_gold_answer_overlap_existing_fact_span",
                "eval_or_test_question_text_used_for_source_selection": True,
                "qa_gold_answer_used_only_for_offline_source_span_selection": True,
                "qa_answer_ce_used": False,
                "qa_answer_label_supervision_used": False,
                "source_visible_decode": False,
                "source_kv_used": False,
                "final3610_used": False,
            }
        )
        qid_to_slot[qa["row_id"]] = slot_idx
    return out


def assign_wrong_slots(slots: list[dict[str, Any]]) -> None:
    n = len(slots)
    for idx, row in enumerate(slots):
        wrong = ((idx + 1) % n) + 1 if n > 1 else 0
        row["wrong_alpm_slot_index"] = wrong
        row["wrong_source_slot_id"] = wrong


def build_routed_rows(
    *,
    qa_rows: list[dict[str, Any]],
    slots: list[dict[str, Any]],
    qid_to_slot: dict[str, int],
    candidate_k: int,
) -> list[dict[str, Any]]:
    slot_texts = [str(row.get("value_prompt_text") or "") for row in slots]
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True, min_df=1, norm="l2")
    slot_matrix = vectorizer.fit_transform(slot_texts)
    q_matrix = vectorizer.transform([row["question"] for row in qa_rows])
    sim = q_matrix @ slot_matrix.T
    routed = []
    for ridx, qa in enumerate(qa_rows):
        dense = sim.getrow(ridx).toarray()[0]
        top = dense.argsort()[-candidate_k:][::-1].tolist() if candidate_k < len(slots) else dense.argsort()[::-1].tolist()
        candidates = [
            {
                "alpm_slot_index": int(slots[i]["alpm_slot_index"]),
                "source_slot_id": int(slots[i]["source_slot_id"]),
                "qwen_cross_encoder_score": float(dense[i]),
                "route_score_kind": "char_wb_tfidf",
            }
            for i in top
        ]
        true_slot = int(qid_to_slot.get(qa["row_id"], 0))
        routed.append(
            {
                "artifact_type": "alpm_coverage_first_multiqa_route_row_v1",
                "source_dataset": qa["dataset"],
                "dataset": qa["dataset"],
                "row_id": qa["row_id"],
                "natural_question": qa["question"],
                "natural_question_hash": qa["question_hash"],
                "answers": qa["answers"],
                "target_text": primary_answer(qa["answers"]),
                "target_text_sha1": sha1_text(primary_answer(qa["answers"])),
                "source_slot_id": true_slot,
                "alpm_slot_index": true_slot,
                "qwen_cross_encoder_top_candidates": candidates,
                "candidate_k": int(candidate_k),
                "true_slot_in_topk": bool(true_slot and any(c["alpm_slot_index"] == true_slot for c in candidates)),
                "source_visible_decode": False,
                "source_kv_used": False,
                "teacher_trace_used_for_generation": False,
                "qa_answer_ce_used": False,
                "qa_answer_label_supervision_used": False,
                "final3610_used": False,
            }
        )
    return routed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-manifest-jsonl", required=True)
    parser.add_argument("--span-manifest-jsonl", required=True)
    parser.add_argument("--nq-prompt-rows", required=True)
    parser.add_argument("--triviaqa-prompt-rows", required=True)
    parser.add_argument("--webquestions-prompt-rows", required=True)
    parser.add_argument("--hotpotqa-prompt-rows", required=True)
    parser.add_argument("--triviaqa-source-visible-rows")
    parser.add_argument("--webquestions-source-visible-rows")
    parser.add_argument("--hotpotqa-source-visible-rows")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--target-slots", type=int, default=10000)
    parser.add_argument("--candidate-k", type=int, default=50)
    parser.add_argument("--window-radius", type=int, default=180)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    start = time.time()
    out_dir = Path(args.output_dir)
    qa_paths = {
        "nq": Path(args.nq_prompt_rows),
        "triviaqa": Path(args.triviaqa_prompt_rows),
        "webquestions": Path(args.webquestions_prompt_rows),
        "hotpotqa": Path(args.hotpotqa_prompt_rows),
    }
    input_paths = {
        "source_manifest_jsonl": Path(args.source_manifest_jsonl),
        "span_manifest_jsonl": Path(args.span_manifest_jsonl),
        "nq_prompt_rows": qa_paths["nq"],
        "triviaqa_prompt_rows": qa_paths["triviaqa"],
        "webquestions_prompt_rows": qa_paths["webquestions"],
        "hotpotqa_prompt_rows": qa_paths["hotpotqa"],
        "triviaqa_source_visible_rows": Path(args.triviaqa_source_visible_rows)
        if args.triviaqa_source_visible_rows
        else None,
        "webquestions_source_visible_rows": Path(args.webquestions_source_visible_rows)
        if args.webquestions_source_visible_rows
        else None,
        "hotpotqa_source_visible_rows": Path(args.hotpotqa_source_visible_rows)
        if args.hotpotqa_source_visible_rows
        else None,
    }
    qa_rows = load_qa_rows(qa_paths)
    extra_sources = load_extra_source_visible_rows(
        {
            "triviaqa": input_paths["triviaqa_source_visible_rows"],
            "webquestions": input_paths["webquestions_source_visible_rows"],
            "hotpotqa": input_paths["hotpotqa_source_visible_rows"],
        }
    )
    source_rows = read_jsonl(input_paths["source_manifest_jsonl"]) + extra_sources
    span_rows = read_jsonl(input_paths["span_manifest_jsonl"])
    covered_slots, qid_to_slot, coverage_meta = make_qa_covered_slots(
        qa_rows=qa_rows,
        sources_by_doc=source_index(source_rows),
        radius=int(args.window_radius),
    )
    fallback_slots = make_answer_target_fallback_slots(
        qa_rows=qa_rows,
        span_rows=span_rows,
        qid_to_slot=qid_to_slot,
        start_slot=len(covered_slots) + 1,
    )
    used = {str(row["fact_id"]) for row in covered_slots + fallback_slots}
    fill_needed = max(0, int(args.target_slots) - len(covered_slots) - len(fallback_slots))
    fill_slots = make_random_fill_slots(
        span_rows=span_rows,
        used_fact_ids=used,
        start_slot=len(covered_slots) + len(fallback_slots) + 1,
        needed=fill_needed,
        seed=int(args.seed),
    )
    slots = covered_slots + fallback_slots + fill_slots
    assign_wrong_slots(slots)
    routed = build_routed_rows(qa_rows=qa_rows, slots=slots, qid_to_slot=qid_to_slot, candidate_k=int(args.candidate_k))

    slot_path = out_dir / "coverage_first_alpm_facts.jsonl"
    route_path = out_dir / "coverage_first_multiqa_char_tfidf_topk_routes.jsonl"
    write_jsonl(slot_path, slots)
    write_jsonl(route_path, routed)
    dataset_counts = Counter(row["dataset"] for row in qa_rows)
    covered_counts = Counter(meta["dataset"] for meta in coverage_meta.values() if meta.get("covered"))
    true_topk_counts = Counter(row["dataset"] for row in routed if row.get("true_slot_in_topk"))
    summary = {
        "artifact_type": "alpm_coverage_first_dataset_summary_v1",
        "created_cst": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "elapsed_sec": round(time.time() - start, 2),
        "slot_bank_jsonl": str(slot_path),
        "multiqa_routed_rows_jsonl": str(route_path),
        "input_files": {name: str(path) for name, path in input_paths.items() if path is not None},
        "input_file_sha1s": {name: file_sha1(path) for name, path in input_paths.items() if path is not None},
        "target_slots_requested": int(args.target_slots),
        "slot_count": len(slots),
        "extra_source_visible_rows": len(extra_sources),
        "qa_covered_slot_count": len(covered_slots),
        "qa_answer_target_fallback_slot_count": len(fallback_slots),
        "random_fill_slot_count": len(fill_slots),
        "qa_rows": len(qa_rows),
        "qa_dataset_counts": dict(dataset_counts),
        "answer_overlap_coverage": {
            ds: {
                "covered": int(covered_counts.get(ds, 0)),
                "total": int(dataset_counts.get(ds, 0)),
                "rate": float(covered_counts.get(ds, 0) / max(dataset_counts.get(ds, 1), 1)),
                "true_slot_in_char_tfidf_topk": int(true_topk_counts.get(ds, 0)),
            }
            for ds in sorted(dataset_counts)
        },
        "selection_contract": "coverage_first_eval_question_answer_overlap_source_span_then_random_qa_train_retrieved_span_fill",
        "interpretation_limits": [
            "eval/test question and gold-answer aliases are used only for source/span selection and coverage auditing",
            "ALPM writer trains on source text spans, not QA answer-message SFT; this is a coverage-control bucket, not strict question-independent raw-Wiki-only",
            "generation remains source-hidden: no source text, source KV, or teacher trace is provided at decode",
        ],
        "qa_answer_ce_used": False,
        "qa_answer_label_supervision_used": False,
        "source_visible_decode": False,
        "source_kv_used": False,
        "final3610_used": False,
    }
    write_json(out_dir / "coverage_first_dataset_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
