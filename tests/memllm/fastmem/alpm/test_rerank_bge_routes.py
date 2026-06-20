from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_module():
    repo = Path(__file__).resolve().parents[4]
    path = repo / "scripts/training/fastmem/alpm/rerank_bge_routes.py"
    spec = importlib.util.spec_from_file_location("rerank_bge_routes_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_writer_gap_key_does_not_read_target_text() -> None:
    module = _load_module()
    base = {
        "value_prompt_text": "Marie Curie was born in [MASK].",
        "writer_source_gap_text": "Warsaw",
        "target_text": "Paris",
    }

    assert module.key_text(base, "writer_gap_unmasked") == "Marie Curie was born in Warsaw."
    assert module.key_text(base, "writer_gap_unmasked") != module.key_text(base, "unmasked")


def test_writer_source_context_key_uses_unmasked_source_context() -> None:
    module = _load_module()
    base = {
        "value_prompt_text": "Marie Curie was born in [MASK].",
        "writer_source_gap_text": "Warsaw",
        "target_text": "Paris",
        "source_text_for_writer": "Marie Curie was born in Warsaw and later worked in Paris.",
    }

    assert module.key_text(base, "writer_source_context") == "Marie Curie was born in Warsaw and later worked in Paris."


def test_rerank_row_sorts_candidates_and_records_contract_flags() -> None:
    module = _load_module()
    row = {
        "alpm_slot_index": 2,
        "qwen_cross_encoder_top_candidates": [
            {"alpm_slot_index": 1, "qwen_cross_encoder_score": 0.9, "rank": 1},
            {"alpm_slot_index": 2, "qwen_cross_encoder_score": 0.1, "rank": 2},
        ],
    }
    facts = {
        1: {"alpm_slot_index": 1},
        2: {"alpm_slot_index": 2},
    }

    out = module.rerank_row(
        row,
        facts_by_slot=facts,
        key_mode="writer_gap_unmasked",
        scores=[0.2, 0.8],
        model_name_or_path="models/BAAI/bge-reranker-base",
    )

    cands = out["qwen_cross_encoder_top_candidates"]
    assert [item["alpm_slot_index"] for item in cands] == [2, 1]
    assert [item["rank"] for item in cands] == [1, 2]
    assert out["route_uses_answer_text_in_memory_key"] is False
    assert out["route_uses_writer_source_gap_text_in_memory_key"] is True
    assert out["route_uses_eval_or_test_answer_for_reranking"] is False
    assert out["qa_answer_ce_used"] is False
    assert module.route_coverage([out])["true_slot_top1"] == 1
