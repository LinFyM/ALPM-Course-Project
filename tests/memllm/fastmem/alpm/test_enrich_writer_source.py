from __future__ import annotations

import importlib.util
import json
from pathlib import Path


def _load_enricher():
    repo = Path(__file__).resolve().parents[4]
    path = repo / "scripts/training/fastmem/alpm/enrich_alpm_facts_with_writer_source.py"
    assert path.exists()
    spec = importlib.util.spec_from_file_location("enrich_alpm_facts_with_writer_source_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_enrich_rows_adds_unmasked_writer_source_by_sha() -> None:
    module = _load_enricher()
    source_text = "Marie Curie was born in Warsaw."
    source_sha = module.sha1_text(source_text)
    facts = [
        {
            "artifact_type": "alpm_coverage_first_fact_row_v1",
            "alpm_slot_index": 1,
            "source_dataset": "toy",
            "source_doc_id": "toy:1",
            "source_kind": "toy_source",
            "source_text_sha1": source_sha,
            "value_prompt_text": "Marie Curie was born in [MASK].",
            "target_text": "Warsaw",
            "qa_answer_ce_used": False,
            "final3610_used": False,
        }
    ]
    sources = [
        {
            "artifact_type": "fastmem_coverage_enhanced_source_row_v1",
            "source_dataset": "toy",
            "source_doc_id": "toy:1",
            "source_kind": "toy_source",
            "retrieved_context_text": source_text,
            "retrieved_context_text_sha1": source_sha,
            "qa_answer_ce_used": False,
            "final3610_used": False,
        }
    ]

    rows, summary = module.enrich_rows(facts, sources)

    assert summary["rows"] == 1
    assert summary["matched_rows"] == 1
    assert rows[0]["source_text_for_writer"] == source_text
    assert rows[0]["source_text_for_writer_sha1"] == source_sha
    assert rows[0]["writer_source_visible_at_decode"] is False
    assert rows[0]["writer_source_is_unmasked_context"] is True
    assert rows[0]["writer_source_may_contain_target_text"] is True
    assert rows[0]["writer_source_gap_extracted"] is True
    assert rows[0]["writer_source_gap_text"] == "Warsaw"
    assert rows[0]["target_text"] == "Warsaw"


def test_cli_writes_enriched_rows_and_summary(tmp_path: Path) -> None:
    module = _load_enricher()
    source_text = "Apollo 17 ended on 14 December 1972 UTC."
    source_sha = module.sha1_text(source_text)
    facts_path = tmp_path / "facts.jsonl"
    sources_path = tmp_path / "sources.jsonl"
    out_path = tmp_path / "enriched.jsonl"
    summary_path = tmp_path / "summary.json"
    facts_path.write_text(
        json.dumps(
            {
                "alpm_slot_index": 1,
                "source_text_sha1": source_sha,
                "value_prompt_text": "Apollo 17 ended on [MASK].",
                "target_text": "14 December 1972 UTC",
                "qa_answer_ce_used": False,
                "final3610_used": False,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    sources_path.write_text(
        json.dumps(
            {
                "retrieved_context_text": source_text,
                "retrieved_context_text_sha1": source_sha,
                "qa_answer_ce_used": False,
                "final3610_used": False,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    module.main(
        [
            "--facts-jsonl",
            str(facts_path),
            "--source-manifest-jsonl",
            str(sources_path),
            "--output-jsonl",
            str(out_path),
            "--summary-json",
            str(summary_path),
        ]
    )

    written = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert written[0]["source_text_for_writer"] == source_text
    assert written[0]["writer_source_gap_text"] == "14 December 1972 UTC"
    assert summary["matched_rows"] == 1
    assert summary["writer_source_gap_extracted_rows"] == 1
    assert summary["qa_answer_ce_used"] is False
    assert summary["final3610_used"] is False


def test_extract_mask_gap_uses_source_context_not_target_text() -> None:
    module = _load_enricher()

    assert (
        module.extract_mask_gap(
            "Passage cue: Marie Curie was born in [MASK].\nMissing span:",
            "Marie Curie was born in Warsaw.",
        )
        == "Warsaw"
    )
