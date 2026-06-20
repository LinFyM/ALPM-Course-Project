from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_route_module():
    repo = Path(__file__).resolve().parents[4]
    path = repo / "scripts/training/fastmem/alpm/route_bge_biencoder.py"
    spec = importlib.util.spec_from_file_location("route_bge_biencoder_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_writer_gap_unmasked_key_uses_writer_source_gap_not_target_text() -> None:
    module = _load_route_module()
    row_a = {
        "value_prompt_text": "Marie Curie was born in [MASK].",
        "writer_source_gap_text": "Warsaw",
        "target_text": "do not read me",
    }
    row_b = {
        "value_prompt_text": "Marie Curie was born in [MASK].",
        "writer_source_gap_text": "Warsaw",
        "target_text": "changed target still ignored",
    }
    row_c = {
        "value_prompt_text": "Marie Curie was born in [MASK].",
        "writer_source_gap_text": "Paris",
        "target_text": "do not read me",
    }

    assert module.key_text(row_a, "writer_gap_unmasked") == "Marie Curie was born in Warsaw."
    assert module.key_text(row_a, "writer_gap_unmasked") == module.key_text(row_b, "writer_gap_unmasked")
    assert module.key_text(row_a, "writer_gap_unmasked") != module.key_text(row_c, "writer_gap_unmasked")


def test_writer_source_context_key_uses_unmasked_source_context() -> None:
    module = _load_route_module()
    row = {
        "value_prompt_text": "Passage cue: Marie Curie was born in [MASK].",
        "writer_source_gap_text": "Warsaw",
        "target_text": "Paris",
        "source_text_for_writer": "Marie Curie was born in Warsaw and later worked in Paris.",
    }

    assert module.key_text(row, "writer_source_context") == "Marie Curie was born in Warsaw and later worked in Paris."
