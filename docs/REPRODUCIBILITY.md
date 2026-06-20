# Reproducibility Notes

This public repository contains the retained code path and report source. It
does not contain heavyweight artifacts such as raw datasets, model weights,
checkpoints, prediction JSONL files, or caches.

## Environment

Suggested baseline:

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch transformers numpy scikit-learn pytest
```

Optional routing and reranking scripts require the corresponding Hugging Face
models to be available locally or through the Hugging Face cache.

## Lightweight Tests

```bash
python -m pytest tests/memllm/fastmem/alpm
```

These tests cover the retained ALPM helper logic and do not require the full QA
datasets.

## Command Templates

Build a coverage-control slot bank:

```bash
python scripts/training/fastmem/alpm/build_coverage_first_alpm_data.py \
  --source-jsonl path/to/source_windows.jsonl \
  --qa-jsonl path/to/qa_rows.jsonl \
  --out-dir artifacts/alpm_data
```

Run BGE routing:

```bash
python scripts/training/fastmem/alpm/route_bge_biencoder.py \
  --facts-jsonl artifacts/alpm_data/facts.jsonl \
  --questions-jsonl artifacts/alpm_data/questions.jsonl \
  --model-name-or-path models/bge-base-en-v1.5 \
  --out-jsonl artifacts/alpm_data/routes.jsonl
```

Run source-hidden ALPM generation:

```bash
python scripts/training/fastmem/alpm/run_soft_prefix_alpm.py \
  --facts-jsonl artifacts/alpm_data/facts.jsonl \
  --routes-jsonl artifacts/alpm_data/routes.jsonl \
  --model-name-or-path models/Qwen3-4B-Instruct-2507 \
  --out-jsonl artifacts/alpm_predictions.jsonl
```

Audit predictions:

```bash
python scripts/training/fastmem/alpm/audit_predictions.py \
  --predictions-jsonl artifacts/alpm_predictions.jsonl \
  --out-json artifacts/alpm_audit.json
```

The exact production run also depends on prepared QA rows, source windows, and
local model availability. The report records the retained scores and their
interpretation boundaries.

