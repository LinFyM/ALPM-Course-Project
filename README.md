# ALPM Course Project

This repository is the clean public handoff for a deep-learning course project
on **Addressed Latent Fact-Program Memory (ALPM)**.

ALPM studies a middle route between retrieval-augmented generation and ordinary
answer-token supervised fine-tuning: can a large language model use a small,
addressed, latent memory program at decode time, while the original source text
is hidden from the prompt?

## Deliverables

- Final report PDF: [`report/课程设计_戴玉鸣_202518020428005.pdf`](report/%E8%AF%BE%E7%A8%8B%E8%AE%BE%E8%AE%A1_%E6%88%B4%E7%8E%89%E9%B8%A3_202518020428005.pdf)
- Report source: [`report/main_en.tex`](report/main_en.tex)
- ALPM code subset: [`src/training/fastmem/alpm`](src/training/fastmem/alpm)
- Experiment entrypoints: [`scripts/training/fastmem/alpm`](scripts/training/fastmem/alpm)
- Focused tests: [`tests/memllm/fastmem/alpm`](tests/memllm/fastmem/alpm)

Heavy artifacts are intentionally omitted: model weights, checkpoints, datasets,
caches, generated predictions, and private machine paths are not part of this
public repository.

## Main Result

The retained positive result is a source-hidden soft-prefix memory interface,
not a completed backbone-parameter merge.

| Condition | Source visible at decode | Hits |
| --- | --- | ---: |
| Base Qwen question-only | No | 620 / 1792 |
| ALPM K8, masked BGE key | No | 736 / 1792 |
| ALPM K8, unmasked BGE key | No | 742 / 1792 |
| Source-derived ALPM, source-context route | No | 739 / 1792 |
| True-source visible teacher | Yes | 1016 / 1792 |

The evidence supports a decoder-facing memory-interface signal: selected latent
fact programs can improve short-answer recall without showing source text,
source-side KV, or QA-answer SFT at decode time. It does **not** claim that
fully autonomous raw-Wiki writing or backbone consolidation is solved.

## Repository Map

- [`docs/CLAIM_BOUNDARY.md`](docs/CLAIM_BOUNDARY.md): what the project claims
  and what remains open.
- [`docs/RESULTS.md`](docs/RESULTS.md): compact result tables used by the
  report.
- [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md): setup and command
  templates for reproducing the retained pipeline when external artifacts are
  available.

## Quick Checks

```bash
python -m pytest tests/memllm/fastmem/alpm
```

Report build:

```bash
cd report
latexmk -pdfxe -interaction=nonstopmode -halt-on-error -outdir=output main_en.tex
```

