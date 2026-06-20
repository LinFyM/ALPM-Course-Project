# ALPM Script Entrypoints

This directory contains the retained report/evidence scripts for the
2026-06-20 coverage-control ALPM / FastMem v3 P0. Decode-time ALPM runs are
source-hidden:
they must not pass source text, source KV, or teacher traces to the decoder.
Under the current cleanup/push goal, do not launch new ALPM, soft-prefix,
merge, or writer experiments from these entrypoints.

## Canonical Flow

1. `build_coverage_first_alpm_data.py`
   - Builds the coverage-first fact slot bank and multi-QA route rows.
   - Current script is intentionally retained as the canonical data builder,
     even though it is large enough to deserve a later split.
2. `enrich_alpm_facts_with_writer_source.py`
   - Joins coverage-first fact rows back to unmasked source windows by source
     sha1 and writes `source_text_for_writer`.
   - This is the retained input-prep path for future ALPM writer experiments.
3. `route_bge_biencoder.py`
   - Produces BGE route candidates for masked or unmasked fact keys.
   - `writer_source_context` keys use the full `source_text_for_writer` and
     currently give the strongest clean source-derived route.
4. `rerank_bge_routes.py`
   - Runs a no-training cross-encoder reranking diagnostic over BGE candidates.
   - Current `bge-reranker-base` result is negative for the clean top50 route
     and should not be promoted.
5. `run_soft_prefix_alpm.py`
   - Runs source-hidden soft-prefix ALPM memory-on generation.
   - `--init target_tokens` reproduces the current strongest
     coverage-control state.
   - `--init source_cue_mean` initializes memory prefixes from
     `value_prompt_text` only; it is a stricter initialization scaffold for
     future writer experiments, but the current training objective still uses
     raw span CE.
   - `--init writer_source_mean` initializes memory prefixes from
     `source_text_for_writer`; it remains a diagnostic initializer, not a
     learned writer.
6. `train_source_text_prefix_writer.py`
   - Trains a strict source-text writer scaffold that maps
     `source_text_for_writer` to source-derived ALPM soft-prefix states.
   - It distills an existing source-derived ALPM prefix state with MSE and
     does not use `target_text` as writer input or target.
   - `--feature-mode embedding_chunks` is the simple negative baseline;
     `--feature-mode qwen_hidden_chunks` uses frozen Qwen source hidden states
     as a richer writer input while keeping decode source-hidden.
   - This is a writer-scaffold experiment, not backbone merge and not
     source-visible decode.
7. `run_source_visible_multiqa_generation.py`
   - Runs the source-visible teacher / upper-bound condition only.
8. `audit_predictions.py`
   - Scores and audits prediction rows without launching training.
9. `run_soft_prefix_merge_adapter.py`
   - Runs the shallow output-adapter merge smoke. Current results are
     negative and should not be presented as successful consolidation.
10. `run_soft_prefix_lora_merge.py`
   - Runs a mergeable LoRA backbone-module smoke over selected Qwen
     `q_proj/o_proj` modules.
   - Trains on ALPM source-induced logit delta (`ALPM teacher - Base`) rather
     than answer strings or teacher full-distribution imitation.
   - This is still a consolidation diagnostic, not a completed backbone merge.

## Evidence Boundary

The current main evidence is the full multi-QA source-hidden ALPM gate:

- masked route: `736-737/1792`;
- unmasked route: `742/1792`;
- clean source-context route: `739/1792`;
- same-protocol Base: `620/1792`.

True-slot, oracle, source-visible, and merge-smoke outputs are diagnostic
unless explicitly promoted by a future plan.

The retained positive is not final non-prefix FastMem parameter memory; it is
a soft-prefix/virtual-token diagnostic used for the course report.
