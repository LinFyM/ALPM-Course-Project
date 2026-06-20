# ALPM Source Helpers

This package contains shared helpers for the retained ALPM / FastMem v3
coverage-control P0 used in the course-report handoff. Experiment work is
frozen under the current cleanup/push goal.

The current ALPM memory-on claim is source-hidden and coverage-control:
`739-742/1792` versus Base `620/1792`. Backbone merge is not solved; shallow
output-adapter merge smokes score `300-305/896` versus same-split Base
`306/896`.

- `common.py`: prompt construction, tokenizer/model helpers, route row helpers,
  prediction scoring helpers, and artifact utilities used by the retained ALPM
  scripts.
- `lora_merge.py`: mergeable LoRA wrappers used by the functional-effect
  backbone consolidation smoke.
- `source_writer.py`: strict source-text-to-soft-prefix writer helpers for
  distilling source-derived ALPM prefix states without `target_text` inputs or
  targets.
- `__init__.py`: package marker.

Do not add new ALPM, soft-prefix, merge, KV, Delta-h, MLP-Memory, or direct
LoRA/CPT logic under the current cleanup/push goal. If post-report work
resumes, shared ALPM reusable code should live here and one-off orchestration
should live in `scripts/training/fastmem/alpm/`.
