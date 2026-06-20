# Claim Boundary

## What This Project Claims

ALPM demonstrates a source-hidden decoder-facing memory interface under a
coverage-control setting. A natural-question router selects a small latent
soft-prefix program, and the frozen Qwen decoder receives the question plus the
selected invisible prefix embeddings. The source text, source KV cache, and
teacher traces are not shown to the decoder at memory-on inference time.

The strongest retained results are:

- Base Qwen question-only: `620 / 1792`
- ALPM K8 masked route: `736 / 1792`
- ALPM K8 unmasked route: `742 / 1792`
- Source-derived ALPM with source-context route: `739 / 1792`
- True-source visible teacher upper bound: `1016 / 1792`

The positive result should be read as evidence that latent addressed memory can
affect factual decoding. It is not merely a retrieved-text prompt and not
answer-token supervised fine-tuning.

## What This Project Does Not Claim

- It does not solve autonomous raw-Wiki memory writing.
- It does not solve backbone-parameter consolidation.
- It does not claim that source-visible teacher performance is a memory result.
- It does not claim that oracle, true-slot, or answer-visible controls are final
  deployable methods.

## Why The Negative Results Matter

Learned source-text writers remain below the same-protocol base result in the
current evidence. Output-adapter and module-level LoRA merge diagnostics also
fail to preserve the useful ALPM behavior. These failures are kept in the report
because they locate the remaining research problem: source-to-prefix writing and
backbone-side consolidation are still open.

