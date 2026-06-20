#!/usr/bin/env python3
"""Conservative ALPM canonical containment audit.

This reproduces the existing ALPM canonical audit convention observed in the
2026-06-19 artifacts: a prediction hits if it contains the exact normalized
target_text, or if target_text is an exact duplicate of two identical halves
and the prediction contains one half. It intentionally does not accept arbitrary
prefix/suffix substrings.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def canonical_targets(target_text: str) -> set[str]:
    target = normalize(target_text)
    targets = {target} if target else set()
    toks = target.split()
    if len(toks) % 2 == 0:
        mid = len(toks) // 2
        if toks[:mid] == toks[mid:]:
            targets.add(" ".join(toks[:mid]))
    return {item for item in targets if item}


def canonical_hit(row: dict[str, Any]) -> bool:
    pred = normalize(str(row.get("prediction") or ""))
    return any(target in pred for target in canonical_targets(str(row.get("target_text") or "")))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generation-rows-jsonl", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--artifact-type", default="alpm_generation_canonical_audit_v1")
    parser.add_argument("--note", default="")
    args = parser.parse_args()

    rows = read_jsonl(Path(args.generation_rows_jsonl))
    by_cond: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_cond[str(row.get("condition") or "")].append(row)

    base_rows = by_cond.get("identity_base", [])
    base_hits_by_hash = {
        str(row.get("natural_question_hash")): canonical_hit(row) for row in base_rows
    }
    conditions: dict[str, dict[str, int]] = {}
    for cond, items in sorted(by_cond.items()):
        conditions[cond] = {
            "canonical_hits": sum(canonical_hit(row) for row in items),
            "raw_hits": sum(bool(row.get("containment_hit")) for row in items),
            "repetition_rows": sum(bool(row.get("repetition_flag")) for row in items),
        }

    selected_cond = "oracle_correct_slot"
    selected_rows = by_cond.get(selected_cond, [])
    fixes = losses = 0
    for row in selected_rows:
        key = str(row.get("natural_question_hash"))
        now = canonical_hit(row)
        old = base_hits_by_hash.get(key, False)
        fixes += int(now and not old)
        losses += int(old and not now)

    payload = {
        "artifact_type": args.artifact_type,
        "rows": max((len(items) for items in by_cond.values()), default=0),
        "conditions": conditions,
        "canonical_fixes_vs_base": fixes,
        "canonical_losses_vs_base": losses,
        "targets_changed_by_canonicalization": sum(
            bool(canonical_targets(str(row.get("target_text") or "")) - {normalize(str(row.get("target_text") or ""))})
            for row in base_rows
        ),
        "note": args.note,
    }
    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
