#!/usr/bin/env python3
"""Build a paper-facing README for the frozen mixed-stress suite."""

from __future__ import annotations

from pathlib import Path


OUT = Path("results/paper_validation/mixed_stress_release_readme.md")


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        """# LongMemEval Mixed-Stress Release Notes

Last updated: 2026-05-22, Asia/Shanghai

## Purpose

This suite is a diagnostic stress set derived from LongMemEval-S500. It is
designed to test whether a memory system can construct task-appropriate evidence
under a token budget.

It is not a replacement for LongMemEval and should not be described as a new
full benchmark.

## Frozen Data

```text
data/processed/longmemeval_s500_mixed_temporal_stress_chunked_256.jsonl
```

Size:

```text
n = 156
```

Composition:

| Question type | Count |
| --- | ---: |
| knowledge-update | 78 |
| multi-session | 78 |

Stress types:

| Stress type | Count |
| --- | ---: |
| naturalized_conflict_update | 78 |
| recent_distractor | 78 |

## Metadata

Metadata manifest:

```text
results/paper_validation/mixed_stress_metadata_manifest.csv
results/paper_validation/mixed_stress_metadata_manifest_summary.md
```

Manifest fields include:

- qid;
- original_qid;
- question_type;
- stress_type;
- memory representation;
- chunk size and overlap;
- answer source ids for diagnostics;
- injected conflict ids;
- whether gold source labels are hidden from deployable methods.

## Construction Summary

The current frozen suite combines two controlled transformations:

1. `naturalized_conflict_update`
   - adds stale but natural-looking conflict memories;
   - tests whether the method suppresses obsolete versions.
2. `recent_distractor`
   - adds recent or high-surface-overlap distractors;
   - tests whether the method avoids task-mismatched evidence.

All deployable methods are evaluated without access to gold source labels.
Gold source ids are kept only for diagnostics.

## Frozen Results

At 4096-token budget:

| Method | Accuracy |
| --- | ---: |
| relevance_topk | 0.1218 |
| routed_bec | 0.4744 |
| TCMC_nonoracle_v4 | 0.6603 |
| oracle_like | 0.6603 |

Budget curve:

```text
results/paper_freeze_20260521/tcmc_v4_budget_curve.csv
results/paper_freeze_20260521/tcmc_v4_budget_curve.png
```

## Rebuild Commands

Export metadata:

```bash
python scripts/export_stress_metadata_manifest.py
```

Rebuild budget curve from cached files:

```bash
python scripts/build_tcmc_v4_budget_curve.py
```

## Release Caveats

Before public release:

1. provide deterministic transformation scripts and seeds;
2. verify stress labels with a small human check;
3. report per-stress-family results rather than only aggregate accuracy;
4. state clearly that this is a diagnostic suite derived from LongMemEval.
""",
    )
    print(f"[saved] {OUT}")


if __name__ == "__main__":
    main()
