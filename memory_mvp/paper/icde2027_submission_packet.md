# ICDE 2027 Submission Packet

Prepared: 2026-06-09 Asia/Shanghai

Official pages checked:

- ICDE 2027 submission guidelines: https://icde2027.github.io/submission-guidelines.html
- ICDE 2027 research CFP: https://icde2027.github.io/cf-research-papers.html
- ICDE 2027 important dates: https://icde2027.github.io/important-dates.html
- CMT submission site: https://cmt3.research.microsoft.com/ICDE2027

## Deadline

Research Round 1 submission deadline: 2026-06-11 17:00 Pacific Time, which is 2026-06-12 08:00 Asia/Shanghai.

## Local Files

- Main PDF: `<repo>/memory_mvp/paper/main.pdf`
- Main source: `<repo>/memory_mvp/paper/main.tex`
- Supplement PDF: `<repo>/memory_mvp/paper/supplement.pdf`
- Supplement source: `<repo>/memory_mvp/paper/supplement.tex`

Build status from LaTeX logs:

- `main.pdf`: 12 pages, 532969 bytes.
- `supplement.pdf`: 5 pages, 283895 bytes.

The main paper uses `IEEEtran` conference format and `IEEEtran` bibliography style.

## CMT Fields

### Track / Category

Research Track, Regular Research Paper.

Do not choose EAB unless the authors intend the title to start with `[Experiment, Analysis, and Benchmark]` and to provide all artifacts required to reproduce the results.

### Title

TRACE: Query-Time Evidence Compilation for Conversational Memory Stores

### Abstract

LLM applications increasingly maintain conversational memory stores, but long-context prompting is a weak query interface for stale, conflicting, redundant, or scattered records. We frame memory use as reader-calibrated evidence coding: the memory layer should compile a bounded evidence view that minimizes reader error, not merely return similar records. TRACE (Transmission of Reader-Aligned Compressed Evidence) is a query-time evidence-view operator that turns raw memory records into support, suppression, ordering, missing-evidence, provenance, and executable typed-readout fields. In no-label runs, TRACE reaches 0.6840 on LongMemEval-S500, 0.5760 on M500, 0.7140 on the O500 oracle-source diagnostic, and 0.6140 on LoCoMo-QA500 with compact reader-facing evidence views. Strict same-selection controls show that the full TRACE code reaches 0.6111, while extractive, non-canonical, and randomized-field renderings of the same memories reach only 0.4000--0.4689.

### Suggested ICDE Topics

- AI and machine learning for data systems and vice versa
- Foundation models and LLMs for data engineering and vice versa
- Data preparation, cleaning, and integration
- Data quality, curation, provenance, and workflows
- Time-series, temporal, spatial, and spatio-temporal data
- Benchmarking, performance modeling, tuning, and testing

### ICDE Scope Explanation

This paper treats conversational memory as a data-engineering problem: an append-only temporal memory relation is queried under a context budget, and the system must materialize a reader-facing physical evidence view rather than return a relevance-ranked transcript slice. TRACE defines evidence contracts, budgeted view materialization, provenance preservation, stale/conflicting-evidence suppression, missing-slot exposure, and typed readout over compiled evidence. The contribution is a query-time physical representation layer above memory access paths, with same-protocol comparisons against raw retrieval, reranking, LLM evidence rewriting, and memory-system reimplementations. The work directly targets data engineering challenges in temporal records, provenance, view construction, representation under rate constraints, and query processing for LLM-backed data systems.

### AI-Generated Content Acknowledgement Template

Replace this with the authors' final disclosure:

> The authors used AI tools for editing assistance and for selected experiment-support workflows. All technical claims, experiment design, implementation, results, figures, and conclusions were reviewed and verified by the authors, who take full responsibility for the submission.

If any paper text, figure, code, data filtering, visualization, judging, or experiment execution was generated or materially assisted by AI systems, identify the systems and affected sections more specifically before submission.

## Required Before Final Submit

- Replace `Author names omitted in this draft` and `Affiliations omitted in this draft` in `main.tex` with the final author list and affiliations. ICDE 2027 is single-blind.
- Confirm every author has an ORCID and a complete CMT profile.
- Confirm all author domain and individual conflicts in CMT. Missing or incorrect COIs can cause desk rejection.
- Confirm the paper is not under review at any other conference or journal during ICDE review.
- Confirm the paper is substantially different from all prior publications and cites any overlapping prior work.
- Confirm no author has more than 5 ICDE 2027 research-track submissions in the selected round.
- Provide a public, standard file-sharing URL for supplemental material or artifact release. The ICDE guidelines discourage personal webpages or reviewer-trackable solutions.
- Decide whether to upload only the main PDF or to include a supplemental-material URL. The official guidelines expect supplemental material such as code, data, and artifacts, especially for EAB papers.
- Final review for formatting, margins, negative space, and page limit after inserting real authors and any AI acknowledgement.

## Public Artifact URL

TODO: Add a public GitHub/Zenodo/OSF or equivalent URL.

## Authors

TODO: Fill final author order exactly as submitted.

For each author:

- Name:
- Email:
- Affiliation:
- Country/region:
- ORCID:
- CMT profile complete: yes/no
- COIs declared in CMT: yes/no

## Submission Confirmation Checklist

- Main PDF uploaded: no
- Supplemental/artifact URL entered: no
- Title matches PDF: no
- Author order matches PDF and CMT: no
- Abstract pasted: no
- Topics selected: no
- COIs completed for all authors: no
- Final submit clicked: no
- Confirmation email/PDF saved: no
