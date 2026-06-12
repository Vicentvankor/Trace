# PRISM Official-Code Sanity Check

Date: 2026-05-25

This note records what was checked for the upstream PRISM repository at `external/PRISM`.

## Repository Status

- Repository: `jingyip-cat/PRISM`
- Local path: `external/PRISM`
- README official LoCoMo command: `PYTHONHASHSEED=0 python -m scripts.eval.run_locomo --mode full --ablation A1`
- Official config defaults use OpenAI-compatible variables: `OPENAI_API_KEY`, `OPENAI_BASE_URL`, and `gpt-4o-mini` model names.
- Current project environment has DeepSeek and DashScope keys, but no `OPENAI_API_KEY`; a DeepSeek substitution would be an LLM-substituted PRISM-code run, not the official PRISM paper protocol.

## Local Dependency Check

I created an isolated PRISM virtual environment:

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Dependency installation completed successfully after enabling network access. Independent dependency checks passed:

```bash
.venv/bin/python -c "import faiss; print('faiss-ok')"
.venv/bin/python -c "from sentence_transformers import SentenceTransformer; model=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu'); print(len(model.encode(['Alice'])[0]))"
```

The checks confirm `faiss` imports, FAISS add/search basics work, and the MiniLM embedding model loads with dimension 384.

## Smoke Test Result

The upstream smoke test was run with:

```bash
.venv/bin/python scripts/smoke_test_alice.py
.venv/bin/python -X faulthandler scripts/smoke_test_alice.py
```

It downloaded and loaded the MiniLM weights, then failed consistently with a process-level segmentation fault and a multiprocessing semaphore warning. `faulthandler` confirmed a segmentation fault rather than a Python exception. Because this occurs inside the upstream dependency stack after model initialization, it is not evidence about the LongMemEval adapter implementation.

## Paper Implication

The paper should not call the PRISM rows official PRISM reproduction. The correct wording is:

- same-protocol LongMemEval PRISM-adapted baseline;
- official-code-inspired mechanism alignment;
- not an author-provided PRISM run;
- official PRISM LoCoMo protocol remains a separate run requiring a stable upstream environment and either the official OpenAI setup or an explicitly labeled DeepSeek-substituted configuration.

The M500 same-protocol adapter run is still useful because it gives a stronger retrieval-heavy comparison on the same LongMemEval examples, reader, judge, and budget. It should be presented as a boundary result, not as proof that RC-TCMC dominates PRISM-like retrieval in larger memory pools.
