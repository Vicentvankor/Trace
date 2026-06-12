# Third Reader Decision

Question:

> Should we run a third cheap API reader now?

## Recommendation

Not immediately.

Reason:

The current paper already has two reader families:

- Qwen3.5-Flash
- DeepSeek-Chat

Both show large gains on the formal S500 heldout split:

- Qwen: 0.2067 -> 0.5844
- DeepSeek: 0.1978 -> 0.6333

The next bottleneck is not cross-reader evidence. It is paper sharpness, mixed-stress protocol, case study presentation, and judge validation.

## When To Run It

Run a third reader only after:

1. current paper draft is stable;
2. mixed-stress appendix is clean;
3. reviewer checklist is addressed;
4. API budget and rate limits are acceptable.

## Minimal Third-Reader Protocol

Do not run a full curve.

Run only:

```text
LongMemEval-S500 heldout450
budget = 4096
methods = relevance_topk, RC-TCMC
judge = DeepSeek-v4-Flash
```

Use it as robustness evidence only, not as a main model comparison.

## Candidate Readers

Preferred:

```text
Qwen3.5-Flash or another Qwen/Alibaba cheap model if API is stable
```

Already used:

```text
Qwen3.5-Flash
DeepSeek-Chat
```

Possible third:

```text
GLM cheap model / Moonshot cheap model / Gemini Flash Lite
```

But payment and API stability may cost more time than the incremental paper value.

## Paper-Safe Position

Current claim:

> RC-TCMC improves two reader models, suggesting the advantage is not specific to a single answer model.

Do not claim:

> RC-TCMC is universally model-invariant.

The versioned-route regression already shows that some specialist operators are reader-sensitive, which is why calibration is part of the method.
