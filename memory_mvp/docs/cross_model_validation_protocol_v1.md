# Cross-Model Validation Protocol v1

Last updated: 2026-05-22, Asia/Shanghai

## Goal

Test whether TCMC gains depend on one answer model.

Current frozen cross-model validation uses:

```text
Dataset: LongMemEval-S300 stratified subset
Answer model: deepseek-chat
Judge model: deepseek-v4-flash
Budget: 4096
```

## Execution Entrypoint

Script:

```text
scripts/run_cross_model_s300_deepseek_chat.sh
```

Run:

```bash
ANSWER_MODEL=deepseek-chat \
JUDGE_MODEL=deepseek-v4-flash \
MAX_WORKERS=16 \
JUDGE_WORKERS=8 \
bash scripts/run_cross_model_s300_deepseek_chat.sh
```

## Frozen Existing Result

Current result directory:

```text
results/cross_model_s300_deepseek_chat/
```

Main numbers:

| Method | Overall | KU | MS | Temporal |
| --- | ---: | ---: | ---: | ---: |
| relevance_topk | 0.2333 | 0.1667 | 0.1207 | 0.0536 |
| routed_bec | 0.5900 | 0.7963 | 0.3966 | 0.2143 |
| compiler_v2_unconditional | 0.5600 | 0.1667 | 0.7241 | 0.3571 |
| TCMC_nonoracle_v4 | 0.6667 | 0.7593 | 0.7241 | 0.3571 |

Paired bootstrap:

```text
TCMC_nonoracle_v4 - routed_bec:
diff = +0.0767, 95% CI = [+0.0367, +0.1167]
```

## Paper Interpretation

Safe claim:

```text
Cross-model S300 suggests that TCMC gains are not solely an artifact of the
default answer model.
```

Do not claim:

```text
The method is fully model-independent.
```

For main-conference submission, add at least one local 7B model or one additional API answer model if budget allows.

## Next Cross-Model Step

Priority:

```text
Add one local 7B answer model.
```

Recommended target:

```text
Qwen2.5-7B-Instruct or Qwen2.5-7B-Instruct-GGUF
```

Minimum protocol:

1. Use `LongMemEval-S300 stratified`.
2. Use the same 4096-token budget.
3. Generate answers with local 7B.
4. Judge with the same `deepseek-v4-flash` judge for comparability.
5. Compare `relevance_topk`, `routed_bec`, and `TCMC_nonoracle_v4`.
6. Report paired bootstrap CI for `TCMC_nonoracle_v4 - routed_bec`.

Do not run the full S500 first. Use S300 as a cost-controlled generalization check.

If local 7B setup is not available, use one additional API answer model and clearly mark it as API cross-model validation.
