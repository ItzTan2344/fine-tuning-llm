# v5 thinking shard and L2/L0 penalties

This is the thinking shard that `data/mix_v5.py --thinking-shard` expects (see [the v5 data pipeline](v5_data_pipeline.md)), plus optional L2 and L0 penalties in `scripts/train_qwen35_v4.py`. The SFT runner, pinned base, template and token masking stay the same as v4.

## Why

On 2026-12-04 the v4 GGUF looked like it reached the answer in its thinking and then never answered. There were two causes. Neither one needs retraining to fix:

1. **Wrong chat template in LM Studio.** The model was loaded with a `Human:/AI:` template instead of the GGUF's Qwen template, so it never emitted `<|im_end|>` and kept writing fake turns. Strict exact-match scores were 0/12 (`basic_diagnostic_20261204-022122.json`) and 0/10 (UI). Reloaded with the GGUF template, it scored 10/12 with thinking on and 8/12 with thinking off (`basic_diagnostic_20261204-153022.json`).
2. **Response limit of 256 in the UI.** The thinking for "hi" took more than 256 tokens, so the limit stopped it right before `</think>`.

What training should fix is the length of the thinking. The model spends 80–740 tokens on trivial prompts, in a templated "Thinking Process: 1. Analyze the Request…" style, and sometimes answers with a sentence when only a number was asked for (`subtract_vi`).

## Data

| Source | Builder | Thinking target |
| --- | --- | --- |
| v4 replay, recovery shard, first-response pilot | see [v5 data pipeline](v5_data_pipeline.md) | Unchanged |
| Short answers and greetings (thinking shard) | `data/build_short_answers.py` → `data/processed_v5_thinking/` | 1–2 sentences, at most 40 tokens (30 for greetings), then the answer in exactly the requested format |

- `max_reasoning_tokens` on a row is enforced by `encode_turn` with the real tokenizer.
- Every thinking target must supervise exactly one `</think>` and end with `<|im_end|>`. The preflight fails otherwise.
- Short answers are recomputed independently: Python operators, or `print()` run in a subprocess.
- The builder rejects held-out prompts from `evals/basic_diagnostic.py` and the UI tests, their operand pairs, and any prompt whose template is 70% or more similar to one of them (accents, case and numbers ignored). Otherwise those diagnostics would test memorised templates instead of transfer.
- Validation families (`max_min`, `count_words`, `upper_text`) never appear in train. Each row carries `family`, so the mixer's train/val family check covers the shard.

## Penalties

- **`--l2 λ`** adds λ·Σw² over trainable LoRA weights to the training loss. This is in addition to any AdamW decay; the runner's decay is 0.
- **`--l0 λ`** puts a hard-concrete gate on every LoRA rank component (Louizos et al. 2018) and adds λ·(mean open probability).
  - Gates are folded into the `lora_A` rows on every save, so the saved adapter is plain LoRA and exports as before.
  - Logs include `l2_sum_sq`, `l0_expected_open` and `l0_open_fraction`.
  - The run fails at start if fused LoRA kernels skip the gates.
  - Resuming an L0 run from a checkpoint is not supported, because gates are not checkpointed. Rerun it instead.
- Eval loss excludes both penalties, so it stays comparable with v4.

## Commands

Locally (Windows, repo root):

```powershell
uv run python -m unittest tests.test_qwen35_v4 tests.test_regularizers
uv run python data/build_short_answers.py
uv run python data/mix_v5.py --thinking-shard data/processed_v5_thinking
uv run python scripts/train_qwen35_v4.py --data data/processed_v5/train.jsonl --validation data/processed_v5/val.jsonl --max-length 8192 --preflight
```

Build the other shards first, as described in [the run guide](v4_run.md#v5-data-and-run). The mixer re-encodes every row, so the `max_reasoning_tokens` budgets are checked there as well. Copy `data/processed_v5/` and the repo to the GPU host. On the GPU host:

```sh
D="--data data/processed_v5/train.jsonl --validation data/processed_v5/val.jsonl --max-length 8192"
# 1. Smoke: confirm gates run, penalties log, loss stays finite
python scripts/train_qwen35_v4.py $D --max-steps 4 --l2 1e-5 --l0 0.01 --out-dir out/v5-smoke
# 2. Matched runs: baseline, L2 only, L2+L0
python scripts/train_qwen35_v4.py $D --out-dir out/v5-base
python scripts/train_qwen35_v4.py $D --l2 1e-5 --out-dir out/v5-l2
python scripts/train_qwen35_v4.py $D --l2 1e-5 --l0 0.01 --out-dir out/v5-l2-l0 --gguf-name qwen3.5-4b-agentic-v5
```

On the smoke run, also confirm two things the code cannot check offline. First, `reg_penalty` × accumulation steps should equal `l2 × l2_sum_sq + l0 × l0_expected_open`; Unsloth patches Trainer's loss scaling, and this check shows whether the penalty is scaled once. Second, `l0_open_fraction` should move away from its initial value, which shows the gates are training. The λ values are starting points, not tuned. Use the smoke logs to check scale: at step 0, `l2 × l2_sum_sq` should be a small fraction of the loss. Then compare `pilot_results.json` (validation loss per mode) across the three runs. With `--gguf-name`, gates are baked into the LoRA weights before the merge, so the GGUF matches the gated model.

## Serving (LM Studio)

- **Prompt template:** the GGUF's own Jinja template. The `Human:/AI:` fallback is wrong. Check `llm.load.promptTemplate` in a chat's genInfo.
- **Reasoning parsing:** `<think>` … `</think>`.
- **Limit response length:** off, or ≥ 2048. It must be above the thinking budget.

## Gates before release

Run `python evals/basic_diagnostic.py --model <id>` on v4 and the candidate. Use the same quantization, context 4096, temperature 0 and seed 42. The candidate passes when all of these hold:

- No `finish=length` at the 512-token cap.
- Reasoning on the simple prompts stays at no more than about 60 tokens.
- Strict passes are at least as high as v4 in both modes.

Then apply the long-reasoning and tool-visibility gates in `docs/v5_training_design.md` §4.
