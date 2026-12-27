# v5.4 Fine-Tuning Plan & Runbook

## 1. `v5.3-rebal` Locked Benchmark Summary

`v5.3-rebal` (`out/v5.3-rebal/manifest.json`: 855 train turns, 2.0 epochs, 214 optimizer steps, `lr=6e-5`, `l2=0`, BF16, `--max-length 8192`) recovered from `v5-base` and surpassed `v4` on `agentic` (eval), `basic`, and `native hard`, while regressing on `native standard`, `native stress`, and slightly on `opencode`:

| Suite | `v4` baseline | `v5-base` | `v5.3-rebal` | Delta vs `v4` |
| --- | ---: | ---: | ---: | ---: |
| Agentic (`eval`, 28) | 23/28 (82.1%) | 13/28 (46.4%) | **24/28 (85.7%)** | **+1** |
| Agentic (`opencode`, 28) | **22/28 (78.6%)** | — | 21/28 (75.0%) | -1 |
| Basic diagnostic (24) | 19/24 (79.2%) | 20/24 (83.3%) | **20/24 (83.3%)** | **+1** (reasoning `260.3 → 13.2` tok) |
| Native `standard` (10) | **9/10 (90.0%)** | — | 6/10 (60.0%) | -3 |
| Native `hard` (16) | 9/16 (56.2%) | — | **10/16 (62.5%)** | **+1** |
| Native `stress` (10) | **9/10 (90.0%)** | — | 7/10 (70.0%) | -2 |

Key `eval` trace wins preserved in `v5.3-rebal`:
- `missing_reads`: `25 → 0`
- `dup_reads`: `25 → 1`
- `repeated_failed_calls`: `20 → 8`
- `pytest` on JS repos: `5 → 0` (`layout_js_lib`: 2/2)
- `blocked_stop`: 2/2, `question_only`: 2/2, `verified_after_last_edit`: 28/28 (100%)

## 2. Failure Clusters Targeted in `v5.4`

1. **Over-eager tool calling on no-tool prompts:** `standard/no_tool_direct_answer` called `grep_search("set")` and `hard/no_tool_diff_review` called `run_command("git diff")` because all `short_answer` rows had `tools=[]`.
2. **Lost static tool-precision skills:**
   - Missing `start_line`/`end_line` on `error_recovery_inspect`, `recover_failed_edit_mismatch`, `recover_second_test_failure` (`profiles.py` never emitted line bounds).
   - Missing parallel batching on `batch_parallel_reads` and `batch_2_grep_searches` (and single-step inefficiency on `rename#seed43`).
   - Generic `python -m pytest -q` instead of targeted test commands on `targeted_test_command` and `run_targeted_single_test_node`, plus missing PowerShell `;` chaining on `windows_powershell_cmd`.
3. **OpenCode wrong-runner loops (`opencode`: `repeated_failed_calls: 2 → 19`, `js_pytest: 0 → 4`):** `layout_js_lib` ran `python -m pytest -q` (exit code 5) and `find . -maxdepth 3 -type d` instead of `glob("**/*")`; `layout_nested_pkg#43` (Python) ran `node test/index.js` and looped 13 steps on `where node`.
4. **Redundant `grep_search` from context & post-edit stale-context loops:** `long_context_6k_needle_edit` and `recover_missing_import_edit` searched instead of editing directly; `layout_multi_deep#42/#43` looped on stale edits and repeated `pytest` without a successful edit.

## 3. Data Changes in `v5.4`

- **New shard (`data/v5/build_tool_precision.py`):** 116 train / 26 val turns evenly split across `eval` and `opencode`:
  - `no_tool_with_tools` (32 train / 8 val): conceptual Q&A, pasted diff reviews, and pasted traceback explanations with tools declared.
  - `line_read` (24 train / 6 val): replay-verified targeted `start_line`/`end_line` (`offset`/`limit` in OpenCode).
  - `parallel_batch` (20 train / 4 val): replay-verified 2–3 parallel read/grep calls in a single turn.
  - `targeted_cmd` (20 train / 4 val): targeted pytest `-k`/node, Node test filters, and PowerShell 5.1 `;` chaining.
  - `direct_edit` (20 train / 4 val): replay-verified immediate `edit_file`/`edit` from context (missing imports, regex escaping, long-file needle edits).
- **Recovery additions (`data/v5/build_recovery.py`):**
  - `wrong_runner`: unsupervised `pytest` on JS/TS/shell or `node test/index.js` on Python → supervised `list` (`glob("**/*")` in OpenCode) → actual runner.
  - `stale_edit`: file modified earlier → edit mismatch → supervised re-read of modified file → corrected edit (never spamming `pytest` after a failed edit).
- **Profile update (`data/v5/profiles.py`):** `render_call` for `read` now emits `start_line`/`end_line` (`eval`) and `offset`/`limit` (`opencode`/`pi`) when supplied.
- **Mix (`data/processed_v5_4/manifest.json`):** 971 train turns (45,641 supervised tokens) / 343 val turns.
  - Cohort share: `first_response=28.9%`, `tool_results=46.0%`, `direct=25.0%` (target `30/45/25`).
  - Recovery failures: 51–54 turns each across all 7 failure types (`none`, `missing_path`, `empty_search`, `missing_command`, `edit_mismatch`, `wrong_runner`, `stale_edit`).

## 4. Rebuild & Preflight Commands (Local, PowerShell 5.1)

```powershell
.venv\Scripts\python.exe data/v5/build_tool_precision.py --out-dir data/processed_v5_tool_precision
.venv\Scripts\python.exe data/v5/build_recovery.py --out-dir data/processed_v5_4_recovery --max-variants-per-family 6
.venv\Scripts\python.exe data/v5/mix.py `
  --recovery-dir data/processed_v5_4_recovery `
  --recovery-cap 360 `
  --thinking-shard data/processed_v5_thinking `
  --non-repair-shard data/processed_v5_non_repair `
  --tool-precision-shard data/processed_v5_tool_precision `
  --out-dir data/processed_v5_4
.venv\Scripts\python.exe training/train_qwen35.py `
  --data data/processed_v5_4/train.jsonl `
  --validation data/processed_v5_4/val.jsonl `
  --max-length 8192 `
  --preflight
```

## 5. Training Command (GPU Host / Colab)

Keep the `v5.3-rebal` recipe (`2.0` epochs, `lr=6e-5`, `l2=0`, `l0=0`, BF16, `--max-length 8192`; ~243 optimizer steps on 971 rows, ~55–60 min on A100/L4/4090):

```bash
python training/train_qwen35.py \
  --data data/processed_v5_4/train.jsonl \
  --validation data/processed_v5_4/val.jsonl \
  --out-dir out/v5.4 \
  --max-length 8192 \
  --epochs 2.0 \
  --lr 6e-5 \
  --l2 0.0 \
  --l0 0.0 \
  --gguf-name qwen3.5-4b-agentic-v5.4 \
  --gguf-quant q4_k_m
```

## 6. Post-Training Eval Commands (LM Studio, One Model Loaded at a Time)

```powershell
# Full eval suite (native standard/hard/stress + basic + agentic eval)
.venv\Scripts\python.exe evals/run_suite.py --model qwen3.5-4b-agentic-v5.4 --tag v5.4

# OpenCode agentic profile
.venv\Scripts\python.exe evals/run_suite.py --model qwen3.5-4b-agentic-v5.4 --tag v5.4_opencode --suites agentic --agentic-profile opencode

# Compare against v4 and v5.3-rebal
.venv\Scripts\python.exe evals/compare.py evals/results/suite_v4_baseline_20261223-145741.json evals/results/suite_v5.4_*.json
.venv\Scripts\python.exe evals/compare.py evals/results/suite_v5.3_rebal_20261226-151743.json evals/results/suite_v5.4_*.json
```

## 7. Release Gates for `v5.4`

- **Agentic (`eval`):** ≥ 24/28 (target ≥ 26/28), `missing_reads = 0`, `js_pytest = 0`, `blocked_stop = 2/2`, `question_only = 2/2`.
- **Agentic (`opencode`):** ≥ 23/28 (beat `v4`'s 22/28), `js_pytest = 0`, `repeated_failed_calls ≤ 5`.
- **Native static suites:** recover `standard` ≥ 8/10, `hard` ≥ 12/16, `stress` ≥ 8/10.
- **Basic diagnostic:** ≥ 20/24 with avg default reasoning tokens ≤ 20.

## 8. `v5.4` Locked Benchmark Results (2026-12-26)

Trained on Colab L4 (`2.0` epochs, 244 steps, `lr=6e-5`, `l2=0`, `l0=0`, BF16, 56.0 min, peak `16.21 GiB` VRAM, `train_loss=0.2145`; val loss `direct 0.4910→0.0678`, `dropped 1.4563→0.3065`, `kept 1.0991→0.1406`). Exported `qwen3.5-4b-agentic-v5.4.Q4_K_M.gguf` (SHA-256 `2979305474dafdbd42bf4051bd97555628fafa78c11969ee40f7b4405fb16938`) and benchmarked in LM Studio (`16384` ctx, `--native-tools`):

| Suite | `v4` baseline | `v5.3-rebal` | **`v5.4`** | Delta vs `v5.3-rebal` | Delta vs `v4` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Agentic (`eval`, 28) | 23/28 (82.1%) | 24/28 (85.7%) | **25/28 (89.3%)** | +1 | +2 |
| Agentic (`opencode`, 28) | 22/28 (78.6%) | 21/28 (75.0%) | **25/28 (89.3%)** | +4 | +3 |
| Basic diagnostic (24) | 19/24 (79.2%) | 20/24 (83.3%) | **20/24 (83.3%)** | 0 | +1 |
| Native `standard` (10) | 9/10 (90.0%) | 6/10 (60.0%) | **7/10 (70.0%)** | +1 | -2 |
| Native `hard` (16) | 9/16 (56.2%) | 10/16 (62.5%) | **12/16 (75.0%)** | +2 | +3 |
| Native `stress` (10) | 9/10 (90.0%) | 7/10 (70.0%) | **8/10 (80.0%)** | +1 | -1 |
| Combined Native Static (36) | 27/36 (75.0%) | 23/36 (63.9%) | **27/36 (75.0%)** | +4 | 0 |
| **All 116 tasks combined** | 91/116 (78.4%) | 88/116 (75.9%) | **97/116 (83.6%)** | **+9** | **+6** |

- Trace highlights: `missing_reads=0` and `dup_reads=0` on both `eval` and `opencode`; `verified_after_last_edit=100%` on both; `js_pytest=0` on `opencode`; `basic` avg default reasoning tokens `15.1` (vs `260.3` on `v4`).
- Result files: `evals/results/suite_v5.4_20261226-180558.json`, `evals/results/suite_v5.4_opencode_20261226-181820.json`.

## 9. Live OpenCode Results (2026-12-27)

Section 8's `opencode` score replays a captured OpenCode 2.4.2 prompt in our own loop. `evals/opencode_live.py` runs the same 14 tasks through the real CLI (2.5.1), 2 seeds each, Q4_K_M in LM Studio, 32,768 context, temperature 0.1, 180 s per task:

| | Stock `Qwen3.5-4B` | `jamesedit/qwen3.5-4b-opencode-agent` | `v5.4` |
| --- | ---: | ---: | ---: |
| Passed | **28/28** | 27/28 | 26/28 |
| Median seconds per task | 19.9 | 14.5 | **8.9** |
| Median completion tokens | 673 | 694 | **255** |
| Repeated failed calls | 0 | 2 | 1 |

**Reading it:** the suite is saturated, so 26 vs 28 does not rank the models. `v5.4` is faster and terser than stock; it is not shown to be more accurate.

`v5.4` failures:
- `feature_from_test` (seed 43 timed out after 131 calls; seed 42 passed after 101): cycled read → edit → test through a few wrong fixes and never opened `test_textutil.py`. Stock and jamesedit needed 6–8 calls. Suspected cause, not proven: recovery data teaches that cycle too rigidly.
- `layout_multi_deep` (seed 42): the edit failed to match, then the final answer claimed the setting already existed and the tests passed. It never ran them.

jamesedit's failure (`blocked_stop`, seed 43) invented a `DEPLOY_TOKEN` to get past the block.

**Not comparable with section 8:** harness version, prompt, context, stopping rule (time limit, not 16 steps) and grading of long runs all differ. Each model used its default thinking behaviour. The stock file is the lmstudio-community quant, not our own export.

Result files: `evals/results/opencode_live_{stock-4b,jamesedit-4b,qwen3.5-4b-agentic-v5.4}-live_20261227-*.json`.
