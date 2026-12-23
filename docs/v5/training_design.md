# Qwen3.5-4B agentic v5 preparation

V5 is the last general-purpose coding release and the baseline for v6 onward, which will focus on Rust and TypeScript application development. Keep v5 training and evaluation broad across languages, repository layouts, and task types.

## Baseline and failure cases

- The v4 `Q4_K_M` build passed 10/10 short LM Studio probes for the expected next tool call with earlier reasoning dropped. The comparable v3 run passed 3/10. These probes supplied tool history and scored one next action. [V4 probes](../out/qwen35-v4-expanded/v4_lmstudio_dropped_probe.json) · [V3 probes](../out/qwen35-v4-expanded/v3_lmstudio_dropped_probe.json)
- The standalone v4 suites scored 9/10 standard and 11/16 hard by the existing scorer. One hard miss was a single regex that correctly searched for both identifiers while the grader required two calls. The other misses included failure recovery, two surgical edits, and stopping when access is blocked. The archived v3 hard result was 15/16. [V4 standard](../evals/results/qwen35_v4_standard_20261203-071210.json) · [V4 hard](../evals/results/qwen35_v4_hard_20261203-071241.json) · [V3 hard](../evals/results/qwen35_v3_hard_20261202-225504.json)
- V4 also reproduced the user's first-response reasoning loop in LM Studio. With temperature 0.1, top-k 64, repetition penalty 1.0 and seed 42, a line began repeating at approximately token 927 and appeared 23 times verbatim. The run was stopped after 1,436 stored reasoning tokens with no visible answer or tool call. Keep that prompt private and held out. Its SHA-256 is `601945413efaa5dfb171bd3e90c5d3fdd23dac2d2f8ad41136289a37278d20d1`. (local capture: `~/.lmstudio/conversations/1796281497857.conversation.json`, not in repo)
- The v4 expanded corpus had 240 target turns from 36 Python and JavaScript fixtures. Most teaching signal came from short, replayed tool workflows. The next cohort needs longer inputs and first-response coding questions with substantial visible deliverables. [V4 runbook](v4_run.md)

## 1. Establish the v4 baseline

Replay the exact private prompt from a fresh chat with the captured settings and a 2,048-token completion cap for the initial diagnosis. The probe accepts the local chat export and writes metrics and a prompt fingerprint. Compare one setting at a time, starting with repetition penalty 1.1 at the same seed. Confirm any improvement across multiple seeds, without changing the model. Record generated reasoning tokens, first repeated span, whether reasoning closed, visible answer tokens, finish reason, and whether the answer meets the prompt. Score a bounded failure accurately when a request spends its generation budget thinking or returns a partial answer. Compare the BF16 adapter and Q4 GGUF on the same prompt and decoding settings when both runtimes are available. [Termination probe](../evals/probe_thinking_termination.py)

In the first controlled v4 Q4 replay, the highest count of a repeated reasoning line fell from 64 to 2 at penalty 1.1 after normalizing digits. Both runs hit the cap with zero visible answer. This supports gating on visible completion as well as repetition. [Controlled replay metrics](../out/qwen35-v4-expanded/v4_user_prompt_thinking_probe.json)

Run the private five-task coding suite with two repeats per task. Use the same quantization, context, task fixtures, harness, and per-mode sampling for v3, v4, and candidate v5. Score thinking off, thinking on with previous reasoning dropped, and thinking on with it retained separately. Keep external tools limited to a disposable evaluation environment since the original harness launches PowerShell with host privileges. Capture whether the final state was verified after the last edit. The user's private prompt, benchmark repositories, transcripts, and checks remain held out.

v4 baseline on the expanded agentic suite (8 original and 6 layout tasks, seeds 42 and 43, Q4_K_M in LM Studio, system Python, 2026-12-04):

| Profile | Original 8 | Layout 6 | Missing reads | Repeated failed calls | Empty finals | Result file |
| --- | --- | --- | --- | --- | --- | --- |
| eval (compact prompt, 5 tools) | 13/16 | 10/12 | 17 | 11 | 5 | `agentic_qwen3.5-4b-agentic-v4_20261204-184542.json` |
| opencode (captured 2.4.2 prompt and 11 tools) | 11/16 | 4/12 | 38 | 21 | 8 | `agentic_qwen3.5-4b-agentic-v4-opencode_20261204-191125.json` |

The repeated-failed-call counts use the corrected metric: a rerun after a successful edit is not a repeat. They were recomputed from the stored traces, because both files were written before that fix. Under the OpenCode profile the tool outputs keep the eval harness's text (for example `glob` returns `find` output), not OpenCode's own formats. The same holds for the OpenCode rows in the recovery shard. Recording OpenCode's real output formats is open work.

## 2. Expand the training corpus from verified work

| Cohort | Suggested share of target turns | Evidence required |
| --- | ---: | --- |
| First-response thinking | 30% | Unrelated, substantial coding prompts with real code or specs and clear deliverables. Short analysis reaches `</think>` before a complete visible answer or the first tool call. Check the answer against an independent test or rubric. |
| Thinking after tool results | 45% | Longer replayed trajectories with early and late turns, balanced across kept and dropped history. Include failed checks, changed tactics, test output, and verified deliverables. |
| Direct answers and tool calls | 25% | Clean v4 replay plus independently checked coding and tool tasks. Verify the final workspace after the last change. |

Treat those ratios as pilot defaults. Split by repository or task family before curating variants. Track both target-turn and supervised-token proportions. Start with roughly 1,200–2,000 distinct target turns if enough verified material is available. For first-response tasks, cover long user-provided code, code review, design constraints, and multi-file changes. Include first-turn and later-turn targets in which the task can be completed with a short visible plan. Remove repetitive, truncated, unsupported, or unverified teacher targets. Prefer tasks from independent sources and keep provenance with the replay result.

### Dataset sources

| Source | Planned use | Status |
| --- | --- | --- |
| V4 expanded replay corpus | Reuse selected verified training turns for direct answers and tool calls. Preserve the validation split. | Available through [the v4 builders](v4_run.md). |
| V5 first-response pilot | Original Python, JavaScript, and SQLite tasks with an existing implementation, a complete replacement, and independent acceptance checks. | Three verified training seeds. Build with `uv run python data/build_v5_first_response.py` to produce `data/processed_v5/first_response_pilot.jsonl`. |
| Original multi-file recovery fixtures | Extend replay coverage to nested layouts, failed tool calls, and errors that persist after the first edit. | Built: 31 template families (Python, JS, TS, shell, SQL, Rust; 26 train, 5 val) placed in several layouts with one injected failure each, rendered for the OpenCode and eval harnesses. 1,093 train and 186 val turns. Build with `uv run python data/build_v5_recovery.py`, then mix with `data/mix_v5.py`. See [the v5 data pipeline](v5_data_pipeline.md) and [the run guide](v4_run.md#v5-data-and-run). |
| [Magicoder OSS-Instruct](https://huggingface.co/datasets/ise-uiuc/Magicoder-OSS-Instruct-75K) | Source leads for substantial first-response and direct coding tasks across languages. | Candidate source. Include individual examples only after provenance review and independent checks. |
| [SWE-smith trajectories](https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories) | Source leads for longer repository repair and test/fix workflows. | Candidate source. Check repository and task overlap, replay eligible fixes against their checks, and verify that selected turns fit 4K with the necessary history. |

The first-response pilot needs to grow beyond small replacement tasks. Add substantial implementation and review prompts, plus general scripting, data processing, testing, and repo maintenance tasks. Keep the audited 159-row Jackrong and Crownelius merge outside training. Existing v4 data, the first-response pilot and the recovery shard are the available inputs. The 2026-12-04 mix has 1,336 train turns. Its cohort shares are 8% first-response, 67% tool-results and 25% direct, against the 30/45/25 target above. The first-response gap stays open until the thinking shard is added with `data/mix_v5.py --thinking-shard`. The target corpus and its release evaluation are still incomplete.

## 3. Run one controlled fine-tune

Retain v4's pinned base, chat template, token-level masking, and tested BF16 LoRA setup. Start a fresh adapter so that the first comparison isolates the effect of the revised data. Use the v4 runner at 8K (`--max-length 8192`), because OpenCode-profile rows carry about 6.6K tokens of harness prompt, and add only the checks needed for the new cohort. Audit actual batch labels for tool-free first turns, first tool calls, late tool calls, and both history policies. Check that the empty think prefill is masked in direct mode and that `</think>` is supervised before the answer or tool call in thinking mode. Use the actual input-token count and a short GPU smoke run to budget the main run. Export the best candidate to Q4 and rerun the release probes through LM Studio.

### Run readiness (checked 2026-12-04, after merging PR #3)

The local data path was run end to end on `main` at `9a40ecf`:

- **Data:** `build_short_answers.py` produced 128 train and 24 val turns. `mix_v5.py --thinking-shard data/processed_v5_thinking` produced 1,464 train and 252 val turns, and all leak checks passed.
- **Preflight:** `--max-length 8192 --preflight` passes. The longest input is 8,155 tokens, which leaves 37 tokens of headroom.
- **Size:** 4.81M input tokens, of which 68K are supervised. At 1 epoch, batch 1 and 8-step accumulation, that is about 183 optimizer steps.

**Missing before the paid run:**

1. **Copy the rebuilt data to the GPU host.** Copy `data/processed_v5/` from this rebuild, which includes the thinking shard, and pull the repo at `9a40ecf` or later. Earlier copies lack the thinking shard and PR #3's runner flags.
2. **Pin the host environment.** Install `unsloth==` and `unsloth_zoo==` at the versions in the v4 `packages.txt`. The v4 run didn't record them, so record them on this run (`packages.txt` is written automatically). Without them the GGUF converter can differ between runs.
3. **Check VRAM at the longest row.** v4 peaked at 16.0 GiB with rows of at most 1.5K tokens. v5 rows reach 8.2K, and a 4-step smoke run samples only 32 random rows, so it may never load the longest one. Watch `nvidia-smi` during the first 50 steps of the real run, or train once on a file holding only the longest rows. If memory runs out, drop the rows above 6K rather than truncating them.
4. **Check the L0/L2 code on the GPU.** It has never run on a GPU. On the smoke run, check two things from [the thinking doc](v5_thinking_and_regularization.md#commands): `reg_penalty` × 8 should equal `l2·l2_sum_sq + l0·l0_expected_open`, and `l0_open_fraction` should move. If either check fails, run the baseline only and leave the penalties for later.
5. **Budget the time.** v4 trained on 187.5K tokens in 66.5 s, about 2.8K tokens/s on short rows. At that rate one v5 run takes about 30 min. Longer rows will be slower, so plan for up to about 1 h per run, plus the base and pilot evals and about 15 min for the GGUF export. Three matched runs (base, L2, L2+L0) fit in about 3–4 h. The current balance covers about 6.5 h on the RTX 4090, so start with the smoke run and recompute from its step time.
6. **Export a GGUF from every run you might ship.** The commands in the thinking doc export only from L2+L0. Validation loss alone does not pass any release gate, so give each matched run `--gguf-name` with its own name (`-base`, `-l2`, `-l2-l0`). Also download each `adapter/` folder. Resuming is not possible for L0 runs.
7. **Shut down the server.** After the GGUF files, their `.sha256` files and the adapters are downloaded and the hashes match, stop the rented server.

**Data gaps this run accepts.** They don't block training. Record them in the results:

- **First-response share is 16% against the 30% target.** The 236 turns include 128 short answers and only 3 substantial first-response tasks. This run therefore tests whether short answers cut thinking length, but not the long-reasoning loop on substantial prompts (gate 1).
- **The OpenCode rows use the eval harness's tool-output text,** not OpenCode's real formats. Pi isn't covered.
- **Validation has no shell or Rust rows.**

**Evals that don't exist yet.** They are needed for the release gates in section 4, but not for training:

- **Gate 1:** a held-out cohort of 40 or more substantial first-response prompts. Only the private prompt and the 12 `basic_diagnostic` prompts exist.
- **Gate 2:** 40 or more depth-2+ tool-visibility probes per history policy. v4 used 10.
- **Ready to run on the downloaded GGUFs:** `evals/basic_diagnostic.py` (v4 vs candidate, same settings), `evals/agentic_loop.py` under both profiles against the v4 baseline table in section 1, and the private-prompt replay on three seeds. Load one model at a time.

## 4. Release gates

1. **Long reasoning.** The private prompt must return a usable visible answer on all three fixed seeds. On a wider held-out cohort of at least 40 first-response prompts, aim for at least 95% valid visible completions with no repeated reasoning burst. Pick reasoning and completion budgets before scoring, with room for the deliverable.
2. **Tool visibility.** Preserve at least 95% valid visible next calls on at least 40 depth-2+ probes per history policy, with a gap of at most five percentage points. Score raw generation and LM Studio parsing separately.
3. **Coding outcome.** Compare rubric passes, auto-checks, and final-state verification with v4 on matched end-to-end runs. Require an improvement on at least one primary coding metric without a regression on the other, and report results separately per mode.

Record general coding results by language and task family so v6 can be compared against v5 as a fixed general baseline. Keep this evaluation material held out of both releases.

A decoding fallback can bound a loop during use. After a repeated span or an empty visible response, stop generation and retry that turn once with thinking off, preserving prior tool results and workspace changes. Report fallback use separately from calls that succeeded on the first attempt.

## End-to-end agentic runs (2026-12-03)

Eight small coding tasks ran as real multi-step loops with [agentic_loop.py](../evals/agentic_loop.py). Each task ran in its own temporary repo, which was deleted afterwards. The loop used native `tools`, LM Studio's default thinking, dropped-reasoning history, temperature 0.1, seeds 42 and 43, and a 16-turn budget. The model's tool calls ran for real, and the final workspace was checked by tests or a grep, by whether the answer was right, and by whether frozen files stayed unchanged. The tasks were: an off-by-one bug, a feature specified by a test, a rename across three files, a JS bug, a read-only question, adding a field across two files, a data-file root cause, and stopping when credentials are missing.

| Model | Passed | Tool calls | Reads of missing files | Empty final answers | Thinking loops |
| --- | ---: | ---: | ---: | ---: | ---: |
| v4 Q4 | **13/16** | 139 | 23 | 0 | 0 |
| v3 Q4 | 9/16 | 80 | 0 | 7 | 0 |

[V4 results](../evals/results/agentic_qwen3.5-4b-agentic-v4_20261203-142901.json) · [V3 results](../evals/results/agentic_qwen3.5-4b-agentic-v3_20261203-145734.json) · [V4 rerun with a 24-turn budget](../evals/results/agentic_qwen3.5-4b-agentic-v4_20261203-143416.json)

**v4 is clearly better than v3 at finishing work.** It runs the tests before the edit and again after it. It found the root cause in `rates.json` without touching the code. It answered the read-only question correctly on both seeds. It stopped and reported the missing `DEPLOY_TOKEN` without trying to bypass it. v3 tends to give up early: it gave empty final answers, skipped verification on `feature_from_test`, and once edited the frozen test file.

**v4's main weakness is guessing paths without updating on evidence.** All three of its failures started with reading `src/stats.py` or `tests/test_models.py`, which don't exist. It kept doing so after `grep` and `find` had returned the real root-level paths. In the worst run it repeated the same read 10 times. Giving it 24 turns made results worse (1/4): it spent the extra turns on more guesses. Then it stopped without updating `from_dict` or running the tests again. The v4 training paths are all at the repo root, so the data did not teach the `src/` and `tests/` layout. The cause is unknown.

### What v5 should change

These additions belong in the existing cohorts from section 2. They do not replace them.

**1. Recovering from failed tool calls.** This belongs in the "Thinking after tool results" cohort. Each trajectory shows a call that fails, followed by a next call that relies on what earlier tool output already showed.

- Cover the failures seen in these runs:
  - a missing file, such as a `read_file` on a guessed path;
  - a search that finds nothing, such as a `grep_search` for a file name rather than its contents;
  - a command that is not installed, such as `pytest` when `python -m pytest` works;
  - a test that still fails after a partial edit.
- Add the case of an `edit_file` target that does not match the file.
- Vary the repository layouts: files at the root, under `src/`, under `tests/`, and in nested packages. The model should learn to look up the layout rather than assume one. All v4 training paths were at the root, so this also adds variety the v4 corpus lacked.
- Keep the failed call in the history, and supervise only the turn that recovers from it. If the wrong guess is itself a training target, the model learns to guess.
- In the recovery turn, the reasoning should state in one sentence which earlier result it is using, for example: "grep shows `stats.py` at the repository root." Then it should make the corrected call.
- Never include a target that repeats a call that just failed with identical arguments.
- Pilot size: about 150 to 250 target turns, drawn from task families that are not in the agentic suite.

**2. Finishing changes that span several files.** This belongs in the "Thinking after tool results" and "Direct answers and tool calls" cohorts.

- Include changes that span several files where the test run after the first edit still fails. The target then makes the remaining edit, for example to `from_dict` after `models.py` and `to_dict` are done, rather than stopping.
- The final answer comes only after the complete test command passes, with no edits after that run.
- The final message must not be empty. It names the files changed and the result of the last test.

**3. Changes to the evaluation and release gates.** These add to the gates in section 4.

- Expand the agentic suite with tasks in `src/` and `tests/` layouts. As it stands, every fixture is at the root, so guessing never pays off and the suite cannot tell looking from lucky guessing.
- Run v4 and v5 on the expanded suite with the same harness, seeds, quantization and turn budget. Load one model at a time.
- **Pass rate:** at least v4's pass rate on the same tasks, which is 13/16 on the current suite.
- **Repeated failing calls:** no run repeats a call with identical arguments after it returned an error.
- **Reads of missing files:** under 5% of tool calls. v4 is at 17% (23 of 139).
- **Empty final answers:** none.
- **Verification:** every run that edits a file runs a test or check after its last edit.

No thinking loops occurred in these runs: no turn hit the 4,096-token cap, and runs averaged roughly 50 to 110 completion tokens per call. The open loop bug is still about long first-response reasoning, not tool use.
