# Qwen3.5-4B agentic v5 preparation

## Baseline and failure cases

- The v4 `Q4_K_M` build passed 10/10 short LM Studio probes for the expected next tool call with earlier reasoning dropped. The comparable v3 run passed 3/10. These probes supplied tool history and scored one next action. [V4 probes](../out/qwen35-v4-expanded/v4_lmstudio_dropped_probe.json) · [V3 probes](../out/qwen35-v4-expanded/v3_lmstudio_dropped_probe.json)
- The standalone v4 suites scored 9/10 standard and 11/16 hard by the existing scorer. One hard miss was a single regex that correctly searched for both identifiers while the grader required two calls. The other misses included failure recovery, two surgical edits, and stopping when access is blocked. The archived v3 hard result was 15/16. [V4 standard](../evals/results/qwen35_v4_standard_20261203-071210.json) · [V4 hard](../evals/results/qwen35_v4_hard_20261203-071241.json) · [V3 hard](../evals/results/qwen35_v3_hard_20261202-225504.json)
- V4 also reproduced the user's first-response reasoning loop in LM Studio. With temperature 0.1, top-k 64, repetition penalty 1.0 and seed 42, a line began repeating at approximately token 927 and appeared 23 times verbatim. The run was stopped after 1,436 stored reasoning tokens with no visible answer or tool call. Keep that prompt private and held out. Its SHA-256 is `601945413efaa5dfb171bd3e90c5d3fdd23dac2d2f8ad41136289a37278d20d1`. (local capture: `~/.lmstudio/conversations/1796281497857.conversation.json`, not in repo)
- The v4 expanded corpus had 240 target turns from 36 Python and JavaScript fixtures. Most teaching signal came from short, replayed tool workflows. The next cohort needs longer inputs and first-response coding questions with substantial visible deliverables. [V4 runbook](v4_run.md)

## 1. Establish the v4 baseline

Replay the exact private prompt from a fresh chat with the captured settings and a 2,048-token completion cap for the initial diagnosis. The probe accepts the local chat export and writes metrics and a prompt fingerprint. Compare one setting at a time, starting with repetition penalty 1.1 at the same seed. Confirm any improvement across multiple seeds, without changing the model. Record generated reasoning tokens, first repeated span, whether reasoning closed, visible answer tokens, finish reason, and whether the answer meets the prompt. Score a bounded failure accurately when a request spends its generation budget thinking or returns a partial answer. Compare the BF16 adapter and Q4 GGUF on the same prompt and decoding settings when both runtimes are available. [Termination probe](../evals/probe_thinking_termination.py)

In the first controlled v4 Q4 replay, the highest count of a repeated reasoning line fell from 64 to 2 at penalty 1.1 after normalizing digits. Both runs hit the cap with zero visible answer. This supports gating on visible completion as well as repetition. [Controlled replay metrics](../out/qwen35-v4-expanded/v4_user_prompt_thinking_probe.json)

Run the private five-task coding suite with two repeats per task. Use the same quantization, context, task fixtures, harness, and per-mode sampling for v3, v4, and candidate v5. Score thinking off, thinking on with previous reasoning dropped, and thinking on with it retained separately. Keep external tools limited to a disposable evaluation environment since the original harness launches PowerShell with host privileges. Capture whether the final state was verified after the last edit. The user's private prompt, benchmark repositories, transcripts, and checks remain held out.

## 2. Expand the training corpus from verified work

| Cohort | Suggested share of target turns | Evidence required |
| --- | ---: | --- |
| First-response thinking | 30% | Unrelated, substantial coding prompts with real code or specs and clear deliverables. Short analysis reaches `</think>` before a complete visible answer or the first tool call. Check the answer against an independent test or rubric. |
| Thinking after tool results | 45% | Longer replayed trajectories with early and late turns, balanced across kept and dropped history. Include failed checks, changed tactics, test output, and verified deliverables. |
| Direct answers and tool calls | 25% | Clean v4 replay plus independently checked coding and tool tasks. Verify the final workspace after the last change. |

Treat those ratios as pilot defaults. Split by repository or task family before curating variants. Track both target-turn and supervised-token proportions. Start with roughly 1,200–2,000 distinct target turns if enough verified material is available. For first-response tasks, cover long user-provided code, code review, design constraints, and multi-file changes. Include first-turn and later-turn targets in which the task can be completed with a short visible plan. Remove repetitive, truncated, unsupported, or unverified teacher targets. Prefer tasks from independent sources and keep provenance with the replay result.

## 3. Run one controlled fine-tune

Retain v4's pinned base, chat template, token-level masking, and tested BF16 LoRA setup. Start a fresh adapter so that the first comparison isolates the effect of the revised data. Use the v4 runner at 4K and add only the checks needed for the new cohort. Audit actual batch labels for tool-free first turns, first tool calls, late tool calls, and both history policies. Check that the empty think prefill is masked in direct mode and that `</think>` is supervised before the answer or tool call in thinking mode. Use the actual input-token count and a short GPU smoke run to budget the main run. Export the best candidate to Q4 and rerun the release probes through LM Studio.

## 4. Release gates

1. **Long reasoning.** The private prompt must return a usable visible answer on all three fixed seeds. On a wider held-out cohort of at least 40 first-response prompts, aim for at least 95% valid visible completions with no repeated reasoning burst. Pick reasoning and completion budgets before scoring, with room for the deliverable.
2. **Tool visibility.** Preserve at least 95% valid visible next calls on at least 40 depth-2+ probes per history policy, with a gap of at most five percentage points. Score raw generation and LM Studio parsing separately.
3. **Coding outcome.** Compare rubric passes, auto-checks, and final-state verification with v4 on matched end-to-end runs. Require an improvement on at least one primary coding metric without a regression on the other, and report results separately per mode.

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
