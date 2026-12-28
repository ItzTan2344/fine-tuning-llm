# v6: Rust App Specialist (planning)

Status (2026-12-28): the Rust eval is ready with 20 validated bugs, 2 from each of 10 repos. Both base candidates were scored on the first 5. No v6 data or training yet.

## Decisions so far
- **Harness:** OpenCode. Hugging Face's published LFM2.5-24B adapter run in Claude Code showed no measured gain, while several of their Pi and OpenCode adapters did.
- **Base model: stock Qwen3.5-4B** (see the first scores below). It also matched or beat `v5.4` on the live general tasks (`docs/v5.4/README.md` section 9).
- **Goal:** learn about local LLM fine-tuning. The question for v6 is whether a fine-tune can improve on stock without breaking what stock already does, not whether the model can build apps alone.
- **Order:** SFT → RL harness adapter only if enough tasks are solved some of the time. An adapter is tied to the weights it was trained on, so it comes last.
- **Start small:** one version with a few clear data fixes, then the same 5 tasks. Use all 20 when a result matters.
- **General suites become regression checks**, run with unchanged tasks, OpenCode version, context and settings.

## Rust eval
`evals/rust_tasks.py` picks bugs from [SWE-smith-rs](https://huggingface.co/datasets/SWE-bench/SWE-smith-rs) (pinned revision) and validates each natively on Windows: tests pass clean (twice), fail with the bug, and pass again once the bug is undone. The task list is `evals/tasks/rust_swesmith.json`.

```powershell
.venv\Scripts\python.exe evals/rust_tasks.py      # rebuild and revalidate the task list
.venv\Scripts\python.exe evals/opencode_live.py --model <lm-studio-id> --suite rust --repeats 1 --timeout 600
```

- **Pass** = the bug's failing tests pass, no other test breaks, existing test code is unchanged, and the model ends with an answer.
- **Held out:** every repo in `REPOS` (`evals/rust_tasks.py`). Never train on their SWE-smith tasks or code.
- **Host privileges:** no Docker here, so models, `cargo` and the repos' build scripts run as the user.

Limits:
- Synthetic bugs (flipped operators, removed conditions), so this measures repairing Rust, **not building apps**. App-building tasks still need writing.
- Doctests are not graded, because their names contain line numbers.
- Tests that fail on Windows with clean code are excluded.
- The SWE-smith-rs page has no licence tag (the main SWE-smith set is MIT). Check before releasing anything trained on it.

## First scores (2026-12-28)
First 5 tasks, 1 try each, OpenCode 2.5.1, 32k context, 10 minutes per task, temperature 0.1. Result files: `evals/results/opencode_live_{stock-4b-rust5,v5.4-rust5}_*.json`. Too small a sample to size the gap.

| | Stock `Qwen3.5-4B` | `v5.4` |
|---|---|---|
| Passed | 2/5 | 0/5 |
| Failures | 3 timeouts: edits near the bug, adds code instead of fixing it, rereads files | 4 `compaction.failed`, 1 wrong-function edit after 53 repeated calls that then claimed tests passed |

**Why `v5.4` fails compaction:** a rerun of the first task with the requests captured showed it often answers OpenCode's summary request with a tool call and one reasoning sentence, even after "Do not call tools". The reasoning matches templates such as those in `data/v5/build_recovery.py`. That the templates also cause the looping is likely but untested.

## Data fixes to carry into v6
- Don't reuse the v5 data unchanged: vary or drop the templated reasoning (coordinate with the contributor who owns thinking behavior).
- Add summary (compaction) examples: with tools listed, reply in text and fill the requested template. Write them from non-eval material.
- Read the failing test before editing.
- Change approach after repeated failed attempts.
- Never claim a check passed without running it.

## Sources worth reusing
- [TRL `async_grpo_harbor`](https://github.com/huggingface/trl/tree/main/examples/async_grpo_harbor): RL inside real harnesses; the launcher defaults to Qwen3.5-2B and needs 2 GPUs.
- [Harness adapters post](https://huggingface.co/blog/harness-adapters-at-scale) and the small-model cards under [harness-hub](https://huggingface.co/harness-hub) (LFM3-1.7B: lr 1e-5; Nanbeige4.3-3B: 1.5e-5, 8× H200, 22.4 h).
- Keep their evaluation trajectories out of training data: they contain benchmark material.
