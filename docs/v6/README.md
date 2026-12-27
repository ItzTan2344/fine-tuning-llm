# v6: Rust App Specialist (planning)

Status (2026-12-27): the Rust eval is ready with 20 validated bugs, 2 from each of 10 repos. No v6 data or training yet, and **no model has been scored on the Rust eval yet**.

## Decisions so far
- **Harness:** OpenCode. Hugging Face's published LFM2.5-24B adapter run in Claude Code showed no measured gain, while several of their Pi and OpenCode adapters did.
- **Base model is open.** Stock Qwen3.5-4B matched or beat `v5.4` on the live general tasks (`docs/v5.4/README.md` section 9). Score both on the Rust eval; the better one becomes the base.
- **Order:** Rust eval → pick base → SFT → RL harness adapter only if enough tasks are solved some of the time. An adapter is tied to the weights it was trained on, so it comes last.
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

## Data fixes to carry into v6
- Read the failing test before editing.
- Change approach after repeated failed attempts.
- Never claim a check passed without running it.

## Sources worth reusing
- [TRL `async_grpo_harbor`](https://github.com/huggingface/trl/tree/main/examples/async_grpo_harbor): RL inside real harnesses; the launcher defaults to Qwen3.5-2B and needs 2 GPUs.
- [Harness adapters post](https://huggingface.co/blog/harness-adapters-at-scale) and the small-model cards under [harness-hub](https://huggingface.co/harness-hub) (LFM3-1.7B: lr 1e-5; Nanbeige4.3-3B: 1.5e-5, 8× H200, 22.4 h).
- Keep their evaluation trajectories out of training data: they contain benchmark material.
