# Agent guide

Read `README.md` for goals, layout and commands. This file covers the rules that aren't obvious from the code.

## Current state
- Latest model: `qwen3.5-4b-agentic-v4`. Next step: v5, planned in `docs/v5_training_design.md`.
- Per-version design and results live in `docs/`. Read the latest one before changing data or training code.

## Environment
- Windows, PowerShell 5.1 (no `&&`). Python deps via `uv`. Training runs on a rented Linux GPU host, not locally.
- The local GPU has 6 GB VRAM. **Load one model at a time in LM Studio.** Unload before switching, or RAM spills into the pagefile and runs slow down.
- LM Studio silently ignores `chat_template_kwargs: {enable_thinking: false}`. See `docs/v3_benchmark_report.md` for the switch that works.

## Data rules
- **Never put benchmark or held-out material into training data:** the private benchmark's tasks, workspaces, transcripts and checks; the held-out thinking-loop prompt in `docs/v5_training_design.md`; the smoke fixtures in `tests/`.
- Training targets must be verified: data builders replay fixtures and check that the checker fails before the fix and passes after it. Keep that check when adding data.
- `data/processed*/` and `out/` are generated and git-ignored. Don't commit datasets, adapters or GGUFs.

## Evals
- Results go to `evals/results/<tag>_<timestamp>.json`. Don't edit old results; rerun with a new tag.
- Compare versions with the same quantization, context, sampling, seeds and harness, or say what differs.
- `evals/agentic_loop.py` runs model-issued commands in a temp sandbox with host privileges. Only run it on tasks you trust.

## Code conventions
- Scripts are standalone CLIs with `argparse` and repo-root-relative default paths. Run them from the repo root.
- `tests/` imports `scripts.train_qwen35_v4`, and `data/build_v4_expanded.py` imports `build_v4_pilot`. Update those imports if you move files.
- Pin the base model and tokenizer revision, as `scripts/train_qwen35_v4.py` does.
