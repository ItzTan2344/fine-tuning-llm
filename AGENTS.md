# Agent guide

Read `README.md` for goals, layout and commands. This file covers the rules that aren't obvious from the code.

## Current state
- Latest model: `qwen3.5-4b-agentic-v5.4` (`docs/v5.4/README.md`). Active work: v6, a Rust specialist (`docs/v6/README.md`). Its base model is undecided: stock Qwen3.5-4B did at least as well as v5.4 in real OpenCode.
- Per-version design and results live in `docs/v3/`, `docs/v4/`, `docs/v5/`, `docs/v5.3/`, `docs/v5.4/`, `docs/v6/`. Read the latest one before changing data or training code.
- Legacy v1-v3 Gemma/ckey scripts and one-off UI scrapers live in `archive/` — ignore them unless explicitly asked.

## Environment
- Windows, PowerShell 5.1 (no `&&`). Python deps via `uv` (`.venv\Scripts\python.exe`). Training runs on a rented Linux GPU host, not locally.
- The local GPU has 6 GB VRAM. **Load one model at a time in LM Studio.** Unload before switching, or RAM spills into the pagefile and runs slow down.
- LM Studio silently ignores `chat_template_kwargs: {enable_thinking: false}`. See `docs/v3/benchmark_report.md` for the switch that works (`reasoning_effort: "none"`).

## Colab
- Read `docs/colab/README.md` before using the `colab` CLI. Run `colab sessions` first and reuse any runtime listed.
- To create a runtime, use `training/colab_new.py` if `COLAB_QUOTA_PROJECT` is set (exact commands in the doc). `colab new` uses an older endpoint that often returns HTTP 503: that's Google's backend, so don't keep retrying or debug auth.
- If neither works, ask the user to connect the GPU in the Colab web UI, then attach it with `training/colab_attach.py`.
- If `colab exec` says `Connection was lost.` or hangs, the GPU is usually fine: run `training/patch_colab_cli.py` (exact command in the doc). Also rerun it after any CLI upgrade.
- `colab stop` shuts down the real GPU and loses its files, even for attached runtimes. Ask before stopping one the user started.

## Data rules
- **Never put benchmark or held-out material into training data:** the private benchmark's tasks, workspaces, transcripts and checks; the held-out thinking-loop prompt in `docs/v5/training_design.md`; the smoke fixtures in `tests/`; the Rust eval repos listed in `REPOS` in `evals/rust_tasks.py`.
- Training targets must be verified: data builders replay fixtures and check that the checker fails before the fix and passes after it. Keep that check when adding data.
- `data/processed*/` and `out/` are generated and git-ignored. Don't commit datasets, adapters or GGUFs.

## Evals
- All active evals emit the unified pass/fail report schema (`evals/schema.py`, `schema_version: 1`) with `summary.passed`, `summary.completed`, `summary.total`, and `config`.
- Results go to `evals/results/<tag>_<timestamp>.json`. Don't edit old results; rerun with a new tag.
- Use `evals/run_suite.py` to run the full iteration benchmark and `evals/compare.py` to compare any two iterations (supports both new and legacy result files).
- Compare versions with the same quantization, context, sampling, seeds and harness, or say what differs.
- `evals/agentic_loop.py` and `evals/opencode_live.py` run model-issued commands in a temp directory with host privileges. Only run it on tasks you trust.

## Code conventions
- Scripts are standalone CLIs with `argparse` and repo-root-relative default paths. Run them from the repo root.
- Active packages: `data/` (`data/v4/`, `data/v5/`), `training/`, `evals/`, `tests/`. Update imports if you move files.
- Pin the base model and tokenizer revision, as `training/train_qwen35.py` does.
