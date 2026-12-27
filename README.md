# Local agentic coding model fine-tuning

Fine-tune a ~4B model into a token-efficient local coding agent. Current base is **Qwen3.5-4B**. v1/v2 used `gemma-3-4b-it`.

- **Serve:** LM Studio (OpenAI-compatible API, `http://localhost:1234/v1`), `Q4_K_M` GGUF, 32K context, `Q8_0` KV cache.
- **Target hardware:** RTX 4050 Laptop (6 GB VRAM) + 16 GB RAM.
- **Train:** rented 24 GB GPU (RTX 3090/4090) or Colab, Unsloth + TRL, BF16 LoRA.

## Goals
1. Reliable tool calls, surgical edits, multi-step test/fix loops.
2. Fits fully on a 6 GB GPU.
3. Few tokens: targeted reads, terse reasoning, small diffs.

## Model history
| Version | Base | Notes |
|---|---|---|
| v1, v2 | Gemma 3 4B | `docs/v3/training_notes.md` |
| v3 | Qwen3.5-4B | Clean tool protocol, weak agent, thinking-mode loop. `docs/v3/benchmark_report.md` |
| v4 | Qwen3.5-4B | Replayed, verified repair trajectories. `docs/v4/training_design.md`, `docs/v4/run.md` |
| v5 / v5.3 | Qwen3.5-4B | Recovery, non-repair, and multi-harness profiles. `docs/v5/training_design.md`, `docs/v5.3/README.md` |
| v5.4 | Qwen3.5-4B | Tool precision and recovery fixes; also scored in real OpenCode against stock. `docs/v5.4/README.md` |
| v6 (planning) | TBD | Rust app specialist; eval first. `docs/v6/README.md` |

## Layout
```
data/
  schema.py                 Core tool schema & compact system prompt
  harness_profiles/         Captured harness prompts/tools (opencode, pi)
  v4/                       v4 verified repair dataset builders (build_pilot, build_expanded)
  v5/                       v5 pipeline (families, profiles, build_recovery, build_non_repair,
                            build_first_response, build_short_answers, mix)
  processed*/               Generated datasets (git-ignored)

training/
  train_qwen35.py           Main Qwen3.5-4B LoRA trainer (runs on GPU host; --preflight on CPU)
  colab_new.py              Create a Colab runtime through Google's public API (avoids `colab new`)
  colab_attach.py           Attach a web-allocated Colab runtime to the `colab` CLI
  patch_colab_cli.py        Fix `colab exec` hanging on slow connections (rerun after CLI upgrades)
  regularizers.py           L0/L2 LoRA regularizers
  capture_harness.py        Proxy to capture live harness requests into data/harness_profiles/

evals/
  schema.py                 Unified pass/fail report schema (v1) + legacy normalizer
  run_suite.py              Single-command benchmark suite runner (writes combined summary)
  compare.py                Iteration comparison CLI (works on v1 & legacy results)
  agentic_loop.py           End-to-end sandboxed agentic benchmark (14 tasks)
  opencode_live.py          Same tasks, or the Rust suite, through the real OpenCode CLI
  rust_tasks.py             Selects, validates and grades the held-out Rust bug-fix tasks
  run_eval.py               Single-turn static tool/answer eval
  stress_probe.py           10-probe stress test (automated pass/fail)
  basic_diagnostic.py       12-prompt sanity check (default & no-thinking)
  probe_thinking_termination.py  Held-out thinking-loop termination probe
  probe_adapter.py          GPU-host raw adapter next-tool-call probe
  tasks/                    Static eval task definitions (standard.jsonl, hard.jsonl) and rust_swesmith.json
  results/                  Committed JSON eval results (append-only)

tests/                      Unit tests (CPU checks + GPU regularizer tests)
docs/                       Design notes, runbooks & reports grouped by version (v3/, v4/, v5/, v5.3/, v5.4/, v6/)
templates/                  Chat templates for LM Studio (Gemma 3, Qwen3.5)
archive/                    Legacy v1-v3 Gemma/ckey scripts, Colab notebook, one-off UI captures
out/                        Training outputs: adapters, GGUFs (git-ignored)
```

## Setup
New collaborator: tell your coding agent "Follow SETUP_prompt.md" and it sets everything up.

```powershell
uv sync      # runtime deps + dev group (transformers, jinja2, pytest) for CPU checks
```
GPU training needs Unsloth and a CUDA PyTorch build on the GPU host. See `docs/v4/run.md`.

## Common commands
```powershell
# Build data
python data/v4/build_pilot.py
python data/v4/build_expanded.py
python data/v5/mix.py --help

# CPU checks
python -m pytest -q --ignore=tests/test_regularizers.py
python training/train_qwen35.py --preflight

# Unified eval suite (load the model in LM Studio first)
python evals/run_suite.py --model qwen3.5-4b-agentic-v4 --tag v4
python evals/run_suite.py --dry-run

# Individual evals
python evals/run_eval.py --model qwen3.5-4b-agentic-v4 --tag v4
python evals/agentic_loop.py --model qwen3.5-4b-agentic-v4 --repeats 2
python evals/opencode_live.py --model qwen3.5-4b-agentic-v5.4 --repeats 2

# Compare two iterations (supports both new unified reports and legacy results)
python evals/compare.py evals/results/<before>.json evals/results/<after>.json
```

### Colab GPUs

See `docs/colab/README.md` for the workflow, including what to do when `colab new` returns 503.

## Contributors
- [@ItzTan2344](https://github.com/ItzTan2344)
- [@thachnood976-hash](https://github.com/thachnood976-hash)
