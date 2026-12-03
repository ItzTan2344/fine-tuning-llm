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
| v1, v2 | Gemma 3 4B | `docs/v3_training_notes.md` |
| v3 | Qwen3.5-4B | Clean tool protocol, weak agent, thinking-mode loop. `docs/v3_benchmark_report.md` |
| v4 | Qwen3.5-4B | Replayed, verified repair trajectories. `docs/v4_training_design.md`, `docs/v4_run.md` |
| v5 | (planned) | `docs/v5_training_design.md` |

## Layout
```
data/        dataset builders (build_dataset.py = v1-v3, build_v4_*.py = v4) + schema.py
             data/processed*/ is generated and git-ignored
evals/       eval runners against LM Studio; tasks*.jsonl; results/ = committed JSON results
scripts/     training scripts (run on the GPU host)
tests/       unit tests for the v4 trainer's masking
notebooks/   Colab SFT notebook (Gemma era)
templates/   Gemma 3 chat template for LM Studio
docs/        design notes, run books, reports per version
out/         training outputs: adapters, GGUFs (git-ignored, multi-GB)
```

## Setup
New collaborator: tell your coding agent "Follow SETUP_prompt.md" and it sets everything up.

```powershell
uv sync      # runtime deps + dev group (transformers, jinja2) for the CPU checks
```
GPU training needs Unsloth and a CUDA PyTorch build on the GPU host. See `docs/v4_run.md`.

## Common commands
```powershell
# Build v4 data
python data/build_v4_pilot.py
python data/build_v4_expanded.py

# CPU checks for the trainer
python -m unittest discover -s tests -v
python scripts/train_qwen35_v4.py --preflight

# Evals (load the model in LM Studio first)
python evals/run_eval.py --model qwen3.5-4b-agentic-v4 --tag v4
python evals/agentic_loop.py --model qwen3.5-4b-agentic-v4 --repeats 2
```

## Contributors
- [@ItzTan2344](https://github.com/ItzTan2344)
- [@thachnood976-hash](https://github.com/thachnood976-hash)
