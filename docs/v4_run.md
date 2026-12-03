# Qwen3.5 v4 pilot run

Use the CUDA 12.9 Ubuntu 24.04 image with one 24 GB GPU. Confirm `nvidia-smi`, available disk space, and Python access after SSH. Use a dedicated Python virtual environment and verify the installed PyTorch CUDA build and BF16 support. Record the resolved packages with `python -m pip freeze` in the run directory. The model and tokenizer revision are pinned in the runner. [Unsloth install guide](https://unsloth.ai/docs/get-started/install/pip-install)

## CPU checks

From the repo root, in an environment with Transformers v5 and Jinja2:

```sh
python -m unittest discover -s tests -v
python scripts/train_qwen35_v4.py --preflight
```

The fixtures cover a native tool call after two tool responses in each mode, plus a final response. Preflight checks that the history is masked, the closing thinking token receives loss only in thinking mode, and tool calls follow that token. It fails on overlength turns. The fixtures exercise the protocol and memory footprint. They are kept out of the training corpus.

## GPU smoke run

After installing Unsloth and a driver-compatible CUDA PyTorch build, run:

```sh
python scripts/train_qwen35_v4.py --out-dir out/qwen35-v4-smoke
```

This loads stock Qwen3.5-4B in BF16 and runs eight optimizer steps at approximately 4K input tokens per example. It records individual step times, peak allocated VRAM, loss, data counts, and the template hash. It saves a smoke adapter and its tokenizer. Use step times after warmup and actual pilot token counts for the paid run estimate. With four examples per smoke step and microbatch size one, divide 16,123 input tokens by the median steady-state step time to get an approximate input tokens/s figure. Check usable memory headroom before increasing context.

## Curated pilot

The runner accepts `--data path/to/turns.jsonl`. Each line contains `mode` (`kept`, `dropped`, or `direct`), `history` (messages up to the target), `target` (one assistant message), and `tools` (native function schemas). Assistant calls use OpenAI-style `tool_calls` with arguments stored as objects. Thinking targets use a separate `reasoning_content` field. Preserve the history's tool messages. The runner removes old reasoning for `dropped` and `direct` automatically. Preflight the curated JSONL with the same arguments as training plus `--preflight`.

Build the small Python repair corpus locally and transfer its train and validation files to the GPU host. The builder records the actual checker output from temporary workspaces. It fails if the initial code passes or the final code fails.

```sh
python data/build_v4_pilot.py
python scripts/train_qwen35_v4.py --data data/processed_v4_pilot/train.jsonl --validation data/processed_v4_pilot/val.jsonl --out-dir out/qwen35-v4-pilot
python evals/probe_qwen35_v4.py --validation data/processed_v4_pilot/val.jsonl --adapter out/qwen35-v4-pilot/adapter --out out/qwen35-v4-pilot/probe.json
```

The trainer evaluates held-out loss before and after training per mode. The probe compares raw stock and adapted continuations after an edit and records whether the model closed thinking and emitted the expected verification command. The probe checks the generated text without executing commands. Keep the private rubric benchmark and padded smoke fixtures out of training. This pilot uses 28 small Python tasks and four held-out tasks, so broader task coverage and the [release gates](v4_training_design.md#4-proposed-release-gates) still apply before GGUF export as a release candidate.

## Expanded pilot

`python data/build_v4_expanded.py` adds 72 training turns from eight multi-file fixes and 18 validation turns from two new tasks. Both Python and Node are used to replay the fixtures. The checker must fail originally, fail differently after the first edit, and succeed after the final edit. The original Python pilot data remains in its existing splits.

Train from stock again with the same runner and the generated `data/processed_v4_expanded` JSONL files. Add `--compare-adapter out/qwen35-v4-pilot/adapter` to the probe command to compare both adapters on the expanded held-out split. The expanded probe checks verification after an edit and whether the agent inspects the next file after a new failure. These replay-based probes and held-out loss guide checkpoint selection. Release still requires the private benchmark and live parser checks.
