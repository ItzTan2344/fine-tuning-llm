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

## GGUF export and versions

Run training inside `tmux` so a dropped SSH session does not kill it. Add `--gguf-name qwen3.5-4b-agentic-v5` to export `Q4_K_M` with Unsloth's `save_pretrained_gguf` after training (`--gguf-quant` changes the quant). The runner renames the file to `<name>.Q4_K_M.gguf`, writes a `.sha256` beside it and records the file, hash and key package versions in `manifest.json`. It writes every installed package to `packages.txt`. The v4 GGUF was also made with Unsloth `Q4_K_M`, but its package versions were not recorded.

Pin the Unsloth version: install `unsloth==` and `unsloth_zoo==` with the versions from the previous run's `packages.txt`, so the converter and templates match across versions. Download the GGUF, its `.sha256` and the `adapter/` folder.

## v5 data and run

The v5 data comes from three builders and one mixer. The design is in `docs/v5_data_pipeline.md`. The runner is the same; only the data and `--max-length` change.

```
uv run python data/build_v5_first_response.py
uv run python data/build_v5_recovery.py
uv run python data/mix_v5.py
uv run python scripts/train_qwen35_v4.py --data data/processed_v5/train.jsonl --validation data/processed_v5/val.jsonl --max-length 8192 --preflight
```

- The recovery builder replays every trajectory and needs Python with pytest, Node and cargo. The default weights are `opencode=0.5,eval=0.5`. Pi is deferred until it is chosen as a deployment harness; to add it, capture `data/harness_profiles/pi.json` with `scripts/capture_harness_request.py` and pass `--profile-weights opencode=0.4,pi=0.4,eval=0.2`.
- The mixer refuses to write if a row contains eval task text, smoke fixtures or the private prompt, if a family is in both splits, or if a target repeats the call that just failed. It writes `manifest.json` with counts by cohort, mode, profile, language, layout and failure.
- Train with `--max-length 8192`: OpenCode's system prompt and tool list alone are about 6.6K tokens. On 2026-12-04 the mix had 1,336 train and 228 validation turns, longest input 8,155 tokens, 4.81M input tokens and 65.4K supervised tokens. Check VRAM and step time in the GPU smoke run before the main run.
- The GPU host needs only `data/processed_v5/train.jsonl` and `val.jsonl`. Copy them over with `scp` rather than rebuilding there.
