# Setup prompt for a coding agent

> **Human:** open this repo in your coding agent (Claude Code, Codex, etc.) and say:
> "Follow SETUP_prompt.md".

---

**Agent: set up this repo on this machine. Work from the repo root. Do every step, report the result of each, and stop to ask the human only where a step says so.**

1. **Read** `AGENTS.md` and `README.md`. Follow their rules for the rest of this session.

2. **Install uv** if `uv --version` fails: see https://docs.astral.sh/uv/getting-started/installation/. Python must be 3.10 or newer.

3. **Install dependencies:**
   ```
   uv sync
   ```
   This also installs the `dev` group (`transformers`, `jinja2`) used by the CPU checks. It does not install PyTorch or Unsloth. Those are only for GPU training on a rented host (`docs/v4_run.md`). Don't install them locally unless the human asks.

4. **Run the CPU checks.** All of them must pass. The first run downloads the Qwen3.5-4B tokenizer from Hugging Face (a few MB, no model weights).
   ```
   uv run python -m unittest discover -s tests -v
   uv run python scripts/train_qwen35_v4.py --preflight
   ```
   A "PyTorch was not found" warning is expected.

5. **Rebuild the v4 datasets.** They are git-ignored. Node.js must be on PATH for the expanded build.
   ```
   uv run python data/build_v4_pilot.py
   uv run python data/build_v4_expanded.py
   ```
   Expected: `data/processed_v4_pilot/` and `data/processed_v4_expanded/` each contain `train.jsonl` and `val.jsonl`. Skip the v1–v3 builders (`data/build_dataset.py`); they download large Hugging Face datasets and are only needed to reproduce old runs.

6. **Check the model server.** Evals need an OpenAI-compatible server with the model loaded: LM Studio on this machine, or the project owner's LM Studio over the network. **Ask the human** for the server URL and model name if they haven't said. Then check:
   ```
   curl <url>/v1/models
   ```
   If it answers, run a quick eval (add `--base-url <url>/v1` if the server is not on `http://localhost:1234`):
   ```
   uv run python evals/run_eval.py --model <model-name> --tag setup-check
   ```
   If no server is available yet, skip this step and say so in the report.

7. **Report** to the human: what passed, what was skipped and why, and anything that failed with its error output. Don't commit the `setup-check` result file unless the human asks.
