# v5 data pipeline design

Status: draft for approval (2026-12-04). Extends `docs/v5_training_design.md` sections 2 and "What v5 should change". That doc still owns the goals, ratios and release gates.

## Why

v5 is the last general-purpose release and the fixed baseline for the Rust/TypeScript work in v6 and v7. The v4 agentic runs showed two weaknesses that data should fix:

- **Path guessing.** 23 of 139 tool calls read files that did not exist, such as `src/stats.py`. v4 kept guessing after `grep` and `find` had shown the real paths. Every v4 training path sat at the repo root, so the data never taught it to look up a layout.
- **Stopping early on changes that span several files.** After a partial edit, v4 sometimes stopped without making the remaining edit or rerunning the tests.

The v5 design asks for 1,200–2,000 verified target turns. 243 exist today: 240 from v4 and 3 first-response turns.

## Goals

1. A **template fixture builder** that produces about 900 verified turns of recovery, layout lookup and finishing changes that span several files, across several languages and repo layouts.
2. **Held-out agentic eval tasks** in `src/`, `tests/` and nested layouts, so the eval can tell looking things up from lucky guessing.
3. A **mixer** that combines every shard into `train.jsonl` and `val.jsonl`. It checks for leakage and writes a manifest with counts by cohort, mode, language, layout and supervised tokens.
4. **Phase 2 (optional, gated on the pilot):** about 300–500 turns from a teacher model running the agentic harness on the rented GPU.

## Non-goals

- **First-response thinking data, how reasoning is written, and fixes for thinking loops.** A contributor owns these. The mixer accepts their shard as an input path.
- Outside datasets such as SWE-smith and Magicoder. Revisit them for v6.
- Changes to the training runner. Its GGUF export and package recording are already done.

## Anti-goals (failure even if it "works")

- Any eval task, fixture or private prompt leaking into training.
- Training the model on a wrong guess. A failed call may appear in the history, never as a target.
- A target that repeats a call that just failed with the same arguments.
- Any target that was not replayed and checked.
- Templates so uniform that the model learns the template instead of the skill.

## Constraints

- Turns must fit 4,096 tokens, history included. The runner rejects longer turns.
- Rows use the existing schema: `task_id`, `mode` (`kept`/`dropped`/`direct`), `history`, `target`, `tools`, plus `source` for provenance.
- Builders run on this Windows laptop with Git Bash. Available toolchains are Python, Node 24 (which runs `.ts` natively by stripping types), cargo and SQLite via Python. Go is not installed.
- Builders are standalone `argparse` CLIs with repo-relative defaults, as AGENTS.md requires.

## Approaches considered

| Approach | Trade-off | Decision |
| --- | --- | --- |
| Template fixtures (layout × bug type × language × failure step) | Cheap, fully verified, aimed at v4's failures. Risk of samey examples. | **Picked for the bulk.** |
| Teacher model through the harness | Natural, varied traces. Costs rented GPU hours. | **Picked as phase 2**, only if the pilot shows a need. |
| Outside datasets (SWE-smith, Magicoder) | Real variety, but heavy to verify, with overlap and provenance risk, and reasoning that needs rewriting. | Skipped for v5. |

## Design

### 1. Template fixture builder: `data/build_v5_recovery.py`

**Tool outputs come from the real harness.** The builder runs each scripted call through `evals/agentic_loop.run_tool` in a temporary repo. Error messages, `exit code` lines and `No matches.` are therefore byte-for-byte what the model sees at eval time and in use. Only the code is reused; nothing from the eval's `TASKS` enters training.

**A family** is one small project with a request, files and an ordered list of fixes. Its fields are placeholders, filled per variant:

- **Layout:** root, `src/` + `tests/`, nested package (`app/core/…`), or a mix. Module paths and imports follow the layout.
- **Language:** Python (pytest or a plain checker), JavaScript (`.mjs`/`.cjs`), TypeScript (run with `node`), shell, SQLite via Python, and a small Rust share (`cargo test`).
- **Names and wording:** each family has 3–5 phrasings of the request and its own identifiers, so variants don't share surface text.

**Failure steps.** Each variant injects zero or one early failure. The failed call stays in the history, and only the following recovery turn is a target:

| Kind | Failed call (history only) | Supervised recovery |
| --- | --- | --- |
| `missing_path` | `read_file` on a plausible guessed path | Look up the layout (`grep_search` or `run_command` with `ls`/`find`), then read the real path |
| `empty_search` | `grep_search` for a file name rather than its contents | Search for content, or find the file by name |
| `missing_command` | `pytest`, which exits 127 | `python -m pytest` |
| `edit_mismatch` | `edit_file` with a target that doesn't match | Reread the lines, then make an exact edit |
| `partial_fix` | (not a failed call) the check still fails after the first file's edit | Read the next file named by the failure, edit it, rerun |

**Scripted trajectory.** Each trajectory runs: reproduce the failure, look up the layout, read, edit, check again (with `partial_fix` repeating the read–edit–check loop), then a final answer. The final answer names the changed files and the result of the last check. No edits follow the last passing check. Steps are shuffled in the same safe orders v4 used.

**Verification, the same rule as v4.** The checker fails before the fix, fails differently after each intermediate fix, and passes after the last one. Every tool output that ends up in a row came from a real run. If replay fails, the build stops.

**Reasoning.** One sentence per thinking-mode target, as in v4. Recovery turns say which earlier result they rely on, for example "grep shows `stats.py` under `src/`." Each family has several phrasings. Direct-mode rows have no reasoning, and modes cycle as in v4.

**Size.** About 25 training families plus about 5 validation families. With 2–3 layouts, 1–3 languages and 1–2 failure kinds each, and about 6 supervised turns per variant, that gives roughly 900 training turns. Validation families are disjoint from training families, so near-copies can't flatter the validation score.

### 2. Tool schemas: train for OpenCode and Pi

v5 will be deployed behind **OpenCode or Pi** and tested in LM Studio through the eval harness. v4 was trained with 3 tools and no system prompt, which matches none of these. Each harness sends different tools:

| Harness | Tools by default | Edit format | Search |
| --- | --- | --- | --- |
| OpenCode (`anomalyco/opencode`, `dev`) | `read`, `edit`, `write`, `shell`, `grep`, `glob`, `webfetch`, `subagent`, maybe `todowrite` | `edit(path, oldString, newString, replaceAll?)`. `patch` is hidden for non-GPT-5 models. | `grep`, `glob` |
| Pi (`earendil-works/pi`) | `read`, `bash`, `edit`, `write` | `edit(path, edits: [{oldText, newText}])` | none: search through `bash` (`grep`, `find`, `ls`) |
| Eval (`data/schema.py`) | `grep_search`, `read_file`, `edit_file`, `run_command` | `edit_file(path, target, replacement)` | `grep_search` |

Sources are those repos' tool definitions as read on 2026-12-04. The OpenCode flag defaults and both harnesses' fully rendered prompts are unverified. Both system prompts are about 2K characters, roughly 500 tokens.

**Design:** the builder records each trajectory as abstract actions (`read`, `search`, `find`, `edit`, `run`, `answer`) and executes them for real. It then renders each variant under **one harness profile**. The profile sets the tool names, argument shapes, schema, system prompt, and how lookups are expressed. For example, Pi finds files with `bash` running `find`, while OpenCode uses `glob`. Tool outputs come from the real execution. Each profile formats them the way its harness does where that's known, and otherwise uses the eval's format.

**Mix of new rows (my call):** about 40% OpenCode, 40% Pi, 20% eval profile. **Update 2026-12-04:** Pi is deferred. The user wants to try OpenCode first and wait for online benchmarks before choosing Pi, so the builder's default is 50% OpenCode, 50% eval. v4 replay rows keep their 3-tool schema. This spread also teaches the model to read the tools it's given instead of assuming one set.

**Pin the real schemas before the build.** Run OpenCode and Pi once against LM Studio with request logging on, capture the exact system prompt and tool JSON each sends, and save them under `data/harness_profiles/` with the harness version. The profiles use those captures, not the descriptions above. Re-capture when you upgrade a harness.

**Eval:** add `--profile {eval,opencode,pi}` to `agentic_loop.py`, so the held-out suite also runs under the deployment schemas. The default stays `eval`, so existing results remain comparable.

**Length:** OpenCode's tools plus system prompt take about 1.5–2K tokens before any history. Long trajectories may not fit 4,096. The builder drops a variant that doesn't fit rather than truncating it, and reports how many it dropped. If too many are dropped, raise `--max-length` to 6,144 after checking VRAM in the smoke run.

### 3. Held-out eval tasks: `evals/agentic_loop.py`

Add about 6 tasks to `TASKS`: a bug in `src/`, a test under `tests/`, a nested package, a JS/TS project with `src/` and `test/`, and two tasks that span several files with a deep layout. Each comes from a family not used in training.

Extend the per-run results with:
- reads of missing files;
- repeated calls that failed with the same arguments;
- empty final answers;
- whether a check ran after the last edit (already recorded).

The new tasks don't change the existing 8, so the v4 13/16 comparison still holds. Compare v4 and v5 on the full suite under one harness version (with the line-ending fix).

### 4. Mixer: `data/mix_v5.py`

**Inputs:** v4 expanded `train`/`val`, the recovery shard, the first-response pilot, and optional `--thinking-shard` (the contributor's) and `--teacher-shard` paths.

**Outputs:** `data/processed_v5/train.jsonl`, `data/processed_v5/val.jsonl` and `manifest.json`.

**Checks, failing the build on any hit:**
- `task_id` and family are disjoint between train and validation.
- No training text contains an eval `TASKS` file body or prompt, or a fixture from `tests/`.
- No user message hashes to the private held-out prompt's SHA-256 from `docs/v5_training_design.md`.
- No row has a target that repeats the previous failed call.
- Every row passes the runner's `encode_turn` within 4,096 tokens. The mixer imports it.

**Manifest:** turn counts and supervised-token counts by cohort, mode, language, layout and failure kind. It reports the shares against the design doc's ratios but does not force them.

### 5. Teacher slice (phase 2, only if the pilot needs it)

Run a larger open model (about 27–32B at Q4, which fits 24 GB) behind an OpenAI-compatible server on the rented GPU. Drive it with `agentic_loop.py` on a new task pool built from training families. Run with thinking off, keep only runs whose final check passes, and convert them to **direct-mode rows**. Its mistakes stay in the history unsupervised. Running it on the disposable Linux host also keeps model-issued commands off the laptop. Pick the model and server when phase 2 starts.

### 6. Pilot and decision

1. Build the recovery shard, add the eval tasks, and mix with the v4 replay and the first-response pilot.
2. Rerun v4 on the extended suite with the line-ending fix to get the baseline.
3. Train the v5 pilot on the rented GPU (smoke run, then full run with `--gguf-name`). Evaluate the downloaded GGUF on the same suite.
4. Apply the release gates in `v5_training_design.md`, "What v5 should change", item 3. If path guessing is fixed and the pass rate holds, phase 2 is optional. Otherwise use the failures to choose teacher tasks.

## Left to the builder

The exact family list and wording, which layout × language × failure combinations each family gets, the phrasing banks, the `edit_mismatch` target perturbations, and the format of the new eval tasks' checks.

## Decided with the user

- Testing happens in LM Studio through the eval harness. Deployment will be OpenCode or Pi, so training targets both (section 2).
- Templates for the bulk, a teacher slice as phase 2, no outside datasets for v5.
- A contributor owns thinking-mode data and loop fixes: see [the thinking shard](v5_thinking_and_regularization.md).

## Needs the user

- Install OpenCode and Pi once and point them at LM Studio, so their real requests can be captured (section 2). I can run the capture after they're installed.
