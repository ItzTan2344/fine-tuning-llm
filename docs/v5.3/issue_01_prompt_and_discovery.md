# Issue #1: Prompt Spoon-Feeding & Missing Repo/Test-Runner Discovery

## Findings

### 1. 100% of agentic training prompts hand the model the exact check command
- In `data/build_v5_recovery.py` (line 255), every generated user message hardcodes:
  ```python
  f"{request} Verify by running `{check}`."
  ```
  Verified on `data/processed_v5_recovery/train.jsonl`: **1,093 / 1,093 (100%)** rows include `"Verify by running"`.
- In `data/processed_v4_expanded/train.jsonl`, **36 / 36 (100%)** unique user prompts also explicitly specify the command (e.g. `Verify by running \`python -B check.py\``).
- Result: across the entire v4 and v5 agentic corpus, **zero** trajectories teach the model what to do when the user does not specify how to run the tests or what language/layout the repository uses.

### 2. Over half of the agentic eval suite omits the check command
In `evals/agentic_loop.py`, **8 of 14 tasks** do not give a command in the prompt:
- `feature_from_test`, `rename`, `multi_file_field`, `root_cause_data`
- `layout_tests_feature`, `layout_nested_pkg`, `layout_multi_deep`, `layout_js_lib`

### 3. Observed failure modes in Dec 14 eval traces
When the command is omitted, `v5-base` and `v5-rebal-l2` fall back on memorized Python reflexes instead of listing the workspace:
- **Wrong test runner on JS repos (`layout_js_lib`):**
  - `v5-base` (`seed=42`, `evals/results/agentic_qwen3.5-4b-agentic-v5-base_20261214-125828.json`): ran `pytest -x` on a Node.js repo, got `exit code 5` (no tests collected), and immediately stopped on step 1 with `"Fixed."`.
  - `v5-base` (`seed=43`): ran `pytest -x -v`, then looped on `find . -name pyproject.toml -not -path './.git/*'`.
  - `v5-rebal-l2` (`seed=42`, `evals/results/agentic_qwen3.5-4b-agentic-v5-rebal-l2_20261214-172355.json`): ran `pytest`, then `find . -name pyproject.toml`, then `read_file(pyproject.toml)` (missing), then `read_file(test/test_chunk.py)` (wrong language/name).
- **Blind config guessing (`pyproject.toml`):**
  - `pyproject.toml` `find` calls jumped from **0** (`v4_eval`) to **14** (`v5-base`) and **15** (`v5-rebal-l2`), including on `layout_multi_deep` (which has `pytest.ini`, not `pyproject.toml`) and `layout_js_lib` (Node.js).
- **Never listing the repo tree:**
  - `v5_profiles.py` only defines `find` as `find . -name <exact_filename> -not -path './.git/*'` (line 48). No training trajectory ever lists the repository tree (`find . -maxdepth 3` / `ls` / `glob("**/*")`) to discover the language, test files, and layout before picking a runner.

---

## Suggested Measures for v5.3

### 1. Omit `"Verify by running ..."` on ~50% of recovery trajectories
In `data/build_v5_recovery.py`:
- Add a deterministic `prompt_style` split per variant:
  - **50% `explicit_check`:** keep `f"{request} Verify by running \`{check}\`."` (covers cases where the user names the command).
  - **50% `discover_check`:** use bare `request` (no command given).
- Ensure `family.requests` in `data/v5_families.py` already read naturally without the suffix (verified: the existing requests already say things like *"The ledger tests fail..."*, *"Fix the failing tests."*, *"Fix it."*).

### 2. Add a first-step repo discovery action (`list_repo`) for `discover_check` variants
In `data/v5_profiles.py` and `data/build_v5_recovery.py`:
- Add a `list` / `discover` abstract `Action` that renders per profile:
  - `eval` / `pi`: `find . -maxdepth 3 -not -path '*/.*' -not -path './node_modules*'` (or `ls -R` / bounded `find`)
  - `opencode`: `glob` with `pattern: "**/*"`
- On `discover_check` variants, start the trajectory with:
  1. `list` repo files (supervised) — reasoning: *"The prompt does not name the test command or file layout; list the repository files first."*
  2. `run(check)` (supervised) — reasoning cites the discovered files (e.g., *"The repo has `test/chunk.test.js` and `lib/chunk.js`, so run `node test/chunk.test.js`."* or *"Found `tests/` and `pytest.ini`, so run `python -m pytest -q`."*).
- Skip the redundant `find`/`search` step when the `list` output already showed the target file path (links directly to Issue #2).

### 3. Add a `wrong_runner` / `exit_code_5` recovery variant (small share)
- Optionally add a failure injection where `pytest` returns `exit code 5` (no tests collected) in a JS/TS/shell repo, and the supervised recovery turn inspects the repo tree (`list`) and switches to `node <test>` / `bash <test>` rather than claiming `"Fixed."` or searching for `pyproject.toml`.

### 4. Verification gates for Issue #1 before training v5.3
- Audit `data/processed_v5_recovery/train.jsonl` manifest:
  - 40–60% of rows must **not** contain `"Verify by running"` in the user message.
  - Every language in `v5_families.py` (`python`, `javascript`, `typescript`, `shell`, `sql`, `rust`) must have `discover_check` trajectories in train (and in val for held-out languages).
- Post-training eval check on `evals/agentic_loop.py`:
  - `pytest` calls on JS/TS tasks (`js_bug`, `layout_js_lib`, `layout_ts_src`) drop to **0**.
  - `layout_js_lib` passes (at least 1/2, target 2/2) and never answers `"Fixed."` after exit code 5.
  - Zero hallucinated `find . -name pyproject.toml` calls on repos without `pyproject.toml`.
