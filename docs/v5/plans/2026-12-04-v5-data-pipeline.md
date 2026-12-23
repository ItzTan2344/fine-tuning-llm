# v5 data pipeline implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build about 900 replay-verified recovery and layout turns, rendered for the OpenCode, Pi and eval tool schemas. Add held-out layout tasks and new metrics to the agentic eval, and mix every shard into leak-checked v5 `train`/`val` files.

**Architecture:** Trajectories are written once as abstract actions. A profile module renders each action as one harness's tool call and maps it back to the eval's `run_tool`, so the builder and the eval execute calls through the same code. Families are small template projects, placed into layouts by an explicit placeholder mechanism. The builder replays every trajectory and verifies it. The mixer only combines, checks and reports.

**Tech stack:** Python 3 stdlib, `unittest`, Git Bash (through `evals/agentic_loop.run_tool`), Node 24 (runs `.ts` natively), cargo, and Transformers for the tokenizer only (the uv `dev` group).

**Spec:** `docs/v5_data_pipeline.md`, which extends `docs/v5_training_design.md`.

## Global constraints

- Turns are at most **4,096 tokens** under `scripts.train_qwen35_v4.encode_turn`. Drop and count over-length turns; never truncate them.
- Row schema: `task_id`, `mode` (`kept`/`dropped`/`direct`), `history`, `target`, `tools`, `source`, `family`.
- Never put eval `TASKS`, `tests/` fixtures, private benchmark material or the held-out prompt (SHA-256 `601945413efaa5dfb171bd3e90c5d3fdd23dac2d2f8ad41136289a37278d20d1`) into training data.
- A failed call may appear only in a row's history, never as its target. No target repeats the immediately preceding failed call.
- Builders are standalone `argparse` CLIs with repo-root-relative defaults, run from the repo root.
- Default profile mix: `opencode=0.4,pi=0.4,eval=0.2`.
- Thinking-mode data and reasoning style belong to another contributor. Reasoning here is one templated sentence, as in v4.
- **Run the agentic eval with system `python`, not `uv run`.** The project `.venv` has no pytest, which invalidated the first v4 rerun.
- Don't commit unless the user asks. Leave changes in the working tree. `data/processed*/` stays git-ignored.
- Tests use `unittest`. Run them with `uv run python -m unittest <module> -v` from the repo root.

## Review focus

1. **Host paths leaking into tool outputs.** `run_tool` errors embed the absolute temp path, such as `C:\Users\<user>~1\AppData\...`. That is private and makes builds non-reproducible. Scrub every output to repo-relative form, and fail the build if `AppData`, `Users` or the temp root survive. Tested in Task 4.
2. **Quotes and spaces in shell-rendered calls** (Pi `bash grep`, `find`). Quote with `shlex.quote`. Tested in Task 2.
3. **Non-deterministic outputs**, such as pytest durations like `in 0.03s`. Normalize them so two builds give byte-identical files. Tested in Task 4.
4. **A missing profile capture** (Pi not installed yet) must fail with a message naming the capture command, unless that profile's weight is 0. Tested in Task 4.
5. **Malformed model arguments under `--profile`**, such as Pi `edit` without `edits`. These must come back to the model as `Error: ...` tool output, not crash the eval. Tested in Task 5.

**Execution order: 1, 2, 5, 3, 4, 6, 7.** Task 5's held-out tasks must exist before Task 3's families are written, so the family author can steer clear of them. Phase 2 (the teacher slice) is not in this plan; it gets its own plan if the pilot calls for it.

---

### Task 1: Capture real harness requests (OpenCode now, Pi later)

**Files:**
- Create: `scripts/capture_harness_request.py`
- Create: `data/harness_profiles/opencode.json` (produced by running the script)
- Test: `tests/test_capture_harness.py`

**Interfaces:**
- Produces: profile JSON `{"harness": str, "version": str, "captured": "YYYY-MM-DD", "system": str | null, "tools": [OpenAI tool dicts]}`.
- Produces: `extract_profile(request: dict, harness: str, version: str, captured: str) -> dict`. `system` is `messages[0].content` when that message's role is `system`, otherwise null. `tools` is `request["tools"]`, verbatim.

- [ ] **Step 1: Write the failing test.** In `test_extract_profile_takes_system_and_tools`, a request with a system message plus 2 tools returns those exact values. In `test_extract_profile_without_system`, the system is `None`. In `test_extract_profile_requires_tools`, a request with no `tools` raises `ValueError`.
- [ ] **Step 2:** Run `uv run python -m unittest tests.test_capture_harness -v`. Expected: an ImportError.
- [ ] **Step 3: Implement.** `main()` runs a stdlib `http.server` proxy on `127.0.0.1:1235` that forwards every request to `http://127.0.0.1:1234` and relays status, headers and the full body. It buffers SSE streams; the client gets them in one piece, which is acceptable. It saves each `POST /v1/chat/completions` JSON body to `--out-dir` (default `out/harness_capture/`) as `NNN.json`. With `--extract FILE --harness NAME --version V`, it instead writes `data/harness_profiles/NAME.json` using `extract_profile`.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5: Capture OpenCode 2.4.2.** Wait until no eval is using LM Studio. Make an empty folder in the scratchpad with an `opencode.json` defining an OpenAI-compatible LM Studio provider whose `baseURL` is `http://127.0.0.1:1235/v1`, with model `qwen3.5-4b-agentic-v4`. Check the provider keys against `https://opencode.ai/config.json` for v2.4.2. Never touch `~/.config/opencode`. Run `opencode run "Reply with the word ready. Do not use tools."` in that folder with the proxy running. Then run `--extract` on the first capture with `--harness opencode --version 2.4.2`.
- [ ] **Step 6: Verify.** `data/harness_profiles/opencode.json` exists, its tool names include `read` and `edit`, and `system` is non-null. Record in the profile any tool names that differ from the spec's table. If tools differ, Task 2's opencode mapping follows the capture.
- [ ] **Step 7 (deferred until the user installs Pi):** Repeat with Pi into `data/harness_profiles/pi.json`. Until then the builder runs with `pi=0`.

### Task 2: Profiles: render actions, map calls back to `run_tool`

**Files:**
- Create: `data/v5_profiles.py`
- Test: `tests/test_v5_profiles.py`

**Interfaces:**
- Produces: `@dataclass Action(kind: str, args: dict, reason: str = "", supervise: bool = True)`. `kind` is one of `read{path}`, `search{pattern, path?}`, `find{name}`, `edit{path, old, new}`, `run{command}` or `answer{text}`.
- Produces: `@dataclass Profile(name: str, version: str, system: str | None, tools: list[dict])`.
- Produces: `load_profile(name: str, directory: Path = Path("data/harness_profiles")) -> Profile`. `eval` is built from `data.schema` (`COMPACT_SYSTEM_PROMPT`, `CORE_TOOLS`, version `"repo"`). Others are read from `<directory>/<name>.json`. A missing file raises `FileNotFoundError` whose message contains `scripts/capture_harness_request.py`.
- Produces: `render_call(profile: str, action: Action) -> tuple[str, dict]`.
- Produces: `to_eval_calls(profile: str, tool: str, arguments: dict) -> list[tuple[str, dict]]` returns `run_tool` calls. Raises `ValueError` on malformed arguments.

Rendering table. `q()` is `shlex.quote`, and `FIND` is `find . -name {q(name)} -not -path './.git/*'`:

| kind | eval | opencode | pi |
| --- | --- | --- | --- |
| read | `read_file{path}` | `read{path}` | `read{path}` |
| search | `grep_search{pattern[,path]}` | `grep{pattern[,path]}` | `bash{command: "grep -rn " + q(pattern) + " " + q(path or ".")}` |
| find | `run_command{command: FIND}` | `glob{pattern: "**/" + name}` | `bash{command: FIND}` |
| edit | `edit_file{path,target,replacement}` | `edit{path,oldString,newString}` | `edit{path, edits:[{oldText,newText}]}` |
| run | `run_command{command}` | `shell{command}` | `bash{command}` |

The inverse maps OpenCode `read{offset,limit}` to `read_file{start_line: offset, end_line: offset+limit-1}`. `glob "**/X"` becomes `FIND` for `X`, and any other pattern becomes `find . -path q("./"+pattern)`. `write{path,content}` becomes `write_file{path,content}` (added to `run_tool` in Task 5). Pi `edit.edits` becomes one `edit_file` per entry, and legacy top-level `oldText`/`newText` is accepted too. `shell`/`bash` become `run_command`, and eval tool names pass through. Unknown tools pass through unchanged; `run_tool` reports them.

- [ ] **Step 1: Write failing tests.**
  - `test_render_table`: one assertion per cell above.
  - `test_round_trip`: for each profile and kind except `answer`, `to_eval_calls(p, *render_call(p, a))` equals the eval column's call. For Pi `search`, it equals `[("run_command", {"command": "grep -rn total src"})]`.
  - `test_quotes_survive`: `Action("search", {"pattern": "it's"})` under Pi, run through `run_tool` in a temp dir holding a file containing `it's`, returns output containing that line.
  - `test_pi_multi_edit`: two `edits` give two `edit_file` calls.
  - `test_malformed_pi_edit_raises`: `{"path": "a"}` raises `ValueError`.
  - `test_missing_profile_message`: the error names `capture_harness_request.py`.
- [ ] **Step 2:** Run `uv run python -m unittest tests.test_v5_profiles -v`. Expected: FAIL (import).
- [ ] **Step 3:** Implement in `data/v5_profiles.py`. Put the repo root on `sys.path` to import `data.schema` and `evals.agentic_loop`, the way `evals/agentic_loop.py` does. If `opencode.json` from Task 1 shows other tool or argument names, follow the capture and update the test.
- [ ] **Step 4:** Run the tests. Expected: PASS.

### Task 3: Families and layout placement

**Files:**
- Create: `data/v5_families.py`
- Test: `tests/test_v5_families.py`

**Interfaces:**
- Produces: `@dataclass Fix(path: str, old: str, new: str, reason: str)`. `path` is the logical name.
- Produces: `@dataclass Family(name: str, language: str, split: str, requests: list[str], files: dict[str, str], fixes: list[Fix], check: str, layouts: tuple[str, ...])`.
- Produces: `place(family: Family, layout: str) -> tuple[dict[str, str], dict[str, str]]`, returning the files keyed by actual path and a map from logical name to actual path.
- Produces: `FAMILIES: list[Family]`.

Placement rules:
- `root`: identity.
- `src_tests`: modules go to `src/`. Tests (`test_*.py`, `*.test.mjs`/`*.test.ts`, `check.*`) go to `tests/`. Python adds `pytest.ini` with `[pytest]\npythonpath = src\n`.
- `nested`: modules go to `app/core/` for Python (pytest `pythonpath = app/core`) or `packages/core/src/` for JS/TS. Tests go to `tests/`.
- `cargo`: Rust only. The `src/lib.rs` and `tests/*.rs` paths are already actual.

In file text and in `check`, `{{path:NAME}}` becomes the root-relative actual path, and `{{rel:NAME}}` becomes a `./`- or `../`-prefixed POSIX path from the containing file's folder. Shell and SQL families use these placeholders instead of fixed paths.

- [ ] **Step 1: Write failing tests.**
  - `test_rel_placeholder`: a JS test with `{{rel:tags.mjs}}` placed `src_tests` resolves to `'../src/tags.mjs'`, and placed `root` to `'./tags.mjs'`.
  - `test_python_src_tests_adds_pytest_ini`.
  - `test_family_inventory`: names are unique; train and val names are disjoint; at least 25 train and 5 val families; at least 12 families have two or more fixes; each of python, javascript, typescript, shell, sql and rust appears in train.
  - `test_no_eval_overlap`: no family file body or request contains any `evals.agentic_loop.TASKS` file body, prompt, or identifiers `moving_average`, `truncate_words`, `calc_total`, `formatDuration`, `fetch_with_retry`, `from_dict` or `DEPLOY_TOKEN`.
- [ ] **Step 2:** Run `uv run python -m unittest tests.test_v5_families -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `place()`, then write the families. Each has 3–5 request phrasings and original content, with domains unlike the eval tasks. Rust families compile with std only. Each fix's `old` occurs exactly once in its file.
- [ ] **Step 4:** Run the tests. Expected: PASS. Replay correctness is proven in Task 4.

### Task 4: Recovery builder

**Files:**
- Create: `data/build_v5_recovery.py`
- Test: `tests/test_build_v5_recovery.py`

**Interfaces:**
- Consumes: `Action`, `load_profile`, `render_call`, `to_eval_calls` (Task 2); `Family`, `place`, `FAMILIES` (Task 3); `run_tool` (`evals/agentic_loop.py`); `MODES` (`data/build_v4_pilot.py`); `encode_turn`, `BASE`, `REVISION` (`scripts/train_qwen35_v4.py`).
- Produces: `FAILURES = ("none", "missing_path", "empty_search", "missing_command", "edit_mismatch")`.
- Produces: `class SkipVariant(Exception)` for a precondition that doesn't hold on this host.
- Produces: `scrub(text: str, root: Path) -> str`.
- Produces: `trajectory(family: Family, layout: str, failure: str, profile: Profile, root: Path) -> list[tuple[Action, str]]`, executed live.
- Produces: `rows_for(trajectory, family, layout, failure, profile: Profile, index: int) -> list[dict]`.
- Produces: `build(families, weights: dict[str, float], tokenizer | None, max_length: int) -> tuple[dict[str, list[dict]], dict]`, returning `{"train": rows, "val": rows}` and a report.
- CLI: `--out-dir data/processed_v5_recovery`, `--profile-weights opencode=0.4,pi=0.4,eval=0.2`, `--max-length 4096`, `--max-variants-per-family 6`, `--families NAME,...`. Writes `train.jsonl`, `val.jsonl` and `report.json`.

Behaviour:
- **Trajectory.** In order: run the check (it must fail) → look up the file → read → edit → run the check. Repeat read, edit and check for each further fix; every intermediate check must fail with output different from the previous one. The final check must start `exit code 0`. Then `answer` names the changed actual paths and the check command.
- **Failure injection.** The injected failed action has `supervise=False`, and its precondition is asserted or `SkipVariant` is raised:
  - `missing_path`: read the file's path in another layout. Its output must start with `Error: FileNotFoundError`.
  - `empty_search`: search for the basename with its extension. Its output must be `No matches.`, or `exit code 1` with no lines for Pi.
  - `missing_command`: swap the check for the first missing candidate per language: python `pytest`, `py.test`; js/ts `jest`, `vitest`, `mocha`. "Missing" is decided by `shutil.which`, and the output must start `exit code 127`.
  - `edit_mismatch`: the first edit's `old` changes its indentation. Its output must start `Error: target found 0 times`, and the recovery rereads the file before editing again.
- **Reasoning.** Each supervised action gets one sentence chosen by a stable hash from a per-purpose phrase bank, with at least 3 phrasings per purpose. A recovery sentence cites the evidence by actual path, for example: "`find` shows `stats_core.py` under `app/core/`."
- **Rows.** The history is the optional system message, then the user request, then rendered assistant calls (`reasoning_content` is the action's reason) and `tool` messages carrying scrubbed outputs. One row per supervised action. Mode is `MODES[(turn + index) % 8]`; direct mode clears reasoning. `task_id` is `"{family}/{layout}/{failure}/{profile}"`, plus `family` and `source{kind: "template", family, language, layout, failure, profile, profile_version}`.
- **`scrub`** replaces the root in every form (`str`, `resolve()`, forward-slash, and the 8.3 short form via `os.path.realpath` of the temp dir) with nothing, and normalizes `in \d+\.\d+s` to `in 0.01s`. `build` raises if any output still contains `AppData`, `Users` or the temp root.
- **Variant selection** is deterministic. It covers every allowed layout and failure for the family and caps at `--max-variants-per-family`. Profiles are assigned by weighted round-robin over the variant index. Rows over `max_length` are dropped and counted in the report. The report also counts skips by reason and rows by profile, language, layout and failure.

- [ ] **Step 1: Write failing tests.** Use a tiny Python family defined in the test file plus one real JS family from `FAMILIES`. Pass `tokenizer=None` to skip length checks except where stated.
  - `test_trajectory_verifies`: `none`/`root`/`eval` ends with a check output starting `exit code 0`.
  - `test_missing_path_not_supervised`: under `src_tests`, the guessed `read` appears only in histories, never as a target, and the next target's reason contains the actual path.
  - `test_no_repeat_of_failed_call`: no target equals the previous failed call.
  - `test_scrub`: across all rows, no output contains `AppData`, `Users` or the temp root.
  - `test_deterministic`: building the same families twice gives identical JSON.
  - `test_js_src_tests_pi`: the JS family under `src_tests` with the `pi` profile verifies. Skip if `data/harness_profiles/pi.json` doesn't exist.
  - `test_missing_profile_errors`: weights `{"pi": 1}` without a capture raise `FileNotFoundError`; `{"pi": 0, "eval": 1}` succeeds.
  - `test_overlength_dropped`: with the real tokenizer and `max_length=64`, every row is dropped and the report counts them.
- [ ] **Step 2:** Run `uv run python -m unittest tests.test_build_v5_recovery -v`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5: Full build.** Run `uv run python data/build_v5_recovery.py --profile-weights opencode=0.5,eval=0.5` until Pi is captured. Expected: about 800–1,000 train rows, no build error, and a report listing skips and drops. Read 5 random rows end to end, one per failure kind, and confirm each reads like a sensible agent.

### Task 5: Eval: held-out layout tasks, metrics, `--profile`

**Files:**
- Modify: `evals/agentic_loop.py`: `run_tool` (`write_file`), `TASKS` (6 new), `run_task` (profile and metrics), `main` (`--profile`)
- Test: `tests/test_agentic_loop.py`

**Interfaces:**
- Consumes: `load_profile`, `to_eval_calls` (Task 2).
- Produces: `trace_metrics(trace: list[dict], final: str) -> dict` with `missing_reads` (outputs starting `Error: FileNotFoundError`), `repeated_failed_calls` (a call with the same tool and arguments as an earlier call whose output started `Error` or matched `^exit code [1-9]`) and `empty_final` (`final.strip() == ""`). `run_task` merges these into each result.
- Produces: `--profile {eval,opencode,pi}`, default `eval`. The model gets that profile's system prompt and tools. Each model call is executed via `to_eval_calls`, and `ValueError`/`KeyError` become an `Error: ...` tool message. The trace keeps the model's original call.
- Produces: 6 new tasks named `layout_*`: a Python bug in `src/` with tests in `tests/` and `pytest.ini`; a Python feature specified by a test under `tests/`; a nested Python package; a TypeScript module in `src/` checked by `node`; a two-file change in a nested layout; a JS library in `lib/` with `test/`. Each task has an extra `"solution": {path: text}` key used only by tests. Write these before Task 3's families, and keep the domains apart.

- [ ] **Step 1: Write failing tests.**
  - `test_trace_metrics`: a hand-made trace with 2 missing reads, one repeat of a failed `run_command`, and an empty final gives `{2, 1, True}`.
  - `test_write_file`: creates nested folders and writes with `\n` line endings.
  - `test_profile_malformed_args`: Pi `edit{"path": "x"}` yields a string starting `Error:`.
  - `test_layout_tasks_fail_then_pass`: for each `layout_*` task, the check fails on `files` and passes after applying `solution`, run through `run_tool("run_command", ...)`.
  - `test_existing_tasks_unchanged`: the 8 original task dicts hash to the values recorded in the test, so earlier results stay comparable.
- [ ] **Step 2:** Run `uv run python -m unittest tests.test_agentic_loop -v`. Expected: FAIL. The layout-task test needs pytest on PATH; run it with system `python -m unittest` if `uv run` lacks pytest.
- [ ] **Step 3:** Implement. `--tasks` keeps defaulting to all tasks. Existing result files are not touched.
- [ ] **Step 4:** Run the tests. Expected: PASS.

### Task 6: Mixer

**Files:**
- Create: `data/mix_v5.py`
- Test: `tests/test_mix_v5.py`

**Interfaces:**
- Consumes: `encode_turn`, `BASE`, `REVISION`; `TASKS` (eval); `smoke_turns` (runner fixtures).
- Produces: `cohort(row) -> str`. The value is `"direct"` if the mode is `direct`; otherwise `"tool_results"` if the history has a `tool` message; otherwise `"first_response"`.
- Produces: `repeats_failed_call(row) -> bool`.
- Produces: `leakage_errors(train: list[dict], val: list[dict]) -> list[str]`. It flags: shared `family`/`task_id` across splits (v4 rows use `task_id`); any eval `TASKS` file body or prompt as a substring of any message; any `smoke_turns()` user message; any user message whose SHA-256 equals `PRIVATE_PROMPT_SHA256`; and any row where `repeats_failed_call` is true.
- Produces: `manifest(train, val, tokenizer) -> dict` with turn and supervised-token counts by cohort, mode, source kind, profile, language, layout and failure, plus `cohort_share` next to the spec targets `{"first_response": 0.30, "tool_results": 0.45, "direct": 0.25}`.
- CLI: `--v4-dir data/processed_v4_expanded`, `--recovery-dir data/processed_v5_recovery`, `--first-response data/processed_v5/first_response_pilot.jsonl` (train only), optional `--thinking-shard` and `--teacher-shard` (`train`/`val` files in a folder, with each row's `source.kind` preserved), and `--out-dir data/processed_v5`. Rows without `source` get `{"kind": "v4_replay"}`. Any leakage error or `encode_turn` failure exits non-zero and lists every problem.

- [ ] **Step 1: Write failing tests.**
  - `test_cohort` covers all three branches.
  - `test_leak_eval_body`: a row containing a `TASKS` file body is flagged.
  - `test_leak_private_hash`: patch `PRIVATE_PROMPT_SHA256` to the hash of `"hello"`; a user message `"hello"` is flagged.
  - `test_split_overlap` flags a shared family.
  - `test_repeat_failed` flags a target that equals the previous failed call.
  - `test_clean_rows_pass` returns `[]`.
- [ ] **Step 2:** Run `uv run python -m unittest tests.test_mix_v5 -v`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests. Expected: PASS.

### Task 7: Build, preflight, baseline, docs

**Files:**
- Modify: `docs/v5_training_design.md` (dataset sources table: recovery fixtures marked built, with commands)
- Modify: `docs/v4_run.md` (a v5 section: the build, mix and train commands)

- [ ] **Step 1:** Run `uv run python data/build_v5_first_response.py`, then the Task 4 build, then `uv run python data/mix_v5.py`. Expected: exit 0, plus `data/processed_v5/manifest.json`.
- [ ] **Step 2:** Run `uv run python scripts/train_qwen35_v4.py --data data/processed_v5/train.jsonl --validation data/processed_v5/val.jsonl --preflight`. Expected: the manifest prints all three modes, with no error.
- [ ] **Step 3: v4 baseline on the extended suite.** With only v4 loaded in LM Studio, run with system Python: `python evals/agentic_loop.py --model qwen3.5-4b-agentic-v4 --repeats 2 --profile eval`, then the same with `--profile opencode`. Results go to new tagged files.
- [ ] **Step 4:** Run the full suite: `uv run python -m unittest discover -s tests -v`. Expected: all PASS.
- [ ] **Step 5:** Update both docs with the commands, row counts, cohort shares from the manifest, and the v4 baseline numbers. Report to the user. The cohort shares will be far from 30/45/25 until the contributor's thinking shard arrives; state that rather than forcing the ratios.
