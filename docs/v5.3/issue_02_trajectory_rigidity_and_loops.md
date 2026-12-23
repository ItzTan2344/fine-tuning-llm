# Issue #2: Rigid Recovery Trajectories, `find` Reflex, and `read_file` Loops

## Findings

### 1. Eval trace metrics show a sharp jump in looping reflexes after v5 training
Measured across the 28-run `eval` profile suite (`evals/results/agentic_*`):

| Metric (across 28 runs) | `v4_eval` | `v5-base` | `v5-rebal-l2` |
| --- | ---: | ---: | ---: |
| Passed | **23/28** | 18/28 | 12/28 |
| Hit `max_steps` (16+) | 4 | 7 | 12 |
| `find . -name` calls | 3 | **25** (8.3×) | **29** (9.7×) |
| Duplicate `read_file` calls (same path already read) | 30 | 26 | **64** (2.1×) |
| `pyproject.toml` `find` calls | 0 | **14** | **15** |

Examples from the failing traces:
- `v5-base`:
  - `multi_file_field s=42`: read `models.py` **6 times** (alternating `read_file` → `edit_file` → `pytest` without ever reading `serializer.py`).
  - `multi_file_field s=43`: read `serializer.py` **6 times** with 5 `edit_file` target-mismatch errors in a row.
  - `js_bug s=42`: read `src/duration.js` **5 times**.
  - `layout_tests_feature s=43`: read `shelf/labels.py` **4 times** before ever reading `tests/test_labels.py` (only read the test on step 15!).
  - `rename s=42`: read `pricing.py` **3 times** consecutively before its first edit.
- `v5-rebal-l2`:
  - `layout_nested_pkg s=42`: read `app/billing/discounts.py` **12 times** in a row after 1 edit.
  - `layout_multi_deep s=42`: read `pyproject.toml` **14 times** in a row.
  - `feature_from_test s=42`: read `textutil.py` **7 times**, never read `test_textutil.py`.

### 2. Root causes in `data/build_v5_recovery.py` and `data/mix_v5.py`

1. **Synthetic recovery templates dominated `v5-base` (75% of train rows):**
   - `data/processed_v5/train.jsonl` has **1,093** `template` rows out of **1,464** total (vs. `240` `v4_replay`, `128` `short_answer`, `3` `original_fixture`).
   - Every single `template` trajectory follows the exact same rigid state machine (`data/build_v5_recovery.py`, lines 193–249):
     ```
     run(check) -> [find/search] -> read(actual) -> [edit_mismatch -> read(actual)] -> edit(actual) -> run(check) -> answer
     ```
2. **`find . -name <file>` is over-represented and narrow:**
   - **333 / 1,093** recovery rows contain `find . -name` in their history/target; under the `eval` profile, `51 / 551` targets are `run_command("find . -name ...")`.
   - Even on `failure="none"` and on the **second fix** of 2-fix families (`14 / 31` families), the generator still forces a `find` or `search` step before `read`, even when the file path is already visible in the stack trace or earlier output.
   - Because `find_command()` (`data/v5_profiles.py`, line 48) only ever searches for a single filename (`find . -name <name> -not -path './.git/*'`), the model learned to spam `find . -name <guessed_file>` whenever stuck.
3. **`edit_mismatch` is the largest failure bucket and always teaches "re-read the whole file":**
   - Failure distribution in `data/processed_v5_recovery/train.jsonl`:
     - `missing_path`: 298 (27.3%)
     - `edit_mismatch`: 291 (26.6%)
     - `none`: 231 (21.1%)
     - `missing_command`: 175 (16.0%)
     - `empty_search`: 98 (9.0%)
   - All **32** target re-reads of an already-read file in `processed_v5_recovery` come from `edit_mismatch` (line 237):
     ```python
     do("read", {"path": actual}, "The edit target did not match the file exactly; reread it to copy the exact text.")
     ```
   - Crucially, in `edit_mismatch`, the model had **just read `actual` on the immediately preceding turn** (the exact text is already in context!). Teaching `read(actual) -> edit(wrong) -> read(actual)` trains a reflex to re-read a file that is already in context rather than copying the exact lines already shown.
4. **No examples of reading the failing test file before guessing an implementation:**
   - In `build_v5_recovery.py` (lines 218–225), `read_test` is only triggered as a fallback when `lookup_options` finds neither `fix.symbol` nor `name` in the check output.
   - As a result, on feature/multi-file tasks (`layout_tests_feature`, `feature_from_test`, `multi_file_field`), the model jumps straight to editing the source file 3–5 times without reading the test file to see the spec.

---

## Suggested Measures for v5.3

### 1. Stop teaching unnecessary re-reads on `edit_mismatch`
In `data/build_v5_recovery.py` (lines 232–238):
- When `actual` was **already read** in the conversation (and not edited since), the recovery turn after `edit_mismatch` should **directly issue the corrected `edit`** citing the exact lines already visible in the earlier `read_file` output — **not** re-read the same file again.
- Only include a `read` after `edit_mismatch` if the file was modified in an earlier step or only a partial line range was read previously (stale context).
- Add a dataset build invariant: reject any supervised `read_file`/`read` target whose `(path, start_line, end_line)` was already read in `history` with no intervening edit to that path.

### 2. Skip redundant `find`/`search` when the path is already in context
In `data/build_v5_recovery.py` (lines 213–228):
- If `actual` (the exact relative path, e.g. `src/thermo.py` or `app/billing/discounts.py`) already appears verbatim in the latest check traceback or an earlier `list`/`grep` output, go **directly to `read(actual)`** instead of running a redundant `find` or `search`.
- Reserve `find` / `glob` for when the layout is genuinely unknown (e.g., `missing_path` / `empty_search` recovery, or `discover_check` repo listing from Issue #1).

### 3. Diversify trajectory shapes (break the 100% rigid script)
- **Read test before editing on spec/feature tasks:** On a subset of families (especially multi-fix and behavior-spec tasks), read the failing test file *before* editing the source so the model sees the exact assertions rather than trial-and-error editing.
- **Rebalance failure injection ratios:** Lower `edit_mismatch` and `missing_path` shares so clean (`failure="none"`) trajectories are ~35–40% of the recovery shard instead of 21%, and failure injections are spread evenly across the rest.
- **Cap recovery share in `data/mix_v5.py`:** Keep recovery templates at ~35–45% of the final mix (not 75%), paired with Issue #4's step-budget fix (more epochs or additional non-template trajectories) so rebalancing does not under-train the model.

### 4. Verification gates for Issue #2 before training v5.3
- Dataset checks on the rebuilt `train.jsonl`:
  - **0** supervised `read_file`/`read` targets that re-read an unchanged file already fully present in `history`.
  - `find . -name` target share in `eval` profile drops from ~10% (`51/551`) to **< 4%**, replaced by repo-level `list` or direct `read` from traceback paths.
  - Recovery `template` share of total mix is **≤ 45%**.
- Post-training eval checks on `evals/agentic_loop.py` (28 runs, eval profile):
  - Duplicate `read_file` calls drop from `26` (`v5-base`) / `64` (`v5-rebal-l2`) to **< 10**.
  - `find . -name` calls drop from `25–29` to **< 8**.
  - `max_steps` timeouts drop from `7` (`v5-base`) / `12` (`v5-rebal-l2`) to **≤ 3** (beating `v4`'s 4).
