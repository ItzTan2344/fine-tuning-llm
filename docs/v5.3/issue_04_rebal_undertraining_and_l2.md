# Issue #4: `v5-rebal-l2` Under-Training & Confounded L2 Ablation

## Findings

### 1. Side-by-side comparison of `v4-expanded`, `v5-base`, and `v5-rebal-l2`
From `out/*/manifest.json`, `train_results.json`, and `pilot_results.json`:

| Metric | `v4-expanded` | `v5-base` | `v5-rebal-l2` |
| --- | ---: | ---: | ---: |
| Train rows | 240 | 1,464 | 731 |
| Effective optimizer steps (`grad_accum=8`, `epochs=1`) | 30 | 183 | **91** |
| Input tokens | 187,521 | 4,813,081 | 1,699,026 |
| Supervised tokens | 11,238 | 68,178 | **31,476** |
| Regularization (`--l2`) | `0.0` | `0.0` | **`1e-5`** |
| Train loss (includes L2 on `v5-rebal-l2`) | 0.3915 | 0.2057 | 0.3549 |
| Val `pilot_direct_loss` (excludes L2) | 0.0564 | **0.0235** | 0.0496 |
| Val `pilot_dropped_loss` (excludes L2) | 0.2649 | **0.2581** | 0.3286 |
| Val `pilot_kept_loss` (excludes L2) | 0.1910 | **0.0698** | 0.1799 |
| Eval agentic pass rate (28 runs) | **23/28** | 18/28 | **12/28** |
| Eval missing reads | 17 | **2** | 22 |

### 2. Why `v5-rebal-l2` degraded across every metric
1. **Two variables changed simultaneously (confounded ablation):**
   - `v5-rebal-l2` applied `--recovery-cap 360` (cutting total rows from `1,464 → 731` and supervised tokens from `68K → 31K`) **and** turned on `--l2 1e-5` in the same run. We cannot tell how much of the `18/28 → 12/28` drop came from halving the step count vs. L2 weight decay.
2. **Hardcoded `num_train_epochs=1` in `scripts/train_qwen35_v4.py` (line 287):**
   - There is no `--epochs` CLI flag in `scripts/train_qwen35_v4.py`. Capping the recovery shard silently halved the optimizer steps (`183 → 91`) at `lr=6e-5`, leaving the model under-converged on the much more diverse v5 mix (which splits updates across 2 harness profiles, 3 modes, 6 languages, and the thinking shard).
   - Validation loss confirms under-fitting across all three modes (`pilot_dropped_loss`: `0.2581 → 0.3286`, `pilot_kept_loss`: `0.0698 → 0.1799`).
3. **Why `v5-rebal-l2` was worse than `v4-expanded` even with 3× more steps (`91` vs `30`):**
   - In `v4-expanded`, all 30 steps reinforced one narrow distribution (root-level Python/JS, `eval` profile only).
   - In `v5-rebal-l2`, 91 steps were split across `eval` recovery (`182` rows), `opencode` recovery (`178` rows, 6.6K-token prompt), `v4_replay` (`240` rows), and `short_answer` (`128` rows), while `--l2 1e-5` simultaneously shrunk the LoRA weights. The result was a half-adapted model that lost `v5-base`'s layout/path gains (`missing_reads` jumped back from `2 → 22`) and looped heavily (`duplicate_read_file=64`).

---

## Suggested Measures for v5.3

### 1. Add `--epochs` and `--lr` CLI flags to `scripts/train_qwen35_v4.py`
- Expose `--epochs` (default `1.0`) and `--lr` (default `6e-5`) and record both (`epochs`, `learning_rate`, `optimizer_steps`) in `manifest.json` so runs are self-documenting and comparable.
- When the rebalanced v5.3 dataset has ~800–1,000 rows, train for **2 epochs** (~200–250 optimizer steps, matching or slightly exceeding `v5-base`'s 183 steps) instead of letting a smaller, cleaner mix silently under-train at 1 epoch.

### 2. Separate data rebalancing from regularization (clean 1-variable-at-a-time ablations)
Run in this order on the GPU host:
1. **`v5.3-rebal` (`--l2 0 --l0 0`, 2 epochs):** Isolates the effect of the Issues #1–#3 data fixes + balanced mix without regularization drag.
2. **`v5.3-rebal-l2` (`--l2 1e-5`, same dataset & epochs):** Only if `v5.3-rebal` passes the agentic gate (≥ `v4`'s 23/28) and shows signs of overfitting or base-capability drift.
- Do **not** combine a new dataset mix with a new regularizer in a single run without a zero-penalty baseline on the exact same `train.jsonl`.

### 3. Log cross-entropy loss separately from `reg_penalty`
- In `RegularizedTrainer` (`scripts/train_qwen35_v4.py`, lines 255–274), log `ce_loss` alongside `loss` and `reg_penalty` (and save final `ce_loss` / `reg_penalty` in `train_results.json`) so train loss remains comparable between `l2=0` and `l2>0` runs.

### 4. Check `val` composition before training
- Note from `docs/v5_training_design.md`: validation currently has no shell or Rust rows, and uses the uncapped recovery validation split (`252` rows). Keep the validation set fixed across `v5.3-rebal` and `v5.3-rebal-l2` so `pilot_*_loss` is strictly apples-to-apples, and treat **eval pass rate + loop metrics** (not just val loss) as the primary selection gate.
