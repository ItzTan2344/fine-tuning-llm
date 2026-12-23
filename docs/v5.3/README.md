# v5.3 Regression Analysis & Suggested Measures

Working notes diagnosing why the Dec 14 v5 candidates (`v5-base`: 18/28 eval, 12/28 opencode; `v5-rebal-l2`: 12/28 eval) regressed against the `v4` baseline (23/28 eval, 15/28 opencode), and concrete data/training changes for `v5.3`.

## Issues (examined in order)

| # | Topic | Status | Doc |
| --- | --- | --- | --- |
| 1 | Prompt spoon-feeding & missing repo/test-runner discovery | Analyzed | [issue_01_prompt_and_discovery.md](issue_01_prompt_and_discovery.md) |
| 2 | Rigid recovery trajectories, `find` reflex, and `read_file` loops | Analyzed | [issue_02_trajectory_rigidity_and_loops.md](issue_02_trajectory_rigidity_and_loops.md) |
| 3 | Missing non-repair task types (`blocked_stop`, read-only QA) | Analyzed | [issue_03_missing_non_repair_tasks.md](issue_03_missing_non_repair_tasks.md) |
| 4 | `v5-rebal-l2` under-training & confounded L2 ablation | Analyzed | [issue_04_rebal_undertraining_and_l2.md](issue_04_rebal_undertraining_and_l2.md) |
