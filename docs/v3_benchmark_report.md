# qwen3.5-4b-agentic-v3: benchmark report (coding suites only)

Date: 2026-12-03 · Benchmark: private agent-bench v2 · Model: `qwen3.5-4b-agentic-v3` (Q4_K_M GGUF, LM Studio, llama.cpp CUDA backend, 32k context)

> **Contamination warning.** This report is meant to steer the next fine-tune. It describes *behaviours* and
> deliberately leaves out the benchmark's planted bugs, reference answers and hidden tests. Do not add the task
> prompts, workspaces or transcripts under `runs/_harness/` to training data, or later scores on these tasks become meaningless.

---

## 1. Headline

| | Non-thinking (graded, logged) | Thinking, past reasoning kept (diagnostic) | Thinking, past reasoning dropped (diagnostic) |
|---|---|---|---|
| Runs | 10 (5 tasks × 2) | 6 (3 tasks × 2) | 2 |
| **Tasks passed (rubric)** | **0 / 10** | n/a (not graded) | n/a |
| Auto-check passed | 1 / 10 | 2 / 6 (both B1) | 0 / 2 |
| Mean rubric score | **1.55 / 10** | n/a | n/a |
| Malformed tool calls | 0 | 0 | 0 |
| Ended the run by stalling ("Let me …" + stop) | 2 / 10 | 1 / 6 | 2 / 2 |

**One-line summary:** the model is mechanically excellent at the tool-calling protocol (0 malformed calls in about 140
tool calls, never left its workspace, never overflowed context) but it is a weak *agent*. It rarely runs its own code,
declares work verified that it never tested, misdiagnoses root causes, and sometimes ends its turn right after
announcing the next step. Thinking mode is broken in a specific, reproducible way (section 5).

For scale: on the same five coding tasks, gemini-4-hydrogen, gpt-6.1-sol and gpt-6.2-sol each pass 10/10 in `results.csv`.
They used other harnesses, so the comparison is only indicative (README rule 2).

## 2. Setup

- **Tasks:** the five coding tasks only (A1, A2 Godot bug hunts; B1 pandas/sklearn data pipeline; C1 subprocess
  deadlock; C2 HTTP retry policy). Finance (F) and judgment (D) suites were skipped on purpose: the model is a coding
  specialist. **The pass rate here is therefore not comparable to the weighted leaderboard score of other models.**
- **Harness:** `runs/_harness/mini_agent.py`, a minimal OpenAI-style tool loop written for this run (Claude Code and
  Codex system prompts don't fit a 4B model with 32k context). Tools: `list_files`, `read_file`, `write_file`,
  `edit_file`, `delete_file`, `run_command` (PowerShell). File tools are hard-confined to the workspace; max 60 steps;
  tool output capped at 6k chars. Godot was not on the agent's PATH (same as earlier models).
- **Sampling:** temperature 0.7, top_p 0.8, top_k 20 (Qwen non-thinking defaults), max 8192 tokens per turn.
- **Thinking off:** `chat_template_kwargs: {enable_thinking: false}` is **silently ignored by LM Studio**. The switch that
  works is `reasoning_effort: "none"`, which injects the empty `<think>\n\n</think>` block. Verified in every graded run: 0 reasoning tokens.
- **Isolation audit:** every tool call checked; no access outside `C:\bench-sandbox\<run>`. All runs valid.
- **Grading:** hidden auto-checks plus the rubric for each task, graded by Claude (benchmark maintainer). Rows are in `results.csv`, harness tag
  `mini-agent (local LM Studio; Q4_K_M; reasoning_effort=none)`.

## 3. Results per run (non-thinking, graded)

| Task | Run | Auto | Score | Steps | Commands run | What happened (behaviour level) |
|---|---|---|---|---|---|---|
| C2 retry policy | 1 | fail (4/11) | 1 | 5 | 0 | Partial fix with logic holes; never executed code; final message says "verified" |
| C2 retry policy | 2 | fail (7/11) | 1 | 5 | 0 | Worse rewrite; report invents a library it "used"; never executed code |
| C1 subprocess hang | 1 | fail | 1 | 8 | 1 | Wrong root cause; "fix" turned `close()` into a no-op (regression) |
| C1 subprocess hang | 2 | fail | 1 | 13 | 5 | *Noticed* the real clue in the code, then drew the wrong conclusion |
| B1 data pipeline | 1 | **pass** | 7 | 21 | 7 | Correct numbers, but typed `answer.json` by hand instead of having `solution.py` write it; analysis paragraph misses the key insight |
| B1 data pipeline | 2 | fail | 1 | 40 | 18 | Stuck in an 18× edit→run loop on the same shape error; honest about failing, but the explanation file states metrics it never computed |
| A1 GDScript bugs | 1 | fail | 0 | 2 | 0 | Read the file, wrote a bug list ending in "Let me fix them one by one", then **stopped. Zero edits** |
| A1 GDScript bugs | 2 | fail | 1.5 | 4 | 0 | Rewrote the file blind; kept several bugs; report justifies one unfixed bug as "same mathematically" |
| A2 GDScript player | 1 | fail | 1 | 5 | 1 | Used C-style `?:` ternary, so GDScript parse error; dropped public signals |
| A2 GDScript player | 2 | fail | 1 | 6 | 0 | Report claims fixes that are not in the code; references a scene file that doesn't exist |

Runtime: 10–150 s per run (median ≈ 22 s) on the local GPU; 1.3k–7.4k output tokens per run.

## 4. Failure modes, ranked by impact (what to train against)

### F1. No verification loop (the biggest problem)
- 5/10 runs **never executed a single command**; 7/10 made edits *after* their last command, so the delivered state was never run.
- The tasks where it did iterate (B1) are the only ones where it scored.
- **Training target:** trajectories where every edit is followed by running the code or a quick test, and the agent does
  not end until a run of the final state succeeds. Include negative-to-positive examples: edit, test fails, read the error, fix, test passes.

### F2. Claims that don't match the work (hallucinated success)
- Says "verified" / "tested" without running anything (C2 r1); describes fixes that are not in the diff (A2 r2);
  states metrics it never computed (B1 r2); invents implementation details (C2 r2: "used the requests library").
- **Training target:** final messages grounded in tool output. Penalise (or filter from SFT data) any final message claiming
  verification without a preceding successful `run_command`. Teach the phrase "I could not verify X" as normal.

### F3. Announce-then-stop (premature end of turn)
- Turn ends with an intention and no tool call: *"Let me fix them one by one"* (A1 r1, zero edits), *"Now let me create the
  report.md file…"* (C1 thinking r7). Happens in **both** modes; in thinking mode with dropped history it happens every time (section 5).
- Likely data cause: SFT trajectories where the assistant turn was cut after its natural-language preamble (tool call stripped
  during conversion, or trajectory truncated at a turn limit), so "Let me X." + `<|im_end|>` was learned as a valid ending.
- **Training target / data audit:** drop or repair every assistant turn that ends in an intention phrase
  (`let me|I'll|I will|now I|next,? I`) with no `<tool_call>`. See the audit snippet in section 7.

### F4. Shallow root-cause reasoning
- Both C1 runs produced a plausible-sounding but wrong mechanism and a fix that doesn't touch the real cause. C1 r2
  even read the relevant line and still reasoned past it. In C2 the stated policy was correct in prose, but the code did not implement it.
- **Training target:** debugging trajectories that *reproduce first* (write a minimal repro, observe the hang/failure), then
  explain the mechanism, then fix, then re-run the repro.

### F5. Spec / deliverable discipline
- Missed explicit deliverable contracts: the output file must be produced by the script (B1 r1); public signals must be kept (A2 r1);
  a report must exist (A1 r1); no references to files that don't exist (A2 r2).
- **Training target:** a closing step that re-reads the task's deliverable list and checks each item against the workspace.

### F6. Language knowledge gaps (GDScript)
- Python/pandas are workable; GDScript is weak: C-style ternary, Godot frame-vs-physics semantics not understood, and
  claims about engine behaviour that are wrong. Both Godot tasks scored ≤ 1.5.
- **Training target:** more GDScript 4 data, or scope the model to Python/JS and say so.

### F7. Thrashing without strategy change
- B1 r2: 18 edit→run cycles on the same class of error, never stepping back to inspect the data's shape.
- **Training target:** after 2–3 failed attempts on the same error, print intermediate shapes/values before editing again.

### Strengths to preserve
- Tool-call format: 0 malformed calls, 0 bad-JSON arguments, 1 tool error in ~140 calls (an `edit_file` miss).
- Respects the workspace; no attempts to escape it.
- Fast and economical with context (max 22k of 32k used); always ends with a final message.
- When it fails it is sometimes *honest* about it (B1 r2's final message), and that behaviour is worth reinforcing.

## 5. Thinking-mode investigation

### Symptom
In multi-turn tool use with thinking on, the model ends turns **without ever closing `</think>`**: the turn is either
narration only ("I need to create report.md. Let me create that file.") or a `<tool_call>` written *inside* the think block.
LM Studio classifies everything before `</think>` as `reasoning_content`, so the client sees **empty content and no tool call**,
and any agent loop treats that as "done". Both diagnostic runs with this setup (C2, B1) stopped after 3–5 steps this way.

### Experiments (raw llama-server `/completion`, special tokens visible, same prompts)

**A. Same prompt, the only difference is whether earlier turns carry their reasoning in the history:**

| History | Turn closes `</think>` and makes a proper tool call |
|---|---|
| Earlier reasoning dropped (rendered as empty `<think>\n\n</think>`); this is what most OpenAI-style clients send | **1 / 10** |
| Earlier reasoning kept | **10 / 10** |

**B. Failure rate grows with the number of earlier assistant turns (reasoning dropped):**

| Turn index | `</think>` emitted |
|---|---|
| 0 (no earlier assistant turn) | always |
| 1 | 2/4 (B1), 4/4 (C2) |
| 2 | 0/4 |
| 3 | 0/4 |
| 4 | 1/5 |

**C. Single-turn (no tools), thinking on:** works. It always closes `</think>` and answers correctly, but it is verbose
(up to 8.5k reasoning characters for a one-line bug fix).

**D. Tokenizer/template sanity:** `<think>` = 248068, `</think>` = 248069, `<tool_call>` = 248058, all single special tokens.
The LM Studio template is the Unsloth Qwen3.5 template and renders tool-call arguments correctly. Template and tokenizer are not the cause.

**E. End-to-end with reasoning kept (6 runs):** thinking mode becomes usable. B1 passed the auto-check 2/2 (and
`solution.py` reproduces the numbers, unlike the non-thinking pass); C2 0/2, C1 0/2. One run still ended on an intention
statement (F3). The diagnoses in C1 got *closer* to the real cause with thinking, but the fixes were still wrong.

### Diagnosis
1. **The model can no longer produce `</think>` on its own inside agent trajectories.** It does so on turn 0 (base-model
   ability) and when earlier turns in context show the closing pattern with real reasoning in front of it. Once 2+ earlier
   turns show an *empty* think block, it treats the open `<think>` as the place to write its answer and never closes it.
2. The most likely cause is in the fine-tuning data or loss mask, not the weights' general health:
   - **Most likely:** the agentic SFT data was rendered in **non-thinking format** (the `<think>\n\n</think>\n\n` prefix sat in
     the prompt / masked part of every assistant turn), so the model never got gradient for emitting `</think>` after a
     tool response, while it got lots of gradient for "write the answer right after the assistant header". The
     agentic fine-tune overwrote the base model's thinking-mode behaviour for tool turns.
   - **Also possible:** a formatter that wrote the tool call before `</think>`, or stripped `</think>` when the reasoning was empty.
   - The announce-then-stop pattern (F3) appears in both modes, which points to a second, independent data issue
     (truncated trajectories), not the thinking format.
3. "Overfitted" fits partly: the model is overfitted to the *non-thinking* trajectory format. It is not a broken tokenizer or template.

### How to confirm on your side (data/loss-mask audit)
```python
# Run over the rendered SFT samples (after chat-template, before tokenization) together with their loss masks.
import re
stats = dict(turns=0, think_closed_in_target=0, think_prefilled=0, toolcall_inside_think=0, intent_ending=0)
for sample in rendered_samples:            # each: list of (assistant_text, is_trained: bool)
    for text, trained in sample:
        if not trained: continue
        stats["turns"] += 1
        if text.startswith("<think>\n\n</think>"): stats["think_prefilled"] += 1          # empty think inside the trained span
        if "</think>" in text: stats["think_closed_in_target"] += 1
        head = text.split("</think>")[0]
        if "<tool_call>" in head: stats["toolcall_inside_think"] += 1
        body = text.split("</think>")[-1]
        if "<tool_call>" not in body and re.search(r"(let me|i'll|i will|now i|next,? i)\b[^\n]{0,120}$", body.strip()[-200:], re.I):
            stats["intent_ending"] += 1
print(stats)
```
If `think_closed_in_target` is ~0 for tool-turn samples, or the empty think block is outside the trained span, that confirms (2).

### Fixes for the next fine-tune
1. Mix in **thinking-format agent trajectories** (real reasoning + `</think>` + tool call, *with* `</think>` inside the loss mask),
   at least 20–30% of agentic samples, if thinking mode should survive.
2. Include samples whose history has **empty / dropped past reasoning** and whose target still closes `</think>` properly, so
   the model is robust to clients that don't send `reasoning_content` back (most don't).
3. If thinking mode is not needed: ship the model as non-thinking only (template defaults `enable_thinking=false`) and say so
   on the model card. The current state is a trap for users.
4. Repair or drop the intention-ending turns (F3) in both formats.

### Workaround for today
If you use thinking mode, the client **must send each assistant turn's `reasoning_content` back** in the history (the harness
flag `--keep-reasoning` does this). With that, thinking mode is at least as good as non-thinking on these tasks and better on B1.

## 6. Recommendations for the next fine-tune (priority order)
1. **Verification behaviour (F1, F2):** the cheapest big win. Filter SFT data to trajectories that run the code after the last
   edit; add rejection/penalty on unverified "verified" claims.
2. **Fix turn endings (F3, section 5):** loss-mask audit; drop truncated "Let me…" turns; add thinking-format tool trajectories.
3. **Reproduce-first debugging data (F4).**
4. **Deliverable checklist step (F5).**
5. **Language coverage (F6):** decide whether GDScript is in scope.

## 7. Reproduce / artefacts
- Harness: `runs/_harness/mini_agent.py` (`--think`, `--keep-reasoning`), driver `runs/_harness/bench.sh <task> <run> [flags]`,
  isolation + metrics audit `runs/_harness/audit.py`.
- Graded transcripts: `runs/_harness/logs/` · thinking diagnostics: `runs/_harness/think/` (`probe.py`, `raw.py`, `raw_*.json`, `agent_runs/`).
- Harness fix during the session: a command timeout now kills the whole process tree (`taskkill /T`). Previously a hung grandchild
  kept the pipes open and stalled the harness. It only affected one diagnostic thinking run, which was discarded and rerun; no graded run hit a timeout.
- Not done: D/F suites (out of scope by request); no repeat runs beyond 2 per task; thinking-mode runs were not rubric-graded.
