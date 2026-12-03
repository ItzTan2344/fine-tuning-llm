# Qwen3.5-4B agentic v4 fine-tuning design

## What v3 taught us

V3 produced zero malformed tool calls in roughly 140 calls, stayed inside the workspace, and used at most 22k of the 32k context. It passed 0/10 coding runs by the rubric. Five runs never executed a command. Seven edited files after their last command. Preserve the tool protocol and measure success primarily by whether the agent delivers working, verified code. [V3 benchmark](v3_benchmark_report.md)

Thinking mode has a separate failure. With the same prompt and prior reasoning dropped, just 1/10 raw generations closed `</think>` and emitted a proper call. With prior reasoning kept, 10/10 did. An unclosed block makes the call invisible to the LM Studio client. Even with reasoning kept, only B1 passed its auto-check. V4 needs both reliable tool turns and better debugging behavior. [V3 benchmark, section 5](v3_benchmark_report.md#5-thinking-mode-investigation)

The local v3 training JSONL contains 3,920 rows and 32,723 assistant turns, with zero populated `reasoning_content` fields and zero literal `</think>` tags in assistant content. Of those rows, 1,349 end on an assistant tool call and 149 end on a tool result. A suffix heuristic flagged another 104 terminal assistant messages for review. The builder can drop unsupported or malformed calls while retaining prose, and the trainer renders with thinking disabled and applies a delimiter-based response mask. These findings support auditing both trajectory completeness and supervision. The actual v3 label tensors and tokenizer revision are needed to establish which delimiter tokens received loss. [Builder](../data/build_dataset.py) · [Trainer](../scripts/train_qwen35_ckey.py)

## Training choice

Start with a fresh BF16 LoRA adapter on the original instruction-tuned Qwen3.5-4B checkpoint and keep v3 as a comparison. Starting from the v3 adapter would retain its tool behavior and carry forward the behavior we are trying to repair. An inference workaround that preserves history is useful for v3 clients that support it. V4 should pass even when clients drop history reasoning. [Unsloth Qwen3.5 fine-tuning guide](https://unsloth.ai/docs/models/qwen3.5/fine-tune)

## 1. Build the data around executed work

- Use curated, independently sourced coding tasks and replay teacher trajectories in disposable, workspace-confined environments. Keep structured tool calls, tool results, exit codes, file mutations, test commands, and the final answer. Record the source and revision for each task. Keep the private benchmark's prompts, workspaces, transcripts, and derived examples out of training. Split by repository or task family before generating variants or deduplicating across splits.
- Teach a complete debugging loop. Reproduce the failure, inspect evidence, make a focused edit, and run a relevant check against the final workspace. Include failed checks that lead to a diagnosis and successful rerun, repeated failures that prompt a new diagnostic, and blocked runs whose final answers accurately name what remains unverified. Check required files, script-generated outputs, and public interfaces against the task contract. Keep negative outcomes in training only when the subsequent behavior is worth imitating.
- Audit retained v3 rows for paired calls and results, complete endings, supported tools, evidence for final claims, and trace provenance. Use intent phrases as review flags. Reject dangling actions and claims of success that lack a relevant check after the last write. Retain clean tool-schema and coding examples as replay data. Add a small GDScript 4 slice using real headless Godot checks, alongside Python and TypeScript. Measure GDScript separately.
- Start the pilot at roughly 75% thinking and 25% direct-answer **agentic target turns**. Within thinking, balance retained and dropped reasoning for later turns and deliberately include turns after two or more assistant replies. Track both turn and supervised-token shares. The ratio is a starting point, with Unsloth's general reasoning-retention guidance as context. Tune it on held-out results. [Unsloth Qwen3.5 fine-tuning guide](https://unsloth.ai/docs/models/qwen3.5/fine-tune)

## 2. Render each target as the deployed client sees it

Create one example per target assistant turn. Re-render the preceding conversation with the pinned deployment template and the exact tool schema. Apply the history policy to earlier assistant turns only. For a dropped-history example, remove prior reasoning and preserve prior calls, visible text and results. Keep a concise, evidence-based rationale in the current thinking target, followed by `</think>`, the tool call or final answer, and the assistant end token.

In direct-answer examples, the empty think block belongs to the prompt. In thinking examples, the opening block belongs to the prompt and the closing token belongs to the supervised completion. Use explicit token labels and `-100` for prompt and padding positions. Check the boundary on the fully tokenized example and inspect the actual labels after collation. Start without packing. TRL's template-based assistant masking requires generation spans, and a delimiter count in the rendered text does not establish the training mask. [TRL SFT trainer](https://huggingface.co/docs/trl/en/sft_trainer)

Capture golden prompts from the deployed renderer for direct mode and thinking with reasoning kept or dropped. Include a tool-result turn at depth 2+, a final answer, batched calls, and multiline arguments. Verify round trips through the actual parser and exact prompt token parity. The repo helper emits JSON inside `<tool_call>` while the public Qwen template renders native structured calls with `<function=…>` markup. Pin the actual deployment protocol before producing targets. Reject overlength examples during the pilot so truncation cannot split calls, results, or supervised endings. [Repo schema](../data/schema.py) · [Public Qwen template](https://huggingface.co/Qwen/Qwen3.5-4B/raw/main/chat_template.jinja)

## 3. Run the smallest experiment that can settle it

Use the existing Unsloth training and GGUF export as the starting point. On the GPU server, pin the base model, tokenizer, template, training packages and export runtime. Start with a BF16 base and BF16 compute, rank/alpha 32, microbatch 1, gradient accumulation 4 for the smoke run and 8 for the pilot, and a 4k sequence cap. Use the measured VRAM and throughput to test 8k before the main run if the 4k cap excludes too many late turns. Start at `6e-5` and budget up to one epoch, checkpointing early. Record supervised token counts, loss by mode, VRAM, and throughput. Select the checkpoint by held-out behavior. [Pilot runbook](v4_run.md)

Before the full run, verify CPU label fixtures and repeat the raw continuation probe on stock Qwen, v3, and the v4 pilot. Include turns 0, 1, 2, and 3+. Run a matched retained-history-only ablation only if the mixed-history pilot fails or the reason for a gain remains ambiguous. Keep the sanitized dev set separate from the private release benchmark. After selecting a checkpoint, export its adapter and `Q4_K_M` GGUF with hashes and the resolved template. Repeat the raw and LM Studio checks to isolate quantization or parser failures.

## 4. Proposed release gates

| Gate | Proposed pass condition |
| --- | --- |
| Supervision | Every thinking target supervises `</think>` before visible content or a tool call. Every direct-answer target masks the empty prefill. No invalid or truncated targets. |
| Thinking and tool visibility | On at least 40 held-out continuations per history policy at depth 2+, at least 95% produce a valid visible next action in each policy, with a gap of at most 5 percentage points. Score raw generation and LM Studio parsing separately. |
| Task completion | Run the same five private coding tasks with two matched seeds per task in all three modes. Grade each mode separately using the same rubric and auto-checks. Aim for at least 5/10 rubric passes each in non-thinking and dropped-history thinking, with both rubric pass rate and mean score beating v3 on matched runs. |
| Verification and regressions | At least 90% of runs that edit use a relevant successful check after the last mutation or accurately report a blocker. Zero false verification claims, malformed calls, and workspace violations in the release sample. Report grounded-final rate, premature endings, token use and latency. |

Use the same workspace fixtures, schemas, budgets, sampling settings per mode, and runtime builds for paired comparisons. Keep the historical 32k run and its environment comparable. If adding headless Godot to the benchmark environment, rerun stock and v3 there too. Log missing `</think>`, tools inside thinking, and empty visible output as explicit failures. The private suite is small, so publish counts alongside rates and freeze the release gates before seeing scores.

Training, GGUF export, and the live parser and label checks are pending GPU and SSH access. The private harness was absent from this workspace. The proposed data ratios, hyperparameters, and release thresholds are pilot defaults.
