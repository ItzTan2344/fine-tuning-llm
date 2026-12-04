# Basic diagnostic ? 2026-12-04

Model: qwen3.5-4b-agentic-v4, Q4_K_M, loaded context 4096. Temperature 0, seed 42, cap 512. 12 authored prompts per request mode. Strict exact-answer grading; raw reasoning tags count as format violations. This is not a standardized knowledge score.

- Requested mode default: strict passes 0/12; token-cap finishes 4/12; average output tokens 234.6.
- Requested mode none: strict passes 0/12; token-cap finishes 4/12; average output tokens 235.1.

## Interpretation
No defensible overfit percentage can be calculated. Correct initial answers followed by Assistant/<think> text demonstrate output-format and termination problems. Exact-answer failures must not be interpreted as universal knowledge failures.
LM Studio server log explicitly reports: No valid custom reasoning fields found; reasoning off cannot be converted to custom KVs. The none run is therefore NOT a valid thinking-off control.
GGUF contains architecture qwen35, EOS ID 248046 and a chat template. LM Studio metadata cache for this file is empty. Suspect serving/template recognition, not proven causation.
Local corpus audit: 240 training rows, 42 validation rows; zero exact shared rows and zero shared task IDs. Eleven distinct target strings overlap; this alone is not proof of leakage. No matched base-model run or checkpoint train/validation token losses were available.

## Next steps
1. Verify the actual rendered chat prompt, runtime model recognition, reasoning parser and EOS behavior; rerun this unchanged suite after fixing any serving mismatch.
2. Evaluate base and tuned checkpoints using the same runtime, quantization and settings; compute assistant-token loss on matched train and held-out families. Report validation minus train loss, not an invented overfit percentage.
3. Only then choose data cleanup or retraining. Preserve these prompts as held-out; do not add them to training.

Raw responses: basic_diagnostic_20261204-022122.json