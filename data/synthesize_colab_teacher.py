"""Optional $0 open-weight teacher synthesis script for Colab Pro (L4 24GB / A100 40GB).

Uses an Apache-2.0 open-weight coding teacher (e.g. Qwen/Qwen2.5-Coder-14B-Instruct in 4-bit)
to generate token-efficient, surgical-edit agentic trajectories in our exact `<tool_call>` schema.
Output JSONL can be passed directly into `data/build_dataset.py --synthetic-jsonl ...`.

Run inside Colab Pro:
    python synthesize_colab_teacher.py --out /content/drive/MyDrive/local-model-experimenting/data/synthetic_teacher.jsonl --count 200
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

TEACHER_PROMPT = """Generate ONE realistic, concise multi-turn coding-agent trajectory as a JSON array of messages.
Roles allowed: "user", "assistant", "tool".
Rules:
- The user reports a specific bug, test failure, or small feature request in a realistic Python/JS/TS codebase.
- The assistant MUST use targeted tools (`grep_search`, `read_file` with `start_line`/`end_line`, `edit_file` with minimal `target`/`replacement`, `run_command` with quiet test flags).
- Each assistant turn before a tool call must have at most 1 short sentence of reasoning (or none), followed by:
  <tool_call>
  {"name": "...", "arguments": {...}}
  </tool_call>
- Include at least one tool-call -> tool-output -> edit_file -> run_command -> concise final summary loop.
- Return ONLY the raw JSON array (no markdown fences).

Scenario seed: {scenario}
"""

SCENARIO_SEEDS = [
    "Off-by-one pagination bug in a FastAPI list endpoint; stack trace points to a specific line.",
    "Null/None dereference in a webhook payload parser when an optional nested field is missing.",
    "Race condition or stale cache key in an in-memory TTL cache; unit test fails with AssertionError.",
    "CLI flag parser ignores a default value when an empty string is passed; fix and re-run targeted pytest.",
    "Two files define duplicate timeout constants; user asks to grep, read both in parallel, and unify them.",
    "Regex in a log/CSV sanitizer fails on escaped quotes; reproduce with pytest, apply minimal edit, verify.",
    "SQLite query builder misses parameterized binding on a filter clause; locate with grep and fix surgically.",
    "Retry backoff helper sleeps exponentially without a max cap; inspect line range, add cap, run unit tests.",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-14B-Instruct")
    parser.add_argument("--out", type=Path, default=Path("synthetic_teacher.jsonl"))
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=bnb, device_map="auto")

    rng = random.Random(args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    written = 0

    with args.out.open("a", encoding="utf-8") as f:
        for i in range(args.count):
            scenario = SCENARIO_SEEDS[i % len(SCENARIO_SEEDS)]
            prompt = TEACHER_PROMPT.format(scenario=scenario)
            msgs = [{"role": "user", "content": prompt}]
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = tok(text, return_tensors="pt").to(model.device)
            with torch.inference_mode():
                out = model.generate(
                    **inputs,
                    max_new_tokens=900,
                    temperature=0.7,
                    top_p=0.9,
                    do_sample=True,
                    pad_token_id=tok.eos_token_id,
                )
            gen = tok.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            if gen.startswith("```"):
                gen = gen.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
            try:
                parsed = json.loads(gen)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, list) and len(parsed) >= 4 and all(isinstance(m, dict) and "role" in m and "content" in m for m in parsed):
                f.write(json.dumps({"messages": parsed}, ensure_ascii=False) + "\n")
                f.flush()
                written += 1
            if (i + 1) % 10 == 0:
                print(f"[{i+1}/{args.count}] valid={written}", flush=True)

    print(f"Done: wrote {written} trajectories to {args.out}")


if __name__ == "__main__":
    main()
