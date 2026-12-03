"""Standalone Qwen3.5-4B agentic coding SFT + GGUF export script for CKEY RTX 3090 (24 GB).

Trains on data/processed_v3 (3,920 examples), MAX_SEQ_LENGTH=8192, LoRA r=32, native bf16,
packing=True, and exports Q4_K_M + Q5_K_M GGUFs + a DONE marker for automated download.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import unsloth  # noqa: F401 - must import before trl/transformers
import torch
from datasets import Dataset
from trl import SFTConfig, SFTTrainer
from unsloth import FastModel
from unsloth.chat_templates import train_on_responses_only

TOOL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
SANITY_PROMPTS = [
    "Stack trace points to `src/billing/tax.py:142` (KeyError: 'region'). Inspect the relevant lines.",
    "Users report a crash in `parse_jwt_header` somewhere in this repo. Find where it is defined first.",
    "Compare `src/auth.py` (lines 1-40) and `src/session.py` (lines 1-40) in one turn.",
]
SYSTEM_HINT = (
    "You are a concise, high-precision coding agent.\n"
    "Rules:\n"
    "1. Use tools efficiently: prefer grep and targeted line-range reads over reading whole files.\n"
    "2. Batch independent read/search tool calls in one turn when possible.\n"
    "3. Make minimal, surgical search/replace edits instead of rewriting entire files.\n"
    "4. Keep reasoning brief (1-2 sentences max) before tool calls.\n"
    "5. Emit tool calls strictly as:\n"
    "<tool_call>\n{\"name\": \"<tool_name>\", \"arguments\": {...}}\n</tool_call>\n"
    "Available tools: grep_search(pattern, path?), read_file(path, start_line?, end_line?), "
    "edit_file(path, target, replacement), run_command(command)."
)


def to_chatml_messages(raw_messages: list[dict]) -> list[dict]:
    """Normalize system/user/tool/assistant turns into Qwen ChatML messages."""
    out: list[dict] = []
    for m in raw_messages:
        role = m["role"]
        content = m["content"].strip()
        if not content:
            continue
        if role == "tool":
            role = "user"
            content = f"<tool_response>\n{content}\n</tool_response>"
        if out and out[-1]["role"] == role and role != "system":
            out[-1]["content"] += "\n\n" + content
        else:
            out.append({"role": role, "content": content})
    return out


def render_chatml(msgs: list[dict], tokenizer, add_generation_prompt: bool = False) -> str:
    try:
        return tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


def load_jsonl_dataset(path: Path, tokenizer) -> Dataset:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            msgs = to_chatml_messages(obj["messages"])
            text = render_chatml(msgs, tokenizer, add_generation_prompt=False)
            rows.append({"text": text})
    return Dataset.from_list(rows)


def quick_eval(model, tokenizer, label: str) -> None:
    FastModel.for_inference(model)
    text_tok = getattr(tokenizer, "tokenizer", tokenizer)
    valid = 0
    tot_tokens = 0
    for p in SANITY_PROMPTS:
        msgs = [
            {"role": "system", "content": SYSTEM_HINT},
            {"role": "user", "content": p},
        ]
        text = render_chatml(msgs, tokenizer, add_generation_prompt=True)
        inputs = text_tok([text], return_tensors="pt").to(model.device)
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=160, do_sample=False)
        gen = out[0, inputs["input_ids"].shape[1] :]
        tot_tokens += int(gen.shape[0])
        ans = text_tok.decode(gen, skip_special_tokens=True)
        ok = bool(TOOL_RE.search(ans))
        valid += int(ok)
        print(f"[{label}] ok={ok} ({len(gen)} tok) -> {ans[:180]!r}")
    print(f"=== {label}: valid_tool_calls={valid}/{len(SANITY_PROMPTS)} | avg_out_tok={tot_tokens/len(SANITY_PROMPTS):.1f} ===")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("/root/work/data_v3"))
    ap.add_argument("--out-dir", type=Path, default=Path("/root/work/out_qwen"))
    ap.add_argument("--model-name", type=str, default="unsloth/Qwen3.5-4B")
    ap.add_argument("--max-seq-length", type=int, default=8192)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--quants", nargs="+", default=["q4_k_m", "q5_k_m"])
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = FastModel.from_pretrained(
        model_name=args.model_name,
        max_seq_length=args.max_seq_length,
        load_in_4bit=True,
        load_in_8bit=False,
        full_finetuning=False,
    )

    model = FastModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0,
        bias="none",
        random_state=3407,
    )

    train_dataset = load_jsonl_dataset(args.data_dir / "train.jsonl", tokenizer)
    val_path = args.data_dir / "val.jsonl"
    val_dataset = load_jsonl_dataset(val_path, tokenizer) if val_path.exists() else None
    print(f"Loaded train={len(train_dataset)}, val={len(val_dataset) if val_dataset else 0}")
    print("Sample rendered preview:\n", train_dataset[0]["text"][:400])

    quick_eval(model, tokenizer, "BASE")

    FastModel.for_training(model)
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        args=SFTConfig(
            dataset_text_field="text",
            max_length=args.max_seq_length,
            packing=True,
            output_dir=str(args.out_dir / "checkpoints"),
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            num_train_epochs=args.epochs,
            warmup_ratio=0.05,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            fp16=not torch.cuda.is_bf16_supported(),
            bf16=torch.cuda.is_bf16_supported(),
            logging_steps=10,
            save_steps=50,
            save_total_limit=3,
            optim="adamw_8bit",
            weight_decay=0.01,
            report_to="none",
            seed=3407,
        ),
    )

    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )

    trainer.train()
    trainer.save_model(str(args.out_dir / "adapter"))
    tokenizer.save_pretrained(str(args.out_dir / "adapter"))

    quick_eval(model, tokenizer, "TUNED")

    gguf_dir = args.out_dir / "gguf"
    gguf_dir.mkdir(exist_ok=True)
    model.save_pretrained_gguf(
        str(gguf_dir),
        tokenizer,
        quantization_method=args.quants,
    )
    exported = []
    for d in (gguf_dir, args.out_dir / "gguf_gguf"):
        if d.exists():
            for g in sorted(d.rglob("*.gguf")):
                exported.append(str(g))
                print(f"Exported GGUF: {g} ({g.stat().st_size / 1e9:.2f} GB)")

    (args.out_dir / "DONE").write_text("\n".join(exported) + "\n", encoding="utf-8")
    print("ALL DONE -> wrote", args.out_dir / "DONE")


if __name__ == "__main__":
    main()
