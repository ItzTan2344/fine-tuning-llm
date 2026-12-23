"""Standalone Gemma 3 4B agentic coding SFT + GGUF export script for CKEY RTX 3090 (24 GB).

Runs full-dataset (2,853 examples), MAX_SEQ_LENGTH=8192, native bf16, packing=True, 2 epochs,
and exports Q4_K_M + Q5_K_M GGUFs ready to scp back to LM Studio.

Usage:
    python train_ckey.py --data-dir /root/work/data --out-dir /root/work/out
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
from unsloth.chat_templates import get_chat_template, train_on_responses_only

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


def to_gemma3_messages(raw_messages: list[dict]) -> list[dict]:
    system_prefix = ""
    out: list[dict] = []
    for m in raw_messages:
        role = m["role"]
        content = m["content"].strip()
        if role == "system":
            system_prefix = content
            continue
        if role == "tool":
            role = "user"
            content = f"<tool_response>\n{content}\n</tool_response>"
        if role == "user" and not out and system_prefix:
            content = f"{system_prefix}\n\n{content}"
        if out and out[-1]["role"] == role:
            out[-1]["content"] += "\n\n" + content
        else:
            out.append({"role": role, "content": content})
    return out


def load_jsonl_dataset(path: Path, tokenizer) -> Dataset:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            msgs = to_gemma3_messages(obj["messages"])
            text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            if text.startswith("<bos>"):
                text = text[len("<bos>") :]
            rows.append({"text": text})
    return Dataset.from_list(rows)


def quick_eval(model, tokenizer, label: str) -> None:
    FastModel.for_inference(model)
    valid = 0
    tot_tokens = 0
    for p in SANITY_PROMPTS:
        msgs = [{"role": "user", "content": SYSTEM_HINT + "\n\n" + p}]
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer([text], return_tensors="pt").to(model.device)
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=160, do_sample=False)
        gen = out[0, inputs["input_ids"].shape[1] :]
        tot_tokens += int(gen.shape[0])
        ans = tokenizer.decode(gen, skip_special_tokens=True)
        ok = bool(TOOL_RE.search(ans))
        valid += int(ok)
        print(f"[{label}] ok={ok} ({len(gen)} tok) -> {ans[:180]!r}")
    print(f"=== {label}: valid_tool_calls={valid}/{len(SANITY_PROMPTS)} | avg_out_tok={tot_tokens/len(SANITY_PROMPTS):.1f} ===")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("/root/work/data"))
    ap.add_argument("--out-dir", type=Path, default=Path("/root/work/out"))
    ap.add_argument("--model-name", type=str, default="unsloth/gemma-3-4b-it")
    ap.add_argument("--max-seq-length", type=int, default=8192)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=16)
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
    tokenizer = get_chat_template(tokenizer, chat_template="gemma-3")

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
            fp16=False,
            bf16=torch.cuda.is_bf16_supported(),
            logging_steps=10,
            save_steps=100,
            save_total_limit=3,
            optim="adamw_8bit",
            weight_decay=0.01,
            report_to="none",
            seed=3407,
        ),
    )

    trainer = train_on_responses_only(
        trainer,
        instruction_part="<start_of_turn>user\n",
        response_part="<start_of_turn>model\n",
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
    for g in sorted(gguf_dir.rglob("*.gguf")):
        print(f"Exported GGUF: {g} ({g.stat().st_size / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
