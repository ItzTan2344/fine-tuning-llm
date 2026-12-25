"""Prepare and smoke-test Qwen3.5 v4 turn supervision."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from time import perf_counter
from collections import Counter
from pathlib import Path

BASE = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
THINK_CLOSE = "</think>"
TOOL_CALL = "<tool_call>"
END = "<|im_end|>"


def smoke_turns() -> list[dict]:
    tools = [
        {"type": "function", "function": {"name": name, "description": description,
         "parameters": {"type": "object", "properties": {arg: {"type": "string"}}, "required": [arg]}}}
        for name, description, arg in (
            ("read_file", "Read a workspace file", "path"),
            ("run_command", "Run a workspace command", "command"),
        )
    ]
    history = [{"role": "user", "content": "Check that normalize.py strips surrounding whitespace."}]
    for path, note, result in (
        ("normalize.py", "Inspect the implementation first.", "def normalize(text):\n    return text.strip()"),
        ("test_normalize.py", "Check that the test covers whitespace on both sides.",
         "from normalize import normalize\nassert normalize(' x ') == 'x'"),
    ):
        history.extend([
            {"role": "assistant", "content": "", "reasoning_content": note,
             "tool_calls": [{"function": {"name": "read_file", "arguments": {"path": path}}}]},
            {"role": "tool", "content": result},
        ])
    call = {"role": "assistant", "content": "",
            "reasoning_content": "Executing the assertion checks the behavior in the current workspace.",
            "tool_calls": [{"function": {"name": "run_command", "arguments": {"command": "python test_normalize.py"}}}]}
    return [
        {"mode": "kept", "history": history, "target": call, "tools": tools},
        {"mode": "dropped", "history": history, "target": call, "tools": tools},
        {"mode": "direct", "history": history, "target": {**call, "reasoning_content": ""}, "tools": tools},
        {"mode": "dropped", "history": [*history, call, {"role": "tool", "content": "Exit code 0."}],
         "target": {"role": "assistant", "reasoning_content": "The assertion exited successfully.",
                    "content": "`python test_normalize.py` passed."}, "tools": tools},
    ]


def installed_packages() -> list[str]:
    from importlib.metadata import distributions
    return sorted(f"{d.metadata['Name']}=={d.version}" for d in distributions())


def finalize_gguf(search_dirs: list[Path], name: str, quant: str) -> Path:
    """Rename Unsloth's exported quant to <name>.<QUANT>.gguf and write a sha256sum file beside it."""
    tag = quant.upper()
    # Unsloth's output folder and file names differ between versions, so search for the quant.
    found = [g for d in search_dirs if d.is_dir() for g in d.rglob("*.gguf") if tag in g.name.upper()]
    if len(found) != 1:
        raise RuntimeError(f"Expected one {tag} GGUF in {search_dirs}, found {found}")
    target = found[0].with_name(f"{name}.{tag}.gguf")
    found[0].rename(target)
    digest = hashlib.sha256()
    with target.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    target.with_name(target.name + ".sha256").write_text(f"{digest.hexdigest()}  {target.name}\n", encoding="utf-8")
    return target


def encode_turn(row, tokenizer, max_length: int) -> dict:
    mode, target = row["mode"], row["target"]
    if mode not in {"kept", "dropped", "direct"} or target.get("role") != "assistant":
        raise ValueError("Expected a supported mode and one assistant target")
    thinking = mode != "direct"
    reasoning = target.get("reasoning_content", "").strip()
    if bool(reasoning) != thinking or any(marker in reasoning for marker in ("<think>", THINK_CLOSE, TOOL_CALL, END)):
        raise ValueError("Invalid target reasoning for mode")
    calls = target.get("tool_calls") or []
    content = (target.get("content") or "").strip()
    if not (calls or content) or any(marker in content for marker in ("<think>", THINK_CLOSE, TOOL_CALL, END)):
        raise ValueError("Expected visible text or a structured tool call")
    history = [dict(message) for message in row["history"]]
    if mode != "kept":
        for message in history:
            if message["role"] == "assistant":
                message["reasoning_content"] = ""

    options = {"tools": row.get("tools"), "enable_thinking": thinking, "tokenize": False}
    prefix = tokenizer.apply_chat_template(history, add_generation_prompt=True, **options)
    rendered = tokenizer.apply_chat_template([*history, target], add_generation_prompt=False, **options).rstrip("\n")
    if not rendered.startswith(prefix) or not rendered.endswith(END):
        raise ValueError("Template did not preserve the generation prefix and assistant terminator")
    completion = rendered[len(prefix):]
    if completion.count(THINK_CLOSE) != int(thinking) or completion.count(TOOL_CALL) != len(calls):
        raise ValueError("Wrong reasoning or tool markers in completion")
    if thinking and calls and completion.index(THINK_CLOSE) > completion.index(TOOL_CALL):
        raise ValueError("Tool call starts inside reasoning")

    ids = tokenizer.encode(rendered, add_special_tokens=False)
    if len(ids) > max_length:
        raise ValueError(f"Example length {len(ids)} exceeds token limit {max_length}")
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    if ids[:len(prefix_ids)] != prefix_ids:
        raise ValueError("Tokenization changed across the prompt/completion boundary")
    supervised = ids[len(prefix_ids):]
    close_id = tokenizer.convert_tokens_to_ids(THINK_CLOSE)
    if supervised.count(close_id) != int(thinking) or supervised[-1] != tokenizer.convert_tokens_to_ids(END):
        raise ValueError("Wrong closing or end token in supervised labels")
    # Per-row budget: short questions must close </think> within a few dozen tokens.
    budget = row.get("max_reasoning_tokens")
    if budget is not None and not thinking:
        raise ValueError("max_reasoning_tokens is set on a turn without thinking")
    if budget is not None and supervised.index(close_id) > budget:
        raise ValueError(f"Reasoning uses {supervised.index(close_id)} tokens, over its budget of {budget}")
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": [-100] * len(prefix_ids) + supervised}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Curated turn JSONL. Omit for a smoke test with synthetic fixtures.")
    parser.add_argument("--validation", type=Path, help="Held-out turn JSONL for loss evaluation.")
    parser.add_argument("--out-dir", type=Path, default=Path("out/qwen35-v4-smoke"))
    parser.add_argument("--template", type=Path, help="Exact deployment template if different from the pinned base.")
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--epochs", type=float, default=1.0, help="Number of training epochs (ignored if --max-steps is set).")
    parser.add_argument("--lr", type=float, default=6e-5, help="Peak AdamW learning rate.")
    parser.add_argument("--preflight", action="store_true", help="Render and check labels without loading model weights.")
    parser.add_argument("--gguf-name", help="Export a GGUF after training, e.g. qwen3.5-4b-agentic-v5.")
    parser.add_argument("--gguf-quant", default="q4_k_m", help="Unsloth quantization method for --gguf-name.")
    parser.add_argument("--l2", type=float, default=0.0, help="Weight of the summed squared LoRA weights added to the loss.")
    parser.add_argument("--l0", type=float, default=0.0, help="Weight of the mean open probability of hard-concrete gates on LoRA ranks.")
    parser.add_argument("--l0-init-keep", type=float, default=0.9, help="Initial gate keep probability.")
    parser.add_argument("--load-in-4bit", action="store_true", help="Use 4-bit QLoRA + adamw_8bit for 15-16 GB GPUs such as T4.")
    parser.add_argument("--fp32", action="store_true", help="Use FP32 compute instead of BF16 (auto-enabled on GPUs without native BF16; Qwen3.5 overflows in FP16).")
    args = parser.parse_args()
    if args.l2 < 0 or args.l0 < 0 or not 0 < args.l0_init_keep < 1:
        parser.error("--l2 and --l0 must be >= 0 and --l0-init-keep must be in (0, 1)")
    if args.epochs <= 0 or args.lr <= 0:
        parser.error("--epochs and --lr must be > 0")

    if not args.preflight:
        from unsloth import FastModel

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
    if args.template:
        tokenizer.chat_template = args.template.read_bytes().decode("utf-8")
    if args.data:
        with args.data.open(encoding="utf-8") as source:
            rows = [json.loads(line) for line in source if line.strip()]
    else:
        rows = smoke_turns()
        # Exercise near-cap memory on a tool result in each smoke example.
        for row in rows:
            row["history"] = [dict(message) for message in row["history"]]
            base_length = len(encode_turn(row, tokenizer, args.max_length)["input_ids"])
            row["history"][2]["content"] += "\n# fixture" * max(0, (args.max_length - base_length - 64) // 3)

    def encode_rows(source, path):
        encoded = []
        for number, row in enumerate(source, start=1):
            try:
                encoded.append(encode_turn(row, tokenizer, args.max_length))
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Invalid turn {number} in {path}: {error}") from error
        if not encoded:
            raise ValueError(f"No turns in {path}")
        return encoded

    samples = encode_rows(rows, args.data or "smoke fixtures")
    validation = None
    if args.validation:
        with args.validation.open(encoding="utf-8") as source:
            validation_rows = [json.loads(line) for line in source if line.strip()]
        validation = {
            mode: encode_rows([row for row in validation_rows if row["mode"] == mode], args.validation)
            for mode in ("kept", "dropped", "direct")
        }
    counts = dict(Counter(row["mode"] for row in rows))
    if set(counts) != {"kept", "dropped", "direct"}:
        raise ValueError("Expected examples for all three modes")
    grad_accum = 8 if args.data else 4
    est_steps = args.max_steps if args.max_steps is not None else (
        math.ceil(len(samples) / grad_accum * args.epochs) if args.data else 8
    )
    manifest = {
        "model": BASE, "revision": REVISION, "data": str(args.data) if args.data else "smoke fixtures",
        "template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
        "turns_by_mode": counts, "max_input_tokens": max(len(s["input_ids"]) for s in samples),
        "training": {"epochs": args.epochs, "learning_rate": args.lr, "grad_accum": grad_accum,
                     "estimated_optimizer_steps": est_steps, "load_in_4bit": args.load_in_4bit},
        "regularization": {"l2": args.l2, "l0": args.l0, "l0_init_keep": args.l0_init_keep if args.l0 else None},
        "validation_turns_by_mode": {mode: len(group) for mode, group in (validation or {}).items()},
        "input_tokens": sum(len(s["input_ids"]) for s in samples),
        "supervised_tokens_by_mode": {
            mode: sum(sum(label != -100 for label in s["labels"]) for r, s in zip(rows, samples) if r["mode"] == mode)
            for mode in counts
        },
    }
    print(json.dumps(manifest, indent=2), flush=True)
    if args.preflight:
        return

    import torch
    from transformers import Trainer, TrainerCallback, TrainingArguments, default_data_collator

    if not torch.cuda.is_available():
        raise RuntimeError("Training requires a CUDA GPU")
    native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    use_fp32 = args.fp32 or not native_bf16
    model_dtype = torch.float32 if use_fp32 else torch.bfloat16
    optim_name = "adamw_8bit" if args.load_in_4bit else "adamw_torch"
    manifest["training"]["dtype"] = "fp32" if use_fp32 else "bf16"
    manifest["training"]["optim"] = optim_name
    for sample in samples[:4]:
        if default_data_collator([sample])["labels"][0].tolist() != sample["labels"]:
            raise RuntimeError("Batch collation changed the audited labels")

    model, _ = FastModel.from_pretrained(
        model_name=BASE, revision=REVISION, max_seq_length=args.max_length,
        dtype=model_dtype, load_in_4bit=args.load_in_4bit, full_finetuning=False,
    )
    model = FastModel.get_peft_model(
        model, finetune_vision_layers=False, finetune_language_layers=True,
        finetune_attention_modules=True, finetune_mlp_modules=True,
        r=32, lora_alpha=32, lora_dropout=0, bias="none",
        use_gradient_checkpointing="unsloth", random_state=3407,
    )
    gates = []
    if args.l0:
        from regularizers import attach_l0_gates, check_gates_used
        gates = attach_l0_gates(model, args.l0_init_keep)
        # Fused LoRA kernels can skip lora_A.forward; fail fast instead of training ungated.
        check_gates_used(model, gates, torch.tensor([samples[0]["input_ids"][:64]], device=model.device))
    max_steps = args.max_steps if args.max_steps is not None else (-1 if args.data else 8)

    class StepTiming(TrainerCallback):
        def on_step_begin(self, args, state, control, **kwargs):
            torch.cuda.synchronize()
            self.started = perf_counter()

        def on_step_end(self, args, state, control, **kwargs):
            torch.cuda.synchronize()
            print(f"step={state.global_step} step_seconds={perf_counter() - self.started:.2f}", flush=True)

    from regularizers import fold_gates_into_adapter, gate_stats, l0_penalty, l2_penalty

    class RegularizedTrainer(Trainer):
        reg_logs: dict = {}

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            if model.training:
                for _, gate in gates:
                    gate.resample()  # one noise draw per micro-batch, reused by checkpoint recompute
            result = super().compute_loss(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)
            if not model.training or not (args.l2 or args.l0):
                return result  # eval loss stays comparable with v4
            loss, outputs = result if return_outputs else (result, None)
            self.reg_logs = {**self.reg_logs, "ce_loss": float(loss.detach())}
            penalty = 0.0
            if args.l2:
                l2 = l2_penalty(model)
                penalty = penalty + args.l2 * l2
                self.reg_logs = {**self.reg_logs, "l2_sum_sq": l2.item()}
            if gates:
                l0 = l0_penalty(gates)
                penalty = penalty + args.l0 * l0
                self.reg_logs = {**self.reg_logs, "l0_expected_open": l0.item()}
            # Trainer divides the loss by accumulation steps only in this case; otherwise do it here,
            # so each optimizer step adds exactly l2*R2 + l0*R0.
            if self.model_accepts_loss_kwargs and num_items_in_batch is not None:
                # The last step of an epoch can have fewer micro-batches; Trainer tracks the real count.
                penalty = penalty / getattr(self, "current_gradient_accumulation_steps", self.args.gradient_accumulation_steps)
            self.reg_logs = {**self.reg_logs, "reg_penalty": float(penalty)}
            loss = loss + penalty
            return (loss, outputs) if return_outputs else loss

        def log(self, logs, *rest, **kwargs):
            if "loss" in logs:
                logs = {**logs, **self.reg_logs, **(gate_stats(gates) if gates else {})}
            super().log(logs, *rest, **kwargs)

        def save_model(self, output_dir=None, _internal_call=False):
            super().save_model(output_dir, _internal_call)
            if gates and self.args.should_save:
                # shortcut: gates are not checkpointed, so resuming an L0 run restarts its gates; rerun instead.
                fold_gates_into_adapter(Path(output_dir or self.args.output_dir), gates)

    trainer = RegularizedTrainer(
        model=model, processing_class=tokenizer, train_dataset=samples, data_collator=default_data_collator,
        eval_dataset=validation,
        callbacks=[] if args.data else [StepTiming()],
        args=TrainingArguments(
            output_dir=str(args.out_dir), per_device_train_batch_size=1, gradient_accumulation_steps=grad_accum,
            per_device_eval_batch_size=1, prediction_loss_only=True,
            bf16=not use_fp32, fp16=False, learning_rate=args.lr, optim=optim_name, num_train_epochs=args.epochs,
            max_steps=max_steps, save_strategy="steps" if args.data else "no", save_steps=50,
            save_total_limit=3, logging_steps=1, logging_nan_inf_filter=False, warmup_steps=0.05, seed=3407, report_to="none",
        ),
    )
    if validation:
        trainer.save_metrics("base", trainer.evaluate(metric_key_prefix="base"))
    result = trainer.train()
    if not math.isfinite(result.training_loss):
        raise RuntimeError("Training loss is non-finite")
    trainer.save_metrics("train", {**result.metrics, "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated() / 2**30})
    trainer.save_model(str(args.out_dir / "adapter"))
    if validation:
        trainer.save_metrics("pilot", trainer.evaluate(metric_key_prefix="pilot"))
    packages = installed_packages()
    (args.out_dir / "packages.txt").write_text("\n".join(packages) + "\n", encoding="utf-8")
    versions = {p.split("==")[0].lower(): p.split("==")[1] for p in packages}
    manifest["packages"] = {k: versions.get(k) for k in ("unsloth", "unsloth_zoo", "torch", "transformers", "peft", "trl")}
    if args.gguf_name:
        if gates:
            from regularizers import fold_gates_into_model
            fold_gates_into_model(model, gates)  # the merge reads lora_A directly, so bake the gates in first
            gates = []
        gguf_dir = args.out_dir / "gguf"
        model.save_pretrained_gguf(str(gguf_dir), tokenizer, quantization_method=args.gguf_quant)
        gguf = finalize_gguf([gguf_dir, args.out_dir / "gguf_gguf"], args.gguf_name, args.gguf_quant)
        manifest["gguf"] = {"file": gguf.name, "quant": args.gguf_quant,
                            "sha256": gguf.with_name(gguf.name + ".sha256").read_text().split()[0]}
        print(f"Exported GGUF: {gguf} ({gguf.stat().st_size / 1e9:.2f} GB)", flush=True)
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
