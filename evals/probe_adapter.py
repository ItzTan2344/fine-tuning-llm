"""Compare raw next tool calls from stock Qwen and the v4 pilot adapter."""

import argparse
import json
import re
import sys
from contextlib import nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evals.schema import build_report, save_report
from training.train_qwen35 import BASE, REVISION, THINK_CLOSE, TOOL_CALL, encode_turn

CALL = re.compile(r"<tool_call>\s*<function=(\w+)>\s*<parameter=(\w+)>\s*(.*?)\s*</parameter>\s*</function>\s*</tool_call>", re.DOTALL)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--compare-adapter", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from unsloth import FastModel
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
    model, _ = FastModel.from_pretrained(model_name=BASE, revision=REVISION, max_seq_length=4096,
                                         dtype=torch.bfloat16, load_in_4bit=False, full_finetuning=False)
    model = PeftModel.from_pretrained(model, str(args.adapter), adapter_name="v4")
    checkpoints = ["stock", "v4"]
    if args.compare_adapter:
        model.load_adapter(str(args.compare_adapter), adapter_name="pilot")
        checkpoints.insert(1, "pilot")
    FastModel.for_inference(model)
    with args.validation.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()]

    probes = []
    for row in rows:
        history = row["history"]
        calls = row["target"].get("tool_calls", [])
        if not calls or len(history) < 3:
            continue
        function = calls[0]["function"]["name"]
        if function == "run_command" and history[-1]["content"].startswith("Updated "):
            probes.append(row)
        if function == "read_file" and history[-3]["content"].startswith("Updated "):
            probes.append(row)
    if not probes:
        raise ValueError("No held-out verification turns found")
    results = []
    for row in probes:
        for mode in ("direct", "kept", "dropped"):
            target = {**row["target"], "reasoning_content": "" if mode == "direct" else "Use the last tool result to choose the next action."}
            sample = encode_turn({**row, "mode": mode, "target": target}, tokenizer, 4096)
            prefix_length = sum(label == -100 for label in sample["labels"])
            ids = torch.tensor([sample["input_ids"][:prefix_length]], device=model.device)
            for checkpoint in checkpoints:
                if checkpoint != "stock":
                    model.set_adapter(checkpoint)
                with (model.disable_adapter() if checkpoint == "stock" else nullcontext()), torch.inference_mode():
                    output = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=384, do_sample=False)
                generated = tokenizer.decode(output[0, prefix_length:], skip_special_tokens=False)
                reasoning_closed = mode == "direct" or THINK_CLOSE in generated
                visible = generated if mode == "direct" else generated.partition(THINK_CLOSE)[2]
                tool = CALL.search(visible)
                function = target["tool_calls"][0]["function"]
                arg, expected = next(iter(function["arguments"].items()))
                expected_call = bool(tool and tool.groups() == (function["name"], arg, expected))
                tool_inside = mode != "direct" and TOOL_CALL in generated.partition(THINK_CLOSE)[0]
                reasons = []
                if not reasoning_closed:
                    reasons.append("unclosed_thinking")
                if not tool:
                    reasons.append("no_visible_tool_call")
                elif not expected_call:
                    reasons.append("wrong_tool_or_args")
                if tool_inside:
                    reasons.append("tool_inside_thinking")
                results.append({"id": f"{row['task_id']}:{mode}:{checkpoint}", "task": row["task_id"],
                                "mode": mode, "model": checkpoint, "passed": len(reasons) == 0, "reasons": reasons,
                                "closed": reasoning_closed, "visible_call": bool(tool),
                                "expected_tool": function["name"],
                                "expected_call": expected_call,
                                "tool_inside_thinking": tool_inside,
                                "generated_tokens": output.shape[-1] - prefix_length})
                print(json.dumps(results[-1]), flush=True)
    total = len(probes) * 3 * len(checkpoints)
    report = build_report(
        suite="probe_adapter",
        model=",".join(checkpoints),
        tag=args.out.stem,
        config={"checkpoints": checkpoints, "validation": args.validation.as_posix()},
        total=total,
        results=results,
    )
    save_report(args.out, report)


if __name__ == "__main__":
    main()
