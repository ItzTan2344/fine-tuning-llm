"""Replay one held-out LM Studio coding prompt and score first-response termination."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evals.schema import build_report, save_report


def repeated_reasoning_line(text: str) -> int:
    lines = [re.sub(r"\d+", "#", line.strip().casefold()) for line in text.splitlines() if line.strip()]
    # shortcut: catches numbered or verbatim line loops, extend if held-out failures repeat across longer spans
    return max((max(Counter(line for line in lines[i:i + 12] if len(line) > 14).values(), default=0)
                for i in range(len(lines))), default=0)


def analyze(choice: dict, usage: dict) -> dict:
    message = choice["message"]
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    visible = (message.get("content") or "").strip()
    repeats = repeated_reasoning_line(reasoning)
    finish = choice["finish_reason"]
    details = usage.get("completion_tokens_details") or {}
    return {"finish": finish, "output_tokens": usage.get("completion_tokens"),
            "reasoning_tokens": details.get("reasoning_tokens"), "reasoning_chars": len(reasoning),
            "visible_chars": len(visible), "repeat_count_in_12_lines": repeats,
            "visible_complete_without_line_loop": bool(visible) and finish == "stop" and repeats < 6}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conversation", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:1234/v1")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--repeat-penalties", type=float, nargs="+", default=[1.0, 1.1])
    parser.add_argument("--max-tokens", type=int, default=2048)
    args = parser.parse_args()

    chat = json.loads(args.conversation.read_text(encoding="utf-8"))
    first = chat["messages"][0]
    blocks = first["versions"][first["currentlySelected"]]["content"]
    prompt = "\n".join(block["text"] for block in blocks if "text" in block)
    if not prompt.strip():
        parser.error("The first user message has no text")

    settings = {"temperature": 0.1, "top_k": 64, "max_tokens": args.max_tokens}
    total = len(args.seeds) * len(args.repeat_penalties)
    results = []
    for seed in args.seeds:
        for penalty in args.repeat_penalties:
            payload = {"model": args.model, "messages": [{"role": "user", "content": prompt}],
                       "seed": seed, "repeat_penalty": penalty, **settings}
            request = urllib.request.Request(args.base_url.rstrip("/") + "/chat/completions",
                                             json.dumps(payload).encode(), {"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=120) as response:
                data = json.load(response)
            metrics = analyze(data["choices"][0], data["usage"])
            passed = bool(metrics["visible_complete_without_line_loop"])
            reasons = []
            if metrics["finish"] != "stop":
                reasons.append(f"finish:{metrics['finish']}")
            if not metrics["visible_chars"]:
                reasons.append("empty_visible")
            if metrics["repeat_count_in_12_lines"] >= 6:
                reasons.append(f"line_loop:{metrics['repeat_count_in_12_lines']}")
            result = {
                "id": f"seed{seed}_rp{penalty}",
                "seed": seed,
                "repeat_penalty": penalty,
                "passed": passed,
                "reasons": reasons,
                **metrics,
            }
            results.append(result)
            print(json.dumps(result), flush=True)

    report = build_report(
        suite="probe_thinking_termination",
        model=args.model,
        tag=args.out.stem,
        config={"seeds": args.seeds, "repeat_penalties": args.repeat_penalties, **settings},
        total=total,
        results=results,
        prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
        settings=settings,
    )
    save_report(args.out, report)


if __name__ == "__main__":
    main()
