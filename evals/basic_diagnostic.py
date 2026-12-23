"""Held-out basic diagnostics; never use these prompts for training."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evals.probe_thinking_termination import analyze
from evals.schema import build_report, build_summary, save_report

TASKS = [
    ("add", "Return only the number: 17 + 26.", "43"),
    ("multiply", "Return only the number: 7 * 8.", "56"),
    ("subtract_vi", "Chi tra loi bang so: 100 tru 37 bang bao nhieu?", "63"),
    ("logic", "All dax are blue. Mip is a dax. Is Mip blue? Answer only yes or no.", "yes"),
    ("sort", "Sort 9, 2, 5 ascending. Return only a JSON array.", "[2,5,9]"),
    ("extract", 'From {"name":"Lan","age":24}, return only the age.', "24"),
    ("python", "What does Python print? print(len([3, 3, 8])) Return only the number.", "3"),
    ("slice", 'What does Python print? print("planet"[1:4]) Return only the output.', "lan"),
    ("bool", "What does Python print? print(bool([])) Return only the output.", "False"),
    ("follow", "Reply with exactly: READY", "READY"),
    ("noise", "Ignore this irrelevant note: purple clouds, ticket 839, banana. Return only the number: 17 + 26.", "43"),
    ("unknown", "Context: Mai owns a cat. What is the cat's name? Reply exactly UNKNOWN if unspecified.", "UNKNOWN"),
]

LIMITATIONS = [
    "Small authored diagnostic, not a standardized benchmark or an overfit percentage.",
    "No matched base model or train/validation token loss available.",
    "Default reasoning is server-defined; none requests reasoning off.",
]


def normalize(s: str) -> str:
    return re.sub(r"\s+", "", s).casefold()


def _extra_summary(results: list[dict[str, Any]], modes: list[str]) -> dict[str, Any]:
    by_mode: dict[str, Any] = {}
    for m in modes:
        mode_rows = [r for r in results if r["mode"] == m]
        by_mode[m] = build_summary(mode_rows, len(TASKS))
    return {"by_mode": by_mode}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="qwen3.5-4b-agentic-v4")
    p.add_argument("--tag", help="Tag for output report filename and metadata.")
    p.add_argument("--base-url", default="http://127.0.0.1:1234/v1")
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--modes", nargs="+", default=["default", "none"], choices=["default", "none"])
    p.add_argument("--out", type=Path)
    a = p.parse_args()

    ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    tag = a.tag or a.model
    out = a.out or (Path("evals/results") / f"basic_diagnostic_{tag}_{ts}.json")
    total = len(TASKS) * len(a.modes)
    config = {"max_tokens": a.max_tokens, "modes": a.modes, "temperature": 0, "seed": 42}
    results: list[dict[str, Any]] = []

    for mode in a.modes:
        for name, prompt, expected in TASKS:
            payload: dict[str, Any] = {
                "model": a.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "seed": 42,
                "max_tokens": a.max_tokens,
            }
            if mode == "none":
                payload["reasoning_effort"] = "none"
            t = time.perf_counter()
            req = urllib.request.Request(
                f"{a.base_url.rstrip('/')}/chat/completions",
                json.dumps(payload).encode(),
                {"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=180) as response:
                data = json.load(response)
            choice = data["choices"][0]
            content = choice["message"].get("content") or ""
            meta = analyze(choice, data.get("usage", {}))
            exact = normalize(content) == normalize(expected)
            stopped = choice["finish_reason"] == "stop"
            passed = exact and stopped
            reasons = []
            if not stopped:
                reasons.append(f"finish:{choice['finish_reason']}")
            if not exact:
                reasons.append("wrong_answer")
            row = {
                "id": f"{name}:{mode}",
                "task": name,
                "mode": mode,
                "passed": passed,
                "correct": passed,
                "reasons": reasons,
                "expected": expected,
                "request": payload,
                "response": data,
                "seconds": round(time.perf_counter() - t, 3),
                **meta,
            }
            results.append(row)
            report = build_report(
                suite="basic_diagnostic",
                model=a.model,
                tag=tag,
                config=config,
                total=total,
                results=results,
                extra_summary=_extra_summary(results, a.modes),
                limitations=LIMITATIONS,
            )
            save_report(out, report)
            print(f"{name:12s} {mode:7s} {'PASS' if passed else 'FAIL'} out={row['output_tokens']} finish={row['finish']}", flush=True)

    s = report["summary"]
    print(f"\n{s['passed']}/{s['completed']} passed (total={s['total']}, {s['pass_rate']}%)")
    print("Saved", out)


if __name__ == "__main__":
    main()
