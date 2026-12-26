"""Zero-dependency eval harness for LM Studio (OpenAI-compatible API).

Measures:
- Tool-call schema validity
- Task correctness (expected tools, required args, surgical edit content, direct answers)
- Token efficiency (output token budget adherence + avg prompt/completion tokens)
- Throughput (tokens/sec)

Usage:
    python evals/run_eval.py --model gemma-3-4b-it --tag baseline
    python evals/run_eval.py --dry-run
    python evals/run_eval.py --compare evals/results/baseline.json evals/results/v1.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.schema import COMPACT_SYSTEM_PROMPT, CORE_TOOLS, estimate_tokens, parse_tool_calls
from evals.schema import build_report, normalize_report, save_report


def load_tasks(path: Path) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                tasks.append(json.loads(line))
    return tasks


def format_messages_for_api(
    turns: list[dict[str, Any]],
    *,
    system_prompt: str,
    tools: list[dict[str, Any]],
    inline_tools: bool,
) -> list[dict[str, Any]]:
    """Format task turns for either inline-JSON (Gemma 3 legacy) or native OpenAI `tools`."""
    system_content = system_prompt
    if inline_tools:
        system_content += "\n\nAvailable tools:\n" + json.dumps(tools, ensure_ascii=False)
    messages: list[dict[str, Any]] = [{"role": "system", "content": system_content}]
    pending_call_ids: list[str] = []
    call_counter = 0

    for m in turns:
        role = m["role"]
        content = m.get("content") or ""
        if inline_tools:
            if role == "tool":
                messages.append({"role": "user", "content": f"<tool_response>\n{content}\n</tool_response>"})
            else:
                messages.append(m)
            continue

        if role == "assistant" and not m.get("tool_calls"):
            parsed = parse_tool_calls(content)
            if parsed:
                tool_calls = []
                for c in parsed:
                    call_counter += 1
                    cid = f"call_{call_counter}"
                    pending_call_ids.append(cid)
                    tool_calls.append({
                        "id": cid,
                        "type": "function",
                        "function": {
                            "name": c["name"],
                            "arguments": json.dumps(c["arguments"], ensure_ascii=False),
                        },
                    })
                messages.append({"role": "assistant", "content": "", "tool_calls": tool_calls})
                continue
        if role == "tool" and not m.get("tool_call_id"):
            cid = pending_call_ids.pop(0) if pending_call_ids else f"call_{call_counter + 1}"
            messages.append({"role": "tool", "tool_call_id": cid, "content": content})
            continue
        messages.append(m)
    return messages


def build_request_messages(task: dict[str, Any], inline_tools: bool) -> list[dict[str, Any]]:
    return format_messages_for_api(
        task["messages"],
        system_prompt=COMPACT_SYSTEM_PROMPT,
        tools=CORE_TOOLS,
        inline_tools=inline_tools,
    )


REASONING_EFFORT = None


def call_openai_chat(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    inline_tools: bool,
    max_tokens: int,
    temperature: float,
    api_key: str,
    timeout: int,
) -> tuple[str, list[dict[str, Any]], dict[str, int], float]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if not inline_tools:
        payload["tools"] = CORE_TOOLS
    if REASONING_EFFORT:
        payload["reasoning_effort"] = REASONING_EFFORT  # LM Studio ignores enable_thinking=false; "none" works

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed = time.perf_counter() - t0

    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    native_calls: list[dict[str, Any]] = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function", {})
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        if isinstance(fn.get("name"), str) and isinstance(args, dict):
            native_calls.append({"name": fn["name"], "arguments": args})

    parsed_calls = native_calls if native_calls else parse_tool_calls(content)
    usage = data.get("usage") or {}
    return content, parsed_calls, usage, elapsed


def score_task(
    task: dict[str, Any],
    content: str,
    calls: list[dict[str, Any]],
    completion_tokens: int,
) -> dict[str, Any]:
    expect = task["expect"]
    expected_tools: list[str] = expect.get("tool_names", [])
    reasons: list[str] = []

    if expected_tools:
        schema_ok = len(calls) > 0
        if not schema_ok:
            reasons.append("missing_tool_call")
    else:
        schema_ok = len(calls) == 0
        if not schema_ok:
            reasons.append("unexpected_tool_call")

    task_ok = schema_ok
    if expected_tools and calls:
        actual_names = [c["name"] for c in calls]
        min_calls = expect.get("min_calls", len(expected_tools))
        if len(calls) < min_calls:
            task_ok = False
            reasons.append(f"expected>={min_calls}_calls_got_{len(calls)}")
        for exp_name in expected_tools:
            if exp_name not in actual_names:
                task_ok = False
                reasons.append(f"missing_tool:{exp_name}")

        first_args = calls[0].get("arguments", {})
        for req_arg in expect.get("require_args", []):
            if req_arg not in first_args or first_args[req_arg] is None:
                task_ok = False
                reasons.append(f"missing_arg:{req_arg}")

        for k, needle in expect.get("arg_contains", {}).items():
            val = str(first_args.get(k, ""))
            if needle.lower() not in val.lower():
                task_ok = False
                reasons.append(f"arg_{k}_missing:{needle}")

    if not expected_tools and expect.get("answer_contains_any"):
        low = content.lower()
        if not any(tok.lower() in low for tok in expect["answer_contains_any"]):
            task_ok = False
            reasons.append("answer_missing_expected_content")

    max_out = expect.get("max_output_tokens", 256)
    token_budget_ok = completion_tokens <= max_out

    return {
        "id": task["id"],
        "category": task["category"],
        "passed": task_ok,
        "schema_ok": schema_ok,
        "task_ok": task_ok,
        "token_budget_ok": token_budget_ok,
        "completion_tokens": completion_tokens,
        "max_output_tokens": max_out,
        "reasons": reasons,
        "calls": calls,
        "content_preview": content[:300],
    }


def _run_eval_extra_summary(
    results: list[dict[str, Any]],
    total_prompt: int,
    total_completion: int,
    total_elapsed: float,
) -> dict[str, Any]:
    n = len(results)
    if not n:
        return {}
    schema_passed = sum(1 for r in results if r["schema_ok"])
    budget_passed = sum(1 for r in results if r["token_budget_ok"])
    return {
        "schema_passed": schema_passed,
        "schema_pass_rate": round(100.0 * schema_passed / n, 2),
        "token_budget_passed": budget_passed,
        "token_budget_pass_rate": round(100.0 * budget_passed / n, 2),
        "avg_prompt_tokens": round(total_prompt / n, 2),
        "avg_completion_tokens": round(total_completion / n, 2),
        "avg_tok_per_sec": round(total_completion / max(total_elapsed, 1e-6), 2),
    }


def compare_reports(path_a: Path, path_b: Path) -> None:
    a = normalize_report(path_a)
    b = normalize_report(path_b)
    sa, sb = a["summary"], b["summary"]
    print(f"Compare: {path_a.name} -> {path_b.name}")
    print(f"  {'passed/completed':24s}: {sa['passed']}/{sa['completed']} (total={sa['total']}) -> {sb['passed']}/{sb['completed']} (total={sb['total']})")
    for key in [
        "pass_rate",
        "schema_pass_rate",
        "token_budget_pass_rate",
        "avg_prompt_tokens",
        "avg_completion_tokens",
        "avg_tok_per_sec",
    ]:
        if key in sa or key in sb:
            va, vb = sa.get(key, 0), sb.get(key, 0)
            delta = vb - va
            print(f"  {key:24s}: {va:8.2f} -> {vb:8.2f} ({delta:+.2f})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run agentic coding evals against LM Studio.")
    parser.add_argument("--tasks", type=Path, default=Path("evals/tasks/standard.jsonl"))
    parser.add_argument("--base-url", type=str, default="http://localhost:1234/v1")
    parser.add_argument("--model", type=str, default="gemma-3-4b-it")
    parser.add_argument("--api-key", type=str, default="lm-studio")
    parser.add_argument("--tag", type=str, default="run")
    parser.add_argument("--inline-tools", action="store_true", default=True, help="Embed tool schema in system prompt (recommended for stock Gemma 3).")
    parser.add_argument("--native-tools", action="store_true", help="Send tools via OpenAI `tools` field instead of system prompt.")
    parser.add_argument("--max-tokens", type=int, default=320)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--reasoning-effort", help='e.g. "none" to turn thinking off in LM Studio')
    parser.add_argument("--out", type=Path, help="Optional explicit output path for the JSON report.")
    parser.add_argument("--dry-run", action="store_true", help="Validate tasks and formatting without calling a server.")
    parser.add_argument("--compare", type=Path, nargs=2, metavar=("BEFORE", "AFTER"))
    args = parser.parse_args()
    global REASONING_EFFORT
    REASONING_EFFORT = args.reasoning_effort

    if args.compare:
        compare_reports(args.compare[0], args.compare[1])
        return

    inline_tools = not args.native_tools
    tasks = load_tasks(args.tasks)

    if args.dry_run:
        for t in tasks:
            msgs = build_request_messages(t, inline_tools=inline_tools)
            assert msgs and t["id"] and "expect" in t
        print(f"Dry-run OK: validated {len(tasks)} tasks from {args.tasks}")
        return

    out_dir = Path("evals/results")
    ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out_path = args.out or (out_dir / f"{args.tag}_{ts}.json")
    config = {
        "tasks_file": args.tasks.as_posix(),
        "native_tools": args.native_tools,
        "reasoning_effort": args.reasoning_effort,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
    }

    results: list[dict[str, Any]] = []
    total_prompt = 0
    total_completion = 0
    total_elapsed = 0.0
    total = len(tasks)

    for t in tasks:
        msgs = build_request_messages(t, inline_tools=inline_tools)
        try:
            content, calls, usage, elapsed = call_openai_chat(
                base_url=args.base_url,
                model=args.model,
                messages=msgs,
                inline_tools=inline_tools,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                api_key=args.api_key,
                timeout=args.timeout,
            )
        except urllib.error.URLError as exc:
            print(f"ERROR connecting to {args.base_url}: {exc}", file=sys.stderr)
            sys.exit(1)

        p_toks = int(usage.get("prompt_tokens") or sum(estimate_tokens(m["content"]) for m in msgs))
        c_toks = int(usage.get("completion_tokens") or estimate_tokens(content))
        total_prompt += p_toks
        total_completion += c_toks
        total_elapsed += elapsed

        res = score_task(t, content, calls, c_toks)
        res["prompt_tokens"] = p_toks
        res["elapsed_sec"] = round(elapsed, 3)
        results.append(res)

        report = build_report(
            suite="run_eval",
            model=args.model,
            tag=args.tag,
            config=config,
            total=total,
            results=results,
            extra_summary=_run_eval_extra_summary(results, total_prompt, total_completion, total_elapsed),
        )
        save_report(out_path, report)

        status = "PASS" if res["passed"] else f"FAIL ({', '.join(res['reasons'])})"
        budget_flag = "" if res["token_budget_ok"] else f" [OVER_BUDGET>{res['max_output_tokens']}]"
        print(f"[{status:32s}] {t['id']} | out={c_toks}t{budget_flag} | {elapsed:.2f}s", flush=True)

    report = build_report(
        suite="run_eval",
        model=args.model,
        tag=args.tag,
        config=config,
        total=total,
        results=results,
        extra_summary=_run_eval_extra_summary(results, total_prompt, total_completion, total_elapsed),
    )
    save_report(out_path, report)

    print("\nSummary:")
    print(json.dumps(report["summary"], indent=2))
    print(f"Saved report -> {out_path}")


if __name__ == "__main__":
    main()
