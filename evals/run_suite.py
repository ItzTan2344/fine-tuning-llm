"""Single-command benchmark suite runner against LM Studio.

Runs selected eval suites, saves each individual unified report, and writes a combined
iteration summary JSON with passed/completed/total counts across all suites.

Usage:
    python evals/run_suite.py --model qwen3.5-4b-agentic-v4 --tag v4
    python evals/run_suite.py --model qwen3.5-4b-agentic-v4 --tag v4 --suites standard,hard,stress
    python evals/run_suite.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evals.schema import build_report, normalize_report, save_report

DEFAULT_SUITES = ("standard", "hard", "stress", "basic", "agentic")


def _tasks_path(name: str) -> Path:
    # Supports both evals/tasks/<name>.jsonl and legacy evals/tasks.jsonl / evals/hard_tasks.jsonl
    new_path = ROOT / "evals" / "tasks" / f"{name}.jsonl"
    if new_path.exists():
        return new_path
    legacy = ROOT / "evals" / ("tasks.jsonl" if name == "standard" else "hard_tasks.jsonl")
    return legacy


def build_suite_command(
    suite_name: str,
    *,
    model: str,
    tag: str,
    base_url: str,
    out_path: Path,
    reasoning_effort: str | None,
    native_tools: bool,
    agentic_repeats: int,
    agentic_profile: str,
    dry_run: bool,
) -> list[str]:
    py = sys.executable
    if suite_name in ("standard", "hard"):
        cmd = [
            py, str(ROOT / "evals" / "run_eval.py"),
            "--tasks", str(_tasks_path(suite_name)),
            "--base-url", base_url,
            "--model", model,
            "--tag", f"{tag}_{suite_name}",
            "--out", str(out_path),
        ]
        if native_tools:
            cmd.append("--native-tools")
        if reasoning_effort:
            cmd += ["--reasoning-effort", reasoning_effort]
        if dry_run:
            cmd.append("--dry-run")
        return cmd

    if suite_name == "stress":
        cmd = [
            py, str(ROOT / "evals" / "stress_probe.py"),
            "--base-url", base_url,
            "--model", model,
            "--tag", f"{tag}_stress",
            "--out", str(out_path),
        ]
        if native_tools:
            cmd.append("--native-tools")
        if reasoning_effort:
            cmd += ["--reasoning-effort", reasoning_effort]
        if dry_run:
            cmd.append("--dry-run")
        return cmd

    if suite_name == "basic":
        cmd = [
            py, str(ROOT / "evals" / "basic_diagnostic.py"),
            "--base-url", base_url,
            "--model", model,
            "--tag", f"{tag}_basic",
            "--out", str(out_path),
        ]
        return cmd

    if suite_name == "agentic":
        cmd = [
            py, str(ROOT / "evals" / "agentic_loop.py"),
            "--model", model,
            "--tag", f"{tag}_agentic",
            "--repeats", str(agentic_repeats),
            "--profile", agentic_profile,
            "--out", str(out_path),
        ]
        if reasoning_effort:
            cmd += ["--reasoning-effort", reasoning_effort]
        return cmd

    raise ValueError(f"Unknown suite: {suite_name}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="qwen3.5-4b-agentic-v4")
    ap.add_argument("--tag", default="iter")
    ap.add_argument("--base-url", default="http://127.0.0.1:1234/v1")
    ap.add_argument("--suites", default=",".join(DEFAULT_SUITES),
                    help=f"Comma-separated subset of: {','.join(DEFAULT_SUITES)}")
    ap.add_argument("--reasoning-effort", help='e.g. "none" to turn thinking off in LM Studio')
    ap.add_argument("--native-tools", action="store_true", default=True,
                    help="Send tools via OpenAI `tools` field for standard/hard/stress (default for Qwen3.5).")
    ap.add_argument("--inline-tools", action="store_false", dest="native_tools",
                    help="Use legacy inline-JSON tools in system prompt (for Gemma 3).")
    ap.add_argument("--agentic-repeats", type=int, default=2)
    ap.add_argument("--agentic-profile", default="eval", choices=("eval", "opencode", "pi"))
    ap.add_argument("--out", type=Path, help="Combined summary JSON path.")
    ap.add_argument("--dry-run", action="store_true", help="Validate suite commands & task files without calling LM Studio.")
    args = ap.parse_args()

    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    for s in suites:
        if s not in DEFAULT_SUITES:
            ap.error(f"Unknown suite '{s}'. Choose from: {', '.join(DEFAULT_SUITES)}")

    ts = time.strftime("%Y%m%d-%H%M%S")
    out_dir = ROOT / "evals" / "results"
    combined_out = args.out or (out_dir / f"suite_{args.tag}_{ts}.json")

    if args.dry_run:
        for sname in suites:
            sub_out = out_dir / f"{args.tag}_{sname}_{ts}.json"
            cmd = build_suite_command(
                sname,
                model=args.model,
                tag=args.tag,
                base_url=args.base_url,
                out_path=sub_out,
                reasoning_effort=args.reasoning_effort,
                native_tools=args.native_tools,
                agentic_repeats=args.agentic_repeats,
                agentic_profile=args.agentic_profile,
                dry_run=True,
            )
            print(f"[dry-run] {sname:10s}: {' '.join(cmd)}")
            if sname in ("standard", "hard", "stress"):
                subprocess.run(cmd, check=True, cwd=ROOT)
        print(f"Dry-run OK for suites: {', '.join(suites)}")
        return

    config = {
        "suites": suites,
        "reasoning_effort": args.reasoning_effort,
        "native_tools": args.native_tools,
        "agentic_repeats": args.agentic_repeats,
        "agentic_profile": args.agentic_profile,
    }
    suite_entries: dict[str, Any] = {}
    all_rows: list[dict[str, Any]] = []
    total_planned = 0

    for sname in suites:
        print(f"\n=== Running suite: {sname} ===", flush=True)
        sub_out = out_dir / f"{args.tag}_{sname}_{ts}.json"
        cmd = build_suite_command(
            sname,
            model=args.model,
            tag=args.tag,
            base_url=args.base_url,
            out_path=sub_out,
            reasoning_effort=args.reasoning_effort,
            native_tools=args.native_tools,
            agentic_repeats=args.agentic_repeats,
            agentic_profile=args.agentic_profile,
            dry_run=False,
        )
        proc = subprocess.run(cmd, cwd=ROOT)
        if not sub_out.exists():
            suite_entries[sname] = {"report_path": sub_out.as_posix(), "exit_code": proc.returncode, "summary": None}
            print(f"WARNING: suite {sname} exited {proc.returncode} without writing {sub_out}", flush=True)
            continue

        rep = normalize_report(sub_out)
        suite_entries[sname] = {
            "report_path": sub_out.relative_to(ROOT).as_posix() if sub_out.is_relative_to(ROOT) else sub_out.as_posix(),
            "exit_code": proc.returncode,
            "summary": rep["summary"],
        }
        total_planned += rep["summary"]["total"]
        for row in rep["results"]:
            all_rows.append({
                "id": f"{sname}/{row['id']}",
                "suite": sname,
                "passed": row.get("passed"),
                "reasons": row.get("reasons") or [],
            })

        combined = build_report(
            suite="all",
            model=args.model,
            tag=args.tag,
            config=config,
            total=total_planned,
            results=all_rows,
            extra_summary={
                "suites_completed": len(suite_entries),
                "suites_total": len(suites),
            },
            suites=suite_entries,
        )
        save_report(combined_out, combined)

    print("\n=== Combined Suite Summary ===")
    for sname in suites:
        entry = suite_entries.get(sname) or {}
        s = entry.get("summary")
        if s:
            print(f"  {sname:10s}: {s['passed']:3d}/{s['completed']:3d} (total={s['total']:3d}, {s['pass_rate']:6.2f}%)")
        else:
            print(f"  {sname:10s}: FAILED TO RUN (exit={entry.get('exit_code')})")
    if all_rows:
        s = combined["summary"]
        print(f"  {'OVERALL':10s}: {s['passed']:3d}/{s['completed']:3d} (total={s['total']:3d}, {s['pass_rate']:6.2f}%)")
        print(f"\nSaved combined report -> {combined_out}")


if __name__ == "__main__":
    main()
