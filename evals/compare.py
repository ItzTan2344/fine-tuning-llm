"""Compare eval reports across iterations (supports unified v1 and legacy formats).

Usage:
    python evals/compare.py evals/results/before.json evals/results/after.json
    python evals/compare.py --summary evals/results/*.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evals.schema import normalize_report

CONFIG_COMPARE_KEYS = (
    "profile",
    "reasoning_effort",
    "repeats",
    "max_tokens",
    "max_steps",
    "native_tools",
    "temperature",
    "tasks_file",
)

EXTRA_METRICS = (
    "schema_pass_rate",
    "token_budget_pass_rate",
    "verified_after_last_edit_rate",
    "avg_completion_tokens",
    "avg_prompt_tokens",
    "avg_steps",
    "avg_tok_per_sec",
)


def config_diffs(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    ca, cb = a.get("config") or {}, b.get("config") or {}
    diffs: list[str] = []
    if ca.get("legacy") or cb.get("legacy"):
        diffs.append("one or both reports are legacy format (config metadata incomplete)")
    for k in CONFIG_COMPARE_KEYS:
        if k in ca or k in cb:
            va, vb = ca.get(k), cb.get(k)
            if va != vb:
                diffs.append(f"{k}: {va!r} -> {vb!r}")
    return diffs


def diff_results(a: dict[str, Any], b: dict[str, Any]) -> dict[str, list[Any]]:
    map_a = {r["id"]: r for r in a.get("results") or [] if "id" in r}
    map_b = {r["id"]: r for r in b.get("results") or [] if "id" in r}
    fixed: list[str] = []
    regressed: list[tuple[str, list[str]]] = []
    still_failing: list[tuple[str, list[str]]] = []
    for rid in sorted(set(map_a) & set(map_b)):
        pa, pb = map_a[rid].get("passed"), map_b[rid].get("passed")
        if pa is False and pb is True:
            fixed.append(rid)
        elif pa is True and pb is False:
            regressed.append((rid, map_b[rid].get("reasons") or []))
        elif pa is False and pb is False:
            still_failing.append((rid, map_b[rid].get("reasons") or []))
    only_a = sorted(set(map_a) - set(map_b))
    only_b = sorted(set(map_b) - set(map_a))
    return {
        "fixed": fixed,
        "regressed": regressed,
        "still_failing": still_failing,
        "only_a": only_a,
        "only_b": only_b,
    }


def format_comparison(path_a: Path, path_b: Path) -> str:
    a = normalize_report(path_a)
    b = normalize_report(path_b)
    sa, sb = a["summary"], b["summary"]
    lines = [
        f"Compare: {path_a.name} ({a.get('model')}) -> {path_b.name} ({b.get('model')})",
        f"Suite:   {a.get('suite')} -> {b.get('suite')}",
    ]
    diffs = config_diffs(a, b)
    if diffs:
        lines.append("Config warnings:")
        for d in diffs:
            lines.append(f"  ! {d}")

    pa, ca, ta = sa["passed"], sa["completed"], sa["total"]
    pb, cb, tb = sb["passed"], sb["completed"], sb["total"]
    delta_rate = sb["pass_rate"] - sa["pass_rate"]
    lines.append(
        f"  {'passed/completed':28s}: {pa}/{ca} (total={ta}, {sa['pass_rate']:.2f}%) -> "
        f"{pb}/{cb} (total={tb}, {sb['pass_rate']:.2f}%) ({delta_rate:+.2f}%)"
    )

    for key in EXTRA_METRICS:
        if key in sa or key in sb:
            va, vb = sa.get(key), sb.get(key)
            if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                lines.append(f"  {key:28s}: {va:8.2f} -> {vb:8.2f} ({vb - va:+.2f})")

    # Per-suite breakdown for combined suite reports
    if a.get("suites") and b.get("suites"):
        lines.append("\nBy suite:")
        all_suites = sorted(set(a["suites"]) | set(b["suites"]))
        for sname in all_suites:
            xa = (a["suites"].get(sname) or {}).get("summary")
            xb = (b["suites"].get(sname) or {}).get("summary")
            a_str = f"{xa['passed']}/{xa['completed']} (tot={xa['total']}, {xa['pass_rate']:.1f}%)" if xa else "—"
            b_str = f"{xb['passed']}/{xb['completed']} (tot={xb['total']}, {xb['pass_rate']:.1f}%)" if xb else "—"
            lines.append(f"  {sname:18s}: {a_str:28s} -> {b_str}")

    td = diff_results(a, b)
    if td["fixed"]:
        lines.append(f"\nFixed ({len(td['fixed'])}):")
        for rid in td["fixed"]:
            lines.append(f"  + {rid}")
    if td["regressed"]:
        lines.append(f"\nRegressed ({len(td['regressed'])}):")
        for rid, reasons in td["regressed"]:
            rtxt = f" ({', '.join(reasons)})" if reasons else ""
            lines.append(f"  - {rid}{rtxt}")
    if td["only_a"] or td["only_b"]:
        lines.append(f"\nTask set delta: {len(td['only_a'])} only in before, {len(td['only_b'])} only in after")

    return "\n".join(lines)


def format_summary_table(paths: list[Path]) -> str:
    header = f"{'File':52s} {'Suite':16s} {'Model':24s} {'Pass/Comp(Tot)':16s} {'Rate':7s}"
    lines = [header, "-" * len(header)]
    for p in paths:
        try:
            r = normalize_report(p)
        except Exception as exc:
            lines.append(f"{p.name:52s} {'ERROR':16s} {str(exc)[:40]}")
            continue
        s = r["summary"]
        pct = f"{s['pass_rate']:6.1f}%" if not s.get("unscored") else "unscrd"
        counts = f"{s['passed']}/{s['completed']}({s['total']})"
        lines.append(f"{p.name[:52]:52s} {str(r.get('suite'))[:16]:16s} {str(r.get('model'))[:24]:24s} {counts:16s} {pct}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", type=Path, nargs="*", help="Two JSON report files to compare (BEFORE AFTER).")
    ap.add_argument("--summary", type=Path, nargs="+", help="Print a unified summary table for one or more report files.")
    args = ap.parse_args()

    if args.summary:
        print(format_summary_table(args.summary))
        return

    if len(args.files) != 2:
        ap.error("Provide exactly 2 files to compare (BEFORE AFTER), or use --summary <files...>")
    print(format_comparison(args.files[0], args.files[1]))


if __name__ == "__main__":
    main()
