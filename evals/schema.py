"""Shared unified pass/fail report schema and legacy result normalizer for evals."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1


def build_summary(
    results: list[dict[str, Any]],
    total: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    completed = len(results)
    passed = sum(1 for r in results if r.get("passed") is True)
    failed = sum(1 for r in results if r.get("passed") is False)
    unscored = completed - passed - failed
    pass_rate = round(100.0 * passed / completed, 2) if completed else 0.0
    summary: dict[str, Any] = {
        "total": total,
        "completed": completed,
        "passed": passed,
        "failed": failed,
        "pass_rate": pass_rate,
    }
    if unscored:
        summary["unscored"] = unscored
    if extra:
        summary.update(extra)
    return summary


def build_report(
    *,
    suite: str,
    model: str,
    tag: str,
    config: dict[str, Any],
    total: int,
    results: list[dict[str, Any]],
    extra_summary: dict[str, Any] | None = None,
    timestamp: str | None = None,
    **extra_fields: Any,
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "suite": suite,
        "model": model,
        "tag": tag,
        "timestamp": timestamp or datetime.now(timezone.utc).isoformat(),
        "config": config,
        "summary": build_summary(results, total, extra_summary),
        "results": results,
    }
    report.update(extra_fields)
    return report


def save_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _infer_model_from_stem(stem: str) -> str:
    parts = stem.split("_")
    if len(parts) >= 2 and parts[0] == "agentic":
        # agentic_<model>_<timestamp>
        return "_".join(parts[1:-1]) if len(parts) >= 3 else parts[1]
    return parts[0] if parts else "unknown"


def normalize_report(source: Path | str | dict[str, Any] | list[Any], name: str = "") -> dict[str, Any]:
    """Normalize either a v1 unified report or any legacy evals/results/*.json file."""
    path: Path | None = None
    if isinstance(source, (Path, str)):
        path = Path(source)
        name = name or path.stem
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        data = source

    # Already unified schema v1
    if isinstance(data, dict) and data.get("schema_version") == SCHEMA_VERSION:
        return data

    # Legacy raw list
    if isinstance(data, list):
        if data and isinstance(data[0], dict) and "task" in data[0] and "passed" in data[0]:
            # Legacy agentic_loop.py output
            norm_rows = []
            for r in data:
                tid = r["task"]
                seed = r.get("seed")
                row_id = f"{tid}#seed{seed}" if seed is not None else tid
                checks = r.get("checks") or {}
                reasons = [k for k, v in checks.items() if not v]
                norm_rows.append({**r, "id": row_id, "passed": bool(r["passed"]), "reasons": reasons})
            n = len(norm_rows)
            extra = {
                "verified_after_last_edit_passed": sum(1 for r in norm_rows if r.get("verified_after_last_edit")),
                "avg_completion_tokens": round(sum(r.get("completion_tokens", 0) for r in norm_rows) / n, 2) if n else 0.0,
                "avg_steps": round(sum(r.get("steps", 0) for r in norm_rows) / n, 2) if n else 0.0,
            }
            return build_report(
                suite="agentic_loop",
                model=_infer_model_from_stem(name),
                tag=name or "legacy",
                config={"legacy": True},
                total=n,
                results=norm_rows,
                extra_summary=extra,
                timestamp="",
            )

        if data and isinstance(data[0], dict) and "group" in data[0] and "calls" in data[0]:
            # Legacy stress_probe.py output (unscored)
            norm_rows = [{**r, "passed": None, "reasons": ["legacy_unscored"]} for r in data]
            return build_report(
                suite="stress_probe",
                model=_infer_model_from_stem(name),
                tag=name or "legacy",
                config={"legacy": True},
                total=len(norm_rows),
                results=norm_rows,
                timestamp="",
            )

        if data and isinstance(data[0], dict) and "expected_call" in data[0]:
            # Legacy probe_qwen35_v4.py output
            norm_rows = []
            for r in data:
                passed = bool(
                    r.get("closed")
                    and r.get("visible_call")
                    and r.get("expected_call")
                    and not r.get("tool_inside_thinking")
                )
                row_id = f"{r.get('task')}:{r.get('mode')}:{r.get('model')}"
                norm_rows.append({**r, "id": row_id, "passed": passed, "reasons": [] if passed else ["probe_failed"]})
            return build_report(
                suite="probe_adapter",
                model="multi",
                tag=name or "legacy",
                config={"legacy": True},
                total=len(norm_rows),
                results=norm_rows,
                timestamp="",
            )

    if isinstance(data, dict):
        results = data.get("results") or []
        summary = data.get("summary") or {}

        # Legacy run_eval.py
        if results and "task_ok" in results[0]:
            norm_rows = [{**r, "passed": bool(r["task_ok"])} for r in results]
            n = len(norm_rows)
            extra = {
                "schema_passed": sum(1 for r in norm_rows if r.get("schema_ok")),
                "schema_pass_rate": summary.get("schema_pass_rate", round(100.0 * sum(1 for r in norm_rows if r.get("schema_ok")) / n, 2)),
                "token_budget_passed": sum(1 for r in norm_rows if r.get("token_budget_ok")),
                "token_budget_pass_rate": summary.get("token_budget_pass_rate", round(100.0 * sum(1 for r in norm_rows if r.get("token_budget_ok")) / n, 2)),
                "avg_prompt_tokens": summary.get("avg_prompt_tokens", 0.0),
                "avg_completion_tokens": summary.get("avg_completion_tokens", 0.0),
                "avg_tok_per_sec": summary.get("avg_tok_per_sec", 0.0),
            }
            return build_report(
                suite="run_eval",
                model=summary.get("model", _infer_model_from_stem(name)),
                tag=summary.get("tag", name or "legacy"),
                config={"legacy": True},
                total=summary.get("tasks", n),
                results=norm_rows,
                extra_summary=extra,
                timestamp="",
            )

        # Legacy basic_diagnostic.py
        if results and "correct" in results[0] and "mode" in results[0]:
            norm_rows = []
            for r in results:
                passed = bool(r["correct"])
                reasons = []
                if not passed:
                    if r.get("finish") != "stop":
                        reasons.append(f"finish:{r.get('finish')}")
                    else:
                        reasons.append("wrong_answer")
                norm_rows.append({**r, "id": f"{r['id']}:{r['mode']}", "passed": passed, "reasons": reasons})
            return build_report(
                suite="basic_diagnostic",
                model=data.get("model", _infer_model_from_stem(name)),
                tag=name or "legacy",
                config={"legacy": True},
                total=len(norm_rows),
                results=norm_rows,
                timestamp="",
            )

        # Legacy probe_thinking_termination.py
        if results and "visible_complete_without_line_loop" in results[0]:
            norm_rows = []
            for r in results:
                passed = bool(r["visible_complete_without_line_loop"])
                reasons = []
                if not passed:
                    if r.get("finish") != "stop":
                        reasons.append(f"finish:{r.get('finish')}")
                    if not r.get("visible_chars"):
                        reasons.append("empty_visible")
                    if (r.get("repeat_count_in_12_lines") or 0) >= 6:
                        reasons.append(f"line_loop:{r.get('repeat_count_in_12_lines')}")
                norm_rows.append({
                    **r,
                    "id": f"seed{r.get('seed')}_rp{r.get('repeat_penalty')}",
                    "passed": passed,
                    "reasons": reasons,
                })
            return build_report(
                suite="probe_thinking_termination",
                model=data.get("model", _infer_model_from_stem(name)),
                tag=name or "legacy",
                config={"legacy": True, **(data.get("settings") or {})},
                total=len(norm_rows),
                results=norm_rows,
                timestamp="",
            )

        # Legacy UI capture reports
        if results and "strict_pass" in results[0]:
            norm_rows = [
                {**r, "passed": bool(r["strict_pass"]), "reasons": [] if r["strict_pass"] else ["mismatch"]}
                for r in results
            ]
            return build_report(
                suite="ui_capture",
                model=data.get("model", _infer_model_from_stem(name)),
                tag=name or "legacy",
                config={"legacy": True},
                total=len(norm_rows),
                results=norm_rows,
                timestamp="",
            )

    raise ValueError(f"Unrecognized eval report format: {path or type(data).__name__}")
