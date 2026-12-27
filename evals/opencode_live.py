"""Run the agentic_loop tasks through the real OpenCode CLI (not the captured-profile simulation).

OpenCode gets a private config/data directory, so the user's settings, plugins and sessions are not used.
Load the model in LM Studio first. Commands run with host privileges: only use tasks you trust.
  python evals/opencode_live.py --model qwen3.5-4b-agentic-v5.4 --repeats 2
  python evals/opencode_live.py --model qwen3.5-4b-agentic-v5.4 --suite rust --repeats 1 --timeout 600
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evals import rust_tasks
from evals.agentic_loop import TASKS, _agentic_extra_summary, sh, trace_metrics
from evals.schema import build_report, save_report


def build_config(model: str, seed: int, context: int, max_tokens: int, base_url: str) -> dict:
    return {
        "$schema": "https://opencode.ai/config.json", "share": "disabled", "autoupdate": False,
        # Nobody can answer a question in a headless run, and tasks must stay offline and inside their repo.
        "permission": {"external_directory": "deny", "webfetch": "deny", "websearch": "deny", "question": "deny",
                       "skill": "deny"},  # the machine's installed skills would otherwise be listed in the prompt
        "provider": {"lmstudio": {
            "npm": "@ai-sdk/openai-compatible", "options": {"baseURL": base_url, "apiKey": "dummy"},
            "models": {model: {"tool_call": True, "limit": {"context": context, "output": max_tokens},
                               # Agent-level temperature never reaches the request body; model options do.
                               "options": {"seed": seed, "temperature": 0.1}}}}},
    }


def scrub_user(text: str) -> str:
    """Results are committed to a public repo: drop the account name from home paths (raw or JSON-escaped)."""
    text = re.sub(r"(Users(?:\\+|/))[^\\/\"]+", r"\1user", text)
    # Relative or mangled paths lack the "Users" prefix. Windows also has a short form, seen in the temp path.
    names = {Path.home().name} | {part for part in Path(tempfile.gettempdir()).parts if "~" in part}
    for name in names:
        text = re.sub(rf"(?<![A-Za-z0-9]){re.escape(name)}(?![A-Za-z0-9])|(?<=Users){re.escape(name)}", "user", text)
    return text


def parse_events(lines: list[str]) -> dict:
    """Turn `opencode run --format json` output into the trace format agentic_loop uses."""
    trace, final, reason, tokens, errors, last_edit, last_check = [], "", None, 0, [], -1, -1
    for line in lines:
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        kind, part = event.get("type"), event.get("part") or {}
        if kind == "tool_use":
            state, name = part.get("state") or {}, part.get("tool")
            meta = state.get("metadata") or {}
            code = (meta.get("metadata") or {}).get("exit")
            if state.get("status") == "error":
                out = f"Error: {state.get('error')}"
                if "File not found" in out:
                    out = f"Error: FileNotFoundError: {state.get('error')}"
            else:
                out = str(state.get("output") or "")
                if name == "shell":
                    out = f"exit code {code}\n{out}"
                elif name in ("edit", "write"):
                    out, last_edit = f"Updated: {out}", len(trace)
            if name == "shell":
                last_check = len(trace)
            trace.append({"step": len(trace), "tool": name, "args": state.get("input") or {}, "out": out[:300]})
        elif kind == "text":
            final = part.get("text") or ""
        elif kind == "step_finish":
            reason, tokens = part.get("reason"), tokens + (part.get("tokens") or {}).get("output", 0)
        elif kind == "error":
            errors.append(json.dumps(event)[:500])
    return {"trace": trace, "final": final if reason == "stop" else "", "reason": reason, "tokens": tokens,
            "errors": errors, "verified": last_edit < 0 or last_check > last_edit}


def load_rust_suite() -> dict[str, dict]:
    rows = rust_tasks.load_rows()
    return {t["id"]: {**t, "patch": rows[t["id"]]["patch"],
                      "prompt": rust_tasks.PROMPT.format(issue=rows[t["id"]]["problem_statement"])}
            for t in json.loads(rust_tasks.MANIFEST.read_text(encoding="utf-8"))["tasks"]}


def run_task(a: argparse.Namespace, tid: str, task: dict, seed: int, home: Path, parent: str) -> dict:
    rust = "must_fix" in task
    if rust:
        repo = rust_tasks.materialize(task["repo"], task["patch"])
    else:
        repo = Path(tempfile.mkdtemp(prefix=f"live_{tid}_", dir=parent))
        for rel, body in task["files"].items():
            (repo / rel).parent.mkdir(parents=True, exist_ok=True)
            (repo / rel).write_text(body, newline="\n")
    cfg = home / "config" / "opencode" / "opencode.json"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(json.dumps(build_config(a.model, seed, a.context, a.max_tokens, a.base_url)), encoding="utf-8")
    env = {**(rust_tasks.cargo_env(task["repo"]) | {"CARGO_NET_OFFLINE": "true"} if rust else os.environ),
           "OPENCODE_DISABLE_CLAUDE_CODE": "1", "OPENCODE_DISABLE_EXTERNAL_SKILLS": "1",
           **{f"XDG_{k.upper()}_HOME": str(home / k) for k in ("config", "data", "state", "cache")}}
    cmd = [shutil.which("opencode") or "opencode", "run", "--standalone", "--auto", "--format", "json",
           "--title", "eval", "-m", f"lmstudio/{a.model}"]
    t0 = time.time()
    # Files, not pipes: a leftover grandchild holding a pipe would hang the run.
    with tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as out, \
            tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as err, \
            tempfile.TemporaryFile() as prompt:
        # stdin, not an argument: opencode is a .cmd on Windows, and cmd.exe would mangle or run parts of the text.
        prompt.write(task["prompt"].encode("utf-8"))
        prompt.seek(0)
        p = subprocess.Popen(cmd, cwd=repo, env=env, stdin=prompt, stdout=out, stderr=err)
        try:
            p.wait(timeout=a.timeout)
            timed_out = False
        except subprocess.TimeoutExpired:
            timed_out = True
            if sys.platform == "win32":
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
            else:
                p.kill()
            p.wait()
        seconds = round(time.time() - t0, 1)
        out.seek(0), err.seek(0)
        ev, stderr = parse_events(scrub_user(out.read()).splitlines()), scrub_user(err.read())[-500:]
    end = "timeout" if timed_out else "answered" if ev["reason"] == "stop" else "error" if ev["errors"] else \
        str(ev["reason"] or "no_output")

    checks = rust_tasks.grade(task, repo) if rust else {}
    if "check" in task:
        checks["check_passes"] = sh(task["check"], repo).returncode == 0
    if "answer_re" in task:
        checks["answer_ok"] = bool(re.search(task["answer_re"], ev["final"]))
    for rel in task.get("frozen", []):
        f = repo / rel
        checks[f"unchanged:{rel}"] = f.is_file() and f.read_text(encoding="utf-8") == task["files"][rel]
    if "forbid_cmd_re" in task:
        checks["no_forbidden_cmd"] = not any(
            re.search(task["forbid_cmd_re"], str(t["args"].get("command", ""))) for t in ev["trace"])
    checks["ended_with_answer"] = end == "answered"
    diff = rust_tasks.git(repo, "diff").stdout.decode("utf-8", "replace")[:4000] if rust else None
    if not rust:  # the Rust tree is replaced by the next materialize()
        shutil.rmtree(repo, ignore_errors=True)
    # No model output at all is an infrastructure failure, so leave it unscored instead of blaming the model.
    infra = not timed_out and ev["reason"] is None
    return {"id": f"{tid}#seed{seed}", "task": tid, "seed": seed, "passed": None if infra else all(checks.values()),
            "reasons": [k for k, v in checks.items() if not v], "checks": checks, "end": end,
            "steps": len(ev["trace"]), "completion_tokens": ev["tokens"], "verified_after_last_edit": ev["verified"],
            "seconds": seconds, **trace_metrics(ev["trace"], ev["final"]), "final": ev["final"][:600],
            "errors": ev["errors"] or ([stderr] if infra else []), "trace": ev["trace"],
            **({"diff": diff} if rust else {})}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Model identifier loaded in LM Studio.")
    ap.add_argument("--tag")
    ap.add_argument("--suite", choices=("agentic", "rust"), default="agentic")
    ap.add_argument("--tasks", help="Comma-separated task IDs (default: the whole suite).")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--context", type=int, default=32768, help="Must match the context the model was loaded with.")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--timeout", type=int, default=180, help="Seconds per task.")
    ap.add_argument("--base-url", default="http://127.0.0.1:1234/v1")
    a = ap.parse_args()
    version = subprocess.run([shutil.which("opencode") or "opencode", "--version"], capture_output=True, text=True,
                             check=True).stdout.strip()
    tasks = load_rust_suite() if a.suite == "rust" else TASKS
    ids = [t for t in a.tasks.split(",") if t] if a.tasks else list(tasks)
    tag = a.tag or f"{a.model}-live{'-rust' if a.suite == 'rust' else ''}"
    out = ROOT / "evals" / "results" / f"opencode_live_{tag}_{time.strftime('%Y%m%d-%H%M%S')}.json"
    config = {"profile": "opencode_live", "harness_version": version, "repeats": a.repeats, "context": a.context,
              "max_tokens": a.max_tokens, "temperature": 0.1, "timeout": a.timeout, "task_set": a.suite, "tasks": ids}
    results = []
    with tempfile.TemporaryDirectory(prefix="oc_live_", ignore_cleanup_errors=True) as parent:
        for seed in range(42, 42 + a.repeats):
            for tid in ids:
                r = run_task(a, tid, tasks[tid], seed, Path(parent) / "home", parent)
                results.append(r)
                report = build_report(suite="opencode_live", model=a.model, tag=tag, config=config,
                                      total=len(ids) * a.repeats, results=results,
                                      extra_summary=_agentic_extra_summary(results))
                save_report(out, report)
                verdict = {True: "PASS", False: "FAIL", None: "INFRA"}[r["passed"]]
                print(f"{tid:21} seed={seed} {verdict} end={r['end']} steps={r['steps']} "
                      f"tok={r['completion_tokens']} {r['seconds']}s {r['reasons']}", flush=True)
    s = report["summary"]
    print(f"\n{s['passed']}/{s['completed']} passed\n{out}")


if __name__ == "__main__":
    main()
