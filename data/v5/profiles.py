"""Harness profiles: render abstract agent actions as OpenCode, Pi or eval tool calls, and map calls back to run_tool."""

from __future__ import annotations

import json
import shlex
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from data.schema import COMPACT_SYSTEM_PROMPT, CORE_TOOLS

PROFILE_DIR = ROOT / "data" / "harness_profiles"
PROFILES = ("eval", "opencode", "pi")
# The eval harness's exact system prompt (evals/agentic_loop.py uses this constant).
EVAL_SYSTEM = COMPACT_SYSTEM_PROMPT + "\nEnvironment: bash shell, cwd is the repository root. Python 3 with pytest and Node.js are installed."


@dataclass
class Action:
    kind: str  # read, search, find, list, edit, run, answer
    args: dict = field(default_factory=dict)
    reason: str = ""
    supervise: bool = True


@dataclass
class Profile:
    name: str
    version: str
    system: str | None
    tools: list[dict]


def load_profile(name: str, directory: Path = PROFILE_DIR) -> Profile:
    if name == "eval":
        return Profile("eval", "repo", EVAL_SYSTEM, CORE_TOOLS)
    path = Path(directory) / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"No {name} profile at {path}. Capture one with training/capture_harness.py "
                                f"(proxy mode, then --extract --harness {name}).")
    data = json.loads(path.read_text(encoding="utf-8"))
    return Profile(name, data["version"], data["system"], data["tools"])


LIST_COMMAND = "find . -maxdepth 3 -type f -not -path '*/.*' -not -path './node_modules/*'"


def find_command(name: str) -> str:
    return f"find . -name {shlex.quote(name)} -not -path './.git/*'"


def render_call(profile: str, action: Action) -> tuple[str, dict]:
    kind, a = action.kind, action.args
    optional_path = {"path": a["path"]} if a.get("path") else {}
    if kind == "read":
        call: dict = {"path": a["path"]}
        if profile == "eval":
            if a.get("start_line") is not None:
                call["start_line"] = int(a["start_line"])
            if a.get("end_line") is not None:
                call["end_line"] = int(a["end_line"])
            return "read_file", call
        if a.get("start_line") is not None:
            call["offset"] = int(a["start_line"])
            if a.get("end_line") is not None:
                call["limit"] = max(1, int(a["end_line"]) - int(a["start_line"]) + 1)
        return "read", call
    if kind == "run":
        return {"eval": "run_command", "opencode": "shell", "pi": "bash"}[profile], {"command": a["command"]}
    if kind == "list":
        if profile == "opencode":
            return "glob", {"pattern": "**/*"}
        return ("run_command" if profile == "eval" else "bash"), {"command": LIST_COMMAND}
    if kind == "find":
        if profile == "opencode":
            return "glob", {"pattern": f"**/{a['name']}"}
        return ("run_command" if profile == "eval" else "bash"), {"command": find_command(a["name"])}
    if kind == "search":
        if profile == "pi":
            return "bash", {"command": f"grep -rn {shlex.quote(a['pattern'])} {shlex.quote(a.get('path') or '.')}"}
        return ("grep_search" if profile == "eval" else "grep"), {"pattern": a["pattern"], **optional_path}
    if kind == "edit":
        if profile == "eval":
            return "edit_file", {"path": a["path"], "target": a["old"], "replacement": a["new"]}
        if profile == "opencode":
            return "edit", {"path": a["path"], "oldString": a["old"], "newString": a["new"]}
        return "edit", {"path": a["path"], "edits": [{"oldText": a["old"], "newText": a["new"]}]}
    raise ValueError(f"Action kind {kind!r} has no tool call")


def _need(arguments: dict, *keys: str) -> list:
    missing = [key for key in keys if not isinstance(arguments.get(key), str)]
    if missing:
        raise ValueError(f"missing or non-string argument(s): {', '.join(missing)}")
    return [arguments[key] for key in keys]


def to_eval_calls(profile: str, tool: str, arguments: dict) -> list[tuple[str, dict]]:
    """Translate one harness tool call into the run_tool calls that execute it."""
    if not isinstance(arguments, dict):
        raise ValueError("arguments must be an object")
    if profile == "eval" or tool in ("grep_search", "read_file", "edit_file", "run_command", "write_file"):
        return [(tool, arguments)]
    if tool in ("shell", "bash"):
        return [("run_command", {"command": _need(arguments, "command")[0]})]
    if tool == "read":
        [path] = _need(arguments, "path")
        call = {"path": path}
        if arguments.get("offset") is not None:
            call["start_line"] = int(arguments["offset"])
            if arguments.get("limit") is not None:
                call["end_line"] = call["start_line"] + int(arguments["limit"]) - 1
        return [("read_file", call)]
    if tool == "write":
        path, content = _need(arguments, "path", "content")
        return [("write_file", {"path": path, "content": content})]
    if tool == "grep":
        [pattern] = _need(arguments, "pattern")
        return [("grep_search", {"pattern": pattern, **({"path": arguments["path"]} if arguments.get("path") else {})})]
    if tool == "glob":
        [pattern] = _need(arguments, "pattern")
        if pattern == "**/*":
            return [("run_command", {"command": LIST_COMMAND})]
        if pattern.startswith("**/") and "/" not in pattern[3:]:
            return [("run_command", {"command": find_command(pattern[3:])})]
        return [("run_command", {"command": f"find . -path {shlex.quote('./' + pattern)}"})]
    if tool == "edit":
        [path] = _need(arguments, "path")
        if profile == "opencode":
            old, new = _need(arguments, "oldString", "newString")
            return [("edit_file", {"path": path, "target": old, "replacement": new})]
        edits = arguments.get("edits")
        if edits is None and "oldText" in arguments:
            edits = [arguments]  # Pi still accepts the legacy top-level form
        if not isinstance(edits, list) or not edits:
            raise ValueError("edit needs a non-empty 'edits' list of {oldText, newText}")
        return [("edit_file", {"path": path, "target": e[0], "replacement": e[1]})
                for e in (_need(edit, "oldText", "newText") for edit in edits)]
    return [(tool, arguments)]  # unknown tool: run_tool reports it to the model
