"""Shared compact tool schema and formatting helpers for Gemma 3 4B agentic coding."""

from __future__ import annotations

import json
import re
from typing import Any

COMPACT_SYSTEM_PROMPT = (
    "You are a concise, high-precision coding agent.\n"
    "Rules:\n"
    "1. Use tools efficiently: prefer grep and targeted line-range reads over reading whole files.\n"
    "2. Batch independent read/search tool calls in one turn when possible.\n"
    "3. Make minimal, surgical search/replace edits instead of rewriting entire files.\n"
    "4. Keep reasoning brief (1-2 sentences max) before tool calls.\n"
    "5. Emit tool calls strictly as:\n"
    "<tool_call>\n"
    '{"name": "<tool_name>", "arguments": {...}}\n'
    "</tool_call>"
)

CORE_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "grep_search",
            "description": "Search for a text or regex pattern in the repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string", "description": "Optional directory or file path."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a specific line range of a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact contiguous block in a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "target": {"type": "string"},
                    "replacement": {"type": "string"},
                },
                "required": ["path", "target", "replacement"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a shell command (tests, linters, git).",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                },
                "required": ["command"],
            },
        },
    },
]

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def format_tool_call(name: str, arguments: dict[str, Any]) -> str:
    payload = json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False)
    return f"<tool_call>\n{payload}\n</tool_call>"


def parse_tool_calls(text: str) -> list[dict[str, Any]]:
    """Extract all valid <tool_call> JSON objects from model output."""
    calls: list[dict[str, Any]] = []
    for match in TOOL_CALL_RE.finditer(text):
        try:
            obj = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("name"), str) and isinstance(obj.get("arguments"), dict):
            calls.append(obj)
    return calls


def estimate_tokens(text: str) -> int:
    """Fast dependency-free token estimate (~4 chars/token for code/English)."""
    return max(1, (len(text) + 3) // 4)
