"""Build, normalize, compress, filter, and split agentic coding SFT datasets for Gemma 3 4B.

Supports:
- `--preset v1`: Curated $0 open mix (SWE-smith verified trajectories + Hermes tool calling + Magicoder retention)
- `--hf-datasets`: Custom Hugging Face specs (`repo/name:config:split`)
- `--synthetic-jsonl`: Optional local synthetic JSONL trajectories (e.g. from Colab open-weight teacher)

All tool calls are normalized into compact `<tool_call>` JSON blocks matching
`templates/gemma3_tool_chat.jinja`, with programmatic preamble compression to cut
output-token verbosity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.schema import COMPACT_SYSTEM_PROMPT, estimate_tokens, format_tool_call

PRESET_V1: list[tuple[str, int]] = [
    ("SWE-bench/SWE-smith-trajectories:default:tool", 1500),
    ("NousResearch/hermes-function-calling-v1:func_calling:train", 1000),
    ("ise-uiuc/Magicoder-OSS-Instruct-75K:default:train", 500),
]

PRESET_V3: list[tuple[str, int]] = [
    ("SWE-bench/SWE-smith-trajectories:default:tool", 2200),
    ("NousResearch/hermes-function-calling-v1:func_calling:train", 1200),
    ("ise-uiuc/Magicoder-OSS-Instruct-75K:default:train", 600),
]

SIMPLE_GREP_RE = re.compile(
    r"^(?:git\s+grep|rg|grep)\s+(?:-[a-zA-Z]+\s+)*(?:--[a-zA-Z0-9_-]+(?:=\S+)?\s+)*"
    r"(?:[\"']([^\"']+)[\"']|([^\s\"'|;&<>]+))(?:\s+([^\s\"'|;&<>-]+))?\s*$"
)

FILLER_PREFIX_RE = re.compile(
    r"^(?:sure[!,.]?|certainly[!,.]?|of course[!,.]?|great[!,.]?|i'?ll help you[^.\n]*\.|"
    r"let'?s follow[^.\n]*\.|##+\s*step\s*\d+[^\n]*)\s*",
    re.IGNORECASE,
)


def flatten_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(p for p in parts if p).strip()
    return str(content).strip()


def compress_thought_prefix(text: str, max_chars: int = 180) -> str:
    """Keep at most one concise sentence of reasoning before a tool call."""
    cleaned = text.strip()
    for _ in range(3):
        next_cleaned = FILLER_PREFIX_RE.sub("", cleaned).strip()
        if next_cleaned == cleaned:
            break
        cleaned = next_cleaned
    if not cleaned:
        return ""
    # Take first non-empty line, capped to first sentence / max_chars.
    first_line = next((ln.strip() for ln in cleaned.splitlines() if ln.strip()), "")
    first_line = re.sub(r"^#+\s*", "", first_line)
    sent = re.split(r"(?<=[.!?])\s+", first_line, maxsplit=1)[0]
    if len(sent) > max_chars:
        sent = sent[: max_chars - 3].rstrip() + "..."
    return sent


def truncate_tool_output(text: str, max_chars: int = 2400) -> str:
    if len(text) <= max_chars:
        return text
    head = text[: int(max_chars * 0.7)].rstrip()
    tail = text[-int(max_chars * 0.25) :].lstrip()
    return f"{head}\n... [truncated {len(text) - max_chars} chars] ...\n{tail}"


def map_swe_smith_tool(name: str, args: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """Map SWE-smith editor/bash tools into our compact 4-tool schema."""
    if name == "bash":
        cmd = str(args.get("command", "")).strip()
        if not cmd:
            return None
        # Convert standalone grep/rg/git grep commands into grep_search so the model learns grep routing.
        if not any(ch in cmd for ch in ("|", ";", "&&", "||", ">", "<", "\n")):
            m = SIMPLE_GREP_RE.match(cmd)
            if m:
                pattern = (m.group(1) or m.group(2) or "").strip()
                path = (m.group(3) or "").strip()
                if pattern:
                    g_args: dict[str, Any] = {"pattern": pattern}
                    if path and path not in (".", "./"):
                        g_args["path"] = path
                    return ("grep_search", g_args)
        return ("run_command", {"command": cmd})

    if name == "str_replace_editor":
        sub = args.get("command")
        path = str(args.get("path", "")).strip()
        if not path:
            return None
        if sub == "view":
            mapped: dict[str, Any] = {"path": path}
            vr = args.get("view_range")
            if isinstance(vr, list) and len(vr) == 2:
                mapped["start_line"] = max(1, int(vr[0]))
                mapped["end_line"] = max(mapped["start_line"], int(vr[1]))
            return ("read_file", mapped)
        if sub == "str_replace":
            old_str = args.get("old_str")
            new_str = args.get("new_str", "")
            if isinstance(old_str, str) and old_str and old_str != str(new_str):
                return ("edit_file", {"path": path, "target": old_str, "replacement": str(new_str)})
        return None

    return (name, args)


def normalize_swe_smith_row(raw: dict[str, Any]) -> dict[str, Any] | None:
    if raw.get("resolved") is False:
        return None
    raw_msgs = raw.get("messages")
    if isinstance(raw_msgs, str):
        try:
            raw_msgs = json.loads(raw_msgs)
        except json.JSONDecodeError:
            return None
    if not isinstance(raw_msgs, list):
        return None

    messages: list[dict[str, str]] = [{"role": "system", "content": COMPACT_SYSTEM_PROMPT}]
    for m in raw_msgs:
        role = m.get("role")
        if role == "system":
            continue
        text = flatten_content(m.get("content"))
        if role == "user":
            if text:
                messages.append({"role": "user", "content": truncate_tool_output(text, 3200)})
        elif role == "tool":
            if text:
                messages.append({"role": "tool", "content": truncate_tool_output(text, 2400)})
        elif role == "assistant":
            blocks: list[str] = []
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function", tc)
                name = fn.get("name")
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        continue
                if isinstance(name, str) and isinstance(args, dict):
                    mapped = map_swe_smith_tool(name, args)
                    if mapped:
                        blocks.append(format_tool_call(mapped[0], mapped[1]))
            if blocks:
                brief = compress_thought_prefix(text)
                content = f"{brief}\n" + "\n".join(blocks) if brief else "\n".join(blocks)
            else:
                content = text
            if content:
                messages.append({"role": "assistant", "content": content})

    if len(messages) < 4 or not any(m["role"] == "assistant" for m in messages):
        return None
    return {"messages": messages, "source": "hf:SWE-smith-trajectories"}


def normalize_magicoder_row(raw: dict[str, Any]) -> dict[str, Any] | None:
    prob = str(raw.get("problem", "")).strip()
    sol = str(raw.get("solution", "")).strip()
    if not prob or not sol:
        return None
    return {
        "messages": [
            {"role": "system", "content": COMPACT_SYSTEM_PROMPT},
            {"role": "user", "content": prob},
            {"role": "assistant", "content": sol},
        ],
        "source": "hf:Magicoder-OSS-Instruct-75K",
    }


def build_seed_examples() -> list[dict[str, Any]]:
    """High-signal seed trajectories teaching targeted reads, batching, surgical edits, and error recovery."""
    return [
        {
            "source": "seed_targeted_read_and_edit",
            "messages": [
                {"role": "system", "content": COMPACT_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": "pytest failed: `src/pricing.py:48: ZeroDivisionError: division by zero` in `apply_discount`. Fix it.",
                },
                {
                    "role": "assistant",
                    "content": (
                        "Inspecting around line 48 of `src/pricing.py`.\n"
                        + format_tool_call("read_file", {"path": "src/pricing.py", "start_line": 35, "end_line": 60})
                    ),
                },
                {
                    "role": "tool",
                    "content": (
                        "43: def apply_discount(total: float, count: int, pct: float) -> float:\n"
                        "44:     if pct < 0 or pct > 100:\n"
                        "45:         raise ValueError('pct must be in [0, 100]')\n"
                        "46:     discounted = total * (1 - pct / 100.0)\n"
                        "47:     per_item = discounted / count\n"
                        "48:     return round(per_item, 2)"
                    ),
                },
                {
                    "role": "assistant",
                    "content": (
                        "Guarding against `count <= 0` before dividing.\n"
                        + format_tool_call(
                            "edit_file",
                            {
                                "path": "src/pricing.py",
                                "target": "    discounted = total * (1 - pct / 100.0)\n    per_item = discounted / count",
                                "replacement": "    if count <= 0:\n        raise ValueError('count must be positive')\n    discounted = total * (1 - pct / 100.0)\n    per_item = discounted / count",
                            },
                        )
                    ),
                },
                {"role": "tool", "content": "OK: edited src/pricing.py"},
                {
                    "role": "assistant",
                    "content": (
                        "Running targeted pricing tests.\n"
                        + format_tool_call("run_command", {"command": "pytest -q tests/test_pricing.py"})
                    ),
                },
                {"role": "tool", "content": "5 passed in 0.14s"},
                {
                    "role": "assistant",
                    "content": "Fixed `ZeroDivisionError` in `src/pricing.py:apply_discount` by validating `count > 0`. Verified with `pytest -q tests/test_pricing.py` (5 passed).",
                },
            ],
        },
        {
            "source": "seed_grep_and_batch_read",
            "messages": [
                {"role": "system", "content": COMPACT_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": "Where is `MAX_RETRIES` configured and used? Check both files and tell me if they disagree.",
                },
                {
                    "role": "assistant",
                    "content": (
                        "Searching for `MAX_RETRIES` across the repo.\n"
                        + format_tool_call("grep_search", {"pattern": "MAX_RETRIES"})
                    ),
                },
                {
                    "role": "tool",
                    "content": "src/config.py:12:MAX_RETRIES = 3\nsrc/client.py:77:    for attempt in range(MAX_RETRIES + 1):",
                },
                {
                    "role": "assistant",
                    "content": (
                        "Reading both definitions/usages in parallel.\n"
                        + format_tool_call("read_file", {"path": "src/config.py", "start_line": 1, "end_line": 25})
                        + "\n"
                        + format_tool_call("read_file", {"path": "src/client.py", "start_line": 70, "end_line": 92})
                    ),
                },
                {
                    "role": "tool",
                    "content": "src/config.py:12 MAX_RETRIES = 3\nsrc/client.py:77 for attempt in range(MAX_RETRIES + 1): # 1 initial + 3 retries",
                },
                {
                    "role": "assistant",
                    "content": "`src/config.py:12` sets `MAX_RETRIES = 3`, and `src/client.py:77` loops `range(MAX_RETRIES + 1)` (1 initial attempt + 3 retries). They are consistent.",
                },
            ],
        },
        {
            "source": "seed_test_error_recovery",
            "messages": [
                {"role": "system", "content": COMPACT_SYSTEM_PROMPT},
                {"role": "user", "content": "Run the parser unit tests and fix any failure."},
                {"role": "assistant", "content": format_tool_call("run_command", {"command": "pytest -q tests/test_parser.py"})},
                {
                    "role": "tool",
                    "content": "FAILED tests/test_parser.py::test_strip_comments - AssertionError: assert 'foo # bar' == 'foo'\nsrc/parser.py:24: in strip_comments",
                },
                {"role": "assistant", "content": format_tool_call("read_file", {"path": "src/parser.py", "start_line": 18, "end_line": 32})},
                {
                    "role": "tool",
                    "content": "20: def strip_comments(line: str) -> str:\n21:     if line.startswith('#'):\n22:         return ''\n23:     return line.strip()",
                },
                {
                    "role": "assistant",
                    "content": format_tool_call(
                        "edit_file",
                        {
                            "path": "src/parser.py",
                            "target": "def strip_comments(line: str) -> str:\n    if line.startswith('#'):\n        return ''\n    return line.strip()",
                            "replacement": "def strip_comments(line: str) -> str:\n    return line.split('#', 1)[0].strip()",
                        },
                    ),
                },
                {"role": "tool", "content": "OK: edited src/parser.py"},
                {"role": "assistant", "content": format_tool_call("run_command", {"command": "pytest -q tests/test_parser.py"})},
                {"role": "tool", "content": "6 passed in 0.09s"},
                {
                    "role": "assistant",
                    "content": "Updated `src/parser.py:strip_comments` to strip inline `#` comments via `line.split('#', 1)[0].strip()`. `pytest -q tests/test_parser.py` now passes (6 passed).",
                },
            ],
        },
    ]


def normalize_message_list(raw: dict[str, Any], source: str) -> dict[str, Any] | None:
    """Normalize SWE-smith, Magicoder, OpenAI messages, ShareGPT conversations, or prompt/completion."""
    if "SWE-smith" in source or ("resolved" in raw and isinstance(raw.get("messages"), str)):
        return normalize_swe_smith_row(raw)
    if "problem" in raw and "solution" in raw:
        return normalize_magicoder_row(raw)

    messages: list[dict[str, str]] = []
    if "messages" in raw and isinstance(raw["messages"], list):
        for m in raw["messages"]:
            role = m.get("role")
            if role not in {"system", "user", "assistant", "tool"}:
                continue
            content = flatten_content(m.get("content"))
            tool_calls = m.get("tool_calls") or []
            if role == "assistant" and tool_calls:
                blocks = []
                for tc in tool_calls:
                    fn = tc.get("function", tc)
                    name = fn.get("name")
                    args = fn.get("arguments", {})
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except json.JSONDecodeError:
                            continue
                    if isinstance(name, str) and isinstance(args, dict):
                        blocks.append(format_tool_call(name, args))
                if blocks:
                    brief = compress_thought_prefix(content)
                    content = (brief + "\n" + "\n".join(blocks)).strip() if brief else "\n".join(blocks)
            if content:
                messages.append({"role": role, "content": content})
    elif "conversations" in raw and isinstance(raw["conversations"], list):
        role_map = {
            "system": "system",
            "human": "user",
            "user": "user",
            "gpt": "assistant",
            "assistant": "assistant",
            "tool": "tool",
            "observation": "tool",
        }
        for turn in raw["conversations"]:
            role = role_map.get(str(turn.get("from", turn.get("role", ""))).lower())
            val = str(turn.get("value", turn.get("content", ""))).strip()
            if role and val:
                messages.append({"role": role, "content": val})
    elif "prompt" in raw and "completion" in raw:
        p, c = raw["prompt"], raw["completion"]
        if isinstance(p, list) and isinstance(c, list):
            return normalize_message_list({"messages": p + c}, source)
        if isinstance(p, str) and isinstance(c, str) and p.strip() and c.strip():
            messages = [
                {"role": "system", "content": COMPACT_SYSTEM_PROMPT},
                {"role": "user", "content": p.strip()},
                {"role": "assistant", "content": c.strip()},
            ]

    if not messages:
        return None
    if messages[0]["role"] != "system":
        messages.insert(0, {"role": "system", "content": COMPACT_SYSTEM_PROMPT})
    if not any(m["role"] == "assistant" for m in messages):
        return None
    return {"messages": messages, "source": source}


def load_jsonl(path: Path, source: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = normalize_message_list(json.loads(line), source=source)
            if item:
                rows.append(item)
    return rows


def load_hf_dataset(spec: str, limit: int, max_est_tokens: int, max_assistant_tokens: int) -> list[dict[str, Any]]:
    """Stream a Hugging Face dataset spec like 'repo/name' or 'repo/name:config:split'."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install `datasets` (e.g. `uv sync`) to pull Hugging Face datasets.") from exc

    parts = spec.split(":")
    repo = parts[0]
    config = parts[1] if len(parts) > 1 and parts[1] else None
    split = parts[2] if len(parts) > 2 and parts[2] else "train"

    ds = load_dataset(repo, config, split=split, streaming=True)
    rows: list[dict[str, Any]] = []
    for raw in ds:
        item = normalize_message_list(raw, source=f"hf:{repo}")
        if not item:
            continue
        msgs = item["messages"]
        if sum(estimate_tokens(m["content"]) for m in msgs) > max_est_tokens:
            continue
        if any(estimate_tokens(m["content"]) > max_assistant_tokens for m in msgs if m["role"] == "assistant"):
            continue
        rows.append(item)
        if len(rows) >= limit:
            break
    return rows


def dedup_and_filter(
    rows: list[dict[str, Any]],
    max_est_tokens: int,
    max_assistant_tokens: int,
) -> list[dict[str, Any]]:
    seen: set[str] = set()
    kept: list[dict[str, Any]] = []
    for row in rows:
        msgs = row["messages"]
        total_toks = sum(estimate_tokens(m["content"]) for m in msgs)
        if total_toks > max_est_tokens:
            continue
        if any(estimate_tokens(m["content"]) > max_assistant_tokens for m in msgs if m["role"] == "assistant"):
            continue
        sig = hashlib.sha256(
            json.dumps([(m["role"], m["content"]) for m in msgs], ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        if sig in seen:
            continue
        seen.add(sig)
        kept.append(row)
    return kept


def compute_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"count": 0}
    total_toks = [sum(estimate_tokens(m["content"]) for m in r["messages"]) for r in rows]
    asst_toks = [
        estimate_tokens(m["content"])
        for r in rows
        for m in r["messages"]
        if m["role"] == "assistant"
    ]
    sources: dict[str, int] = {}
    for r in rows:
        sources[r["source"]] = sources.get(r["source"], 0) + 1
    return {
        "count": len(rows),
        "sources": sources,
        "total_tokens_median": int(statistics.median(total_toks)),
        "total_tokens_max": max(total_toks),
        "assistant_turn_tokens_median": int(statistics.median(asst_toks)) if asst_toks else 0,
        "assistant_turn_tokens_max": max(asst_toks) if asst_toks else 0,
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Gemma 3 4B agentic coding SFT dataset.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--preset", choices=["v1", "v3"], default=None, help="Use curated $0 HF dataset mix.")
    parser.add_argument("--scale", type=float, default=1.0, help="Scale preset counts (e.g. 0.1 for quick test).")
    parser.add_argument("--synthetic-jsonl", type=Path, nargs="*", default=[])
    parser.add_argument("--synthetic-repeat", type=int, default=1, help="Upweight factor for synthetic rows in train split only.")
    parser.add_argument("--hf-datasets", type=str, nargs="*", default=[], help="Specs like repo/name or repo/name:config:split")
    parser.add_argument("--hf-limit-per-source", type=int, default=1500)
    parser.add_argument("--no-seed", action="store_true")
    parser.add_argument("--max-est-tokens", type=int, default=7500, help="Drop examples exceeding ~8k context budget.")
    parser.add_argument("--max-assistant-tokens", type=int, default=900, help="Drop verbose assistant turns.")
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()

    all_rows: list[dict[str, Any]] = []
    if not args.no_seed:
        all_rows.extend(build_seed_examples())

    for syn_path in args.synthetic_jsonl:
        all_rows.extend(load_jsonl(syn_path, source=f"synthetic:{syn_path.stem}"))

    hf_specs: list[tuple[str, int]] = []
    if args.preset == "v1":
        hf_specs.extend([(spec, max(1, int(lim * args.scale))) for spec, lim in PRESET_V1])
    elif args.preset == "v3":
        hf_specs.extend([(spec, max(1, int(lim * args.scale))) for spec, lim in PRESET_V3])
    for spec in args.hf_datasets:
        hf_specs.append((spec, args.hf_limit_per_source))

    for spec, limit in hf_specs:
        print(f"Streaming {spec} (target={limit})...", flush=True)
        fetched = load_hf_dataset(spec, limit=limit, max_est_tokens=args.max_est_tokens, max_assistant_tokens=args.max_assistant_tokens)
        print(f"  kept {len(fetched)} filtered examples from {spec}", flush=True)
        all_rows.extend(fetched)

    filtered = dedup_and_filter(all_rows, args.max_est_tokens, args.max_assistant_tokens)
    rng = random.Random(args.seed)
    rng.shuffle(filtered)

    val_n = max(1, int(len(filtered) * args.val_ratio)) if len(filtered) > 1 else 0
    val_rows = filtered[:val_n]
    train_rows = filtered[val_n:]

    if args.synthetic_repeat > 1:
        syn_in_train = [r for r in train_rows if r["source"].startswith("synthetic:")]
        for _ in range(args.synthetic_repeat - 1):
            train_rows.extend(syn_in_train)
        rng.shuffle(train_rows)

    write_jsonl(args.out_dir / "train.jsonl", train_rows)
    write_jsonl(args.out_dir / "val.jsonl", val_rows)

    stats = {
        "train": compute_stats(train_rows),
        "val": compute_stats(val_rows),
    }
    (args.out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
