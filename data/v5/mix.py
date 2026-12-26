"""Mix the v5 shards into train/val JSONL, refusing leaks and over-length turns, and write a manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from data.v5.build_recovery import has_duplicate_unchanged_read, leaks
from evals.agentic_loop import TASKS

# Held-out thinking-loop prompt from docs/v5_training_design.md; it must never appear in training data.
PRIVATE_PROMPT_SHA256 = "601945413efaa5dfb171bd3e90c5d3fdd23dac2d2f8ad41136289a37278d20d1"
COHORT_TARGETS = {"first_response": 0.30, "tool_results": 0.45, "direct": 0.25}


def load_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def cohort(row: dict) -> str:
    if row["mode"] == "direct":
        return "direct"
    return "tool_results" if any(m["role"] == "tool" for m in row["history"]) else "first_response"


def _call_key(message: dict):
    calls = message.get("tool_calls") or []
    return [(c["function"]["name"], json.dumps(c["function"]["arguments"], sort_keys=True)) for c in calls]


def repeats_failed_call(row: dict) -> bool:
    history = row["history"]
    if len(history) < 2 or history[-1]["role"] != "tool" or not history[-2].get("tool_calls"):
        return False
    result = history[-1]["content"]
    failed = result.startswith("Error") or (result.startswith("exit code ") and not result.startswith("exit code 0"))
    return failed and _call_key(row["target"]) == _call_key(history[-2])


def _texts(row: dict) -> list[str]:
    """Task-specific text of a row: everything except the harness system prompt."""
    texts = [m.get("content") or "" for m in row["history"] if m["role"] != "system"]
    for message in [*row["history"], row["target"]]:
        texts += [json.dumps(c["function"]["arguments"]) for c in message.get("tool_calls") or []]
    return texts + [row["target"].get("content") or ""]


def leakage_errors(train: list[dict], val: list[dict]) -> list[str]:
    from training.train_qwen35 import smoke_turns
    errors = []
    key = lambda r: r.get("family") or r["task_id"]
    for shared in sorted({key(r) for r in train} & {key(r) for r in val}):
        errors.append(f"family/task {shared!r} is in both train and val")
    bodies = [body for task in TASKS.values() for body in [*task["files"].values(), *task.get("solution", {}).values()]]
    held_out = [body for body in bodies if len(body) > 40]
    held_out += [task["prompt"] for task in TASKS.values()]
    held_out += [m["content"] for turn in smoke_turns() for m in turn["history"] if m["role"] == "user"]
    # A distinctive single line catches near-copies that change the rest of a file; import lines are boilerplate.
    held_out += sorted({line.strip() for body in bodies for line in body.splitlines()
                        if len(line.strip()) >= 30 and not line.lstrip().startswith(("import ", "from "))})
    for split, rows in (("train", train), ("val", val)):
        for number, row in enumerate(rows, 1):
            where = f"{split} row {number} ({row.get('task_id')})"
            texts = _texts(row)
            for text in held_out:
                if any(text in t for t in texts):
                    errors.append(f"{where} contains held-out eval or fixture text: {text[:60]!r}")
            if any(leaks(t) for t in texts):
                errors.append(f"{where} contains a host path")
            for message in row["history"]:
                if message["role"] == "user" and hashlib.sha256(message["content"].encode()).hexdigest() == PRIVATE_PROMPT_SHA256:
                    errors.append(f"{where} contains the private held-out prompt")
            if repeats_failed_call(row):
                errors.append(f"{where} repeats the call that just failed")
            if has_duplicate_unchanged_read(row):
                errors.append(f"{where} re-reads an unchanged file already read in history")
    return errors


def manifest(train: list[dict], val: list[dict], tokenizer, max_length: int) -> dict:
    from training.train_qwen35 import encode_turn
    result, problems = {}, []
    for split, rows in (("train", train), ("val", val)):
        turns, tokens = defaultdict(Counter), defaultdict(Counter)
        for number, row in enumerate(rows, 1):
            try:
                sample = encode_turn(row, tokenizer, max_length)
            except ValueError as error:
                problems.append(f"{split} row {number} ({row.get('task_id')}): {error}")
                continue
            supervised = sum(label != -100 for label in sample["labels"])
            source = row.get("source", {})
            facets = {"cohort": cohort(row), "mode": row["mode"], "kind": source.get("kind"),
                      "profile": source.get("profile"), "language": source.get("language"),
                      "layout": source.get("layout"), "failure": source.get("failure"),
                      "prompt_style": source.get("prompt_style")}
            for facet, value in facets.items():
                if value is not None:
                    turns[facet][value] += 1
                    tokens[facet][value] += supervised
        total = sum(turns["cohort"].values()) or 1
        result[split] = {"turns": len(rows), "turns_by": {k: dict(v) for k, v in turns.items()},
                         "supervised_tokens_by": {k: dict(v) for k, v in tokens.items()},
                         "cohort_share": {k: round(turns["cohort"][k] / total, 3) for k in COHORT_TARGETS},
                         "cohort_target": COHORT_TARGETS}
    if problems:
        raise ValueError("Rows failed encode_turn:\n" + "\n".join(problems[:50]))
    return result


def downsample_stratified(rows: list[dict], cap: int, seed: int = 3407) -> list[dict]:
    """Deterministically cap rows while balancing (profile, failure, mode) and spreading across families."""
    if cap <= 0 or len(rows) <= cap:
        return list(rows)
    rng = random.Random(seed)
    buckets: dict[tuple, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        src = row.get("source", {})
        bucket_key = (src.get("profile") or "", src.get("failure") or "", row.get("mode") or "")
        fam_key = row.get("family") or row.get("task_id") or ""
        buckets[bucket_key][fam_key].append(row)
    queues: list[list[dict]] = []
    for bucket_key in sorted(buckets):
        fams = buckets[bucket_key]
        fam_keys = sorted(fams)
        rng.shuffle(fam_keys)
        for fk in fam_keys:
            rng.shuffle(fams[fk])
        ordered = []
        while any(fams[fk] for fk in fam_keys):
            for fk in fam_keys:
                if fams[fk]:
                    ordered.append(fams[fk].pop())
        queues.append(ordered)
    selected: list[dict] = []
    while len(selected) < cap and any(queues):
        for q in queues:
            if q and len(selected) < cap:
                selected.append(q.pop(0))
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v4-dir", type=Path, default=Path("data/processed_v4_expanded"))
    parser.add_argument("--recovery-dir", type=Path, default=Path("data/processed_v5_recovery"))
    parser.add_argument("--recovery-cap", type=int, default=0, help="If >0, stratified-cap train recovery turns.")
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--first-response", type=Path, default=Path("data/processed_v5/first_response_pilot.jsonl"))
    parser.add_argument("--thinking-shard", type=Path, help="Folder with train.jsonl/val.jsonl from the thinking work.")
    parser.add_argument("--non-repair-shard", type=Path, help="Folder with train.jsonl/val.jsonl from build_non_repair.py.")
    parser.add_argument("--tool-precision-shard", type=Path, help="Folder with train.jsonl/val.jsonl from build_tool_precision.py.")
    parser.add_argument("--teacher-shard", type=Path, help="Folder with train.jsonl/val.jsonl from teacher runs.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed_v5"))
    parser.add_argument("--max-length", type=int, default=8192)
    args = parser.parse_args()

    splits = {"train": [], "val": []}
    for split in splits:
        for row in load_jsonl(args.v4_dir / f"{split}.jsonl"):
            splits[split].append({**row, "source": row.get("source", {"kind": "v4_replay"})})
        recovery = load_jsonl(args.recovery_dir / f"{split}.jsonl")
        if split == "train" and args.recovery_cap > 0:
            recovery = downsample_stratified(recovery, args.recovery_cap, seed=args.seed)
        splits[split] += recovery
        for shard in (args.thinking_shard, args.non_repair_shard, args.tool_precision_shard, args.teacher_shard):
            if shard and (shard / f"{split}.jsonl").exists():
                splits[split] += load_jsonl(shard / f"{split}.jsonl")
    splits["train"] += load_jsonl(args.first_response)

    errors = leakage_errors(splits["train"], splits["val"])
    if errors:
        sys.exit("Refusing to write the mix:\n" + "\n".join(errors[:50]))
    from transformers import AutoTokenizer
    from training.train_qwen35 import BASE, REVISION
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
    try:
        summary = manifest(splits["train"], splits["val"], tokenizer, args.max_length)
    except ValueError as error:
        sys.exit(str(error))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in splits.items():
        (args.out_dir / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (args.out_dir / "manifest.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({s: {"turns": v["turns"], "cohort_share": v["cohort_share"]} for s, v in summary.items()}, indent=1))


if __name__ == "__main__":
    main()
