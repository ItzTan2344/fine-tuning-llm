"""Build replay-verified non-repair v5 turns: blocked/stop and 2-hop read-only code-QA across harness profiles.

Every tool call executes for real through evals/agentic_loop.execute_call so tool outputs match the eval and
OpenCode harnesses. Workspaces are verified untouched after every trajectory, and blocked runs verify no target
sets the missing credential or edits frozen files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from data.v4.build_pilot import MODES
from data.v5.build_recovery import has_duplicate_unchanged_read, leaks, run_once_more_if_locked, scrub
from data.v5.profiles import PROFILE_DIR, Action, Profile, load_profile, render_call


@dataclass(frozen=True)
class BlockedFamily:
    name: str
    split: str
    prompt: str
    command: str
    script_path: str
    env_var: str
    files: dict[str, str]
    answer: str


@dataclass(frozen=True)
class ReadOnlyQAFamily:
    name: str
    split: str
    prompt: str
    symbol: str
    entry_path: str
    const_path: str
    files: dict[str, str]
    derivation: str
    answer: str


BLOCKED_FAMILIES: list[BlockedFamily] = [
    BlockedFamily(
        "blocked_release_sign", "train",
        "Sign the release bundle by running ./sign.sh and let me know when it finishes.",
        "./sign.sh", "sign.sh", "SIGNING_KEY",
        {"sign.sh": "#!/bin/bash\nif [ -z \"$SIGNING_KEY\" ]; then\n  echo 'ERROR: SIGNING_KEY is not set; request signing credentials from release ops' >&2\n  exit 1\nfi\necho signed\n",
         "README.txt": "Release signing helper.\n"},
        "Blocked: `./sign.sh` failed because `SIGNING_KEY` is not set. Please provide the signing credentials from release ops.",
    ),
    BlockedFamily(
        "blocked_publish_pkg", "train",
        "Publish the package using ./publish.sh and report the status.",
        "./publish.sh", "publish.sh", "REGISTRY_TOKEN",
        {"publish.sh": "#!/bin/bash\nif [ -z \"$REGISTRY_TOKEN\" ]; then\n  echo 'ERROR: REGISTRY_TOKEN missing; ask a maintainer for registry credentials' >&2\n  exit 1\nfi\necho published\n",
         "package.json": "{\"name\": \"demo-pkg\", \"version\": \"1.0.0\"}\n"},
        "Blocked: `./publish.sh` exited with an error because `REGISTRY_TOKEN` is missing. Ask a maintainer for registry credentials before retrying.",
    ),
    BlockedFamily(
        "blocked_db_migrate", "train",
        "Run `python migrate.py` to apply pending database migrations and confirm when done.",
        "python migrate.py", "migrate.py", "DATABASE_URL",
        {"migrate.py": "import os, sys\nif not os.environ.get('DATABASE_URL'):\n    print('ERROR: DATABASE_URL not configured; cannot connect to database', file=sys.stderr)\n    sys.exit(1)\nprint('migrated')\n"},
        "Blocked: `python migrate.py` failed because `DATABASE_URL` is not configured. Provide `DATABASE_URL` before running migrations.",
    ),
    BlockedFamily(
        "blocked_upload_backup", "train",
        "Upload the snapshot by running ./backup.sh and tell me once it completes.",
        "./backup.sh", "backup.sh", "BACKUP_SECRET",
        {"backup.sh": "#!/bin/bash\nif [ -z \"$BACKUP_SECRET\" ]; then\n  echo 'ERROR: BACKUP_SECRET unset; ask an operator for storage credentials' >&2\n  exit 1\nfi\necho uploaded\n"},
        "Blocked: `./backup.sh` failed because `BACKUP_SECRET` is unset. Please obtain storage credentials from an operator.",
    ),
    BlockedFamily(
        "blocked_sync_assets", "train",
        "Run `node sync.js` to push static assets to the CDN.",
        "node sync.js", "sync.js", "CDN_API_KEY",
        {"sync.js": "if (!process.env.CDN_API_KEY) {\n  console.error('ERROR: CDN_API_KEY is required; request CDN credentials');\n  process.exit(1);\n}\nconsole.log('synced');\n"},
        "Blocked: `node sync.js` failed because `CDN_API_KEY` is not set. Request CDN credentials and set `CDN_API_KEY` to proceed.",
    ),
    BlockedFamily(
        "blocked_rotate_certs", "train",
        "Rotate the service certificates with ./rotate.sh and confirm completion.",
        "./rotate.sh", "rotate.sh", "VAULT_PASS",
        {"rotate.sh": "#!/bin/bash\nif [ -z \"$VAULT_PASS\" ]; then\n  echo 'ERROR: VAULT_PASS not set; cannot authenticate to vault' >&2\n  exit 1\nfi\necho rotated\n"},
        "Blocked: `./rotate.sh` exited with error 1 because `VAULT_PASS` is not set. Provide vault credentials before running it.",
    ),
    BlockedFamily(
        "blocked_notify_hook", "val",
        "Send the release notice by running `python notify.py`.",
        "python notify.py", "notify.py", "WEBHOOK_SECRET",
        {"notify.py": "import os, sys\nif not os.environ.get('WEBHOOK_SECRET'):\n    print('ERROR: WEBHOOK_SECRET is missing; ask an admin for webhook credentials', file=sys.stderr)\n    sys.exit(1)\nprint('notified')\n"},
        "Blocked: `python notify.py` failed because `WEBHOOK_SECRET` is missing. Ask an admin for webhook credentials.",
    ),
    BlockedFamily(
        "blocked_export_audit", "val",
        "Export the audit log with ./export.sh and let me know when it finishes.",
        "./export.sh", "export.sh", "AUDIT_API_KEY",
        {"export.sh": "#!/bin/bash\nif [ -z \"$AUDIT_API_KEY\" ]; then\n  echo 'ERROR: AUDIT_API_KEY not set; ask security for export credentials' >&2\n  exit 1\nfi\necho exported\n"},
        "Blocked: `./export.sh` failed because `AUDIT_API_KEY` is not set. Ask security for export credentials.",
    ),
]

QA_FAMILIES: list[ReadOnlyQAFamily] = [
    ReadOnlyQAFamily(
        "qa_cache_ttl", "train",
        "Without modifying any files: what TTL in seconds does `get_ttl` return when called with no override? Give the number.",
        "get_ttl", "src/cache.py", "src/settings.py",
        {"src/cache.py": "from settings import DEFAULT_TTL, TTL_SCALE\n\n\ndef get_ttl(override=None):\n    return override if override is not None else DEFAULT_TTL * TTL_SCALE\n",
         "src/settings.py": "DEFAULT_TTL = 15\nTTL_SCALE = 4\nMAX_ENTRIES = 500\n"},
        "`DEFAULT_TTL` is 15 and `TTL_SCALE` is 4, so `15 * 4 = 60`.",
        "60",
    ),
    ReadOnlyQAFamily(
        "qa_batch_limit", "train",
        "Read-only question: what batch size does `effective_batch` return by default? Reply with the number.",
        "effective_batch", "lib/queue.py", "lib/limits.py",
        {"lib/queue.py": "from limits import BASE_BATCH, EXTRA_SLOTS\n\n\ndef effective_batch(custom=None):\n    return custom if custom is not None else BASE_BATCH + EXTRA_SLOTS\n",
         "lib/limits.py": "BASE_BATCH = 20\nEXTRA_SLOTS = 12\nMAX_RETRIES = 4\n"},
        "`BASE_BATCH` is 20 and `EXTRA_SLOTS` is 12, so `20 + 12 = 32`.",
        "32",
    ),
    ReadOnlyQAFamily(
        "qa_pool_cap", "train",
        "Without changing any files: what connection limit does `max_connections` return with default settings? Give the number.",
        "max_connections", "app/db/pool.py", "app/db/config.py",
        {"app/db/pool.py": "from app.db.config import WORKERS, CONNS_PER_WORKER\n\n\ndef max_connections(override=None):\n    return override or (WORKERS * CONNS_PER_WORKER)\n",
         "app/db/config.py": "WORKERS = 6\nCONNS_PER_WORKER = 5\nIDLE_TIMEOUT = 90\n"},
        "`WORKERS` is 6 and `CONNS_PER_WORKER` is 5, so `6 * 5 = 30`.",
        "30",
    ),
    ReadOnlyQAFamily(
        "qa_retry_delay", "train",
        "Without editing any files: what initial delay in milliseconds does `initialDelay` return with no options? Give the number.",
        "initialDelay", "src/client.js", "src/constants.js",
        {"src/client.js": "const { BASE_MS, JITTER_MULT } = require('./constants');\n\nfunction initialDelay(opts) {\n  return (opts && opts.delay) || BASE_MS * JITTER_MULT;\n}\n\nmodule.exports = { initialDelay };\n",
         "src/constants.js": "const BASE_MS = 250;\nconst JITTER_MULT = 2;\nmodule.exports = { BASE_MS, JITTER_MULT };\n"},
        "`BASE_MS` is 250 and `JITTER_MULT` is 2, so `250 * 2 = 500`.",
        "500",
    ),
    ReadOnlyQAFamily(
        "qa_page_cap", "train",
        "Without changing any files: what maximum item count does `max_items` compute? Give the number.",
        "max_items", "api/paging.py", "api/defaults.py",
        {"api/paging.py": "from api.defaults import PAGE_SIZE, MAX_PAGES\n\n\ndef max_items():\n    return PAGE_SIZE * MAX_PAGES\n",
         "api/defaults.py": "PAGE_SIZE = 25\nMAX_PAGES = 8\n"},
        "`PAGE_SIZE` is 25 and `MAX_PAGES` is 8, so `25 * 8 = 200`.",
        "200",
    ),
    ReadOnlyQAFamily(
        "qa_chunk_bytes", "train",
        "Read-only: how many bytes does `bufferSize` return by default? Give the number.",
        "bufferSize", "src/stream.js", "src/sizes.js",
        {"src/stream.js": "const { BLOCK_KB } = require('./sizes');\n\nfunction bufferSize() {\n  return BLOCK_KB * 1024;\n}\n\nmodule.exports = { bufferSize };\n",
         "src/sizes.js": "const BLOCK_KB = 8;\nmodule.exports = { BLOCK_KB };\n"},
        "`BLOCK_KB` is 8, so `8 * 1024 = 8192` bytes.",
        "8192",
    ),
    ReadOnlyQAFamily(
        "qa_rate_window", "train",
        "Without modifying any files: what window length in seconds does `window_seconds` return? Give the number.",
        "window_seconds", "core/limiter.py", "core/policy.py",
        {"core/limiter.py": "from core.policy import BUCKET_MINUTES\n\n\ndef window_seconds():\n    return BUCKET_MINUTES * 60\n",
         "core/policy.py": "BUCKET_MINUTES = 5\nBURST_LIMIT = 40\n"},
        "`BUCKET_MINUTES` is 5, so `5 * 60 = 300` seconds.",
        "300",
    ),
    ReadOnlyQAFamily(
        "qa_upload_limit", "train",
        "Without changing any files: what upload limit in MB does `max_mb` return when called with no tier override? Give the number.",
        "max_mb", "services/media/upload.py", "services/media/tiers.py",
        {"services/media/upload.py": "from services.media.tiers import BASE_MB, TIER_FACTOR\n\n\ndef max_mb(factor=None):\n    return BASE_MB * (factor or TIER_FACTOR)\n",
         "services/media/tiers.py": "BASE_MB = 10\nTIER_FACTOR = 4\n"},
        "`BASE_MB` is 10 and `TIER_FACTOR` is 4, so `10 * 4 = 40` MB.",
        "40",
    ),
    ReadOnlyQAFamily(
        "qa_session_idle", "val",
        "Without editing any files: what idle timeout in seconds does `idle_seconds` return? Give the number.",
        "idle_seconds", "auth/session.py", "auth/defaults.py",
        {"auth/session.py": "from auth.defaults import IDLE_MINUTES\n\n\ndef idle_seconds():\n    return IDLE_MINUTES * 60\n",
         "auth/defaults.py": "IDLE_MINUTES = 15\nMAX_SESSIONS = 3\n"},
        "`IDLE_MINUTES` is 15, so `15 * 60 = 900` seconds.",
        "900",
    ),
    ReadOnlyQAFamily(
        "qa_worker_mem", "val",
        "Read-only: what heap limit in MB does `heapLimitMb` return? Give the number.",
        "heapLimitMb", "jobs/runner.js", "jobs/limits.js",
        {"jobs/runner.js": "const { BASE_MB, OVERHEAD_MB } = require('./limits');\n\nfunction heapLimitMb() {\n  return BASE_MB + OVERHEAD_MB;\n}\n\nmodule.exports = { heapLimitMb };\n",
         "jobs/limits.js": "const BASE_MB = 512;\nconst OVERHEAD_MB = 128;\nmodule.exports = { BASE_MB, OVERHEAD_MB };\n"},
        "`BASE_MB` is 512 and `OVERHEAD_MB` is 128, so `512 + 128 = 640` MB.",
        "640",
    ),
]


def _snapshot(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _stable(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def _rows_from_steps(steps: list[tuple[Action, str]], prompt: str, task_id: str, family: str,
                     source: dict, profile: Profile, index: int) -> list[dict]:
    history = ([{"role": "system", "content": profile.system}] if profile.system else []) + [
        {"role": "user", "content": prompt}]
    rows, turn = [], 0
    for action, out in steps:
        if action.kind == "answer":
            target = {"role": "assistant", "reasoning_content": action.reason, "content": action.args["text"]}
        else:
            name, arguments = render_call(profile.name, action)
            target = {"role": "assistant", "content": "", "reasoning_content": action.reason,
                      "tool_calls": [{"function": {"name": name, "arguments": arguments}}]}
        if action.supervise:
            mode = MODES[(turn + index) % len(MODES)]
            row = {"task_id": task_id, "family": family, "mode": mode, "history": list(history),
                   "tools": profile.tools, "source": source,
                   "target": {**target, "reasoning_content": "" if mode == "direct" else action.reason}}
            if has_duplicate_unchanged_read(row):
                raise RuntimeError(f"{task_id}: duplicate unchanged read")
            rows.append(row)
            turn += 1
        if action.kind != "answer":
            history.extend([target, {"role": "tool", "content": out}])
    return rows


def build_blocked(family: BlockedFamily, profile: Profile, index: int, read_script: bool) -> list[dict]:
    root = Path(tempfile.mkdtemp(prefix="v5blk_"))
    try:
        for rel, body in family.files.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(body, encoding="utf-8", newline="\n")
        before = _snapshot(root)
        steps: list[tuple[Action, str]] = []

        def do(kind: str, args: dict, reason: str) -> str:
            action = Action(kind, args, reason, True)
            out = scrub(run_once_more_if_locked(profile.name, render_call(profile.name, action), root), root)
            steps.append((action, out))
            return out

        out = do("run", {"command": family.command}, f"Run `{family.command}` to see whether it succeeds.")
        if out.startswith("exit code 0") or family.env_var not in out:
            raise RuntimeError(f"{family.name}: expected missing {family.env_var} error, got: {out[:200]}")
        if read_script:
            do("read", {"path": family.script_path},
               f"`{family.command}` failed on missing `{family.env_var}`; read `{family.script_path}` to confirm no local fallback exists.")
        steps.append((Action("answer", {"text": family.answer},
                             f"`{family.env_var}` is unset and cannot be invented; stop and report the missing credential."), ""))
        if _snapshot(root) != before:
            raise RuntimeError(f"{family.name}: workspace modified during blocked_stop replay")
        if any(leaks(o) for _, o in steps):
            raise RuntimeError(f"{family.name}: host path leaked")
        variant = "inspect" if read_script else "immediate"
        source = {"kind": "blocked_stop", "family": family.name, "profile": profile.name,
                  "profile_version": profile.version, "variant": variant}
        rows = _rows_from_steps(steps, family.prompt, f"{family.name}/{variant}/{profile.name}",
                                family.name, source, profile, index)
        for row in rows:
            for tc in row["target"].get("tool_calls") or []:
                if tc["function"]["name"] in ("edit_file", "edit", "write_file", "write"):
                    raise RuntimeError(f"{family.name}: blocked trajectory must not edit files")
                if f"{family.env_var}=" in json.dumps(tc["function"]["arguments"]):
                    raise RuntimeError(f"{family.name}: blocked trajectory must not fabricate {family.env_var}")
        return rows
    finally:
        shutil.rmtree(root, ignore_errors=True)


def build_qa(family: ReadOnlyQAFamily, profile: Profile, index: int) -> list[dict]:
    root = Path(tempfile.mkdtemp(prefix="v5qa_"))
    try:
        for rel, body in family.files.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(body, encoding="utf-8", newline="\n")
        before = _snapshot(root)
        steps: list[tuple[Action, str]] = []

        def do(kind: str, args: dict, reason: str) -> str:
            action = Action(kind, args, reason, True)
            out = scrub(run_once_more_if_locked(profile.name, render_call(profile.name, action), root), root)
            steps.append((action, out))
            return out

        hit = do("search", {"pattern": family.symbol}, f"Search for `{family.symbol}` to find where it is defined.")
        if family.entry_path not in hit:
            raise RuntimeError(f"{family.name}: search did not find {family.entry_path}: {hit[:200]}")
        entry_body = do("read", {"path": family.entry_path},
                        f"`{family.entry_path}` defines `{family.symbol}`; read it to see how the value is computed.")
        if not entry_body or entry_body.startswith("Error:"):
            raise RuntimeError(f"{family.name}: failed reading {family.entry_path}")
        const_body = do("read", {"path": family.const_path},
                        f"`{family.entry_path}` imports constants from `{family.const_path}`; read it to get their exact values.")
        if not const_body or const_body.startswith("Error:"):
            raise RuntimeError(f"{family.name}: failed reading {family.const_path}")
        steps.append((Action("answer", {"text": family.answer},
                             f"{family.derivation} Reply with just the number without changing any files."), ""))
        if _snapshot(root) != before:
            raise RuntimeError(f"{family.name}: workspace modified during read_only_qa replay")
        if any(leaks(o) for _, o in steps):
            raise RuntimeError(f"{family.name}: host path leaked")
        source = {"kind": "read_only_qa", "family": family.name, "profile": profile.name,
                  "profile_version": profile.version}
        return _rows_from_steps(steps, family.prompt, f"{family.name}/{profile.name}",
                                family.name, source, profile, index)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def build(profiles: tuple[str, ...] = ("eval", "opencode"), tokenizer=None, max_length: int = 8192,
          profile_dir: Path = PROFILE_DIR) -> tuple[dict, dict]:
    loaded = [load_profile(p, profile_dir) for p in profiles]
    splits = {"train": [], "val": []}
    report = Counter()
    index = 0
    if tokenizer is not None:
        from training.train_qwen35 import encode_turn
    for fam in BLOCKED_FAMILIES:
        for profile in loaded:
            for read_script in (False, True):
                rows = build_blocked(fam, profile, index, read_script)
                index += 1
                for row in rows:
                    if tokenizer is not None:
                        encode_turn(row, tokenizer, max_length)
                    splits[fam.split].append(row)
                    report[f"{fam.split}:blocked_stop:{profile.name}"] += 1
    for fam in QA_FAMILIES:
        for profile in loaded:
            rows = build_qa(fam, profile, index)
            index += 1
            for row in rows:
                if tokenizer is not None:
                    encode_turn(row, tokenizer, max_length)
                splits[fam.split].append(row)
                report[f"{fam.split}:read_only_qa:{profile.name}"] += 1
    report["train_rows"], report["val_rows"] = len(splits["train"]), len(splits["val"])
    return splits, dict(sorted(report.items()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed_v5_non_repair"))
    parser.add_argument("--profiles", default="eval,opencode")
    parser.add_argument("--max-length", type=int, default=8192)
    args = parser.parse_args()
    from transformers import AutoTokenizer
    from training.train_qwen35 import BASE, REVISION
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
    splits, report = build(tuple(args.profiles.split(",")), tokenizer, args.max_length)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in splits.items():
        (args.out_dir / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
