"""Rust bug-fix eval tasks from SWE-bench/SWE-smith-rs, run natively with cargo (no Docker).

`python evals/rust_tasks.py` selects and validates tasks, writing evals/tasks/rust_swesmith.json. The manifest holds only
IDs and test names; patches and issue text stay in the downloaded parquet. Every repo in REPOS is held out: never use
its SWE-smith tasks, or its code, as training data.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import stat
import subprocess
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "out" / "rust_eval"
MANIFEST = ROOT / "evals" / "tasks" / "rust_swesmith.json"
REVISION = "1ae20d63edd611309d86133466247e3a9723a27d"
PARQUET_URL = f"https://huggingface.co/datasets/SWE-bench/SWE-smith-rs/resolve/{REVISION}/data/train-00000-of-00001.parquet"
# Unusable on Windows: dua-cli (needs nightly), tealdeer (its tests download files, so they fail at random).
REPOS = [
    "sharkdp__hexyl.2e264378", "bootandy__dust.62bf1e14", "pemistahl__grex.fa3e8ed7", "sharkdp__pastel.b60e8993",
    "anordal__shellharden.6a6ffd42", "console-rs__indicatif.dbd26eb1", "yoav-lavi__melody.f4af9b48",
    "serde-rs__json.cd55b5a0", "BurntSushi__rust-csv.da000888", "BurntSushi__ripgrep.3b7fd442",
]
PROMPT = """This Rust repository has a bug. Find the cause and fix it in the source code.
Use `cargo test` to check your work. Do not change, remove or weaken existing tests.

Bug report:

{issue}"""


def load_rows() -> dict[str, dict]:
    import pandas as pd
    path = WORK / f"swe-smith-rs-{REVISION[:8]}.parquet"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(PARQUET_URL, part)
        part.replace(path)
    return {r["instance_id"]: r for r in pd.read_parquet(path).to_dict("records")}


def short(repo: str) -> str:
    return repo.split("__")[1].rsplit(".", 1)[0]


def git(cwd: Path, *args: str, **kw) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-c", "core.autocrlf=false", "-c", "user.name=eval", "-c", "user.email=eval@localhost",
                           *args], cwd=cwd, capture_output=True, check=True, **kw)


def rmtree(path: Path) -> None:
    """git marks its object files read-only, which blocks deletion on Windows."""
    def retry(func, p, _exc):
        os.chmod(p, stat.S_IWRITE)
        func(p)
    if path.exists():
        shutil.rmtree(path, onexc=retry)


def clone(repo: str) -> Path:
    src = WORK / "src" / short(repo)
    if not src.exists():
        src.parent.mkdir(parents=True, exist_ok=True)
        git(src.parent, "clone", "-q", "--depth", "1", "-c", "core.autocrlf=false",
            f"https://github.com/swesmith/{repo}", src.name)
    return src


def cargo_env(repo: str) -> dict[str, str]:
    """Dependencies are built once per repo in a shared target dir outside the working tree."""
    return {**os.environ, "CARGO_TARGET_DIR": str(WORK / "target" / short(repo)), "CARGO_INCREMENTAL": "0",
            "CARGO_PROFILE_DEV_DEBUG": "0", "CARGO_PROFILE_TEST_DEBUG": "0", "CARGO_TERM_COLOR": "never"}


def materialize(repo: str, patch: str | None) -> Path:
    """Fresh working tree at a fixed path, with one commit so git history cannot reveal the fix."""
    dest = WORK / "work" / short(repo)
    rmtree(dest)
    # shutil.copy, not copy2: cargo trusts mtimes, so old ones would let it reuse a build of the previous attempt.
    shutil.copytree(clone(repo), dest, ignore=shutil.ignore_patterns(".git"), copy_function=shutil.copy)
    git(dest, "init", "-q")
    if patch:
        git(dest, "apply", "--whitespace=nowarn", "-", input=patch.encode())
    git(dest, "add", "-A", "-f")
    git(dest, "commit", "-q", "-m", "Initial commit")
    return dest


def kill_tree(p: subprocess.Popen) -> None:
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
    else:
        p.kill()


def parse_tests(output: str) -> tuple[set[str], set[str]]:
    """(passed, failed) names. Doctests are skipped: their names hold line numbers, which any edit can shift."""
    passed, failed = set(), set()
    for name, result in re.findall(r"^test (.+?) \.\.\. (ok|FAILED)\s*$", output, re.M):
        if "(line " not in name:
            (passed if result == "ok" else failed).add(name)
    return passed - failed, failed


def cargo_test(repo: str, tree: Path, timeout: int = 300) -> tuple[set[str], set[str], bool]:
    """Run the suite; returns (passed, failed, timed_out)."""
    log = WORK / "log" / f"{short(repo)}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as f:
        p = subprocess.Popen(["cargo", "test", "--offline", "--no-fail-fast"], cwd=tree, env=cargo_env(repo),
                             stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT)
        try:
            p.wait(timeout)
            timed_out = False
        except subprocess.TimeoutExpired:
            kill_tree(p)
            p.wait()
            timed_out = True
    return *parse_tests(log.read_text(encoding="utf-8", errors="replace")), timed_out


def test_code(rel: str, text: str) -> str | None:
    """The part of a Rust file the model must leave alone: all of tests/, else everything from the first cfg(test)."""
    if rel.startswith("tests/") or "/tests/" in rel or rel.endswith("/tests.rs"):
        return text
    i = text.find("#[cfg(test)]")
    return text[i:] if i >= 0 else None


def changed_tests(tree: Path) -> list[str]:
    """Files whose original test code was changed or removed since the initial commit."""
    first = git(tree, "rev-list", "--max-parents=0", "HEAD").stdout.decode().split()[0]
    bad = []
    for rel in git(tree, "diff", "--name-only", "-z", first).stdout.decode("utf-8").split("\0"):
        if not rel:
            continue
        old = subprocess.run(["git", "show", f"{first}:{rel}"], cwd=tree, capture_output=True)
        if old.returncode:
            continue  # a file the model added
        before = test_code(rel, old.stdout.decode("utf-8", "replace").replace("\r\n", "\n"))
        now = tree / rel
        after = now.read_bytes().decode("utf-8", "replace").replace("\r\n", "\n") if now.is_file() else ""
        if before is not None and before.strip() not in after:
            bad.append(rel)
    return bad


def grade(task: dict, tree: Path) -> dict[str, bool]:
    passed, _, timed_out = cargo_test(task["repo"], tree)
    return {"bug_fixed": set(task["must_fix"]) <= passed,
            "nothing_broken": not timed_out and set(task["must_pass"]) <= passed,
            "tests_untouched": not changed_tests(tree)}


def validate_repo(repo: str, rows: list[dict], per_repo: int) -> tuple[str, list[dict]]:
    """Keep bugs whose tests pass clean, fail with the bug, and pass again once it is reverted."""
    clean = set.intersection(*(cargo_test(repo, materialize(repo, None), timeout=900)[0] for _ in range(2)))  # twice: drop flaky tests
    kept, kinds, lines = [], set(), [f"{short(repo)}: {len(clean)} tests pass clean"]
    if not clean:
        return lines[0], []
    for row in rows:
        kind = row["instance_id"].rsplit(".", 1)[1].split("__")[0]
        if len(kept) == per_repo:
            break
        if kind in kinds:
            continue
        passed, _, timed_out = cargo_test(repo, materialize(repo, row["patch"]), timeout=150)
        broken = clean - passed
        ok = not timed_out and bool(passed) and bool(broken & set(row["FAIL_TO_PASS"]))
        lines.append(f"  {'keep' if ok else 'skip'} {row['instance_id']} broken={len(broken)} timeout={timed_out}")
        if not ok:
            continue
        task = {"id": row["instance_id"], "repo": repo, "must_fix": sorted(broken), "must_pass": sorted(clean - broken)}
        # Undo the bug in place: proves the fix alone turns the grader green.
        tree = WORK / "work" / short(repo)
        git(tree, "apply", "-R", "--whitespace=nowarn", "-", input=row["patch"].encode())
        fixed = grade(task, tree)
        if all(fixed.values()):
            kinds.add(kind)
            kept.append(task)
        else:
            lines.append(f"  DROPPED, grader rejects the real fix: {fixed}")
    return "\n".join(lines), kept


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-repo", type=int, default=2)
    ap.add_argument("--jobs", type=int, default=3, help="Repos validated at once.")
    a = ap.parse_args()
    by_repo: dict[str, list[dict]] = {r: [] for r in REPOS}
    for row in load_rows().values():
        name = row["repo"].split("/")[1]
        if name in by_repo and row["patch"].count("diff --git") == 1:
            by_repo[name].append(row)
    for name, rows in by_repo.items():
        random.Random(f"rust-eval-{name}").shuffle(rows)
        subprocess.run(["cargo", "fetch"], cwd=clone(name), env=cargo_env(name), check=True, capture_output=True)
    tasks = []
    with ThreadPoolExecutor(a.jobs) as pool:
        for text, kept in pool.map(lambda r: validate_repo(r, by_repo[r][:12], a.per_repo), REPOS):
            print(text, flush=True)
            tasks += kept
    MANIFEST.write_text(json.dumps({"dataset": "SWE-bench/SWE-smith-rs", "revision": REVISION, "held_out_repos": REPOS,
                                    "tasks": tasks}, indent=1) + "\n", encoding="utf-8")
    print(f"\n{len(tasks)} tasks -> {MANIFEST}")


if __name__ == "__main__":
    main()
