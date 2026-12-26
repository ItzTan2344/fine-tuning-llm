"""Build replay-verified v5 recovery turns: template families × layouts × one injected failure, per harness profile.

Every tool call is executed for real through evals/agentic_loop.run_tool (via the profile mapping), so tool
outputs match what the model sees in the eval and in OpenCode/Pi. A failed call stays in the history and is
never a training target.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import posixpath
import re
import shutil
import sys
import tempfile
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from data.v4.build_pilot import MODES
from data.v5.families import FAMILIES, Family, is_test, place, resolve
from data.v5.profiles import PROFILE_DIR, Action, Profile, load_profile, render_call
from evals.agentic_loop import execute_call

FAILURES = ("none", "missing_path", "empty_search", "missing_command", "edit_mismatch", "wrong_runner", "stale_edit")
MISSING_COMMANDS = {"python": ("pytest", "py.test"), "javascript": ("jest", "vitest", "mocha"),
                    "typescript": ("jest", "vitest", "mocha")}
REASONS = {
    "discover_repo": ["The prompt does not name the test command or layout; list the repository files first.",
                      "Inspect the repository file layout first to see the language and tests."],
    "reproduce_discovered": ["The repository contains `{hint}`; run `{check}` to reproduce the failure.",
                             "Found `{hint}` in the repository; run `{check}` first to see the failure."],
    "reproduce": ["Run the check first to see the current failure.",
                  "Start by reproducing the failure with the project's check.",
                  "Reproduce the problem before reading any code."],
    # Tier 1: the token is in the latest check output. Tier 2: it is only in earlier output.
    "lookup_search": ["The failure points at `{symbol}`; search for where it is defined.",
                      "The failing check calls `{symbol}`. Find its definition before editing."],
    "lookup_find": ["The failure mentions `{name}`; look up where it lives instead of assuming a path.",
                    "The check output names `{name}`. Locate it first; the layout is not known yet."],
    "earlier_search": ["`{symbol}` appears in the output above; search for where it is defined.",
                       "The output above uses `{symbol}`. Search for its definition."],
    "earlier_find": ["The output above refers to `{name}`; look up where it lives instead of assuming a path.",
                     "Find `{name}`, which the output above refers to, before reading it."],
    "read_test": ["The failing test is `{test}`; read it to see which code it exercises.",
                  "Read `{test}`, the failing test, to see what it imports."],
    "read_evidence": ["{tool} shows `{name}` at `{path}`; read it.",
                      "The {tool} result puts `{name}` at `{path}`, so read that file.",
                      "{tool} found `{name}` at `{path}`. Read it before editing."],
    "next_lookup_search": ["The check still fails, now in `{symbol}`; find where that is defined.",
                           "One fix is in, but `{symbol}` still fails. Search for it next."],
    "next_lookup_find": ["The check still fails in `{name}`; locate that file next.",
                         "The first fix landed, but the failure moved to `{name}`. Find it."],
    "recheck": ["Rerun the same check after the edit.",
                "Run the check again to see whether the edit fixed it.",
                "Verify the edit with the same check."],
    "final": ["The check passes after the last edit.",
              "The final check run passed, so the work is done.",
              "Everything passes now; report the result."],
    "guess_read": ["Read the module that the failing test imports."],
    "guess_search": ["Search for the module's file name."],
    "guess_edit": ["Apply the fix."],
    "bad_command": ["Run the tests."],
}
FINAL_TEXT = ["Updated {files}. `{check}` now passes.",
              "Fixed {files}; `{check}` passes.",
              "Changed {files}, and `{check}` passes after the last edit."]


class SkipVariant(Exception):
    """A failure injection whose precondition does not hold on this host."""


def stable(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def pick(options: list[str], *key) -> str:
    return options[stable(*key) % len(options)]


def scrub(text: str, root: Path) -> str:
    """Make tool output repo-relative and deterministic."""
    def relative_missing(match: re.Match) -> str:
        raw = match.group(1).replace("\\\\", "\\")
        for base in (root, root.resolve()):
            try:
                return f"No such file or directory: '{Path(raw).relative_to(base).as_posix()}'"
            except ValueError:
                continue
        return match.group(0)
    text = re.sub(r"No such file or directory: '([^']*)'", relative_missing, text)
    forms = set()
    for base in {root, root.resolve()}:
        posix = base.as_posix()
        uri = base.as_uri() if base.is_absolute() else ""
        forms |= {str(base), posix, str(base).replace("\\", "\\\\"), uri, uri.replace("~", "%7E")} - {""}
        if re.match(r"^[A-Za-z]:/", posix):
            forms.add("/" + posix[0].lower() + posix[2:])  # Git Bash style
    for form in sorted(forms, key=len, reverse=True):
        for sep in ("/", "\\\\", "\\"):
            text = text.replace(form + sep, "")
        text = text.replace(form, ".")
    text = re.sub(r"\b(in|finished in) \d+(?:\.\d+)?s\b", r"\1 0.01s", text)
    return re.sub(r"-[0-9a-f]{16}\b", "-0000000000000000", text)  # cargo artifact hashes


def leaks(text: str) -> bool:
    return any(marker in text for marker in ("AppData", "\\Users\\", "/Users/", "\\\\Users\\\\",
                                             tempfile.gettempdir()))


def path_without(commands, path: str) -> str:
    """PATH minus directories that provide any of `commands`, so 'command not found' can be replayed."""
    return os.pathsep.join(d for d in path.split(os.pathsep) if d and not any(shutil.which(c, path=d) for c in commands))


def run_once_more_if_locked(profile: str, call: tuple[str, dict], root: Path) -> str:
    """Windows can keep a just-built test binary locked (LNK1104); rebuild once after a pause."""
    out = execute_call(profile, *call, root)
    for _ in range(3):
        if "exit code: 1104" not in out:
            break
        time.sleep(2)
        out = execute_call(profile, *call, root)
    return out


def lookup_options(latest: str, symbol: str, name: str, index: int, earlier: str = "") -> list[tuple[str, str]]:
    """(action kind, REASONS key) pairs whose cited token is visible: in the latest check output, else earlier."""
    prefix = "lookup" if index == 0 else "next_lookup"
    latest_options = [(kind, f"{prefix}_{kind}") for kind, token in (("search", symbol), ("find", name)) if token in latest]
    return latest_options or [(kind, f"earlier_{kind}") for kind, token in (("search", symbol), ("find", name))
                              if token in earlier]


def tool_label(profile: str, kind: str, name: str = "") -> str:
    """How the reasoning names a lookup: the tool the model called, or the command if it went through a shell."""
    args = {"pattern": name} if kind == "search" else ({"name": name} if kind == "find" else {})
    tool, rendered = render_call(profile, Action(kind, args))
    return rendered["command"].split()[0] if tool in ("run_command", "shell", "bash") else tool


def is_discover_check(family_name: str, layout: str, failure: str, profile_name: str) -> bool:
    """Deterministically omit the explicit check command on ~50% of variants so the model learns repo discovery."""
    if failure == "wrong_runner":
        return True
    return stable("prompt_style", family_name, layout, failure, profile_name) % 2 == 1


def has_duplicate_unchanged_read(row: dict) -> bool:
    """True if a supervised read target re-reads an unchanged full file already read in history."""
    tcs = row["target"].get("tool_calls") or []
    if not tcs:
        return False
    call = tcs[0]["function"]
    if call["name"] not in ("read_file", "read"):
        return False
    args = call.get("arguments") or {}
    if any(k in args for k in ("start_line", "end_line", "offset", "limit")):
        return False
    target_path = args.get("path")
    read_clean: set[str] = set()
    for msg in row["history"]:
        if msg.get("role") != "assistant":
            continue
        for tc in msg.get("tool_calls") or []:
            fn = tc["function"]["name"]
            fargs = tc["function"].get("arguments") or {}
            p = fargs.get("path")
            if fn in ("read_file", "read") and p and not any(k in fargs for k in ("start_line", "end_line", "offset", "limit")):
                read_clean.add(p)
            elif fn in ("edit_file", "edit", "write_file", "write") and p:
                read_clean.discard(p)
    return target_path in read_clean


@contextmanager
def patched_environ(**values: str):
    saved = os.environ.copy()
    os.environ.update(values)
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(saved)


def guess_path(actual: str) -> str:
    name = posixpath.basename(actual)
    return name if "/" in actual else f"src/{name}"


def trajectory(family: Family, layout: str, failure: str, profile: Profile, root: Path,
               discover_check: bool | None = None) -> list[tuple[Action, str]]:
    files, mapping = place(family, layout)
    for rel, body in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(body, encoding="utf-8", newline="\n")
    check = resolve(family.check, mapping)
    key = (family.name, layout, failure, profile.name)
    if discover_check is None:
        discover_check = is_discover_check(*key)
    steps: list[tuple[Action, str]] = []
    read_paths: set[str] = set()

    def do(kind: str, args: dict, reason: str, supervise: bool = True) -> str:
        action = Action(kind, args, reason, supervise)
        out = scrub(run_once_more_if_locked(profile.name, render_call(profile.name, action), root), root)
        steps.append((action, out))
        if kind == "read" and not out.startswith("Error:"):
            read_paths.add(args["path"])
        return out

    def require(condition: bool, why: str) -> None:
        if not condition:
            raise SkipVariant(why)

    listed_out = ""
    if failure == "wrong_runner":
        if family.language in ("javascript", "typescript", "shell"):
            wrong_cmd = "python -m pytest -q"
            why_list = "`python -m pytest -q` found no tests; list the repository files to see the actual language and test layout."
        elif family.language == "python":
            wrong_cmd = "node test/index.js"
            why_list = "`node test/index.js` failed; list the repository files to see the actual language and test layout."
        else:
            raise SkipVariant("wrong_runner not applicable for this language")
        bad_out = do("run", {"command": wrong_cmd}, pick(REASONS["bad_command"], *key), supervise=False)
        require(not bad_out.startswith("exit code 0"), f"wrong runner {wrong_cmd} unexpectedly passed")
        listed_out = do("list", {}, why_list)
        test_hints = [p for p in mapping.values() if (is_test(p) or p in check) and p in listed_out]
        hint = test_hints[0] if test_hints else next((p for p in mapping.values() if p in listed_out), "")
        reproduce = (f"The repository contains `{hint}`; run `{check}` instead."
                     if hint else f"Run the project's actual test command `{check}` instead.")
    elif discover_check:
        listed_out = do("list", {}, pick(REASONS["discover_repo"], *key))
        test_hints = [p for p in mapping.values() if (is_test(p) or p in check) and p in listed_out]
        hint = test_hints[0] if test_hints else next((p for p in mapping.values() if p in listed_out), "")
        reproduce = (pick(REASONS["reproduce_discovered"], *key).format(hint=hint, check=check)
                     if hint else pick(REASONS["reproduce"], *key))
    else:
        reproduce = pick(REASONS["reproduce"], *key)
    if failure == "missing_command":
        # Hide e.g. a venv's pytest script for this one call only; `python -m pytest` still works.
        hidden = path_without(MISSING_COMMANDS.get(family.language, ()), os.environ["PATH"])
        candidates = [c for c in MISSING_COMMANDS.get(family.language, ()) if not shutil.which(c, path=hidden)]
        require(bool(candidates), "no missing test command for this language")
        test_file = next(path for name, path in mapping.items() if name in family.check) if "{{" in family.check else ""
        bad = f"{candidates[0]} -q" if family.language == "python" else f"{candidates[0]} {test_file}".strip()
        with patched_environ(PATH=hidden):
            out = do("run", {"command": bad}, pick(REASONS["bad_command"], *key), supervise=False)
        require(out.startswith("exit code 127"), f"{candidates[0]} exists")
        reproduce = f"`{candidates[0]}` is not installed (exit code 127), so run the check with `{check}` instead."
    previous = do("run", {"command": check}, reproduce)
    if previous.startswith("exit code 0"):
        raise RuntimeError(f"{family.name}/{layout}: check passes before any fix")

    for i, fix in enumerate(family.fixes):
        actual, name = mapping[fix.path], posixpath.basename(mapping[fix.path])
        earlier = lambda: "\n".join(output for _, output in steps)
        # On ~50% of clean variants, read the failing test first so the model sees assertions before editing.
        if i == 0 and failure == "none" and stable("read_test_first", *key) % 2 == 1:
            tests = [p for p in mapping.values() if ((is_test(p) and (p in previous or p in listed_out)) or p in check)
                     and p not in read_paths]
            if tests:
                do("read", {"path": tests[0]}, pick(REASONS["read_test"], *key, "spec").format(test=tests[0]))

        if i == 0 and failure == "missing_path":
            guess = guess_path(actual)
            out = do("read", {"path": guess}, pick(REASONS["guess_read"], *key), supervise=False)
            require(out.startswith("Error: FileNotFoundError"), f"guessed path {guess} exists")
            out = do("find", {"name": name}, f"`{guess}` does not exist; look up where `{name}` actually lives.")
            evidence_tool = f"`{tool_label(profile.name, 'find', name)}`"
        elif i == 0 and failure == "empty_search":
            out = do("search", {"pattern": name}, pick(REASONS["guess_search"], *key), supervise=False)
            require(out.strip() in ("No matches.", "exit code 1"), f"{name} appears in file contents")
            out = do("find", {"name": name},
                     f"Searching file contents for `{name}` found nothing; look the file up by name instead.")
            evidence_tool = f"`{tool_label(profile.name, 'find', name)}`"
        elif actual in previous or actual in earlier():
            # Path is already visible in check output or earlier repo listing; skip redundant find/search.
            out = earlier()
            evidence_tool = (f"`{tool_label(profile.name, 'list')}`" if actual in listed_out and actual not in previous
                             else "The output above")
        else:
            # Cite only what the history shows: the latest check output first, then earlier output,
            # else read the failing test so the import becomes visible.
            options = lookup_options(previous, fix.symbol, name, i, earlier())
            if not options:
                # A test named in the failure output, or a check script named in the check command itself.
                tests = [p for p in mapping.values() if ((is_test(p) and p in previous) or p in check) and p not in read_paths]
                require(bool(tests), "check output names neither the code nor a test file")
                do("read", {"path": tests[0]}, pick(REASONS["read_test"], *key, i).format(test=tests[0]))
                options = lookup_options(previous, fix.symbol, name, i, earlier())
            require(bool(options), f"no visible evidence for {name}")
            tool, reason = options[stable(*key, i) % len(options)]
            reason = pick(REASONS[reason], *key, i).format(symbol=fix.symbol, name=name)
            out = do(tool, {"pattern": fix.symbol} if tool == "search" else {"name": name}, reason)
            require(actual in out, f"{tool} did not show {actual}")
            evidence_tool = f"`{tool_label(profile.name, tool, name)}`"
        if actual not in out:
            raise RuntimeError(f"{family.name}/{layout}: lookup did not show {actual}: {out[:200]}")
        if actual not in read_paths:
            do("read", {"path": actual}, pick(REASONS["read_evidence"], *key, i, "read").format(
                tool=evidence_tool, name=name, path=actual))
        edit_reason = fix.reason
        edit_old = fix.old
        if i == 0 and failure == "edit_mismatch":
            wrong = fix.old.replace(" ", "  ", 1) if " " in fix.old else fix.old + ";"
            out = do("edit", {"path": actual, "old": wrong, "new": fix.new}, pick(REASONS["guess_edit"], *key),
                     supervise=False)
            require(out.startswith("Error: target found 0 times"), "perturbed edit target still matches")
            # File is already in context from the preceding read; fix the target directly instead of re-reading.
            edit_reason = f"The edit target did not match `{actual}` exactly; use the exact text from the earlier read. {fix.reason}"
        elif i == 0 and failure == "stale_edit":
            require(family.language in ("python", "javascript", "typescript") and "\n" not in fix.old and " " in fix.old,
                    "stale_edit requires single-line fix with space")
            broken = fix.old.replace(" ", "  ", 1)
            require(broken != fix.old and fix.old not in broken, "perturbed stale_edit still contains old")
            out1 = do("edit", {"path": actual, "old": fix.old, "new": broken}, pick(REASONS["guess_edit"], *key),
                      supervise=False)
            require(out1.startswith("Updated"), "initial stale_edit did not apply")
            chk = do("run", {"command": check}, pick(REASONS["recheck"], *key, "stale"), supervise=False)
            require(not chk.startswith("exit code 0"), "stale_edit unexpectedly passed")
            out2 = do("edit", {"path": actual, "old": fix.old, "new": fix.new}, pick(REASONS["guess_edit"], *key),
                      supervise=False)
            require(out2.startswith("Error: target found 0 times"), "stale_edit target still matched")
            # File was modified since the earlier read, so re-reading it is necessary and passes the invariant.
            do("read", {"path": actual},
               f"`{actual}` was modified earlier so the edit target is stale; reread `{actual}` before editing.")
            edit_old = broken
            edit_reason = f"Use the exact current text from `{actual}` to apply the fix. {fix.reason}"
        out = do("edit", {"path": actual, "old": edit_old, "new": fix.new}, edit_reason)
        if not out.startswith("Updated"):
            raise RuntimeError(f"{family.name}/{layout}: edit failed: {out}")
        current = do("run", {"command": check}, pick(REASONS["recheck"], *key, i, "check"))
        if i == len(family.fixes) - 1:
            if not current.startswith("exit code 0"):
                raise RuntimeError(f"{family.name}/{layout}: check fails after the last fix: {current[:300]}")
        elif current.startswith("exit code 0") or current == previous:
            raise RuntimeError(f"{family.name}/{layout}: intermediate fix did not change the failure")
        previous = current

    changed = ", ".join(f"`{p}`" for p in dict.fromkeys(mapping[f.path] for f in family.fixes))
    text = pick(FINAL_TEXT, *key).format(files=changed, check=check)
    steps.append((Action("answer", {"text": text}, pick(REASONS["final"], *key)), ""))
    return steps


def rows_for(steps: list[tuple[Action, str]], family: Family, layout: str, failure: str, profile: Profile,
             index: int, check: str, discover_check: bool | None = None) -> list[dict]:
    request = pick(family.requests, family.name, layout, failure, profile.name)
    if discover_check is None:
        discover_check = is_discover_check(family.name, layout, failure, profile.name)
    user_prompt = request if discover_check else f"{request} Verify by running `{check}`."
    history = ([{"role": "system", "content": profile.system}] if profile.system else []) + [
        {"role": "user", "content": user_prompt}]
    source = {"kind": "template", "family": family.name, "language": family.language, "layout": layout,
              "failure": failure, "profile": profile.name, "profile_version": profile.version,
              "prompt_style": "discover_check" if discover_check else "explicit_check"}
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
            rows.append({"task_id": f"{family.name}/{layout}/{failure}/{profile.name}", "family": family.name,
                         "mode": mode, "history": list(history), "tools": profile.tools, "source": source,
                         "target": {**target, "reasoning_content": "" if mode == "direct" else action.reason}})
            turn += 1
        if action.kind != "answer":
            history.extend([target, {"role": "tool", "content": out}])
    return rows


def variants(family: Family, max_variants: int) -> list[tuple[str, str]]:
    combos = [(layout, failure) for layout in family.layouts for failure in FAILURES
              if (failure != "missing_command" or family.language in MISSING_COMMANDS)
              and (failure != "wrong_runner" or family.language in ("python", "javascript", "typescript", "shell"))
              and (failure != "stale_edit" or family.language in ("python", "javascript", "typescript"))]
    combos.sort(key=lambda combo: stable(family.name, *combo))
    chosen, layouts, failures = [], set(), set()
    for combo in combos:  # first cover every layout and failure kind, then fill
        if combo[0] not in layouts or combo[1] not in failures:
            chosen.append(combo)
            layouts.add(combo[0])
            failures.add(combo[1])
    chosen += [combo for combo in combos if combo not in chosen]
    return chosen  # build() takes the first max_variants that replay, so skipped ones are replaced


def build(*args, **kwargs) -> tuple[dict, dict]:
    with patched_environ(PYTHONDONTWRITEBYTECODE="1"):  # a same-size edit within one second would reuse stale bytecode
        return _build(*args, **kwargs)


def _build(families: list[Family], weights: dict[str, float], tokenizer, max_length: int, families_filter=None,
           combos=None, profile_dir: Path = PROFILE_DIR, max_variants: int = 5) -> tuple[dict, dict]:
    active = {name: weight for name, weight in weights.items() if weight > 0}
    profiles = {name: load_profile(name, profile_dir) for name in active}
    credit = {name: 0.0 for name in active}
    splits = {"train": [], "val": []}
    report = Counter()
    index = 0
    if tokenizer is not None:
        from training.train_qwen35 import encode_turn
    for family in families:
        if families_filter and family.name not in families_filter:
            continue
        built = 0
        for layout, failure in combos or variants(family, max_variants):
            if not combos and built >= max_variants:
                break
            for name in credit:  # smooth weighted round-robin keeps the profile mix deterministic
                credit[name] += active[name]
            chosen = max(credit, key=credit.get)
            credit[chosen] -= sum(active.values())
            profile = profiles[chosen]
            root = Path(tempfile.mkdtemp(prefix="v5rec_"))
            try:
                steps = trajectory(family, layout, failure, profile, root)
            except SkipVariant as skip:
                report[f"skipped:{failure}:{skip}"] += 1
                continue
            finally:
                shutil.rmtree(root, ignore_errors=True)
            check = resolve(family.check, place(family, layout)[1])
            # Check tool outputs only: OpenCode's scrubbed prompt legitimately names a generic C:\Users\user path.
            if any(leaks(out) for _, out in steps):
                raise RuntimeError(f"{family.name}/{layout}/{failure}: a host path survived scrubbing")
            rows = rows_for(steps, family, layout, failure, profile, index, check)
            index += 1
            built += 1
            for row in rows:
                if has_duplicate_unchanged_read(row):
                    raise RuntimeError(f"{row['task_id']}: supervised read repeats an already-read unchanged file")
                if tokenizer is not None:
                    try:
                        encode_turn(row, tokenizer, max_length)
                    except ValueError as error:
                        if "exceeds token limit" not in str(error):
                            raise
                        report["dropped_overlength"] += 1
                        continue
                splits[family.split].append(row)
                for field in ("profile", "language", "layout", "failure", "prompt_style"):
                    report[f"{family.split}:{field}:{row['source'][field]}"] += 1
    report["train_rows"], report["val_rows"] = len(splits["train"]), len(splits["val"])
    report.setdefault("dropped_overlength", 0)
    return splits, dict(sorted(report.items()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed_v5_recovery"))
    parser.add_argument("--profile-weights", default="opencode=0.5,eval=0.5",
                        help="Pi is deferred until it is chosen as a harness; add e.g. pi=0.4 after capturing it.")
    parser.add_argument("--max-length", type=int, default=8192,
                        help="Token limit per turn; OpenCode's prompt alone is about 6.6K tokens.")
    parser.add_argument("--max-variants-per-family", type=int, default=5)
    parser.add_argument("--families", help="Comma-separated family names (debugging).")
    args = parser.parse_args()
    weights = {name: float(value) for name, value in (part.split("=") for part in args.profile_weights.split(","))}
    from transformers import AutoTokenizer
    from training.train_qwen35 import BASE, REVISION
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
    splits, report = build(FAMILIES, weights, tokenizer, args.max_length,
                           set(args.families.split(",")) if args.families else None,
                           max_variants=args.max_variants_per_family)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in splits.items():
        (args.out_dir / f"{split}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if ":" not in k or k.startswith("skipped")}, indent=1))


if __name__ == "__main__":
    main()
