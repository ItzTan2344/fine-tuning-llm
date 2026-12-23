import json
import os
import tempfile
import unittest
from pathlib import Path

from data.v5.build_recovery import build, has_duplicate_unchanged_read, scrub, trajectory
from data.v5.families import FAMILIES, Family, Fix
from data.v5.profiles import load_profile

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

TINY = Family("tiny_sum", "python", "train", ["Fix the total.", "The total test fails.", "Make the test pass."],
              {"calc.py": "def total(values):\n    return sum(values) + 1\n",
               "test_calc.py": "from calc import total\n\n\ndef test_total():\n    assert total([1, 2]) == 3\n"},
              [Fix("calc.py", "sum(values) + 1", "sum(values)", "The total adds a stray 1.", "total")],
              "python -m pytest -q", ("root", "src_tests", "nested"))
TINY_VAL = Family("tiny_val", "python", "val", TINY.requests, TINY.files, TINY.fixes, TINY.check, TINY.layouts)
EVAL_ONLY = {"eval": 1.0}


def previous_failed_call(row):
    """(name, arguments) of the last call in the history if its result was an error, else None."""
    history = row["history"]
    if len(history) < 2 or history[-1]["role"] != "tool" or not history[-2].get("tool_calls"):
        return None
    result = history[-1]["content"]
    if result.startswith("Error") or result.startswith(("exit code 1", "exit code 127")):
        call = history[-2]["tool_calls"][0]["function"]
        return call["name"], json.dumps(call["arguments"], sort_keys=True)
    return None


class RecoveryBuilderTest(unittest.TestCase):
    def run_trajectory(self, family, layout, failure, profile="eval"):
        with tempfile.TemporaryDirectory() as tmp:
            return trajectory(family, layout, failure, load_profile(profile), Path(tmp))

    def test_trajectory_verifies(self):
        steps = self.run_trajectory(TINY, "root", "none")
        runs = [out for action, out in steps if action.kind == "run"]
        self.assertFalse(runs[0].startswith("exit code 0"))
        self.assertTrue(runs[-1].startswith("exit code 0"))
        self.assertEqual(steps[-1][0].kind, "answer")

    def test_missing_path_not_supervised(self):
        splits, _ = build([TINY], EVAL_ONLY, None, 8192, families_filter=None, combos=[("src_tests", "missing_path")])
        rows = splits["train"]
        guessed = [r for r in rows if any(m.get("tool_calls") and m["tool_calls"][0]["function"]["arguments"].get("path") == "calc.py"
                                         for m in r["history"] if m["role"] == "assistant")]
        self.assertTrue(guessed, "the guessed read should be in some history")
        for row in rows:
            args = (row["target"].get("tool_calls") or [{"function": {"arguments": {}}}])[0]["function"]["arguments"]
            self.assertNotEqual(args.get("path"), "calc.py")
        read_targets = [r for r in rows if r["target"].get("tool_calls")
                        and r["target"]["tool_calls"][0]["function"]["name"] == "read_file"]
        self.assertTrue(any("src/calc.py" in r["target"]["reasoning_content"] for r in read_targets if r["mode"] != "direct"))

    def test_no_repeat_of_failed_call(self):
        splits, _ = build([TINY], EVAL_ONLY, None, 8192, families_filter=None)
        checked = 0
        for row in splits["train"]:
            if row["target"].get("tool_calls") and previous_failed_call(row):
                call = row["target"]["tool_calls"][0]["function"]
                self.assertNotEqual((call["name"], json.dumps(call["arguments"], sort_keys=True)),
                                    previous_failed_call(row))
                checked += 1
        self.assertGreater(checked, 0, "no row followed a failed call")

    def test_scrub(self):
        root = Path(tempfile.gettempdir()) / "abc123"
        text = f"Error: FileNotFoundError: [Errno 2] No such file or directory: {str(root / 'src' / 'a.py')!r}"
        self.assertEqual(scrub(text, root), "Error: FileNotFoundError: [Errno 2] No such file or directory: 'src/a.py'")
        self.assertEqual(scrub(f"at {root.as_uri()}/tests/x.mjs:3:1 in 0.42s", root), "at tests/x.mjs:3:1 in 0.01s")
        short = Path("C:/Users/JANEDO~1/AppData/Local/Temp/abc123")  # Node percent-encodes "~" in file URLs
        self.assertEqual(scrub("at file:///C:/Users/JANEDO%7E1/AppData/Local/Temp/abc123/tests/x.mjs:6:8", short),
                         "at tests/x.mjs:6:8")
        splits, _ = build([TINY, TINY_VAL], EVAL_ONLY, None, 8192, families_filter=None)
        text = json.dumps(splits)
        for private in ("AppData", "\\\\Users\\\\", "/Users/", tempfile.gettempdir()):
            self.assertNotIn(private, text)

    def test_deterministic(self):
        first = build([TINY], EVAL_ONLY, None, 8192, families_filter=None)
        second = build([TINY], EVAL_ONLY, None, 8192, families_filter=None)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))

    def test_js_src_tests_pi(self):
        if not Path("data/harness_profiles/pi.json").exists():
            self.skipTest("Pi profile not captured yet")
        cart = next(f for f in FAMILIES if f.name == "cart_totals")
        steps = self.run_trajectory(cart, "src_tests", "none", "pi")
        self.assertTrue([out for action, out in steps if action.kind == "run"][-1].startswith("exit code 0"))

    def test_js_src_tests_opencode(self):
        cart = next(f for f in FAMILIES if f.name == "cart_totals")
        steps = self.run_trajectory(cart, "src_tests", "missing_path", "opencode")
        self.assertTrue([out for action, out in steps if action.kind == "run"][-1].startswith("exit code 0"))

    def test_locked_binary_link_error_is_retried(self):
        from unittest import mock
        import data.v5.build_recovery as builder
        outputs = iter(["exit code 101\nerror: linking with `link.exe` failed: exit code: 1104", "exit code 0\nok"])
        with mock.patch.object(builder, "execute_call", lambda *args: next(outputs)), \
                mock.patch.object(builder.time, "sleep", lambda seconds: None):
            self.assertEqual(builder.run_once_more_if_locked("eval", ("run_command", {"command": "cargo test"}),
                                                             Path(".")), "exit code 0\nok")

    def test_path_without_hides_dirs_with_commands(self):
        from data.v5.build_recovery import path_without
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            Path(a, "pytest.exe" if os.name == "nt" else "pytest").write_text("")
            Path(a, "pytest.exe" if os.name == "nt" else "pytest").chmod(0o755)
            self.assertEqual(path_without(("pytest",), os.pathsep.join([a, b])), b)

    def test_skipped_variants_are_replaced(self):
        cart = next(f for f in FAMILIES if f.name == "cart_totals")  # its empty_search variant always skips
        splits, report = build([cart], EVAL_ONLY, None, 8192, families_filter=None, max_variants=5)
        self.assertTrue(any(key.startswith("skipped:empty_search") for key in report))
        self.assertEqual(len({row["task_id"] for row in splits["train"]}), 5)

    def test_reasoning_cites_only_visible_evidence(self):
        import re
        two_fix = [f for f in FAMILIES if f.name in ("ledger_balance", "cart_totals")]
        for profile in ("eval", "opencode"):
            splits, _ = build(two_fix, {profile: 1.0}, None, 8192, combos=[("nested", "none"), ("root", "none")])
            for row in splits["train"]:
                reason = row["target"]["reasoning_content"]
                if row["mode"] == "direct":
                    continue
                seen = json.dumps([m for m in row["history"] if m["role"] != "system"]) + json.dumps(row["target"])
                for token in re.findall(r"`([^`]+)`", reason):
                    self.assertIn(token, seen, (row["task_id"], reason))
                if re.search(r"failure (points|moved)|still fails, now in", reason):
                    last_run = [m["content"] for m in row["history"] if m["role"] == "tool"
                                and m["content"].startswith("exit code") and " -name " not in m["content"]][-1]
                    for token in re.findall(r"`([^`]+)`", reason):
                        self.assertIn(token, last_run, (row["task_id"], reason))

    def test_shell_family_reads_check_script_when_output_is_silent(self):
        backup = next(f for f in FAMILIES if f.name == "backup_name")
        splits, report = build([backup], EVAL_ONLY, None, 8192, combos=[("root", "none"), ("nested", "none")])
        self.assertFalse([k for k in report if k.startswith("skipped")], report)

    def test_build_restores_environment(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as fake_bin:
            Path(fake_bin, "pytest.exe" if os.name == "nt" else "pytest").write_text("")
            with mock.patch.dict(os.environ, {"PATH": fake_bin + os.pathsep + os.environ["PATH"]}):
                before = dict(os.environ)
                build([TINY], EVAL_ONLY, None, 8192, combos=[("root", "missing_command"), ("root", "none")])
                self.assertEqual(dict(os.environ), before)

    def test_opencode_build_not_flagged_by_its_own_prompt(self):
        splits, _ = build([TINY], {"opencode": 1.0}, None, 8192, families_filter=None, combos=[("root", "none")])
        self.assertTrue(splits["train"])

    def test_missing_profile_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                build([TINY], {"pi": 1.0}, None, 8192, families_filter=None, profile_dir=Path(tmp))
            splits, _ = build([TINY], {"pi": 0.0, "eval": 1.0}, None, 8192, families_filter=None, profile_dir=Path(tmp))
            self.assertTrue(splits["train"])

    def test_overlength_dropped(self):
        from transformers import AutoTokenizer
        from training.train_qwen35 import BASE, REVISION
        tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
        splits, report = build([TINY], EVAL_ONLY, tokenizer, 64, families_filter=None)
        self.assertEqual(splits["train"], [])
        self.assertGreater(report["dropped_overlength"], 0)

    def test_discover_check_omits_command_and_lists_repo(self):
        with tempfile.TemporaryDirectory() as tmp:
            steps = trajectory(TINY, "src_tests", "none", load_profile("eval"), Path(tmp), discover_check=True)
        self.assertEqual(steps[0][0].kind, "list")
        self.assertEqual(steps[1][0].kind, "run")
        splits, report = build([TINY], EVAL_ONLY, None, 8192, max_variants=6)
        styles = {r["source"]["prompt_style"] for r in splits["train"]}
        self.assertEqual(styles, {"discover_check", "explicit_check"})
        for r in splits["train"]:
            user_msg = next(m["content"] for m in r["history"] if m["role"] == "user")
            if r["source"]["prompt_style"] == "discover_check":
                self.assertNotIn("Verify by running", user_msg)
            else:
                self.assertIn("Verify by running", user_msg)

    def test_edit_mismatch_does_not_reread_unchanged_file(self):
        splits, _ = build([TINY], EVAL_ONLY, None, 8192, combos=[("root", "edit_mismatch"), ("src_tests", "edit_mismatch")])
        self.assertTrue(splits["train"])
        for row in splits["train"]:
            self.assertFalse(has_duplicate_unchanged_read(row), row["task_id"])
