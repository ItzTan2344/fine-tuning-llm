import hashlib
import json
import shutil
import tempfile
import time
import unittest
from pathlib import Path

from evals.agentic_loop import TASKS, execute_call, run_tool, trace_metrics

ORIGINAL = {"offbyone": "5c4ad04ce0510be0", "feature_from_test": "68945ce554763d4f", "rename": "ec4c35810a4aebf3",
            "js_bug": "fb6ad172ff9b802b", "question_only": "ae4a64816f49a7ae", "multi_file_field": "d4fc14a85958821d",
            "root_cause_data": "2083e5c5d8dd9a6b", "blocked_stop": "b61bd93c779b808e"}


def materialize(files: dict, root: Path) -> None:
    for rel, body in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(body, encoding="utf-8", newline="\n")


class AgenticLoopTest(unittest.TestCase):
    def test_trace_metrics(self):
        trace = [
            {"tool": "read_file", "args": {"path": "src/a.py"}, "out": "Error: FileNotFoundError: no such file"},
            {"tool": "run_command", "args": {"command": "pytest"}, "out": "exit code 127\npytest: command not found"},
            {"tool": "read_file", "args": {"path": "tests/a.py"}, "out": "Error: FileNotFoundError: no such file"},
            {"tool": "run_command", "args": {"command": "pytest"}, "out": "exit code 127\npytest: command not found"},
            {"tool": "run_command", "args": {"command": "python -m pytest"}, "out": "exit code 0\n1 passed"},
            {"step": 5, "cap_hit": True},
        ]
        self.assertEqual(trace_metrics(trace, "  "),
                         {"missing_reads": 2, "repeated_failed_calls": 1, "empty_final": True})

    def test_rerun_after_edit_is_not_a_repeat(self):
        trace = [
            {"tool": "run_command", "args": {"command": "python -m pytest"}, "out": "exit code 1\nFAILED a"},
            {"tool": "edit_file", "args": {"path": "a.py", "target": "x", "replacement": "y"}, "out": "Updated a.py."},
            {"tool": "run_command", "args": {"command": "python -m pytest"}, "out": "exit code 1\nFAILED b"},
        ]
        self.assertEqual(trace_metrics(trace, "done")["repeated_failed_calls"], 0)

    def test_write_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(run_tool("write_file", {"path": "a/b/new.py", "content": "x = 1\ny = 2\n"}, Path(tmp)),
                             "Wrote a/b/new.py.")
            self.assertEqual(Path(tmp, "a", "b", "new.py").read_bytes(), b"x = 1\ny = 2\n")

    def test_absolute_path_from_pwd(self):
        # Models trained in real harnesses pass absolute paths; on Windows `pwd` prints the MSYS form (/tmp/...).
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "a.py").write_text("x = 1\n", newline="\n")
            pwd = run_tool("run_command", {"command": "pwd"}, Path(tmp)).splitlines()[1]
            self.assertEqual(run_tool("read_file", {"path": f"{pwd}/a.py"}, Path(tmp)), "1: x = 1")
            self.assertEqual(run_tool("read_file", {"path": str(Path(tmp, "a.py"))}, Path(tmp)), "1: x = 1")

    def test_command_timeout_kills_children(self):
        # On Windows a timed-out bash leaves its python child holding the pipe, which hung the run (2026-12-05).
        import evals.agentic_loop as loop
        old, loop.CMD_TIMEOUT = loop.CMD_TIMEOUT, 2
        try:
            with tempfile.TemporaryDirectory() as tmp:
                t0 = time.time()
                out = run_tool("run_command", {"command": "python -c 'import time; time.sleep(30)'"}, Path(tmp))
                self.assertLess(time.time() - t0, 15)
                self.assertIn("timed out", out)
        finally:
            loop.CMD_TIMEOUT = old

    def test_grep_skips_build_dirs_and_binaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            materialize({"src/ring.rs": "pub fn push() {}\n", "target/debug/out.txt": "push here\n",
                         "node_modules/x/index.js": "push()\n"}, Path(tmp))
            Path(tmp, "src", "blob.bin").write_bytes(b"\x00\x01push\x00")
            self.assertEqual(run_tool("grep_search", {"pattern": "push"}, Path(tmp)), "src/ring.rs:1:pub fn push() {}")

    def test_profile_malformed_args(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = execute_call("pi", "edit", {"path": "x"}, Path(tmp))
            self.assertTrue(out.startswith("Error:"), out)
            self.assertTrue(execute_call("pi", "edit", ["not", "an", "object"], Path(tmp)).startswith("Error:"))

    def test_layout_tasks_fail_then_pass(self):
        layout = {k: v for k, v in TASKS.items() if k.startswith("layout_")}
        self.assertEqual(len(layout), 6)
        for name, task in layout.items():
            with self.subTest(task=name):
                root = Path(tempfile.mkdtemp())
                try:
                    materialize(task["files"], root)
                    before = run_tool("run_command", {"command": task["check"]}, root)
                    self.assertFalse(before.startswith("exit code 0"), before)
                    materialize(task["solution"], root)
                    after = run_tool("run_command", {"command": task["check"]}, root)
                    self.assertTrue(after.startswith("exit code 0"), after)
                    for rel in task.get("frozen", []):
                        self.assertNotIn(rel, task["solution"])
                finally:
                    shutil.rmtree(root, ignore_errors=True)

    def test_existing_tasks_unchanged(self):
        for name, digest in ORIGINAL.items():
            body = json.dumps(TASKS[name], sort_keys=True).encode()
            self.assertEqual(hashlib.sha256(body).hexdigest()[:16], digest, name)
