import tempfile
import unittest
from pathlib import Path

from data.v5.profiles import LIST_COMMAND, Action, load_profile, render_call, to_eval_calls
from evals.agentic_loop import run_tool

FIND = "find . -name stats.py -not -path './.git/*'"
ACTIONS = {
    "read": Action("read", {"path": "src/stats.py"}),
    "search": Action("search", {"pattern": "total", "path": "src"}),
    "find": Action("find", {"name": "stats.py"}),
    "list": Action("list"),
    "edit": Action("edit", {"path": "a.py", "old": "x = 1", "new": "x = 2"}),
    "run": Action("run", {"command": "python -m pytest -q"}),
}
EXPECTED = {
    "eval": {
        "read": ("read_file", {"path": "src/stats.py"}),
        "search": ("grep_search", {"pattern": "total", "path": "src"}),
        "find": ("run_command", {"command": FIND}),
        "list": ("run_command", {"command": LIST_COMMAND}),
        "edit": ("edit_file", {"path": "a.py", "target": "x = 1", "replacement": "x = 2"}),
        "run": ("run_command", {"command": "python -m pytest -q"}),
    },
    "opencode": {
        "read": ("read", {"path": "src/stats.py"}),
        "search": ("grep", {"pattern": "total", "path": "src"}),
        "find": ("glob", {"pattern": "**/stats.py"}),
        "list": ("glob", {"pattern": "**/*"}),
        "edit": ("edit", {"path": "a.py", "oldString": "x = 1", "newString": "x = 2"}),
        "run": ("shell", {"command": "python -m pytest -q"}),
    },
    "pi": {
        "read": ("read", {"path": "src/stats.py"}),
        "search": ("bash", {"command": "grep -rn total src"}),
        "find": ("bash", {"command": FIND}),
        "list": ("bash", {"command": LIST_COMMAND}),
        "edit": ("edit", {"path": "a.py", "edits": [{"oldText": "x = 1", "newText": "x = 2"}]}),
        "run": ("bash", {"command": "python -m pytest -q"}),
    },
}


class ProfileTest(unittest.TestCase):
    def test_render_table(self):
        for profile, calls in EXPECTED.items():
            for kind, expected in calls.items():
                with self.subTest(profile=profile, kind=kind):
                    self.assertEqual(render_call(profile, ACTIONS[kind]), expected)

    def test_round_trip(self):
        for profile in EXPECTED:
            for kind, action in ACTIONS.items():
                with self.subTest(profile=profile, kind=kind):
                    eval_call = EXPECTED["eval"][kind]
                    if profile == "pi" and kind == "search":
                        eval_call = ("run_command", {"command": "grep -rn total src"})
                    self.assertEqual(to_eval_calls(profile, *render_call(profile, action)), [eval_call])

    def test_quotes_survive(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "note.txt").write_text("it's here\n", encoding="utf-8")
            [(tool, args)] = to_eval_calls("pi", *render_call("pi", Action("search", {"pattern": "it's"})))
            self.assertIn("it's here", run_tool(tool, args, Path(tmp)))

    def test_pi_multi_edit(self):
        calls = to_eval_calls("pi", "edit", {"path": "a.py", "edits": [{"oldText": "a", "newText": "b"},
                                                                       {"oldText": "c", "newText": "d"}]})
        self.assertEqual(calls, [("edit_file", {"path": "a.py", "target": "a", "replacement": "b"}),
                                 ("edit_file", {"path": "a.py", "target": "c", "replacement": "d"})])
        legacy = to_eval_calls("pi", "edit", {"path": "a.py", "oldText": "a", "newText": "b"})
        self.assertEqual(legacy, [("edit_file", {"path": "a.py", "target": "a", "replacement": "b"})])

    def test_malformed_pi_edit_raises(self):
        with self.assertRaises(ValueError):
            to_eval_calls("pi", "edit", {"path": "a"})

    def test_opencode_read_range_and_glob(self):
        self.assertEqual(to_eval_calls("opencode", "read", {"path": "a.py", "offset": 5, "limit": 10}),
                         [("read_file", {"path": "a.py", "start_line": 5, "end_line": 14})])
        self.assertEqual(to_eval_calls("opencode", "glob", {"pattern": "src/*.py"}),
                         [("run_command", {"command": "find . -path './src/*.py'"})])
        self.assertEqual(to_eval_calls("opencode", "write", {"path": "n.py", "content": "x"}),
                         [("write_file", {"path": "n.py", "content": "x"})])

    def test_missing_profile_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(FileNotFoundError, "capture_harness.py"):
                load_profile("pi", Path(tmp))

    def test_eval_profile_from_schema(self):
        profile = load_profile("eval")
        self.assertEqual([t["function"]["name"] for t in profile.tools],
                         ["grep_search", "read_file", "edit_file", "run_command"])
