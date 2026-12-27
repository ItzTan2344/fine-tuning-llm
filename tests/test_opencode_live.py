import json
import unittest

from evals.agentic_loop import trace_metrics
from evals.opencode_live import build_config, parse_events, scrub_user


def tool(name, args, output="", exit_code=None, error=None):
    state = {"status": "error" if error else "completed", "input": args, "output": output, "error": error,
             "metadata": {"metadata": {"exit": exit_code}}}
    return json.dumps({"type": "tool_use", "part": {"tool": name, "state": state}})


def finish(reason, output=10):
    return json.dumps({"type": "step_finish", "part": {"reason": reason, "tokens": {"output": output}}})


class OpenCodeLiveTest(unittest.TestCase):
    def test_parses_trace_and_metrics(self):
        run = {"command": "pytest"}
        ev = parse_events([
            "not json", tool("read", {"path": "x.py"}, error="File not found: x.py"),
            tool("shell", run, "boom", 1), tool("shell", run, "boom", 1), finish("tool-calls"),
            tool("edit", {"path": "a.py"}, "Edited a.py"), tool("shell", run, "ok", 0),
            json.dumps({"type": "text", "part": {"text": "Fixed."}}), finish("stop")])
        self.assertEqual((ev["final"], ev["reason"], ev["tokens"], ev["verified"]), ("Fixed.", "stop", 20, True))
        self.assertEqual(trace_metrics(ev["trace"], ev["final"]),
                         {"missing_reads": 1, "repeated_failed_calls": 1, "empty_final": False})

    def test_unverified_edit_and_unfinished_run(self):
        ev = parse_events([tool("shell", {"command": "pytest"}, "", 1), tool("edit", {"path": "a.py"}, "Edited"),
                           finish("tool-calls")])
        self.assertFalse(ev["verified"])
        self.assertEqual(ev["final"], "")

    def test_scrub_user(self):
        raw = json.dumps({"a": r"C:\Users\Jane Doe\x", "b": r"C:\Users\JANEDO~1\y", "c": "/c/Users/Jane Doe/z"})
        self.assertEqual(json.loads(scrub_user(raw)),
                         {"a": r"C:\Users\user\x", "b": r"C:\Users\user\y", "c": "/c/Users/user/z"})

    def test_no_output_has_no_reason(self):
        self.assertIsNone(parse_events([])["reason"])

    def test_sampling_goes_in_model_options(self):
        cfg = build_config("m", 43, 32768, 4096, "http://x/v1")
        self.assertEqual(cfg["provider"]["lmstudio"]["models"]["m"]["options"], {"seed": 43, "temperature": 0.1})


if __name__ == "__main__":
    unittest.main()
