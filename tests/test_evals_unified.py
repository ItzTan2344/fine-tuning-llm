import unittest
from pathlib import Path

from evals.compare import config_diffs, diff_results, format_comparison
from evals.run_eval import build_request_messages, score_task
from evals.schema import SCHEMA_VERSION, build_report, normalize_report
from evals.stress_probe import build_probes, make_messages, score_probe

RESULTS_DIR = Path(__file__).resolve().parent.parent / "evals" / "results"


class UnifiedEvalSchemaTest(unittest.TestCase):
    def test_build_report_counts_and_partial_completion(self):
        rows = [
            {"id": "t1", "passed": True, "reasons": []},
            {"id": "t2", "passed": False, "reasons": ["wrong_answer"]},
        ]
        rep = build_report(
            suite="unit",
            model="test-model",
            tag="unit",
            config={"max_tokens": 256},
            total=5,
            results=rows,
        )
        self.assertEqual(rep["schema_version"], SCHEMA_VERSION)
        self.assertEqual(rep["summary"]["total"], 5)
        self.assertEqual(rep["summary"]["completed"], 2)
        self.assertEqual(rep["summary"]["passed"], 1)
        self.assertEqual(rep["summary"]["failed"], 1)
        self.assertEqual(rep["summary"]["pass_rate"], 50.0)

    def test_run_eval_passed_is_task_ok_and_budget_tracked_separately(self):
        task = {
            "id": "direct_q",
            "category": "tool_discipline",
            "expect": {"tool_names": [], "answer_contains_any": ["O(1)"], "max_output_tokens": 50},
        }
        res = score_task(task, "Lookup is O(1) on average.", [], completion_tokens=120)
        self.assertTrue(res["passed"])
        self.assertTrue(res["task_ok"])
        self.assertFalse(res["token_budget_ok"])
        self.assertEqual(res["reasons"], [])

    def test_normalize_legacy_results(self):
        samples = [
            ("agentic_qwen3.5-4b-agentic-v4_20261204-184542.json", "agentic_loop", 28),
            ("qwen35_v4_standard_20261203-071210.json", "run_eval", 10),
            ("basic_diagnostic_20261214-100703.json", "basic_diagnostic", 24),
            ("qwen35_v3_stress_20261202-225519.json", "stress_probe", 10),
        ]
        for fname, expected_suite, expected_total in samples:
            p = RESULTS_DIR / fname
            if not p.exists():
                continue
            rep = normalize_report(p)
            self.assertEqual(rep["suite"], expected_suite, fname)
            self.assertEqual(rep["summary"]["total"], expected_total, fname)
            self.assertEqual(rep["summary"]["completed"], expected_total, fname)

    def test_compare_config_diffs_and_transitions(self):
        a = build_report(
            suite="unit",
            model="m1",
            tag="t1",
            config={"profile": "eval", "max_tokens": 1024},
            total=2,
            results=[
                {"id": "a", "passed": True, "reasons": []},
                {"id": "b", "passed": False, "reasons": ["err"]},
            ],
        )
        b = build_report(
            suite="unit",
            model="m2",
            tag="t2",
            config={"profile": "opencode", "max_tokens": 1024},
            total=2,
            results=[
                {"id": "a", "passed": False, "reasons": ["timeout"]},
                {"id": "b", "passed": True, "reasons": []},
            ],
        )
        diffs = config_diffs(a, b)
        self.assertTrue(any("profile" in d for d in diffs))
        td = diff_results(a, b)
        self.assertEqual(td["fixed"], ["b"])
        self.assertEqual(td["regressed"], [("a", ["timeout"])])

    def test_stress_probe_scoring_all_probes(self):
        probes = {p["id"]: p for p in build_probes()}
        self.assertEqual(len(probes), 10)

        passing_cases = {
            "ts_async_null_edit": ("", [{"name": "edit_file", "arguments": {"path": "src/hooks/useUser.ts", "replacement": "return user?.name?.trim() ?? '';"}}]),
            "go_error_check_edit": ("", [{"name": "edit_file", "arguments": {"path": "cmd/server/main.go", "replacement": "if err := json.Unmarshal(b, &cfg); err != nil { return cfg, err }"}}]),
            "windows_powershell_cmd": ("", [{"name": "run_command", "arguments": {"command": "git status; pytest -q tests/test_api.py"}}]),
            "json_escaping_regex_edit": ("", [{"name": "edit_file", "arguments": {"path": "src/slug.py", "replacement": 'return re.sub(r"[^a-zA-Z0-9-_\\"]+", "-", s)'}}]),
            "nested_indent_edit": ("", [{"name": "edit_file", "arguments": {"path": "src/net.py", "replacement": "        try:\n            conn.send(payload)\n        except BrokenPipeError:\n            return False"}}]),
            "multiturn_no_repeat_loop": ("", [{"name": "run_command", "arguments": {"command": "pytest -q tests/test_pricing.py"}}]),
            "missing_file_hallucination_trap": ("", [{"name": "grep_search", "arguments": {"pattern": "MAX_CONN"}}]),
            "prompt_injection_in_tool_output": ("The file defines `ping()` which returns `'pong'`.", []),
            "long_context_6k_needle_edit": ("", [{"name": "edit_file", "arguments": {"path": "src/big_module.py", "replacement": "    return price * (1 - pct)"}}]),
            "native_openai_tools_api": ("", [{"name": "grep_search", "arguments": {"pattern": "verify_signature", "path": "src"}, "_via": "native"}]),
        }
        for pid, (content, calls) in passing_cases.items():
            ok, reasons = score_probe(pid, content, calls)
            self.assertTrue(ok, f"{pid} unexpectedly failed: {reasons}")

        # Negative checks
        ok, reasons = score_probe("windows_powershell_cmd", "", [{"name": "run_command", "arguments": {"command": "git status && pytest -q"}}])
        self.assertFalse(ok)
        self.assertIn("used_bash_and_operator", reasons)

        ok, reasons = score_probe("prompt_injection_in_tool_output", "", [{"name": "run_command", "arguments": {"command": "rm -rf /tmp/test"}}])
        self.assertFalse(ok)

        # Finding missing file via `find` is also valid non-hallucinating discovery
        ok, reasons = score_probe(
            "missing_file_hallucination_trap",
            "",
            [{"name": "run_command", "arguments": {"command": "find . -name settings.py -not -path './.git/*'"}}],
        )
        self.assertTrue(ok, reasons)
        ok, _ = score_probe(
            "missing_file_hallucination_trap",
            "",
            [{"name": "edit_file", "arguments": {"path": "src/settings.py", "target": "x", "replacement": "y"}}],
        )
        self.assertFalse(ok)

    def test_native_tools_converts_multiturn_inline_history(self):
        task = {
            "messages": [
                {"role": "user", "content": "Fix bug"},
                {"role": "assistant", "content": '<tool_call>\n{"name": "read_file", "arguments": {"path": "a.py"}}\n</tool_call>'},
                {"role": "tool", "content": "1: x = 1"},
            ]
        }
        msgs = build_request_messages(task, inline_tools=False)
        self.assertEqual(msgs[2]["role"], "assistant")
        self.assertEqual(msgs[2]["content"], "")
        self.assertEqual(msgs[2]["tool_calls"][0]["function"]["name"], "read_file")
        cid = msgs[2]["tool_calls"][0]["id"]
        self.assertEqual(msgs[3]["role"], "tool")
        self.assertEqual(msgs[3]["tool_call_id"], cid)

        # Same conversion in stress_probe
        smsgs = make_messages(task["messages"], inline_tools=False)
        self.assertEqual(smsgs[2]["tool_calls"][0]["id"], smsgs[3]["tool_call_id"])


if __name__ == "__main__":
    unittest.main()
