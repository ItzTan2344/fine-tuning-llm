import hashlib
import unittest
from unittest import mock

import data.v5.mix as mix
from evals.agentic_loop import TASKS


def row(family="fam", mode="dropped", history=None, target=None):
    return {"task_id": f"{family}/root", "family": family, "mode": mode,
            "history": history or [{"role": "user", "content": "Fix the thing."}],
            "target": target or {"role": "assistant", "reasoning_content": "Done.", "content": "Fixed."}}


def call(name, **arguments):
    return {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": arguments}}]}


class MixTest(unittest.TestCase):
    def test_cohort(self):
        self.assertEqual(mix.cohort(row(mode="direct")), "direct")
        self.assertEqual(mix.cohort(row()), "first_response")
        with_tool = row(history=[{"role": "user", "content": "x"}, call("read_file", path="a"),
                                 {"role": "tool", "content": "1: a"}])
        self.assertEqual(mix.cohort(with_tool), "tool_results")

    def test_leak_eval_body(self):
        body = next(body for body in TASKS["offbyone"]["files"].values() if len(body) > 40)
        leaked = row(history=[{"role": "user", "content": "x"}, call("read_file", path="a"),
                              {"role": "tool", "content": body}])
        self.assertTrue(mix.leakage_errors([leaked], []))

    def test_leak_private_hash(self):
        with mock.patch.object(mix, "PRIVATE_PROMPT_SHA256", hashlib.sha256(b"hello").hexdigest()):
            self.assertTrue(mix.leakage_errors([row(history=[{"role": "user", "content": "hello"}])], []))

    def test_split_overlap(self):
        self.assertTrue(mix.leakage_errors([row("shared")], [row("shared")]))

    def test_repeat_failed(self):
        failed = row(history=[{"role": "user", "content": "x"}, call("run_command", command="pytest"),
                              {"role": "tool", "content": "exit code 127\npytest: command not found"}],
                     target=call("run_command", command="pytest"))
        self.assertTrue(mix.repeats_failed_call(failed))
        self.assertTrue(mix.leakage_errors([failed], []))
        recovered = {**failed, "target": call("run_command", command="python -m pytest")}
        self.assertFalse(mix.repeats_failed_call(recovered))

    def test_leak_host_path(self):
        leaked = row(history=[{"role": "user", "content": "x"}, call("run_command", command="node t.mjs"),
                              {"role": "tool", "content": "at file:///C:/Users/JANEDO%7E1/AppData/Local/Temp/x/t.mjs:1"}])
        self.assertTrue(mix.leakage_errors([leaked], []))

    def test_leak_solution_body(self):
        body = next(iter(TASKS["layout_src_bug"]["solution"].values()))
        leaked = row(target={"role": "assistant", "reasoning_content": "", "content": body})
        self.assertTrue(mix.leakage_errors([leaked], []))

    def test_leak_single_eval_line(self):
        line = max(TASKS["layout_ts_src"]["files"]["src/queue.ts"].splitlines(), key=len)
        leaked = row(history=[{"role": "user", "content": "x"}, call("read_file", path="q.ts"),
                              {"role": "tool", "content": f"1: // other\n2: {line}\n"}])
        self.assertTrue(mix.leakage_errors([leaked], []))

    def test_shared_import_line_is_not_a_leak(self):
        common = row(history=[{"role": "user", "content": "x"}, call("read_file", path="t.mjs"),
                              {"role": "tool", "content": '1: import assert from "node:assert/strict";\n2: assert.ok(1);'}])
        self.assertEqual(mix.leakage_errors([common], []), [])

    def test_clean_rows_pass(self):
        self.assertEqual(mix.leakage_errors([row("a")], [row("b")]), [])

    def test_downsample_stratified(self):
        rows = [
            {**row(f"f{i % 4}", mode=mode), "source": {"profile": prof, "failure": fail}}
            for i in range(24)
            for prof in ("eval", "opencode")
            for fail in ("missing_path", "edit_mismatch")
            for mode in ("kept", "dropped")
        ]
        capped = mix.downsample_stratified(rows, cap=16, seed=42)
        self.assertEqual(len(capped), 16)
        self.assertEqual(capped, mix.downsample_stratified(rows, cap=16, seed=42))
        self.assertEqual({r["source"]["profile"] for r in capped}, {"eval", "opencode"})
        self.assertEqual({r["source"]["failure"] for r in capped}, {"missing_path", "edit_mismatch"})
        self.assertEqual({r["mode"] for r in capped}, {"kept", "dropped"})
        self.assertEqual(len(mix.downsample_stratified(rows, cap=0)), len(rows))

    def test_duplicate_unchanged_read_rejected(self):
        dup = row(history=[{"role": "user", "content": "x"}, call("read_file", path="a.py"),
                           {"role": "tool", "content": "1: x = 1"}],
                  target=call("read_file", path="a.py"))
        self.assertTrue(mix.leakage_errors([dup], []))
        after_edit = row(history=[{"role": "user", "content": "x"}, call("read_file", path="a.py"),
                                  {"role": "tool", "content": "1: x = 1"}, call("edit_file", path="a.py", target="x = 1", replacement="x = 2"),
                                  {"role": "tool", "content": "Updated a.py."}],
                         target=call("read_file", path="a.py"))
        self.assertEqual(mix.leakage_errors([after_edit], []), [])
