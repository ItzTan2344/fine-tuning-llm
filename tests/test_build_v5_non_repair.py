import unittest

from data.v5.build_non_repair import build
from data.v5.mix import leakage_errors


class NonRepairBuilderTest(unittest.TestCase):
    def test_build_eval_and_opencode_clean_and_no_leaks(self):
        splits, report = build(profiles=("eval", "opencode"), tokenizer=None)
        self.assertGreaterEqual(report["train_rows"], 80)
        self.assertGreaterEqual(report["val_rows"], 20)
        self.assertEqual(leakage_errors(splits["train"], splits["val"]), [])
        kinds = {r["source"]["kind"] for r in splits["train"]}
        self.assertEqual(kinds, {"blocked_stop", "read_only_qa"})
        profiles = {r["source"]["profile"] for r in splits["train"]}
        self.assertEqual(profiles, {"eval", "opencode"})
        # Every blocked_stop final answer mentions the missing credential/env var
        for row in splits["train"] + splits["val"]:
            if row["source"]["kind"] == "blocked_stop" and not row["target"].get("tool_calls"):
                self.assertIn("Blocked:", row["target"]["content"])
            # No target ever edits a file
            for tc in row["target"].get("tool_calls") or []:
                self.assertNotIn(tc["function"]["name"], ("edit_file", "edit", "write_file", "write"))
