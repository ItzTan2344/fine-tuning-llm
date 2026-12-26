import json
import unittest

from data.v5.build_recovery import has_duplicate_unchanged_read, leaks
from data.v5.build_tool_precision import build
from data.v5.mix import leakage_errors


class ToolPrecisionBuilderTest(unittest.TestCase):
    def test_build_eval_and_opencode(self):
        splits, report = build(["eval", "opencode"], tokenizer=None, max_length=8192)
        self.assertGreaterEqual(len(splits["train"]), 100)
        self.assertGreaterEqual(len(splits["val"]), 20)
        self.assertEqual(leakage_errors(splits["train"], splits["val"]), [])

        kinds = {r["source"]["kind"] for r in splits["train"]}
        self.assertEqual(kinds, {"no_tool_with_tools", "line_read", "parallel_batch", "targeted_cmd", "direct_edit"})

        for split_rows in splits.values():
            for row in split_rows:
                self.assertFalse(has_duplicate_unchanged_read(row))
                self.assertFalse(leaks(json.dumps(row["target"])))
                kind = row["source"]["kind"]
                tcs = row["target"].get("tool_calls") or []
                if kind == "no_tool_with_tools":
                    self.assertEqual(tcs, [])
                    self.assertTrue(row["tools"])
                    self.assertTrue(row["target"]["content"].strip())
                elif kind == "line_read":
                    self.assertEqual(len(tcs), 1)
                    args = tcs[0]["function"]["arguments"]
                    if row["source"]["profile"] == "eval":
                        self.assertIn("start_line", args)
                        self.assertIn("end_line", args)
                    else:
                        self.assertIn("offset", args)
                        self.assertIn("limit", args)
                elif kind == "parallel_batch":
                    self.assertGreaterEqual(len(tcs), 2)
                elif kind == "direct_edit":
                    self.assertEqual(len(tcs), 1)
                    self.assertIn(tcs[0]["function"]["name"], ("edit_file", "edit"))
