import unittest
from copy import deepcopy

from transformers import AutoTokenizer

from scripts.train_qwen35_v4 import BASE, REVISION, encode_turn, smoke_turns


class TurnLabelsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION)

    def test_current_thinking_is_supervised_and_history_is_masked(self):
        kept, dropped, direct, final = smoke_turns()
        for row in (kept, dropped, direct, final):
            with self.subTest(mode=row["mode"], has_call="tool_calls" in row["target"]):
                sample = encode_turn(row, self.tokenizer, 4096)
                split = sample["labels"].index(next(x for x in sample["labels"] if x != -100))
                prompt = self.tokenizer.decode(sample["input_ids"][:split])
                target = self.tokenizer.decode(sample["labels"][split:])
                self.assertEqual(sample["labels"][:split], [-100] * split)
                self.assertTrue(target.endswith("<|im_end|>"))
                self.assertNotIn("<think>", target)
                if row["mode"] == "direct":
                    self.assertTrue(prompt.endswith("<think>\n\n</think>\n\n"))
                    self.assertNotIn("</think>", target)
                else:
                    self.assertTrue(prompt.endswith("<think>\n"))
                    self.assertEqual(target.count("</think>"), 1)
                if "tool_calls" in row["target"]:
                    self.assertIn("<function=run_command>", target)
                    if row["mode"] != "direct":
                        self.assertLess(target.index("</think>"), target.index("<tool_call>"))
                prior_note = kept["history"][1]["reasoning_content"]
                self.assertEqual(prior_note in prompt, row["mode"] == "kept")

    def test_rejects_overlength_and_tool_markup_in_reasoning(self):
        row = deepcopy(smoke_turns()[1])
        with self.assertRaisesRegex(ValueError, "token limit"):
            encode_turn(row, self.tokenizer, 4)
        row["target"]["reasoning_content"] += " <tool_call>"
        with self.assertRaisesRegex(ValueError, "reasoning"):
            encode_turn(row, self.tokenizer, 4096)
