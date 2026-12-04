import hashlib
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from transformers import AutoTokenizer

from scripts.train_qwen35_v4 import BASE, REVISION, encode_turn, finalize_gguf, installed_packages, smoke_turns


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
        budget_row = deepcopy(row)
        budget_row["max_reasoning_tokens"] = 3
        with self.assertRaisesRegex(ValueError, "over its budget"):
            encode_turn(budget_row, self.tokenizer, 4096)
        budget_row["max_reasoning_tokens"] = 200
        encode_turn(budget_row, self.tokenizer, 4096)
        direct = deepcopy(smoke_turns()[2])
        direct["max_reasoning_tokens"] = 40
        with self.assertRaisesRegex(ValueError, "without thinking"):
            encode_turn(direct, self.tokenizer, 4096)
        row["target"]["reasoning_content"] += " <tool_call>"
        with self.assertRaisesRegex(ValueError, "reasoning"):
            encode_turn(row, self.tokenizer, 4096)


class GgufExportTest(unittest.TestCase):
    def test_renames_quant_and_writes_sha256(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "gguf_gguf"  # newer Unsloth adds a _gguf suffix
            out.mkdir()
            (out / "model.Q4_K_M.gguf").write_bytes(b"quant")
            (out / "model.BF16.gguf").write_bytes(b"full")
            gguf = finalize_gguf([Path(tmp) / "gguf", out], "qwen-test", "q4_k_m")
            self.assertEqual(gguf.name, "qwen-test.Q4_K_M.gguf")
            self.assertEqual((out / "qwen-test.Q4_K_M.gguf.sha256").read_text(),
                             f"{hashlib.sha256(b'quant').hexdigest()}  qwen-test.Q4_K_M.gguf\n")
            with self.assertRaisesRegex(RuntimeError, "Expected one Q5_K_M"):
                finalize_gguf([out], "qwen-test", "q5_k_m")

    def test_installed_packages_lists_transformers(self):
        self.assertTrue(any(p.lower().startswith("transformers==") for p in installed_packages()))
