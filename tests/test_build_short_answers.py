import random
import unittest

from data.v5 import build_short_answers as b


class ShortAnswerShardTest(unittest.TestCase):
    def test_held_out_templates_are_rejected_even_with_new_numbers_or_accents(self):
        self.assertTrue(b.too_close_to_held_out("Chỉ trả lời bằng số: 11 trừ 6 bằng bao nhiêu?"))
        self.assertTrue(b.too_close_to_held_out("Reply with exactly: ACK"))
        self.assertFalse(b.too_close_to_held_out("Write maple in uppercase. Output only the word."))

    def test_shard_is_clear_of_held_out_and_well_formed(self):
        rng = random.Random(3407)
        for split, families in (("train", b.TRAIN), ("val", b.VALIDATION)):
            rows = b.build(families, 15 if split == "train" else 8, rng, split)
            for row in rows:
                prompt = row["history"][0]["content"]
                self.assertFalse(b.too_close_to_held_out(prompt), prompt)
                self.assertTrue(row["target"]["reasoning_content"] and row["target"]["content"])
                self.assertIn(row["max_reasoning_tokens"], (b.SIMPLE_BUDGET, b.GREETING_BUDGET))
        self.assertFalse({r["family"] for r in b.build(b.TRAIN, 2, random.Random(1), "train")}
                         & {r["family"] for r in b.build(b.VALIDATION, 2, random.Random(1), "val")})


if __name__ == "__main__":
    unittest.main()
