import json
import unittest
from collections import Counter

from data.v5_families import FAMILIES, Family, Fix, place, resolve
from evals.agentic_loop import TASKS

EVAL_IDENTIFIERS = ("moving_average", "truncate_words", "calc_total", "formatDuration", "fetch_with_retry",
                    "from_dict", "DEPLOY_TOKEN", "to_celsius", "parse_shelf_code", "apply_discount",
                    "BoundedQueue", "chunk(")


def js_family() -> Family:
    return Family("demo", "javascript", "train", ["Fix it."],
                  {"tags.mjs": "export const x = 1;\n",
                   "tags.test.mjs": "import { x } from '{{rel:tags.mjs}}';\n"},
                  [Fix("tags.mjs", "x = 1", "x = 2", "Set x.", "x")], "node {{path:tags.test.mjs}}",
                  ("root", "src_tests", "nested"))


class FamilyTest(unittest.TestCase):
    def test_rel_placeholder(self):
        files, mapping = place(js_family(), "src_tests")
        self.assertEqual(mapping, {"tags.mjs": "src/tags.mjs", "tags.test.mjs": "tests/tags.test.mjs"})
        self.assertIn("'../src/tags.mjs'", files["tests/tags.test.mjs"])
        self.assertEqual(resolve("node {{path:tags.test.mjs}}", mapping), "node tests/tags.test.mjs")
        files, _ = place(js_family(), "root")
        self.assertIn("'./tags.mjs'", files["tags.test.mjs"])

    def test_python_src_tests_adds_pytest_ini(self):
        family = next(f for f in FAMILIES if f.language == "python")
        files, _ = place(family, "src_tests")
        self.assertEqual(files["pytest.ini"], "[pytest]\npythonpath = src\n")
        files, _ = place(family, "nested")
        self.assertEqual(files["pytest.ini"], "[pytest]\npythonpath = app/core\n")

    def test_family_inventory(self):
        names = [f.name for f in FAMILIES]
        self.assertEqual(len(names), len(set(names)))
        train = [f for f in FAMILIES if f.split == "train"]
        val = [f for f in FAMILIES if f.split == "val"]
        self.assertGreaterEqual(len(train), 25)
        self.assertGreaterEqual(len(val), 5)
        self.assertGreaterEqual(sum(len(f.fixes) >= 2 for f in FAMILIES), 12)
        self.assertLessEqual({"python", "javascript", "typescript", "shell", "sql", "rust"},
                             set(Counter(f.language for f in train)))
        for family in FAMILIES:
            with self.subTest(family=family.name):
                self.assertGreaterEqual(len(family.requests), 3)
                for fix in family.fixes:
                    self.assertEqual(family.files[fix.path].count(fix.old), 1, fix.old)
                    self.assertIn(fix.symbol, family.files[fix.path])

    def test_no_eval_overlap(self):
        eval_text = [body for task in TASKS.values() for body in task["files"].values() if len(body) > 40]
        eval_text += [task["prompt"] for task in TASKS.values()]
        for family in FAMILIES:
            text = json.dumps([family.requests, family.files])
            for body in eval_text:
                self.assertNotIn(json.dumps(body)[1:-1], text, family.name)
            for identifier in EVAL_IDENTIFIERS:
                self.assertNotIn(identifier, text, (family.name, identifier))
