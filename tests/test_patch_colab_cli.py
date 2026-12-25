import unittest

from training.patch_colab_cli import PATCHES, patched


class PatchTest(unittest.TestCase):
    def test_applies_once_then_is_a_no_op(self):
        for _, name, old, new in PATCHES:
            with self.subTest(name):
                result = patched(b"a " + old + b" b", old, new)
                self.assertEqual(result, b"a " + new + b" b")
                self.assertIsNone(patched(result, old, new))

    def test_refuses_unknown_source(self):
        _, _, old, new = PATCHES[0]
        for source in (b"", old + old):
            with self.assertRaises(SystemExit):
                patched(source, old, new)


if __name__ == "__main__":
    unittest.main()
