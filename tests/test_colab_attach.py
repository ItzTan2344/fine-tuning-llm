import unittest
from types import SimpleNamespace

from training.colab_attach import pick_runtime

A, B = SimpleNamespace(endpoint="gpu-a"), SimpleNamespace(endpoint="gpu-b")


class PickRuntimeTest(unittest.TestCase):
    def test_picks_the_unattached_runtime(self):
        self.assertIs(pick_runtime([A], {}, "new"), A)
        self.assertIs(pick_runtime([A, B], {"old": A}, "new"), B)
        self.assertIs(pick_runtime([A, B], {}, "new", "gpu-b"), B)

    def test_refuses_unsafe_or_ambiguous_choices(self):
        for assignments, sessions, endpoint in [
            ([], {}, None), ([A, B], {}, None), ([A], {"old": A}, None),
            ([A], {"old": A}, "gpu-a"), ([A, B], {"new": A}, None), ([A], {}, "gone"),
        ]:
            with self.subTest(sessions=sessions, endpoint=endpoint), self.assertRaises(SystemExit):
                pick_runtime(assignments, sessions, "new", endpoint)


if __name__ == "__main__":
    unittest.main()
