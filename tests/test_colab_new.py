import unittest
from unittest import mock

from training import colab_new

L4 = {"accelerator": "L4", "variant": "VARIANT_GPU", "shape": "SHAPE_HIGHMEM"}
T4 = {"accelerator": "T4", "variant": "VARIANT_GPU", "shape": "SHAPE_HIGHMEM"}
SPECS = {"runtimeSpecs": [{"key": L4, "eligible": True}, {"key": T4, "eligible": True},
                          {"key": {**T4, "shape": "SHAPE_STANDARD"}, "eligible": True},
                          {"key": {**L4, "accelerator": "H100"}}]}


def fake(*operations):
    replies = iter(operations)
    return mock.Mock(side_effect=lambda method, path, **_: SPECS if path == "runtimespecs" else next(replies))


@mock.patch.object(colab_new.time, "sleep")
class CreateTest(unittest.TestCase):
    def test_waits_for_the_runtime_and_creates_it_once(self, _):
        call = fake({"name": "operations/1"}, {"name": "operations/1", "done": True, "response": {"name": "runtimes/x"}})
        self.assertEqual(colab_new.create(call, "L4"), {"name": "runtimes/x"})
        posts = [c for c in call.call_args_list if c.args[0] == "POST"]
        self.assertEqual([c.kwargs["json"] for c in posts], [{"runtimeSpec": L4}])

    def test_prefers_standard_shape(self, _):
        call = fake({"done": True, "response": {}})
        colab_new.create(call, "T4")
        self.assertEqual(call.call_args.kwargs["json"]["runtimeSpec"]["shape"], "SHAPE_STANDARD")

    def test_exits_when_refused_ineligible_or_too_slow(self, _):
        for call, gpu, wait in [(fake({"done": True, "error": {"code": 9}}), "L4", 300),
                                (fake(), "H100", 300), (fake({"name": "operations/1"}), "L4", -1)]:
            with self.subTest(gpu=gpu, wait=wait), self.assertRaises(SystemExit):
                colab_new.create(call, gpu, wait)


if __name__ == "__main__":
    unittest.main()
