import subprocess
import tempfile
import unittest
from pathlib import Path

from evals.rust_tasks import changed_tests, git, parse_tests

SRC = "fn f() -> i32 { 1 }\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn t() { assert_eq!(super::f(), 2); }\n}\n"


class RustTasksTest(unittest.TestCase):
    def test_parse_tests(self):
        out = ("test a::b ... ok\ntest c ... FAILED\ntest dup ... ok\ntest dup ... FAILED\n"
               "test src/lib.rs - f (line 12) ... ok\ntest slow ... ignored\n")
        self.assertEqual(parse_tests(out), ({"a::b"}, {"c", "dup"}))

    def test_changed_tests(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            tree = Path(d)
            (tree / "src").mkdir()
            (tree / "tests").mkdir()
            (tree / "src/lib.rs").write_text(SRC, newline="\n")
            (tree / "tests/it.rs").write_text("#[test]\nfn x() {}\n", newline="\n")
            git(tree, "init", "-q")
            git(tree, "add", "-A")
            git(tree, "commit", "-q", "-m", "x")
            (tree / "src/lib.rs").write_text(SRC.replace("{ 1 }", "{ 2 }"), newline="\r\n")
            self.assertEqual(changed_tests(tree), [])  # source fix, CRLF rewrite
            (tree / "src/lib.rs").write_text(SRC.replace("f(), 2", "f(), 1"), newline="\n")
            (tree / "tests/it.rs").unlink()
            git(tree, "commit", "-aqm", "hide it")  # committing must not hide the change
            self.assertEqual(changed_tests(tree), ["src/lib.rs", "tests/it.rs"])


if __name__ == "__main__":
    unittest.main()
