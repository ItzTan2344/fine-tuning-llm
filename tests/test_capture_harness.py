import unittest

from scripts.capture_harness_request import extract_profile

TOOLS = [{"type": "function", "function": {"name": "read", "parameters": {}}},
         {"type": "function", "function": {"name": "edit", "parameters": {}}}]


class ExtractProfileTest(unittest.TestCase):
    def test_extract_profile_takes_system_and_tools(self):
        request = {"messages": [{"role": "system", "content": "You are OpenCode."},
                                {"role": "user", "content": "hi"}], "tools": TOOLS}
        self.assertEqual(extract_profile(request, "opencode", "2.4.2", "2026-12-04"),
                         {"harness": "opencode", "version": "2.4.2", "captured": "2026-12-04",
                          "system": "You are OpenCode.", "tools": TOOLS})

    def test_extract_profile_without_system(self):
        request = {"messages": [{"role": "user", "content": "hi"}], "tools": TOOLS}
        self.assertIsNone(extract_profile(request, "pi", "1", "2026-12-04")["system"])

    def test_extract_profile_requires_tools(self):
        with self.assertRaises(ValueError):
            extract_profile({"messages": [{"role": "user", "content": "hi"}]}, "pi", "1", "2026-12-04")


class ScrubSystemTest(unittest.TestCase):
    def test_removes_personal_instructions_and_paths(self):
        from scripts.capture_harness_request import scrub_system
        system = ("You are an AI agent.\n\nInstructions from: C:/Users/Jane Doe/.claude/CLAUDE.md\n# Personal notes\n\n"
                  "- private benchmark at D:/bench\n\n\nToday's date: Fri Dec 04 2026\n<env>\n"
                  "  Working directory: C:/Users/JANEDO~1/AppData/Local/Temp/x\n"
                  "  Workspace root folder: C:/Users/Jane Doe/AppData/Local/Temp/x\n"
                  "  Prefer C:/Users/Jane Doe/AppData/Local/Temp/opencode over generic system temporary directories\n"
                  "</env>").replace("/", chr(92))  # Windows backslashes, without escape noise
        cleaned = scrub_system(system)
        for private in ("Personal notes", "Jane Doe", "JANEDO~1", "bench", "Instructions from"):
            self.assertNotIn(private, cleaned)
        self.assertIn("Today's date: Fri Dec 04 2026", cleaned)
        self.assertIn("Working directory: C:" + chr(92) + "projects" + chr(92) + "app", cleaned)
