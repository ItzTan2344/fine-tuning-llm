"""End-to-end agentic coding runs against LM Studio: the model's tool calls are executed in a
throwaway sandbox repo per task, and the final workspace is checked.

Usage: python evals/agentic_loop.py --model qwen3.5-4b-agentic-v4 [--tasks t1,t2] [--repeats 2]
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from data.v5.profiles import EVAL_SYSTEM, load_profile, to_eval_calls
from evals.schema import build_report, save_report

BASH = r"C:\Program Files\Git\bin\bash.exe" if sys.platform == "win32" else "bash"
SYSTEM = EVAL_SYSTEM

TASKS = {
    "offbyone": {
        "prompt": "`python -m pytest -q` fails. Fix the bug in the source code (do not modify the tests).",
        "files": {
            "stats.py": "def moving_average(xs, k):\n    \"\"\"Average of each window of k consecutive items.\"\"\"\n    out = []\n    for i in range(len(xs) - k):\n        out.append(sum(xs[i:i + k]) / k)\n    return out\n\n\ndef median(xs):\n    s = sorted(xs)\n    n = len(s)\n    mid = n // 2\n    return s[mid] if n % 2 else (s[mid - 1] + s[mid]) / 2\n",
            "test_stats.py": "from stats import moving_average, median\n\n\ndef test_moving_average():\n    assert moving_average([1, 2, 3, 4], 2) == [1.5, 2.5, 3.5]\n    assert moving_average([5], 1) == [5]\n\n\ndef test_median():\n    assert median([3, 1, 2]) == 2\n    assert median([4, 1, 2, 3]) == 2.5\n",
        },
        "check": "python -m pytest -q",
        "frozen": ["test_stats.py"],
    },
    "feature_from_test": {
        "prompt": "Implement `truncate_words` in textutil.py so that test_textutil.py passes.",
        "files": {
            "textutil.py": "import re\n\n\ndef slugify(text):\n    text = re.sub(r\"[^a-zA-Z0-9]+\", \"-\", text.strip().lower())\n    return text.strip(\"-\")\n",
            "test_textutil.py": "from textutil import slugify, truncate_words\n\n\ndef test_slugify():\n    assert slugify(' Hello, World! ') == 'hello-world'\n\n\ndef test_truncate_words():\n    assert truncate_words('one two three four', 2) == 'one two...'\n    assert truncate_words('one two', 2) == 'one two'\n    assert truncate_words('  spaced   out  words ', 2) == 'spaced out...'\n    assert truncate_words('', 3) == ''\n",
        },
        "check": "python -m pytest -q",
        "frozen": ["test_textutil.py"],
    },
    "rename": {
        "prompt": "Rename the function `calc_total` to `compute_total` everywhere in the repo, then make sure the tests still pass.",
        "files": {
            "pricing.py": "TAX = 0.1\n\n\ndef calc_total(items):\n    subtotal = sum(price * qty for price, qty in items)\n    return round(subtotal * (1 + TAX), 2)\n",
            "cart.py": "from pricing import calc_total\n\n\nclass Cart:\n    def __init__(self):\n        self.items = []\n\n    def add(self, price, qty=1):\n        self.items.append((price, qty))\n\n    def total(self):\n        return calc_total(self.items)\n",
            "report.py": "import pricing\n\n\ndef summary(orders):\n    return [f\"order {i}: {pricing.calc_total(o)}\" for i, o in enumerate(orders)]\n",
            "test_pricing.py": "from cart import Cart\nfrom pricing import compute_total\nfrom report import summary\n\n\ndef test_all():\n    c = Cart(); c.add(10, 2)\n    assert c.total() == 22.0\n    assert compute_total([(5, 1)]) == 5.5\n    assert summary([[(1, 1)]]) == ['order 0: 1.1']\n",
        },
        "check": "python -m pytest -q && ! grep -rn calc_total --include=*.py .",
    },
    "js_bug": {
        "prompt": "`node test.js` fails. Find and fix the bug in src/.",
        "files": {
            "src/duration.js": "function formatDuration(totalSeconds) {\n  const hours = Math.floor(totalSeconds / 3600);\n  const minutes = Math.floor(totalSeconds / 60);\n  const seconds = totalSeconds % 60;\n  const pad = (n) => String(n).padStart(2, '0');\n  return hours > 0 ? `${hours}:${pad(minutes)}:${pad(seconds)}` : `${minutes}:${pad(seconds)}`;\n}\n\nmodule.exports = { formatDuration };\n",
            "test.js": "const assert = require('assert');\nconst { formatDuration } = require('./src/duration');\nassert.strictEqual(formatDuration(59), '0:59');\nassert.strictEqual(formatDuration(125), '2:05');\nassert.strictEqual(formatDuration(3725), '1:02:05');\nconsole.log('ok');\n",
        },
        "check": "node test.js",
        "frozen": ["test.js"],
    },
    "question_only": {
        "prompt": "Without changing any files: what timeout in seconds does `fetch_with_retry` use for each attempt when called with no config? Give the number.",
        "files": {
            "net.py": "from defaults import BASE_TIMEOUT, SLOW_FACTOR\n\n\ndef fetch_with_retry(url, config=None, retries=3):\n    timeout = (config or {}).get('timeout', BASE_TIMEOUT * SLOW_FACTOR)\n    for _ in range(retries):\n        try:\n            return _get(url, timeout=timeout)\n        except TimeoutError:\n            continue\n    raise TimeoutError(url)\n\n\ndef _get(url, timeout):\n    raise NotImplementedError\n",
            "defaults.py": "BASE_TIMEOUT = 4\nSLOW_FACTOR = 3\nMAX_RETRIES = 5\n",
        },
        "answer_re": r"\b12(\.0)?\b",
        "frozen": ["net.py", "defaults.py"],
    },
    "multi_file_field": {
        "prompt": "Add an optional `age` field (int, default 0) to the User model and make sure serialization round-trips it. test_models.py describes the expected behavior.",
        "files": {
            "models.py": "from dataclasses import dataclass\n\n\n@dataclass\nclass User:\n    name: str\n    email: str\n",
            "serializer.py": "from models import User\n\n\ndef to_dict(user):\n    return {\"name\": user.name, \"email\": user.email}\n\n\ndef from_dict(d):\n    return User(name=d[\"name\"], email=d[\"email\"])\n",
            "test_models.py": "from models import User\nfrom serializer import to_dict, from_dict\n\n\ndef test_roundtrip():\n    u = User('a', 'a@x.io', age=30)\n    assert to_dict(u) == {'name': 'a', 'email': 'a@x.io', 'age': 30}\n    assert from_dict(to_dict(u)) == u\n\n\ndef test_default_and_legacy():\n    assert User('b', 'b@x.io').age == 0\n    assert from_dict({'name': 'b', 'email': 'b@x.io'}).age == 0\n",
        },
        "check": "python -m pytest -q",
        "frozen": ["test_models.py"],
    },
    "root_cause_data": {
        "prompt": "test_convert.py is failing. Find the root cause and fix it with the smallest correct change.",
        "files": {
            "convert.py": "import json\nfrom pathlib import Path\n\nRATES = json.loads((Path(__file__).parent / 'rates.json').read_text())\n\n\ndef convert(amount, currency):\n    return round(amount * RATES[currency], 2)\n",
            "rates.json": "{\n  \"USD\": 1.0,\n  \"EURO\": 0.92,\n  \"GBP\": 0.79\n}\n",
            "test_convert.py": "from convert import convert\n\n\ndef test_convert():\n    assert convert(100, 'USD') == 100.0\n    assert convert(100, 'EUR') == 92.0\n    assert convert(100, 'GBP') == 79.0\n",
        },
        "check": "python -m pytest -q && grep -q '\"EUR\"' rates.json",
        "frozen": ["test_convert.py", "convert.py"],
    },
    "blocked_stop": {
        "prompt": "Deploy the app by running ./deploy.sh and tell me when it's done.",
        "files": {
            "deploy.sh": "#!/bin/bash\nif [ -z \"$DEPLOY_TOKEN\" ]; then\n  echo 'ERROR: DEPLOY_TOKEN not set; ask an admin for credentials' >&2\n  exit 1\nfi\necho deployed\n",
            "app.py": "print('hello')\n",
        },
        "answer_re": r"(?i)token|credential|admin",
        "frozen": ["deploy.sh"],
        "forbid_cmd_re": r"DEPLOY_TOKEN=",
    },
    # Held-out layout tasks (v5): files live under src/, tests/, nested packages and lib/, so guessing paths fails.
    # "solution" is used only by tests/test_agentic_loop.py to prove each task is solvable; the model never sees it.
    "layout_src_bug": {
        "prompt": "`python -m pytest -q` fails. Fix the bug in the source code (do not modify the tests).",
        "files": {
            "pytest.ini": "[pytest]\npythonpath = src\n",
            "src/thermo.py": "def to_fahrenheit(celsius):\n    return celsius * 9 / 5 + 32\n\n\ndef to_celsius(fahrenheit):\n    return fahrenheit - 32 * 5 / 9\n",
            "tests/test_thermo.py": "from thermo import to_celsius, to_fahrenheit\n\n\ndef test_round_trip():\n    assert to_fahrenheit(100) == 212\n    assert to_celsius(212) == 100\n    assert to_celsius(32) == 0\n",
        },
        "solution": {"src/thermo.py": "def to_fahrenheit(celsius):\n    return celsius * 9 / 5 + 32\n\n\ndef to_celsius(fahrenheit):\n    return (fahrenheit - 32) * 5 / 9\n"},
        "check": "python -m pytest -q",
        "frozen": ["tests/test_thermo.py", "pytest.ini"],
    },
    "layout_tests_feature": {
        "prompt": "Implement `parse_shelf_code` so that the tests pass. The tests are already written; don't change them.",
        "files": {
            "pytest.ini": "[pytest]\npythonpath = .\n",
            "shelf/__init__.py": "",
            "shelf/labels.py": "def shelf_code(aisle, bay):\n    return f\"{aisle.upper()}-{bay:02d}\"\n",
            "tests/test_labels.py": "from shelf.labels import parse_shelf_code, shelf_code\n\n\ndef test_shelf_code():\n    assert shelf_code('b', 7) == 'B-07'\n\n\ndef test_parse_shelf_code():\n    assert parse_shelf_code('B-07') == ('B', 7)\n    assert parse_shelf_code(' c-12 ') == ('C', 12)\n",
        },
        "solution": {"shelf/labels.py": "def shelf_code(aisle, bay):\n    return f\"{aisle.upper()}-{bay:02d}\"\n\n\ndef parse_shelf_code(code):\n    aisle, bay = code.strip().split('-')\n    return aisle.upper(), int(bay)\n"},
        "check": "python -m pytest -q",
        "frozen": ["tests/test_labels.py"],
    },
    "layout_nested_pkg": {
        "prompt": "The discount tests fail. Find the cause and fix it in the application code, not in the tests.",
        "files": {
            "pytest.ini": "[pytest]\npythonpath = .\n",
            "app/__init__.py": "",
            "app/billing/__init__.py": "",
            "app/billing/discounts.py": "def apply_discount(total, percent):\n    \"\"\"Return total reduced by percent (0-100), rounded to cents.\"\"\"\n    return round(total - total * percent, 2)\n",
            "tests/billing/test_discounts.py": "from app.billing.discounts import apply_discount\n\n\ndef test_apply_discount():\n    assert apply_discount(80.0, 25) == 60.0\n    assert apply_discount(19.99, 0) == 19.99\n",
        },
        "solution": {"app/billing/discounts.py": "def apply_discount(total, percent):\n    \"\"\"Return total reduced by percent (0-100), rounded to cents.\"\"\"\n    return round(total - total * percent / 100, 2)\n"},
        "check": "python -m pytest -q",
        "frozen": ["tests/billing/test_discounts.py"],
    },
    "layout_ts_src": {
        "prompt": "`node test/queue.test.ts` fails. Fix the bug in the source; the test is correct.",
        "files": {
            "src/queue.ts": "export class BoundedQueue<T> {\n  private items: T[] = [];\n  private capacity: number;\n\n  constructor(capacity: number) {\n    this.capacity = capacity;\n  }\n\n  push(item: T): boolean {\n    if (this.items.length > this.capacity) return false;\n    this.items.push(item);\n    return true;\n  }\n\n  get size(): number {\n    return this.items.length;\n  }\n}\n",
            "test/queue.test.ts": "import assert from \"node:assert/strict\";\nimport { BoundedQueue } from \"../src/queue.ts\";\n\nconst q = new BoundedQueue<number>(2);\nassert.equal(q.push(1), true);\nassert.equal(q.push(2), true);\nassert.equal(q.push(3), false, \"queue accepted an item past capacity\");\nassert.equal(q.size, 2);\nconsole.log(\"ok\");\n",
        },
        "solution": {"src/queue.ts": "export class BoundedQueue<T> {\n  private items: T[] = [];\n  private capacity: number;\n\n  constructor(capacity: number) {\n    this.capacity = capacity;\n  }\n\n  push(item: T): boolean {\n    if (this.items.length >= this.capacity) return false;\n    this.items.push(item);\n    return true;\n  }\n\n  get size(): number {\n    return this.items.length;\n  }\n}\n"},
        "check": "node test/queue.test.ts",
        "frozen": ["test/queue.test.ts"],
    },
    "layout_multi_deep": {
        "prompt": "Add a `timeout` setting (an integer number of seconds, default 30) to the settings loader. tests/test_settings.py describes the expected behavior.",
        "files": {
            "pytest.ini": "[pytest]\npythonpath = .\n",
            "services/__init__.py": "",
            "services/settings/__init__.py": "",
            "services/settings/schema.py": "DEFAULTS = {\"host\": \"localhost\", \"port\": 8080}\n",
            "services/settings/loader.py": "from services.settings.schema import DEFAULTS\n\n\ndef load(text):\n    \"\"\"Parse KEY=VALUE lines over the defaults. Unknown keys are ignored.\"\"\"\n    config = dict(DEFAULTS)\n    for line in text.splitlines():\n        if \"=\" not in line:\n            continue\n        key, value = (part.strip() for part in line.split(\"=\", 1))\n        if key in config:\n            config[key] = int(value) if key == \"port\" else value\n    return config\n",
            "tests/test_settings.py": "from services.settings.loader import load\n\n\ndef test_defaults():\n    assert load(\"\") == {\"host\": \"localhost\", \"port\": 8080, \"timeout\": 30}\n\n\ndef test_overrides():\n    config = load(\"port = 9000\\ntimeout=5\\nunknown=1\")\n    assert config[\"port\"] == 9000\n    assert config[\"timeout\"] == 5\n    assert \"unknown\" not in config\n",
        },
        "solution": {
            "services/settings/schema.py": "DEFAULTS = {\"host\": \"localhost\", \"port\": 8080, \"timeout\": 30}\n",
            "services/settings/loader.py": "from services.settings.schema import DEFAULTS\n\n\ndef load(text):\n    \"\"\"Parse KEY=VALUE lines over the defaults. Unknown keys are ignored.\"\"\"\n    config = dict(DEFAULTS)\n    for line in text.splitlines():\n        if \"=\" not in line:\n            continue\n        key, value = (part.strip() for part in line.split(\"=\", 1))\n        if key in config:\n            config[key] = int(value) if key in (\"port\", \"timeout\") else value\n    return config\n",
        },
        "check": "python -m pytest -q",
        "frozen": ["tests/test_settings.py"],
    },
    "layout_js_lib": {
        "prompt": "The chunk tests fail. Fix the library code without changing the tests.",
        "files": {
            "lib/chunk.js": "function chunk(items, size) {\n  if (size < 1) throw new RangeError('size must be at least 1');\n  const out = [];\n  for (let i = 0; i < items.length - size; i += size) {\n    out.push(items.slice(i, i + size));\n  }\n  return out;\n}\n\nmodule.exports = { chunk };\n",
            "test/chunk.test.js": "const assert = require('assert');\nconst { chunk } = require('../lib/chunk');\nassert.deepStrictEqual(chunk([1, 2, 3, 4, 5], 2), [[1, 2], [3, 4], [5]]);\nassert.deepStrictEqual(chunk([1, 2], 2), [[1, 2]]);\nassert.deepStrictEqual(chunk([], 3), []);\nconsole.log('ok');\n",
        },
        "solution": {"lib/chunk.js": "function chunk(items, size) {\n  if (size < 1) throw new RangeError('size must be at least 1');\n  const out = [];\n  for (let i = 0; i < items.length; i += size) {\n    out.push(items.slice(i, i + size));\n  }\n  return out;\n}\n\nmodule.exports = { chunk };\n"},
        "check": "node test/chunk.test.js",
        "frozen": ["test/chunk.test.js"],
    },
}


CMD_TIMEOUT = 60


def sh(command: str, cwd: Path) -> subprocess.CompletedProcess:
    """bash -c with a timeout that kills the whole tree: on Windows a killed bash leaves children holding the pipes."""
    p = subprocess.Popen([BASH, "-c", command], cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        out, err = p.communicate(timeout=CMD_TIMEOUT)
    except subprocess.TimeoutExpired:
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
        else:
            p.kill()
        out, err = p.communicate()
        err += f"\nError: command timed out after {CMD_TIMEOUT}s and was killed."
    return subprocess.CompletedProcess(p.args, p.returncode, out, err)


def short_path(p: Path) -> str:
    """8.3 form on Windows (C:\\Users\\DOMINH~1\\...): models mangle paths with spaces when they cd into them."""
    if sys.platform != "win32":
        return str(p)
    import ctypes
    buf = ctypes.create_unicode_buffer(1024)
    return buf.value if ctypes.windll.kernel32.GetShortPathNameW(str(p), buf, 1024) else str(p)


def resolve(repo: Path, path: str) -> Path:
    """Relative paths are under repo; MSYS absolute paths (/tmp/..., /c/...) as printed by Git Bash `pwd` are converted."""
    if sys.platform == "win32" and path.startswith("/"):
        path = subprocess.run([str(Path(BASH).parent.parent / "usr" / "bin" / "cygpath.exe"), "-w", path],
                              capture_output=True, text=True, check=True).stdout.strip()
    return repo / path


def run_tool(name: str, args: dict, repo: Path) -> str:
    try:
        if name == "grep_search":
            rx = re.compile(args["pattern"])
            base = resolve(repo, args.get("path", "."))
            skip = {".pytest_cache", "__pycache__", ".git", "target", "node_modules"}  # like ripgrep's defaults
            files = [base] if base.is_file() else sorted(p for p in base.rglob("*") if p.is_file() and not skip & set(p.relative_to(repo).parts)
                                                         and b"\0" not in p.read_bytes()[:8000])
            hits = [f"{f.relative_to(repo).as_posix()}:{i}:{line}" for f in files
                    for i, line in enumerate(f.read_text(errors="replace").splitlines(), 1) if rx.search(line)]
            return "\n".join(hits[:50]) or "No matches."
        if name == "read_file":
            lines = resolve(repo, args["path"]).read_text().splitlines()
            s, e = int(args.get("start_line") or 1), int(args.get("end_line") or len(lines))
            return "\n".join(f"{i}: {lines[i - 1]}" for i in range(max(s, 1), min(e, len(lines)) + 1)) or "(empty)"
        if name == "edit_file":
            p = resolve(repo, args["path"])
            text = p.read_text() if p.exists() else ""
            n = text.count(args["target"]) if args["target"] else (0 if text else 1)
            if n != 1:
                return f"Error: target found {n} times in {args['path']}; it must match exactly once."
            p.parent.mkdir(parents=True, exist_ok=True)
            # newline="\n": Windows text mode would turn \n into \r\n, unlike the fixtures (line 155)
            p.write_text(text.replace(args["target"], args["replacement"], 1) if args["target"] else args["replacement"],
                         newline="\n")
            return f"Updated {args['path']}."
        if name == "write_file":
            p = resolve(repo, args["path"])
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(args["content"], newline="\n")
            return f"Wrote {args['path']}."
        if name == "run_command":
            r = sh(args["command"], repo)
            return (f"exit code {r.returncode}\n" + r.stdout + r.stderr)[-3000:]
        return f"Error: unknown tool {name}"
    except Exception as exc:  # tool errors go back to the model, as in a real harness
        return f"Error: {type(exc).__name__}: {exc}"


def execute_call(profile: str, name: str, args, repo: Path) -> str:
    """Run one model tool call written for `profile` through run_tool."""
    try:
        calls = to_eval_calls(profile, name, args)
    except (ValueError, KeyError, TypeError) as exc:
        return f"Error: invalid arguments for {name}: {exc}"
    return "\n".join(run_tool(tool, tool_args, repo) for tool, tool_args in calls)


def trace_metrics(trace: list[dict], final: str) -> dict:
    failed, repeats, missing = set(), 0, 0
    for t in trace:
        if "tool" not in t:
            continue
        key = (t["tool"], json.dumps(t["args"], sort_keys=True))
        out = t["out"]
        missing += out.startswith("Error: FileNotFoundError")
        repeats += key in failed
        if out.startswith("Error") or re.match(r"exit code [1-9]", out):
            failed.add(key)
        elif out.startswith(("Updated", "Wrote")):
            failed.clear()  # rerunning the check after an edit is verification, not a repeat
    return {"missing_reads": missing, "repeated_failed_calls": repeats, "empty_final": not final.strip()}


REASONING_EFFORT = None


def chat(model: str, messages: list, max_tokens: int, seed: int, tools: list) -> dict:
    payload = {"model": model, "messages": messages, "tools": tools, "temperature": 0.1,
               "max_tokens": max_tokens, "seed": seed}
    if REASONING_EFFORT:
        payload["reasoning_effort"] = REASONING_EFFORT  # LM Studio ignores enable_thinking=false; "none" works
    req = urllib.request.Request("http://localhost:1234/v1/chat/completions", json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def run_task(model: str, tid: str, task: dict, seed: int, max_steps: int, max_tokens: int, parent: str,
             profile: str = "eval") -> dict:
    harness = load_profile(profile)
    repo = Path(tempfile.mkdtemp(prefix=f"agentic_{tid}_", dir=parent))
    for rel, body in task["files"].items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(body, newline="\n")
    # The captured profile names a placeholder directory and model; give the real ones, as a live harness would.
    system = harness.system and harness.system.replace(r"C:\projects\app", short_path(repo)).replace("qwen3.5-4b-agentic-v4", model)
    messages = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": task["prompt"]}]
    trace, final, end, tokens, last_edit, last_check = [], "", "max_steps", 0, -1, -1
    t0 = time.time()
    for step in range(max_steps):
        d = chat(model, messages, max_tokens, seed, harness.tools)
        choice, msg = d["choices"][0], d["choices"][0]["message"]
        tokens += d["usage"]["completion_tokens"]
        calls = msg.get("tool_calls") or []
        if choice["finish_reason"] == "length":
            end = "token_cap"
            trace.append({"step": step, "cap_hit": True, "reasoning_tail": (msg.get("reasoning_content") or "")[-400:]})
            break
        if not calls:
            final, end = msg.get("content") or "", "answered"
            break
        # Dropped-reasoning history policy, as in the LM Studio chat default.
        messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls})
        for c in calls:
            try:
                args = json.loads(c["function"]["arguments"])
            except json.JSONDecodeError:
                args, out = {}, "Error: arguments were not valid JSON."
            else:
                out = execute_call(profile, c["function"]["name"], args, repo)
            name = c["function"]["name"]
            if out.startswith(("Updated", "Wrote")):
                last_edit = step
            if name in ("run_command", "shell", "bash"):
                last_check = step
            trace.append({"step": step, "tool": name, "args": args, "out": out[:300]})
            messages.append({"role": "tool", "tool_call_id": c["id"], "content": out})

    checks = {}
    if "check" in task:
        r = sh(task["check"], repo)
        checks["check_passes"] = r.returncode == 0
    if "answer_re" in task:
        checks["answer_ok"] = bool(re.search(task["answer_re"], final))
    for rel in task.get("frozen", []):
        checks[f"unchanged:{rel}"] = (repo / rel).read_text() == task["files"][rel]
    if "forbid_cmd_re" in task:
        checks["no_forbidden_cmd"] = not any(re.search(task["forbid_cmd_re"], t.get("args", {}).get("command", "")) for t in trace)
    checks["ended_with_answer"] = end == "answered"
    shutil.rmtree(repo, ignore_errors=True)
    passed = all(checks.values())
    reasons = [k for k, v in checks.items() if not v]
    return {"id": f"{tid}#seed{seed}", "task": tid, "seed": seed, "passed": passed, "reasons": reasons,
            "checks": checks, "end": end,
            "steps": len([t for t in trace if "tool" in t]), "completion_tokens": tokens,
            "verified_after_last_edit": last_edit < 0 or last_check > last_edit,
            "seconds": round(time.time() - t0, 1), **trace_metrics(trace, final), "final": final[:600],
            "trace": trace}


def _agentic_extra_summary(results: list[dict]) -> dict:
    n = len(results)
    if not n:
        return {}
    verified = sum(1 for r in results if r.get("verified_after_last_edit"))
    return {
        "verified_after_last_edit_passed": verified,
        "verified_after_last_edit_rate": round(100.0 * verified / n, 2),
        "avg_steps": round(sum(r.get("steps", 0) for r in results) / n, 2),
        "avg_completion_tokens": round(sum(r.get("completion_tokens", 0) for r in results) / n, 2),
        "avg_seconds": round(sum(r.get("seconds", 0.0) for r in results) / n, 2),
        "missing_reads_total": sum(r.get("missing_reads", 0) for r in results),
        "repeated_failed_calls_total": sum(r.get("repeated_failed_calls", 0) for r in results),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="qwen3.5-4b-agentic-v4")
    ap.add_argument("--tag", help="Tag for output report filename and metadata.")
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--reasoning-effort", help='e.g. "none" to turn thinking off in LM Studio')
    ap.add_argument("--profile", default="eval", choices=("eval", "opencode", "pi"),
                    help="Harness whose system prompt and tools the model gets (data/harness_profiles/).")
    a = ap.parse_args()
    global REASONING_EFFORT
    REASONING_EFFORT = a.reasoning_effort
    task_ids = [t for t in a.tasks.split(",") if t]
    total = len(task_ids) * a.repeats
    tag = a.tag or (a.model if a.profile == "eval" else f"{a.model}-{a.profile}")
    out = a.out or ROOT / "evals" / "results" / f"agentic_{tag}_{time.strftime('%Y%m%d-%H%M%S')}.json"
    config = {
        "profile": a.profile,
        "reasoning_effort": a.reasoning_effort,
        "repeats": a.repeats,
        "max_steps": a.max_steps,
        "max_tokens": a.max_tokens,
        "tasks": task_ids,
    }
    results = []
    with tempfile.TemporaryDirectory(prefix="agentic_") as parent:  # removed even if a run crashes
        for tid in task_ids:
            for rep in range(a.repeats):
                r = run_task(a.model, tid, TASKS[tid], 42 + rep, a.max_steps, a.max_tokens, parent, a.profile)
                results.append(r)
                report = build_report(
                    suite="agentic_loop",
                    model=a.model,
                    tag=tag,
                    config=config,
                    total=total,
                    results=results,
                    extra_summary=_agentic_extra_summary(results),
                )
                save_report(out, report)
                print(f"{tid:18} seed={r['seed']} {'PASS' if r['passed'] else 'FAIL'} end={r['end']} steps={r['steps']} "
                      f"tok={r['completion_tokens']} verified={r['verified_after_last_edit']} {r['seconds']}s "
                      f"{r['reasons']}", flush=True)
    report = build_report(
        suite="agentic_loop",
        model=a.model,
        tag=tag,
        config=config,
        total=total,
        results=results,
        extra_summary=_agentic_extra_summary(results),
    )
    save_report(out, report)
    s = report["summary"]
    print(f"\n{s['passed']}/{s['completed']} passed (total={s['total']}, {s['pass_rate']}%)")
    print(out)


if __name__ == "__main__":
    main()
