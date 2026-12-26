"""Build verified v5.4 tool-precision turns across harness profiles.

Targets the five static/agentic precision gaps observed in v5.3-rebal:
1. no_tool_with_tools: direct answers, diff reviews, and traceback explanations when tools are declared.
2. line_read: targeted line-range reads (start_line/end_line or offset/limit) from tracebacks/mismatches.
3. parallel_batch: 2-3 independent read or grep tool calls batched in a single assistant turn.
4. targeted_cmd: single-test pytest/node invocations and Windows PowerShell semicolon chaining.
5. direct_edit: immediate edit_file/edit when the file and error are already in context (including imports & regex).

File-based cases replay against real temp workspaces via evals/agentic_loop.execute_call to verify tool
outputs and edits.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from data.v4.build_pilot import MODES
from data.v5.build_recovery import has_duplicate_unchanged_read, leaks, run_once_more_if_locked, scrub
from data.v5.profiles import PROFILE_DIR, Action, Profile, load_profile, render_call


@dataclass(frozen=True)
class NoToolCase:
    name: str
    split: str
    category: str
    prompt: str
    reason: str
    answer: str


@dataclass(frozen=True)
class LineReadCase:
    name: str
    split: str
    prompt: str
    path: str
    content: str
    start_line: int
    end_line: int
    reason: str
    prior_error: str | None = None


@dataclass(frozen=True)
class ParallelBatchCase:
    name: str
    split: str
    prompt: str
    files: dict[str, str]
    actions: tuple[tuple[str, dict], ...]
    reason: str


@dataclass(frozen=True)
class TargetedCmdCase:
    name: str
    split: str
    prompt: str
    command: str
    reason: str
    extra_system: str = ""


@dataclass(frozen=True)
class DirectEditCase:
    name: str
    split: str
    prompt: str
    path: str
    content: str
    old: str
    new: str
    reason: str
    check_cmd: str | None = None
    extra_files: dict[str, str] | None = None


NO_TOOL_CASES: list[NoToolCase] = [
    # Conceptual / direct coding Q&A with tools present
    NoToolCase(
        "nt_dict_get", "train", "direct_qa",
        "In Python, what is the difference between `d[k]` and `d.get(k)`? Answer briefly without calling tools.",
        "This is a conceptual Python question; no repository inspection is needed.",
        "`d[k]` raises `KeyError` if `k` is missing, whereas `d.get(k)` returns `None` (or a specified default) without raising.",
    ),
    NoToolCase(
        "nt_tuple_list", "train", "direct_qa",
        "Why can a Python `tuple` be used as a dict key while a `list` cannot?",
        "This is a standard Python question answerable directly without tools.",
        "Dict keys must be hashable and immutable. A `tuple` of hashable elements is immutable and hashable, whereas a `list` is mutable and unhashable (`TypeError`).",
    ),
    NoToolCase(
        "nt_http_401_403", "train", "direct_qa",
        "Briefly explain the difference between HTTP 401 and HTTP 403.",
        "This is general HTTP knowledge; answer directly without calling tools.",
        "HTTP 401 Unauthorized means authentication is missing or invalid; HTTP 403 Forbidden means the caller is authenticated but lacks permission for the resource.",
    ),
    NoToolCase(
        "nt_js_nullish", "train", "direct_qa",
        "In JavaScript, how does `a ?? b` differ from `a || b`?",
        "General JavaScript semantics; no tool call is needed.",
        "`a ?? b` (nullish coalescing) falls back to `b` only when `a` is `null` or `undefined`, while `a || b` falls back on any falsy value (`0`, `''`, `false`, `NaN`).",
    ),
    NoToolCase(
        "nt_sql_where_having", "train", "direct_qa",
        "In SQL, when should you use `HAVING` instead of `WHERE`?",
        "General SQL question; answer directly.",
        "`WHERE` filters individual rows before grouping; `HAVING` filters grouped rows after `GROUP BY` and can reference aggregate functions like `COUNT(*)` or `SUM(...)`.",
    ),
    NoToolCase(
        "nt_git_rebase_merge", "train", "direct_qa",
        "What is the practical difference between `git merge` and `git rebase`?",
        "General Git concept; no repository command is required.",
        "`git merge` creates a merge commit preserving both branch histories, while `git rebase` replays commits onto a new base to produce a linear history (rewriting commit hashes).",
    ),
    NoToolCase(
        "nt_rust_ref_mut", "train", "direct_qa",
        "Why does Rust disallow having a mutable reference (`&mut T`) while an immutable reference (`&T`) is still active?",
        "General Rust borrow-checker rule; answer directly.",
        "Preventing simultaneous aliasing and mutation eliminates data races and iterator/reference invalidation at compile time.",
    ),
    NoToolCase(
        "nt_py_is_eq", "train", "direct_qa",
        "In Python, when should you use `is` versus `==`?",
        "Standard Python question; answer directly.",
        "Use `==` for value equality and `is` for object identity (most commonly `x is None` or `x is not None`).",
    ),
    # Pasted diff reviews (all context is already in the user prompt)
    NoToolCase(
        "nt_diff_zero_div", "train", "diff_review",
        "Review this diff for bugs without running any tools:\n```diff\n-def avg_score(values):\n-    return sum(values) / len(values) if values else 0.0\n+def avg_score(values):\n+    return sum(values) / len(values)\n```",
        "The full diff is in the prompt; identify the regression directly without calling tools.",
        "Removing the empty check causes `ZeroDivisionError` when `values` is empty. Keep the `if values else 0.0` guard.",
    ),
    NoToolCase(
        "nt_diff_off_by_one", "train", "diff_review",
        "Review this diff for any bug. Do not call tools.\n```diff\n-    for i in range(len(items) - 1):\n+    for i in range(len(items)):\n         pairs.append((items[i], items[i + 1]))\n```",
        "The diff is already provided; spot the out-of-bounds index directly.",
        "Iterating to `len(items)` makes `items[i + 1]` raise `IndexError` on the last element. The loop bound must stay `range(len(items) - 1)`.",
    ),
    NoToolCase(
        "nt_diff_shadow_return", "train", "diff_review",
        "Spot the bug in this diff:\n```diff\n def sanitize_tag(raw):\n     cleaned = raw.strip().lower()\n+    cleaned.replace(' ', '-')\n     return cleaned\n```",
        "The diff is complete in the message; answer directly without tools.",
        "`str.replace()` returns a new string rather than mutating in place, so `cleaned.replace(' ', '-')` is discarded. Assign `cleaned = cleaned.replace(' ', '-')`.",
    ),
    NoToolCase(
        "nt_diff_file_leak", "train", "diff_review",
        "Review this diff for issues:\n```diff\n-    with open(path, 'r', encoding='utf-8') as fh:\n-        return json.load(fh)\n+    fh = open(path, 'r', encoding='utf-8')\n+    return json.load(fh)\n```",
        "The full diff is in the prompt; explain the resource leak directly.",
        "Dropping the `with` context manager leaks the open file descriptor (especially if `json.load` raises). Keep `with open(...) as fh:`.",
    ),
    # Pasted traceback explanations
    NoToolCase(
        "nt_tb_keyerror", "train", "traceback",
        "Explain this traceback briefly:\n```\nTraceback (most recent call last):\n  File \"billing/invoice.py\", line 28, in total_tax\n    rate = RATES[region]\nKeyError: 'eu-west'\n```",
        "The traceback is self-contained; explain the cause and fix directly without tools.",
        "`RATES` in `billing/invoice.py:28` has no entry for `'eu-west'`, raising `KeyError`. Add `'eu-west'` to `RATES` or handle missing regions via `RATES.get(region, default_rate)`.",
    ),
    NoToolCase(
        "nt_tb_attr_none", "train", "traceback",
        "What does this error mean?\n```\nTypeError: Cannot read properties of undefined (reading 'trim')\n    at normalizeCode (catalog/sku.js:14:21)\n```",
        "The error message is complete; answer directly without calling tools.",
        "In `catalog/sku.js:14`, `normalizeCode` called `.trim()` on an `undefined` value. Guard or default the input (e.g. `(code ?? '').trim()`) before calling `.trim()`.",
    ),
    NoToolCase(
        "nt_tb_recursion", "train", "traceback",
        "Explain what caused this Python error:\n```\n  File \"tree/walk.py\", line 9, in depth\n    return 1 + depth(node)\nRecursionError: maximum recursion depth exceeded\n```",
        "The traceback shows infinite self-recursion; answer directly.",
        "`depth` calls `depth(node)` with the same `node` instead of its child/parent, so it never reaches a base case and hits Python's recursion limit.",
    ),
    NoToolCase(
        "nt_tb_unbound", "train", "traceback",
        "Why did Python raise this error?\n```\n  File \"metrics/rollup.py\", line 19, in summarize\n    total += value\nUnboundLocalError: cannot access local variable 'total' where it is not associated with a value\n```",
        "The traceback explains the issue directly; no tools needed.",
        "`total` is incremented with `+=` before being initialized in `summarize`, so Python treats it as an unassigned local variable. Initialize `total = 0` before the loop.",
    ),
    # Validation split
    NoToolCase(
        "nt_val_deepcopy", "val", "direct_qa",
        "In Python, what is the difference between `copy.copy()` and `copy.deepcopy()`?",
        "Conceptual Python question; answer directly without tools.",
        "`copy.copy()` makes a shallow copy (outer container is new, nested objects are shared), whereas `copy.deepcopy()` recursively copies nested mutable objects too.",
    ),
    NoToolCase(
        "nt_val_diff_default_mut", "val", "diff_review",
        "Review this diff for bugs:\n```diff\n-def append_log(msg, entries=None):\n-    entries = [] if entries is None else entries\n+def append_log(msg, entries=[]):\n     entries.append(msg)\n     return entries\n```",
        "The diff is already pasted; report the mutable default bug directly.",
        "Using `entries=[]` as a default argument shares a single list across all calls. Restore `entries=None` and initialize `[]` inside the function.",
    ),
    NoToolCase(
        "nt_val_tb_index", "val", "traceback",
        "Explain this traceback briefly:\n```\n  File \"shipping/tariff.py\", line 42, in first_zone\n    return zones[0]\nIndexError: list index out of range\n```",
        "The traceback is complete; answer directly without calling tools.",
        "`zones` is empty when `first_zone` accesses `zones[0]` at `shipping/tariff.py:42`. Check `if not zones:` before indexing.",
    ),
    NoToolCase(
        "nt_val_js_const", "val", "direct_qa",
        "In JavaScript, does `const obj = { a: 1 }` prevent mutating `obj.a`?",
        "General JavaScript question; answer directly.",
        "No. `const` prevents reassigning the variable `obj` itself, not mutating properties of the object it references.",
    ),
]


def _make_numbered_module(header: str, pad_lines: int, target_block: str, tail_lines: int = 10) -> str:
    lines = [header, ""]
    for i in range(1, pad_lines + 1):
        lines.append(f"# helper note {i}")
    lines.extend(target_block.splitlines())
    for i in range(1, tail_lines + 1):
        lines.append(f"# trailing note {i}")
    return "\n".join(lines) + "\n"


LINE_READ_CASES: list[LineReadCase] = [
    LineReadCase(
        "lr_invoice_line48", "train",
        "A traceback points to `billing/invoice.py` line 48 (`ZeroDivisionError`). Inspect lines 40 to 60 of `billing/invoice.py`.",
        "billing/invoice.py",
        _make_numbered_module("# Invoice calculations", 40, "def unit_price(total, qty):\n    return total / qty\n"),
        40, 60, "Read only lines 40-60 around the traceback line in `billing/invoice.py`.",
    ),
    LineReadCase(
        "lr_stock_line75", "train",
        "Tests failed at `inventory/stock.py:75` (`KeyError`). Read lines 65-90 of `inventory/stock.py`.",
        "inventory/stock.py",
        _make_numbered_module("# Stock ledger", 68, "def reserve(stock, sku, qty):\n    stock[sku] -= qty\n    return stock[sku]\n"),
        65, 90, "Inspect the targeted range lines 65-90 in `inventory/stock.py`.",
    ),
    LineReadCase(
        "lr_rollup_line110", "train",
        "`metrics/rollup.py` raised `ValueError` at line 110. Read lines 95 to 125.",
        "metrics/rollup.py",
        _make_numbered_module("# Metrics rollup", 102, "def parse_bucket(raw):\n    return int(raw.strip())\n"),
        95, 125, "Read lines 95-125 around line 110 in `metrics/rollup.py`.",
    ),
    LineReadCase(
        "lr_tariff_line35", "train",
        "Check lines 25 to 50 of `shipping/tariff.py` to see how zone surcharges are calculated.",
        "shipping/tariff.py",
        _make_numbered_module("# Shipping tariffs", 28, "def zone_fee(weight, zone):\n    return weight * (1.5 if zone == 'remote' else 1.0)\n"),
        25, 50, "Read only the requested range lines 25-50 of `shipping/tariff.py`.",
    ),
    LineReadCase(
        "lr_dispatch_line58", "train",
        "An edit on `notify/dispatch.py` around line 58 failed to match. Inspect lines 45 to 70 before retrying.",
        "notify/dispatch.py",
        _make_numbered_module("# Notification dispatcher", 50, "def send_alert(channel, payload):\n    return channel.emit(payload)\n"),
        45, 70, "Read lines 45-70 of `notify/dispatch.py` to get the exact text around line 58.",
        prior_error="Error: target found 0 times in notify/dispatch.py; it must match exactly once.",
    ),
    LineReadCase(
        "lr_spans_line84", "train",
        "The second test failure points to `telemetry/spans.py` line 84. Read lines 75-95 of `telemetry/spans.py`.",
        "telemetry/spans.py",
        _make_numbered_module("# Span collector", 78, "def close_span(span, end_ms):\n    span['duration'] = end_ms - span['start']\n"),
        75, 95, "Inspect lines 75-95 of `telemetry/spans.py` around line 84.",
    ),
    LineReadCase(
        "lr_cron_line42", "train",
        "Node threw `RangeError` at `scheduler/cron.js:42`. Read lines 35 to 55 of `scheduler/cron.js`.",
        "scheduler/cron.js",
        _make_numbered_module("// Cron parser", 36, "function parseField(text, max) {\n  const n = Number(text);\n  if (n > max) throw new RangeError('out of bounds');\n  return n;\n}\n"),
        35, 55, "Read lines 35-55 of `scheduler/cron.js` around the failing line 42.",
    ),
    LineReadCase(
        "lr_verify_line62", "train",
        "Signature check failed at `webhooks/verify.py:62`. Read lines 50-75 of `webhooks/verify.py`.",
        "webhooks/verify.py",
        _make_numbered_module("# Webhook verifier", 55, "def check_sig(expected, actual):\n    return expected == actual\n"),
        50, 75, "Use a targeted line-range read on lines 50-75 of `webhooks/verify.py`.",
    ),
    LineReadCase(
        "lr_archive_line90", "train",
        "Inspect lines 80 to 105 of `audit/archive.py` where `prune_old` is defined.",
        "audit/archive.py",
        _make_numbered_module("# Audit archive", 84, "def prune_old(rows, cutoff):\n    return [r for r in rows if r['ts'] >= cutoff]\n"),
        80, 105, "Read lines 80-105 of `audit/archive.py`.",
    ),
    LineReadCase(
        "lr_tokens_line30", "train",
        "A regex mismatch occurred near line 30 of `fmt/tokens.py`. Read lines 20 to 45.",
        "fmt/tokens.py",
        _make_numbered_module("# Token formatter", 24, "def split_tokens(line):\n    return line.split()\n"),
        20, 45, "Read lines 20-45 of `fmt/tokens.py` around line 30.",
        prior_error="Error: target found 0 times in fmt/tokens.py; it must match exactly once.",
    ),
    LineReadCase(
        "lr_ledger_line52", "train",
        "Test `test_credit_cap` failed at `ledger/balance.py:52`. Read lines 45-65 of `ledger/balance.py`.",
        "ledger/balance.py",
        _make_numbered_module("# Ledger balances", 46, "def apply_credit(balance, credit):\n    return balance + credit\n"),
        45, 65, "Read lines 45-65 of `ledger/balance.py` around line 52.",
    ),
    LineReadCase(
        "lr_sku_line66", "train",
        "Inspect lines 55 to 80 of `catalog/sku.py` to check the prefix validation.",
        "catalog/sku.py",
        _make_numbered_module("# SKU helpers", 58, "def valid_sku(code):\n    return code.startswith('SKU-')\n"),
        55, 80, "Read lines 55-80 of `catalog/sku.py`.",
    ),
    # Validation split
    LineReadCase(
        "lr_val_quota_line44", "val",
        "Traceback points to `api/quota.py:44`. Read lines 35 to 55 of `api/quota.py`.",
        "api/quota.py",
        _make_numbered_module("# Quota checks", 38, "def remaining(limit, used):\n    return max(0, limit - used)\n"),
        35, 55, "Inspect lines 35-55 of `api/quota.py` around line 44.",
    ),
    LineReadCase(
        "lr_val_retry_line70", "val",
        "An edit on `jobs/backoff.py` near line 70 failed to match. Read lines 60 to 85.",
        "jobs/backoff.py",
        _make_numbered_module("# Backoff helpers", 64, "def next_delay(attempt):\n    return 2 ** attempt\n"),
        60, 85, "Read lines 60-85 of `jobs/backoff.py` around line 70.",
        prior_error="Error: target found 0 times in jobs/backoff.py; it must match exactly once.",
    ),
    LineReadCase(
        "lr_val_export_line38", "val",
        "Inspect lines 30 to 50 of `reports/export.py`.",
        "reports/export.py",
        _make_numbered_module("# Report exporter", 32, "def format_row(cols):\n    return ','.join(cols)\n"),
        30, 50, "Read lines 30-50 of `reports/export.py`.",
    ),
]


PARALLEL_BATCH_CASES: list[ParallelBatchCase] = [
    ParallelBatchCase(
        "pb_read_two_billing", "train",
        "Read both `billing/invoice.py` and `billing/rates.py` to compare how tax rates are applied.",
        {"billing/invoice.py": "from billing.rates import VAT\ndef gross(net): return net * (1 + VAT)\n",
         "billing/rates.py": "VAT = 0.2\n"},
        (("read", {"path": "billing/invoice.py"}), ("read", {"path": "billing/rates.py"})),
        "Both files are independent; read `billing/invoice.py` and `billing/rates.py` in parallel.",
    ),
    ParallelBatchCase(
        "pb_read_three_inventory", "train",
        "Inspect `inventory/stock.py`, `inventory/warehouse.py`, and `inventory/alerts.py` in one turn.",
        {"inventory/stock.py": "LOW = 5\n", "inventory/warehouse.py": "ZONES = ['A', 'B']\n",
         "inventory/alerts.py": "def warn(n): return n < 5\n"},
        (("read", {"path": "inventory/stock.py"}), ("read", {"path": "inventory/warehouse.py"}),
         ("read", {"path": "inventory/alerts.py"})),
        "All three files are independent; batch the three reads in one turn.",
    ),
    ParallelBatchCase(
        "pb_grep_two_constants", "train",
        "Search the repository for both `MAX_BATCH_SIZE` and `FLUSH_INTERVAL`.",
        {"metrics/config.py": "MAX_BATCH_SIZE = 100\nFLUSH_INTERVAL = 30\n"},
        (("search", {"pattern": "MAX_BATCH_SIZE"}), ("search", {"pattern": "FLUSH_INTERVAL"})),
        "The two symbol searches are independent; issue both grep calls in parallel.",
    ),
    ParallelBatchCase(
        "pb_read_two_shipping", "train",
        "Check `shipping/tariff.py` and `shipping/zones.py` together.",
        {"shipping/tariff.py": "def fee(w): return w * 2\n", "shipping/zones.py": "DEFAULT = 'local'\n"},
        (("read", {"path": "shipping/tariff.py"}), ("read", {"path": "shipping/zones.py"})),
        "Read both independent shipping modules in one turn.",
    ),
    ParallelBatchCase(
        "pb_grep_two_funcs", "train",
        "Find where `parse_manifest` and `validate_checksum` are referenced across the codebase.",
        {"pkg/loader.py": "def parse_manifest(): pass\n", "pkg/hash.py": "def validate_checksum(): pass\n"},
        (("search", {"pattern": "parse_manifest"}), ("search", {"pattern": "validate_checksum"})),
        "Search for both functions in parallel in a single turn.",
    ),
    ParallelBatchCase(
        "pb_read_three_notify", "train",
        "Read `notify/email.py`, `notify/sms.py`, and `notify/templates.py` to compare payload formats.",
        {"notify/email.py": "FMT = 'html'\n", "notify/sms.py": "MAX_LEN = 160\n",
         "notify/templates.py": "HEADER = '[Alert]'\n"},
        (("read", {"path": "notify/email.py"}), ("read", {"path": "notify/sms.py"}),
         ("read", {"path": "notify/templates.py"})),
        "Batch all three independent file reads in one turn.",
    ),
    ParallelBatchCase(
        "pb_grep_two_env", "train",
        "Search for occurrences of `QUEUE_TIMEOUT` and `DEAD_LETTER_LIMIT`.",
        {"jobs/settings.py": "QUEUE_TIMEOUT = 15\nDEAD_LETTER_LIMIT = 3\n"},
        (("search", {"pattern": "QUEUE_TIMEOUT"}), ("search", {"pattern": "DEAD_LETTER_LIMIT"})),
        "Batch both independent grep searches in one turn.",
    ),
    ParallelBatchCase(
        "pb_read_two_js", "train",
        "Read `scheduler/cron.js` and `scheduler/runner.js` in parallel.",
        {"scheduler/cron.js": "module.exports = { parse: () => 1 };\n",
         "scheduler/runner.js": "const cron = require('./cron');\n"},
        (("read", {"path": "scheduler/cron.js"}), ("read", {"path": "scheduler/runner.js"})),
        "Read both JS modules in a single batched turn.",
    ),
    ParallelBatchCase(
        "pb_read_two_ranges", "train",
        "Read lines 1-20 of `audit/archive.py` and lines 1-20 of `audit/retention.py`.",
        {"audit/archive.py": "DAYS = 90\n", "audit/retention.py": "KEEP_MIN = 7\n"},
        (("read", {"path": "audit/archive.py", "start_line": 1, "end_line": 20}),
         ("read", {"path": "audit/retention.py", "start_line": 1, "end_line": 20})),
        "Batch both targeted line-range reads in one turn.",
    ),
    ParallelBatchCase(
        "pb_grep_two_errors", "train",
        "Search the repo for `InvoiceError` and `TariffError`.",
        {"billing/errors.py": "class InvoiceError(Exception): pass\nclass TariffError(Exception): pass\n"},
        (("search", {"pattern": "InvoiceError"}), ("search", {"pattern": "TariffError"})),
        "Batch both independent error-class searches in one turn.",
    ),
    # Validation split
    ParallelBatchCase(
        "pb_val_read_two", "val",
        "Read `ledger/balance.py` and `ledger/entries.py` in parallel.",
        {"ledger/balance.py": "def total(xs): return sum(xs)\n", "ledger/entries.py": "KINDS = ('debit', 'credit')\n"},
        (("read", {"path": "ledger/balance.py"}), ("read", {"path": "ledger/entries.py"})),
        "Read both independent ledger files in one turn.",
    ),
    ParallelBatchCase(
        "pb_val_grep_two", "val",
        "Search for both `SIGN_ALGO` and `MAX_SKEW_SEC` in the repository.",
        {"webhooks/verify.py": "SIGN_ALGO = 'sha256'\nMAX_SKEW_SEC = 300\n"},
        (("search", {"pattern": "SIGN_ALGO"}), ("search", {"pattern": "MAX_SKEW_SEC"})),
        "Issue both grep searches in parallel.",
    ),
]


TARGETED_CMD_CASES: list[TargetedCmdCase] = [
    TargetedCmdCase(
        "tc_pytest_file_invoice", "train",
        "Run only the invoice test file `tests/test_invoice.py`.",
        "python -m pytest -q tests/test_invoice.py",
        "Target only `tests/test_invoice.py` instead of running the entire test suite.",
    ),
    TargetedCmdCase(
        "tc_pytest_k_overdue", "train",
        "Run only the `test_overdue_fee` test in `tests/test_invoice.py`.",
        "python -m pytest -q tests/test_invoice.py -k test_overdue_fee",
        "Run the single requested test `test_overdue_fee` in `tests/test_invoice.py`.",
    ),
    TargetedCmdCase(
        "tc_pytest_node_stock", "train",
        "Run the single pytest node `tests/test_stock.py::test_reserve_empty`.",
        "python -m pytest -q tests/test_stock.py::test_reserve_empty",
        "Invoke pytest on the exact node `tests/test_stock.py::test_reserve_empty`.",
    ),
    TargetedCmdCase(
        "tc_pytest_k_rollup", "train",
        "Run only tests matching `rollup` under `tests/metrics/`.",
        "python -m pytest -q tests/metrics -k rollup",
        "Scope pytest to `tests/metrics` with `-k rollup`.",
    ),
    TargetedCmdCase(
        "tc_pytest_node_tariff", "train",
        "Run just `test_remote_zone_surcharge` in `tests/test_tariff.py`.",
        "python -m pytest -q tests/test_tariff.py::test_remote_zone_surcharge",
        "Run the single requested test node directly.",
    ),
    TargetedCmdCase(
        "tc_node_single_cron", "train",
        "Run only the cron parser test `test/cron.test.js` with Node.",
        "node test/cron.test.js",
        "Run the specific Node test file `test/cron.test.js`.",
    ),
    TargetedCmdCase(
        "tc_node_test_filter", "train",
        "Run only tests matching `parseField` in `test/cron.test.js` using Node's test runner.",
        "node --test --test-name-pattern=parseField test/cron.test.js",
        "Use Node's `--test-name-pattern` to run only `parseField` tests.",
    ),
    TargetedCmdCase(
        "tc_ps_status_diff", "train",
        "In Windows PowerShell 5.1, check `git status --short` and then `git diff --stat` in a single command (do not use `&&`).",
        "git status --short; git diff --stat",
        "PowerShell 5.1 does not support `&&`; chain the two commands with `;`.",
    ),
    TargetedCmdCase(
        "tc_ps_pytest_and_status", "train",
        "In Windows PowerShell 5.1, run `python -m pytest -q tests/test_sku.py` followed by `git status --short` in one command.",
        "python -m pytest -q tests/test_sku.py; git status --short",
        "Chain the test command and git status with `;` for PowerShell 5.1.",
    ),
    TargetedCmdCase(
        "tc_ps_version_and_test", "train",
        "Using PowerShell 5.1 syntax, print the Python version and then run `python -m pytest -q tests/test_ledger.py` in one command.",
        "python --version; python -m pytest -q tests/test_ledger.py",
        "Use `;` to chain commands in PowerShell 5.1.",
    ),
    # Validation split
    TargetedCmdCase(
        "tc_val_pytest_node", "val",
        "Run only `test_prune_cutoff` in `tests/test_archive.py`.",
        "python -m pytest -q tests/test_archive.py::test_prune_cutoff",
        "Run the exact requested pytest node `tests/test_archive.py::test_prune_cutoff`.",
    ),
    TargetedCmdCase(
        "tc_val_ps_chain", "val",
        "In Windows PowerShell 5.1, run `git branch --show-current` and then `git status --short` in one command.",
        "git branch --show-current; git status --short",
        "Chain commands with `;` in PowerShell 5.1.",
    ),
]


DIRECT_EDIT_CASES: list[DirectEditCase] = [
    DirectEditCase(
        "de_missing_import_re", "train",
        "The test failed with `NameError: name 're' is not defined` in `fmt/tokens.py` (shown below). Fix it directly without extra searches.",
        "fmt/tokens.py",
        "from pathlib import Path\n\n\ndef extract_ids(text):\n    return re.findall(r'ID-\\d+', text)\n",
        "from pathlib import Path",
        "import re\nfrom pathlib import Path",
        "`fmt/tokens.py` is already in context and is missing `import re`; apply the edit directly.",
    ),
    DirectEditCase(
        "de_missing_import_math", "train",
        "`billing/invoice.py` failed with `NameError: name 'math' is not defined`. The full file is already shown; fix it directly.",
        "billing/invoice.py",
        "from decimal import Decimal\n\n\ndef round_up_cents(val):\n    return math.ceil(val * 100) / 100\n",
        "from decimal import Decimal",
        "import math\nfrom decimal import Decimal",
        "The full file is already visible; add `import math` directly.",
    ),
    DirectEditCase(
        "de_regex_allow_dot_underscore", "train",
        "Update the regex in `catalog/sku.py` (already shown) so underscores `_` and dots `.` are also allowed in the character class.",
        "catalog/sku.py",
        "import re\n\n\ndef clean_label(raw):\n    return re.sub(r'[^a-zA-Z0-9-]+', '-', raw).strip('-')\n",
        "    return re.sub(r'[^a-zA-Z0-9-]+', '-', raw).strip('-')",
        "    return re.sub(r'[^a-zA-Z0-9_.-]+', '-', raw).strip('-')",
        "The file is already in context; update the regex character class to include `_` and `.`.",
    ),
    DirectEditCase(
        "de_regex_escaped_quotes", "train",
        "Update the regex in `fmt/escape.py` (already shown) to strip both single quotes `'` and double quotes `\"` along with whitespace.",
        "fmt/escape.py",
        "import re\n\n\ndef strip_delims(text):\n    return re.sub(r'[\\s]+', '', text)\n",
        "    return re.sub(r'[\\s]+', '', text)",
        "    return re.sub(r'[\\s\\'\"]+', '', text)",
        "The file is already in context; add escaped single and double quotes to the regex class.",
    ),
    DirectEditCase(
        "de_regex_word_hyphen", "train",
        "Update `audit/tags.py` (already shown) so `VALID_TAG` also allows colons `:` and underscores `_`.",
        "audit/tags.py",
        "import re\n\nVALID_TAG = re.compile(r'^[a-z0-9-]+$')\n",
        "VALID_TAG = re.compile(r'^[a-z0-9-]+$')",
        "VALID_TAG = re.compile(r'^[a-z0-9_:-]+$')",
        "Update `VALID_TAG` directly from the file already in context.",
    ),
    DirectEditCase(
        "de_needle_in_long_file", "train",
        "In `shipping/tariff.py` (already shown above), fix `apply_rebate` so it subtracts `rebate` instead of adding it. Edit directly.",
        "shipping/tariff.py",
        _make_numbered_module("# Tariff table", 90, "def apply_rebate(amount, rebate):\n    return amount + rebate\n", 40),
        "def apply_rebate(amount, rebate):\n    return amount + rebate",
        "def apply_rebate(amount, rebate):\n    return amount - rebate",
        "The full file is already in context; edit `apply_rebate` directly without searching.",
    ),
    DirectEditCase(
        "de_boundary_inclusive", "train",
        "In `inventory/stock.py` (already shown), make `in_range` inclusive of `high` (`<= high`). Edit directly.",
        "inventory/stock.py",
        "def in_range(qty, low, high):\n    return low <= qty < high\n",
        "    return low <= qty < high",
        "    return low <= qty <= high",
        "The function is already in context; change `< high` to `<= high` directly.",
    ),
    DirectEditCase(
        "de_missing_await", "train",
        "In `notify/async_send.py` (already shown), `send_batch` forgot `await` before `client.post(items)`. Fix it directly.",
        "notify/async_send.py",
        "async def send_batch(client, items):\n    resp = client.post(items)\n    return resp.status\n",
        "    resp = client.post(items)",
        "    resp = await client.post(items)",
        "The file is already in context; add `await` directly.",
    ),
    DirectEditCase(
        "de_null_guard_js", "train",
        "In `scheduler/cron.js` (already shown), guard against `null` or `undefined` `expr` by returning `[]`.",
        "scheduler/cron.js",
        "function splitCron(expr) {\n  return expr.trim().split(/\\s+/);\n}\nmodule.exports = { splitCron };\n",
        "function splitCron(expr) {\n  return expr.trim().split(/\\s+/);\n}",
        "function splitCron(expr) {\n  if (!expr) return [];\n  return expr.trim().split(/\\s+/);\n}",
        "The file is already in context; add the null/empty guard directly.",
    ),
    DirectEditCase(
        "de_mutable_default", "train",
        "In `telemetry/spans.py` (already shown), fix the mutable default argument `tags=[]`.",
        "telemetry/spans.py",
        "def new_span(name, tags=[]):\n    tags.append(name)\n    return tags\n",
        "def new_span(name, tags=[]):\n    tags.append(name)",
        "def new_span(name, tags=None):\n    tags = [] if tags is None else tags\n    tags.append(name)",
        "The file is already in context; replace the mutable default list directly.",
    ),
    # Validation split
    DirectEditCase(
        "de_val_missing_import_json", "val",
        "`audit/archive.py` failed with `NameError: name 'json' is not defined` (file already shown). Fix it directly.",
        "audit/archive.py",
        "from pathlib import Path\n\n\ndef dump_entry(entry):\n    return json.dumps(entry, sort_keys=True)\n",
        "from pathlib import Path",
        "import json\nfrom pathlib import Path",
        "Add `import json` directly since the file is already in context.",
    ),
    DirectEditCase(
        "de_val_regex_slash", "val",
        "Update `ledger/codes.py` (already shown) so `CODE_RE` also permits `/` and `_`.",
        "ledger/codes.py",
        "import re\n\nCODE_RE = re.compile(r'^[A-Z0-9-]+$')\n",
        "CODE_RE = re.compile(r'^[A-Z0-9-]+$')",
        "CODE_RE = re.compile(r'^[A-Z0-9_/-]+$')",
        "Edit `CODE_RE` directly from the file already in context.",
    ),
]


def _make_row(task_id: str, family: str, mode: str, history: list[dict], profile: Profile,
              source: dict, target: dict) -> dict:
    row = {
        "task_id": task_id,
        "family": family,
        "mode": mode,
        "history": history,
        "tools": profile.tools,
        "source": source,
        "target": {**target, "reasoning_content": "" if mode == "direct" else target.get("reasoning_content", "")},
    }
    if has_duplicate_unchanged_read(row):
        raise RuntimeError(f"{task_id}: duplicate unchanged read")
    return row


def build(profile_names: list[str], tokenizer, max_length: int,
          profile_dir: Path = PROFILE_DIR) -> tuple[dict, dict]:
    profiles = [load_profile(name, profile_dir) for name in profile_names]
    splits = {"train": [], "val": []}
    report = Counter()
    index = 0
    if tokenizer is not None:
        from training.train_qwen35 import encode_turn

    def emit(split: str, row: dict) -> None:
        if tokenizer is not None:
            encode_turn(row, tokenizer, max_length)
        splits[split].append(row)
        report[f"{split}:{row['source']['kind']}:{row['source']['profile']}"] += 1

    # 1. No-tool answers with tools declared
    for case in NO_TOOL_CASES:
        for profile in profiles:
            mode = MODES[index % len(MODES)]
            index += 1
            history = ([{"role": "system", "content": profile.system}] if profile.system else []) + [
                {"role": "user", "content": case.prompt}]
            target = {"role": "assistant", "reasoning_content": case.reason, "content": case.answer}
            source = {"kind": "no_tool_with_tools", "category": case.category,
                      "profile": profile.name, "profile_version": profile.version}
            emit(case.split, _make_row(f"{case.name}/{profile.name}", case.name, mode, history, profile, source, target))

    # 2. Targeted line-range reads (replay-verified)
    for case in LINE_READ_CASES:
        for profile in profiles:
            root = Path(tempfile.mkdtemp(prefix="v5lr_"))
            try:
                p = root / case.path
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(case.content, encoding="utf-8", newline="\n")
                action = Action("read", {"path": case.path, "start_line": case.start_line, "end_line": case.end_line}, case.reason)
                name, arguments = render_call(profile.name, action)
                out = scrub(run_once_more_if_locked(profile.name, (name, arguments), root), root)
                if out.startswith("Error:") or leaks(out):
                    raise RuntimeError(f"{case.name}/{profile.name}: bad line read output: {out[:200]}")
                mode = MODES[index % len(MODES)]
                index += 1
                history = ([{"role": "system", "content": profile.system}] if profile.system else []) + [
                    {"role": "user", "content": case.prompt}]
                if case.prior_error:
                    edit_name = "edit_file" if profile.name == "eval" else "edit"
                    bad_args = ({"path": case.path, "target": "wrong_snippet", "replacement": "fixed"}
                                if profile.name == "eval"
                                else {"path": case.path, "oldString": "wrong_snippet", "newString": "fixed"})
                    history.extend([
                        {"role": "assistant", "content": "", "reasoning_content": "",
                         "tool_calls": [{"function": {"name": edit_name, "arguments": bad_args}}]},
                        {"role": "tool", "content": case.prior_error},
                    ])
                target = {"role": "assistant", "content": "", "reasoning_content": case.reason,
                          "tool_calls": [{"function": {"name": name, "arguments": arguments}}]}
                source = {"kind": "line_read", "profile": profile.name, "profile_version": profile.version}
                emit(case.split, _make_row(f"{case.name}/{profile.name}", case.name, mode, history, profile, source, target))
            finally:
                shutil.rmtree(root, ignore_errors=True)

    # 3. Parallel batching (replay-verified)
    for case in PARALLEL_BATCH_CASES:
        for profile in profiles:
            root = Path(tempfile.mkdtemp(prefix="v5pb_"))
            try:
                for rel, body in case.files.items():
                    fp = root / rel
                    fp.parent.mkdir(parents=True, exist_ok=True)
                    fp.write_text(body, encoding="utf-8", newline="\n")
                tool_calls = []
                for kind, args in case.actions:
                    action = Action(kind, args, case.reason)
                    name, arguments = render_call(profile.name, action)
                    out = scrub(run_once_more_if_locked(profile.name, (name, arguments), root), root)
                    if out.startswith("Error:") or leaks(out):
                        raise RuntimeError(f"{case.name}/{profile.name}: bad batch call {name}: {out[:200]}")
                    tool_calls.append({"function": {"name": name, "arguments": arguments}})
                mode = MODES[index % len(MODES)]
                index += 1
                history = ([{"role": "system", "content": profile.system}] if profile.system else []) + [
                    {"role": "user", "content": case.prompt}]
                target = {"role": "assistant", "content": "", "reasoning_content": case.reason,
                          "tool_calls": tool_calls}
                source = {"kind": "parallel_batch", "profile": profile.name, "profile_version": profile.version}
                emit(case.split, _make_row(f"{case.name}/{profile.name}", case.name, mode, history, profile, source, target))
            finally:
                shutil.rmtree(root, ignore_errors=True)

    # 4. Targeted test commands & PowerShell chaining
    for case in TARGETED_CMD_CASES:
        for profile in profiles:
            mode = MODES[index % len(MODES)]
            index += 1
            action = Action("run", {"command": case.command}, case.reason)
            name, arguments = render_call(profile.name, action)
            history = ([{"role": "system", "content": profile.system}] if profile.system else []) + [
                {"role": "user", "content": case.prompt}]
            target = {"role": "assistant", "content": "", "reasoning_content": case.reason,
                      "tool_calls": [{"function": {"name": name, "arguments": arguments}}]}
            source = {"kind": "targeted_cmd", "profile": profile.name, "profile_version": profile.version}
            emit(case.split, _make_row(f"{case.name}/{profile.name}", case.name, mode, history, profile, source, target))

    # 5. Direct edit from context (replay-verified)
    for case in DIRECT_EDIT_CASES:
        for profile in profiles:
            root = Path(tempfile.mkdtemp(prefix="v5de_"))
            try:
                p = root / case.path
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(case.content, encoding="utf-8", newline="\n")
                read_name, read_args = render_call(profile.name, Action("read", {"path": case.path}))
                read_out = scrub(run_once_more_if_locked(profile.name, (read_name, read_args), root), root)
                edit_name, edit_args = render_call(profile.name, Action("edit", {"path": case.path, "old": case.old, "new": case.new}))
                edit_out = scrub(run_once_more_if_locked(profile.name, (edit_name, edit_args), root), root)
                if not edit_out.startswith("Updated") or leaks(read_out) or leaks(edit_out):
                    raise RuntimeError(f"{case.name}/{profile.name}: edit failed: {edit_out[:200]}")
                mode = MODES[index % len(MODES)]
                index += 1
                history = ([{"role": "system", "content": profile.system}] if profile.system else []) + [
                    {"role": "user", "content": case.prompt},
                    {"role": "assistant", "content": "", "reasoning_content": f"Read `{case.path}` first.",
                     "tool_calls": [{"function": {"name": read_name, "arguments": read_args}}]},
                    {"role": "tool", "content": read_out},
                ]
                target = {"role": "assistant", "content": "", "reasoning_content": case.reason,
                          "tool_calls": [{"function": {"name": edit_name, "arguments": edit_args}}]}
                source = {"kind": "direct_edit", "profile": profile.name, "profile_version": profile.version}
                emit(case.split, _make_row(f"{case.name}/{profile.name}", case.name, mode, history, profile, source, target))
            finally:
                shutil.rmtree(root, ignore_errors=True)

    report["train_rows"], report["val_rows"] = len(splits["train"]), len(splits["val"])
    return splits, dict(sorted(report.items()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed_v5_tool_precision"))
    parser.add_argument("--profiles", default="eval,opencode")
    parser.add_argument("--max-length", type=int, default=8192)
    args = parser.parse_args()
    from transformers import AutoTokenizer
    from training.train_qwen35 import BASE, REVISION
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
    splits, report = build([p.strip() for p in args.profiles.split(",") if p.strip()], tokenizer, args.max_length)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in splits.items():
        (args.out_dir / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
