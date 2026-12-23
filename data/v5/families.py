"""Template project families for the v5 recovery builder, and their placement into repository layouts.

File names are logical. place() puts them under a layout and resolves {{path:NAME}} (repo-relative path)
and {{rel:NAME}} (path relative to the file that contains it) placeholders.
"""

from __future__ import annotations

import posixpath
import re
from dataclasses import dataclass
from textwrap import dedent


@dataclass
class Fix:
    path: str  # logical file name
    old: str
    new: str
    reason: str
    symbol: str  # an identifier defined in that file, used for content-search lookups


@dataclass
class Family:
    name: str
    language: str
    split: str
    requests: list[str]
    files: dict[str, str]
    fixes: list[Fix]
    check: str
    layouts: tuple[str, ...]


LAYOUTS = ("root", "src_tests", "nested", "cargo")
TEST_DIR = "tests"
MODULE_DIRS = {
    "src_tests": {"python": "src", "javascript": "src", "typescript": "src", "shell": "scripts", "sql": "queries"},
    "nested": {"python": "app/core", "javascript": "packages/core/src", "typescript": "packages/core/src",
               "shell": "tools/ops/bin", "sql": "db/reports/sql"},
}
PLACEHOLDER = re.compile(r"\{\{(path|rel):([^}]+)\}\}")


def is_test(name: str) -> bool:
    return bool(re.match(r"(test_.*\.py|check_.*\.(sh|py))$", name) or re.search(r"\.test\.(mjs|js|ts)$", name))


def resolve(text: str, mapping: dict[str, str], source: str = "") -> str:
    def replace(match: re.Match) -> str:
        kind, name = match.groups()
        target = mapping[name]
        if kind == "path":
            return target
        rel = posixpath.relpath(target, posixpath.dirname(source) or ".")
        return rel if rel.startswith("../") else "./" + rel
    return PLACEHOLDER.sub(replace, text)


def place(family: Family, layout: str) -> tuple[dict[str, str], dict[str, str]]:
    if layout not in family.layouts:
        raise ValueError(f"{family.name} does not support layout {layout}")
    if layout in ("root", "cargo"):
        mapping = {name: name for name in family.files}
    else:
        module_dir = MODULE_DIRS[layout][family.language]
        mapping = {name: f"{TEST_DIR if is_test(name) else module_dir}/{name}" for name in family.files}
    files = {mapping[name]: resolve(text, mapping, mapping[name]) for name, text in family.files.items()}
    if family.language == "python" and layout in MODULE_DIRS:
        files["pytest.ini"] = f"[pytest]\npythonpath = {MODULE_DIRS[layout]['python']}\n"
    return files, mapping


DEFAULT_LAYOUTS = {"rust": ("cargo",)}
PYTEST = "python -m pytest -q"


def _d(text: str) -> str:
    return dedent(text).lstrip("\n")


def fam(name, language, requests, files, fixes, check, split="train") -> Family:
    files = {path: _d(body) for path, body in files.items()}
    fixes = [Fix(*fix) for fix in fixes]
    return Family(name, language, split, requests, files, fixes, check,
                  DEFAULT_LAYOUTS.get(language, ("root", "src_tests", "nested")))


FAMILIES: list[Family] = [
    # ---------------- Python, train ----------------
    fam("word_frequency", "python", [
        "`top_words` counts 'Apple' and 'apple' as different words. Make the counting case-insensitive.",
        "The word-frequency test fails. Fix the code so it passes, without editing the test.",
        "Fix the failing test for `top_words`.",
    ], {
        "wordfreq.py": """
            from collections import Counter


            def top_words(text, n):
                counts = Counter(text.split())
                return [word for word, _ in counts.most_common(n)]
            """,
        "test_wordfreq.py": """
            from wordfreq import top_words


            def test_case_insensitive():
                assert top_words("Apple apple banana APPLE banana cherry", 2) == ["apple", "banana"]
            """,
    }, [("wordfreq.py", "Counter(text.split())", "Counter(text.lower().split())",
         "Words are counted with their original case, so lowercase them before counting.", "top_words")], PYTEST),
    fam("ledger_balance", "python", [
        "The ledger tests fail: debits should reduce the balance and the summary should show two decimals.",
        "Fix the balance calculation and its summary line so the tests pass. Don't change the tests.",
        "`summary` reports the wrong balance. Find out why and fix it.",
    ], {
        "ledger.py": """
            def balance(entries):
                total = 0
                for kind, amount in entries:
                    if kind == "credit":
                        total += amount
                    elif kind == "debit":
                        total = total + amount
                return total
            """,
        "report.py": """
            from ledger import balance


            def summary(entries):
                value = balance(entries)
                return f"Balance: {value}"
            """,
        "test_ledger.py": """
            from ledger import balance
            from report import summary


            def test_balance():
                assert balance([("credit", 10), ("debit", 4)]) == 6


            def test_summary():
                assert summary([("credit", 10.5), ("debit", 3)]) == "Balance: 7.50"
            """,
    }, [("ledger.py", "total = total + amount", "total = total - amount",
         "Debits are added instead of subtracted.", "balance"),
        ("report.py", 'f"Balance: {value}"', 'f"Balance: {value:.2f}"',
         "The balance is now right, but the summary must show two decimals.", "summary")], PYTEST),
    fam("env_flags", "python", [
        "`parse_flag` should accept 1, true, yes and on in any case, with surrounding spaces. Fix it.",
        "The flag-parsing test fails. Make it pass without changing the test.",
        "Boolean settings like ' TRUE ' are read as false. Fix the parser.",
    ], {
        "flags.py": """
            def parse_flag(value):
                return value == "true"
            """,
        "test_flags.py": """
            from flags import parse_flag


            def test_parse_flag():
                assert parse_flag(" TRUE ")
                assert parse_flag("yes") and parse_flag("1") and parse_flag("on")
                assert not parse_flag("off") and not parse_flag("")
            """,
    }, [("flags.py", 'return value == "true"', 'return value.strip().lower() in {"1", "true", "yes", "on"}',
         "Only the exact string 'true' is accepted. Normalize the value and accept every truthy spelling.",
         "parse_flag")], PYTEST),
    fam("retry_backoff", "python", [
        "Retry delays should double each attempt and be capped at the limit. The tests fail; fix the code.",
        "Fix the backoff schedule so the tests pass. Leave the tests as they are.",
        "`capped_delays` returns the wrong schedule. Track down the cause and fix it.",
    ], {
        "backoff.py": """
            def delays(base, attempts):
                return [base * attempt for attempt in range(attempts)]
            """,
        "schedule.py": """
            from backoff import delays


            def capped_delays(base, attempts, limit):
                return [max(delay, limit) for delay in delays(base, attempts)]
            """,
        "test_schedule.py": """
            from backoff import delays
            from schedule import capped_delays


            def test_delays_double():
                assert delays(1, 4) == [1, 2, 4, 8]


            def test_capped():
                assert capped_delays(1, 5, 5) == [1, 2, 4, 5, 5]
            """,
    }, [("backoff.py", "base * attempt for", "base * 2 ** attempt for",
         "Delays grow linearly. They should double each attempt.", "delays"),
        ("schedule.py", "max(delay, limit)", "min(delay, limit)",
         "Doubling works now; the cap uses max, which raises small delays to the limit.", "capped_delays")], PYTEST),
    fam("date_range", "python", [
        "`days_between` should include both the start and the end date. Fix it.",
        "The date-range test fails. Fix the code, not the test.",
        "The last day is missing from date ranges. Please fix that.",
    ], {
        "days.py": """
            from datetime import timedelta


            def days_between(start, end):
                \"\"\"All dates from start to end, both included.\"\"\"
                return [start + timedelta(days=i) for i in range((end - start).days)]
            """,
        "test_days.py": """
            from datetime import date

            from days import days_between


            def test_inclusive():
                days = days_between(date(2024, 2, 27), date(2024, 3, 1))
                assert [d.day for d in days] == [27, 28, 29, 1]
            """,
    }, [("days.py", "range((end - start).days)", "range((end - start).days + 1)",
         "The range stops one day early; the end date must be included.", "days_between")], PYTEST),
    fam("nested_lookup", "python", [
        "`dig` ignores its `default` argument when a key is missing. Fix it.",
        "Make the lookup test pass without editing it.",
        "Looking up a missing nested key should return the default. It returns None. Fix it.",
    ], {
        "lookup.py": """
            def dig(data, path, default=None):
                current = data
                for key in path.split("."):
                    if not isinstance(current, dict) or key not in current:
                        return None
                    current = current[key]
                return current
            """,
        "test_lookup.py": """
            from lookup import dig


            def test_dig():
                data = {"a": {"b": {"c": 3}}}
                assert dig(data, "a.b.c") == 3
                assert dig(data, "a.x", default=0) == 0
            """,
    }, [("lookup.py", "return None", "return default",
         "A missing key returns None instead of the caller's default.", "dig")], PYTEST),
    fam("inventory_restock", "python", [
        "Items at the threshold should count as low stock, and reorders should top stock up to the target. Fix the failing tests.",
        "The restock tests fail. Fix the code without touching the tests.",
        "`reorder` returns negative quantities. Find the cause and fix it.",
    ], {
        "stock.py": """
            def low_stock(items, threshold):
                return [item["sku"] for item in items if item["qty"] < threshold]
            """,
        "orders.py": """
            from stock import low_stock


            def reorder(items, threshold, target):
                by_sku = {item["sku"]: item for item in items}
                return {sku: by_sku[sku]["qty"] - target for sku in low_stock(items, threshold)}
            """,
        "test_restock.py": """
            from orders import reorder
            from stock import low_stock

            ITEMS = [{"sku": "A", "qty": 2}, {"sku": "B", "qty": 5}, {"sku": "C", "qty": 9}]


            def test_low_stock_includes_threshold():
                assert low_stock(ITEMS, 5) == ["A", "B"]


            def test_reorder_tops_up():
                assert reorder(ITEMS, 5, 10) == {"A": 8, "B": 5}
            """,
    }, [("stock.py", 'item["qty"] < threshold', 'item["qty"] <= threshold',
         "Items exactly at the threshold are excluded from low stock.", "low_stock"),
        ("orders.py", 'by_sku[sku]["qty"] - target', 'target - by_sku[sku]["qty"]',
         "Low stock is right now; the reorder amount is subtracted the wrong way round.", "reorder")], PYTEST),
    fam("markdown_toc", "python", [
        "`headings` gets the level wrong for titles that contain '#', like 'C# tips'. Fix it.",
        "The table-of-contents test fails. Fix the code.",
        "Heading levels are miscounted. Please fix the parser so the test passes.",
    ], {
        "toc.py": """
            def headings(markdown):
                result = []
                for line in markdown.splitlines():
                    if line.startswith("#"):
                        level = line.count("#")
                        result.append((level, line.lstrip("#").strip()))
                return result
            """,
        "test_toc.py": """
            from toc import headings


            def test_headings():
                md = "# Intro\\ntext\\n## C# tips\\n### Deep"
                assert headings(md) == [(1, "Intro"), (2, "C# tips"), (3, "Deep")]
            """,
    }, [("toc.py", 'level = line.count("#")', 'level = len(line) - len(line.lstrip("#"))',
         "The level counts every '#' in the line, not just the leading ones.", "headings")], PYTEST),
    fam("size_units", "python", [
        "Sizes use binary units (1 KB = 1024 bytes) and `human(1024)` should say '1.0 KB'. Fix the failing tests.",
        "The size parsing and formatting tests fail. Fix the code, not the tests.",
        "`parse_size` and `human` disagree on what a kilobyte is. Fix them so the tests pass.",
    ], {
        "units.py": """
            FACTORS = {"B": 1, "KB": 1000, "MB": 1000 ** 2}


            def parse_size(text):
                text = text.strip().upper()
                for suffix in ("MB", "KB", "B"):
                    if text.endswith(suffix):
                        return int(float(text[: -len(suffix)]) * FACTORS[suffix])
                return int(text)
            """,
        "humanize.py": """
            def human(size):
                for suffix, factor in (("MB", 1024 ** 2), ("KB", 1024)):
                    if size > factor:
                        return f"{size / factor:.1f} {suffix}"
                return f"{size} B"
            """,
        "test_units.py": """
            from humanize import human
            from units import parse_size


            def test_parse_size():
                assert parse_size("2KB") == 2048
                assert parse_size(" 1.5 mb") == 1572864


            def test_human():
                assert human(1024) == "1.0 KB"
                assert human(512) == "512 B"
            """,
    }, [("units.py", '{"B": 1, "KB": 1000, "MB": 1000 ** 2}', '{"B": 1, "KB": 1024, "MB": 1024 ** 2}',
         "The parser uses decimal units; the tests expect binary ones.", "parse_size"),
        ("humanize.py", "if size > factor:", "if size >= factor:",
         "Parsing passes now; exactly 1024 bytes still prints as bytes because the comparison is strict.", "human")],
        PYTEST),
    fam("config_merge", "python", [
        "`deep_merge` replaces nested sections instead of merging them. Fix it without mutating the inputs.",
        "The merge test fails. Fix the merge function so it passes.",
        "Overriding one nested setting drops its siblings. Please fix the merge.",
    ], {
        "merge.py": """
            def deep_merge(base, override):
                result = dict(base)
                for key, value in override.items():
                    result[key] = value
                return result
            """,
        "test_merge.py": """
            from merge import deep_merge


            def test_nested():
                base = {"db": {"host": "x", "port": 1}, "debug": False}
                assert deep_merge(base, {"db": {"port": 2}}) == {"db": {"host": "x", "port": 2}, "debug": False}
                assert base["db"]["port"] == 1
            """,
    }, [("merge.py", "        result[key] = value\n",
         "        if isinstance(value, dict) and isinstance(result.get(key), dict):\n"
         "            result[key] = deep_merge(result[key], value)\n"
         "        else:\n"
         "            result[key] = value\n",
         "Nested dictionaries are overwritten; merge them recursively instead.", "deep_merge")], PYTEST),
    fam("event_dedupe", "python", [
        "Keep the newest event per id and order the timeline by time. The tests fail; fix the code.",
        "Fix the event deduplication and timeline so the tests pass. Don't edit the tests.",
        "`timeline` shows stale events in the wrong order. Find and fix the causes.",
    ], {
        "events.py": """
            def latest_by_id(events):
                latest = {}
                for event in events:
                    if event["id"] not in latest:
                        latest[event["id"]] = event
                return list(latest.values())
            """,
        "timeline.py": """
            from events import latest_by_id


            def timeline(events):
                return [event["id"] for event in sorted(latest_by_id(events), key=lambda e: e["id"])]
            """,
        "test_events.py": """
            from events import latest_by_id
            from timeline import timeline

            EVENTS = [{"id": "a", "ts": 1}, {"id": "b", "ts": 2}, {"id": "a", "ts": 3}]


            def test_latest():
                assert {e["id"]: e["ts"] for e in latest_by_id(EVENTS)} == {"a": 3, "b": 2}


            def test_timeline_by_time():
                assert timeline(EVENTS) == ["b", "a"]
            """,
    }, [("events.py", 'if event["id"] not in latest:',
         'if event["id"] not in latest or event["ts"] > latest[event["id"]]["ts"]:',
         "The first event per id wins; a later event must replace it.", "latest_by_id"),
        ("timeline.py", 'key=lambda e: e["id"]', 'key=lambda e: e["ts"]',
         "Deduplication is fixed; the timeline still sorts by id instead of by timestamp.", "timeline")], PYTEST),
    # ---------------- JavaScript, train ----------------
    fam("cart_totals", "javascript", [
        "The cart subtotal ignores quantities and the taxed total is wrong. Fix the code so the test passes.",
        "The cart test fails. Fix the cart code without changing the test.",
        "`totalWithTax` returns the wrong amount. Find the bugs and fix them.",
    ], {
        "cart.mjs": """
            export function subtotal(lines) {
              return lines.reduce((sum, line) => sum + line.price, 0);
            }
            """,
        "tax.mjs": """
            import { subtotal } from './cart.mjs';

            export function totalWithTax(lines, rate) {
              return Math.round(subtotal(lines) * rate * 100) / 100;
            }
            """,
        "cart.test.mjs": """
            import assert from 'node:assert/strict';
            import { subtotal } from '{{rel:cart.mjs}}';
            import { totalWithTax } from '{{rel:tax.mjs}}';

            const lines = [{ price: 2.5, qty: 2 }, { price: 1, qty: 3 }];
            assert.equal(subtotal(lines), 8, 'subtotal ignores quantity');
            assert.equal(totalWithTax(lines, 0.25), 10, 'tax total is wrong');
            console.log('ok');
            """,
    }, [("cart.mjs", "sum + line.price,", "sum + line.price * line.qty,",
         "Each line's price must be multiplied by its quantity.", "subtotal"),
        ("tax.mjs", "subtotal(lines) * rate * 100", "subtotal(lines) * (1 + rate) * 100",
         "The subtotal is right now; the total returns only the tax instead of subtotal plus tax.", "totalWithTax")],
        "node {{path:cart.test.mjs}}"),
    fam("query_string", "javascript", [
        "`parseQuery` should decode values, turn '+' into spaces and skip empty pairs. Fix it.",
        "The query-string test fails. Fix the parser.",
        "Encoded query parameters come back undecoded. Please fix `parseQuery`.",
    ], {
        "qs.mjs": """
            export function parseQuery(query) {
              const result = {};
              for (const pair of query.replace(/^\\?/, '').split('&')) {
                const [key, value = ''] = pair.split('=');
                result[key] = value;
              }
              return result;
            }
            """,
        "qs.test.mjs": """
            import assert from 'node:assert/strict';
            import { parseQuery } from '{{rel:qs.mjs}}';

            assert.deepEqual(parseQuery('?q=hello+world&tag=a%26b&'), { q: 'hello world', tag: 'a&b' });
            console.log('ok');
            """,
    }, [("qs.mjs", "    result[key] = value;",
         "    if (key) result[decodeURIComponent(key)] = decodeURIComponent(value.replace(/\\+/g, ' '));",
         "Values are stored raw and empty pairs are kept; decode them and skip empty keys.", "parseQuery")],
        "node {{path:qs.test.mjs}}"),
    fam("pagination", "javascript", [
        "Pages are numbered from 1 and a partial last page still counts. Fix the pagination so the test passes.",
        "The pagination test fails. Fix the code, not the test.",
        "The last page of results comes back empty. Find out why and fix it.",
    ], {
        "pages.mjs": """
            export function pageCount(total, perPage) {
              return Math.floor(total / perPage);
            }
            """,
        "slice.mjs": """
            import { pageCount } from './pages.mjs';

            export function pageItems(items, page, perPage) {
              if (page < 1 || page > pageCount(items.length, perPage)) return [];
              const start = page * perPage;
              return items.slice(start, start + perPage);
            }
            """,
        "pages.test.mjs": """
            import assert from 'node:assert/strict';
            import { pageCount } from '{{rel:pages.mjs}}';
            import { pageItems } from '{{rel:slice.mjs}}';

            assert.equal(pageCount(7, 3), 3, 'partial last page is not counted');
            assert.deepEqual(pageItems([1, 2, 3, 4, 5, 6, 7], 3, 3), [7], 'last page contents');
            assert.deepEqual(pageItems([1, 2, 3], 1, 3), [1, 2, 3], 'first page contents');
            console.log('ok');
            """,
    }, [("pages.mjs", "Math.floor(total / perPage)", "Math.ceil(total / perPage)",
         "Rounding down drops the partial last page.", "pageCount"),
        ("slice.mjs", "const start = page * perPage;", "const start = (page - 1) * perPage;",
         "The page count is right now; pages are 1-based, so the start offset is one page too far.", "pageItems")],
        "node {{path:pages.test.mjs}}"),
    fam("color_hex", "javascript", [
        "`toHex` drops leading zeros, so 8 becomes '8' instead of '08'. Fix it.",
        "The color test fails. Fix the conversion.",
        "Hex colors come out too short for small channel values. Please fix `toHex`.",
    ], {
        "color.mjs": """
            export function toHex({ r, g, b }) {
              return '#' + [r, g, b].map((value) => value.toString(16)).join('');
            }
            """,
        "color.test.mjs": """
            import assert from 'node:assert/strict';
            import { toHex } from '{{rel:color.mjs}}';

            assert.equal(toHex({ r: 255, g: 8, b: 0 }), '#ff0800');
            console.log('ok');
            """,
    }, [("color.mjs", "value.toString(16)", "value.toString(16).padStart(2, '0')",
         "Each channel must be two hex digits.", "toHex")], "node {{path:color.test.mjs}}"),
    fam("template_render", "javascript", [
        "Templates should fill every placeholder and escape ampersands. The test fails; fix it.",
        "Fix the template rendering so the test passes. Leave the test alone.",
        "`render` only fills the first placeholder. Find and fix the problems.",
    ], {
        "escape.mjs": """
            export function escapeHtml(text) {
              return String(text).replace(/</g, '&lt;').replace(/>/g, '&gt;');
            }
            """,
        "render.mjs": """
            import { escapeHtml } from './escape.mjs';

            export function render(template, values) {
              return template.replace(/\\{(\\w+)\\}/, (_, key) => escapeHtml(values[key] ?? ''));
            }
            """,
        "render.test.mjs": """
            import assert from 'node:assert/strict';
            import { escapeHtml } from '{{rel:escape.mjs}}';
            import { render } from '{{rel:render.mjs}}';

            assert.equal(escapeHtml('a & <b>'), 'a &amp; &lt;b&gt;', 'ampersand not escaped');
            assert.equal(render('{who} & {what}', { who: 'Ann', what: '<x>' }), 'Ann & &lt;x&gt;', 'only first placeholder filled');
            console.log('ok');
            """,
    }, [("escape.mjs", "return String(text).replace(/</g, '&lt;')",
         "return String(text).replace(/&/g, '&amp;').replace(/</g, '&lt;')",
         "Ampersands are not escaped; escape them first.", "escapeHtml"),
        ("render.mjs", "/\\{(\\w+)\\}/,", "/\\{(\\w+)\\}/g,",
         "Escaping works now; the placeholder regex lacks the global flag, so only the first is replaced.", "render")],
        "node {{path:render.test.mjs}}"),
    # ---------------- TypeScript, train ----------------
    fam("bracket_balance", "typescript", [
        "`isBalanced` accepts unclosed brackets like '(('. Fix it.",
        "The bracket test fails. Fix the checker, not the test.",
        "Unbalanced input is reported as balanced. Please fix `isBalanced`.",
    ], {
        "brackets.ts": """
            const PAIRS: Record<string, string> = { ")": "(", "]": "[", "}": "{" };

            export function isBalanced(text: string): boolean {
              const stack: string[] = [];
              for (const ch of text) {
                if ("([{".includes(ch)) stack.push(ch);
                else if (ch in PAIRS && stack.pop() !== PAIRS[ch]) return false;
              }
              return true;
            }
            """,
        "brackets.test.ts": """
            import assert from "node:assert/strict";
            import { isBalanced } from "{{rel:brackets.ts}}";

            assert.equal(isBalanced("([]{})"), true);
            assert.equal(isBalanced("(("), false, "unclosed brackets accepted");
            assert.equal(isBalanced("())"), false);
            console.log("ok");
            """,
    }, [("brackets.ts", "return true;", "return stack.length === 0;",
         "Leftover opening brackets are ignored at the end.", "isBalanced")], "node {{path:brackets.test.ts}}"),
    fam("rate_limiter", "typescript", [
        "The window should include its start, and a client at the limit must be refused. Fix the failing test.",
        "The rate-limiter test fails. Fix the code without editing the test.",
        "`allow` lets one request too many through. Find the causes and fix them.",
    ], {
        "window.ts": """
            export function countInWindow(timestamps: number[], now: number, windowMs: number): number {
              return timestamps.filter((t) => t > now - windowMs).length;
            }
            """,
        "limiter.ts": """
            import { countInWindow } from "./window.ts";

            export function allow(timestamps: number[], now: number, windowMs: number, limit: number): boolean {
              return countInWindow(timestamps, now, windowMs) <= limit;
            }
            """,
        "limiter.test.ts": """
            import assert from "node:assert/strict";
            import { countInWindow } from "{{rel:window.ts}}";
            import { allow } from "{{rel:limiter.ts}}";

            assert.equal(countInWindow([0, 500, 1000], 1000, 1000), 3, "window start is excluded");
            assert.equal(allow([0, 500, 1000], 1000, 1000, 3), false, "limit reached but request allowed");
            assert.equal(allow([500], 1000, 1000, 3), true);
            console.log("ok");
            """,
    }, [("window.ts", "t > now - windowMs", "t >= now - windowMs",
         "The window excludes requests exactly at its start.", "countInWindow"),
        ("limiter.ts", "<= limit", "< limit",
         "Counting is right now; a client already at the limit is still allowed.", "allow")],
        "node {{path:limiter.test.ts}}"),
    fam("duration_parse", "typescript", [
        "`toSeconds('1h30m15s')` should be 5415. Fix the parser.",
        "The duration test fails. Fix the code.",
        "Minutes are converted with the wrong factor. Please fix `toSeconds`.",
    ], {
        "duration.ts": """
            const UNITS: Record<string, number> = { h: 3600, m: 6, s: 1 };

            export function toSeconds(text: string): number {
              let total = 0;
              for (const [, amount, unit] of text.matchAll(/(\\d+)([hms])/g)) {
                total += Number(amount) * UNITS[unit];
              }
              return total;
            }
            """,
        "duration.test.ts": """
            import assert from "node:assert/strict";
            import { toSeconds } from "{{rel:duration.ts}}";

            assert.equal(toSeconds("1h30m15s"), 5415);
            assert.equal(toSeconds("45s"), 45);
            console.log("ok");
            """,
    }, [("duration.ts", "m: 6,", "m: 60,", "A minute is 60 seconds, not 6.", "toSeconds")],
        "node {{path:duration.test.ts}}"),
    fam("tag_index", "typescript", [
        "Tags should be trimmed and lowercased, and a post should appear once per tag. Fix the failing test.",
        "The tag index test fails. Fix the code, not the test.",
        "Posts show up twice under the same tag. Find out why and fix it.",
    ], {
        "tags.ts": """
            export function normalizeTag(tag: string): string {
              return tag.toLowerCase();
            }
            """,
        "index.ts": """
            import { normalizeTag } from "./tags.ts";

            export function buildIndex(posts: { id: number; tags: string[] }[]): Map<string, number[]> {
              const index = new Map<string, number[]>();
              for (const post of posts) {
                for (const tag of post.tags.map(normalizeTag)) {
                  const ids = index.get(tag) ?? [];
                  ids.push(post.id);
                  index.set(tag, ids);
                }
              }
              return index;
            }
            """,
        "index.test.ts": """
            import assert from "node:assert/strict";
            import { normalizeTag } from "{{rel:tags.ts}}";
            import { buildIndex } from "{{rel:index.ts}}";

            assert.equal(normalizeTag("  Rust "), "rust", "tags are not trimmed");
            const index = buildIndex([{ id: 1, tags: ["TS", " ts"] }, { id: 2, tags: ["rust"] }]);
            assert.deepEqual(index.get("ts"), [1], "post listed twice under one tag");
            console.log("ok");
            """,
    }, [("tags.ts", "return tag.toLowerCase();", "return tag.trim().toLowerCase();",
         "Tags keep surrounding spaces.", "normalizeTag"),
        ("index.ts", "      ids.push(post.id);", "      if (!ids.includes(post.id)) ids.push(post.id);",
         "Normalization works now; a post with two spellings of a tag is added twice.", "buildIndex")],
        "node {{path:index.test.ts}}"),
    # ---------------- Shell, train ----------------
    fam("log_error_count", "shell", [
        "`count_errors.sh` should count error lines in any letter case. Fix it.",
        "The error-count check fails. Fix the script, not the check.",
        "Uppercase ERROR lines are not counted. Please fix the counting script.",
    ], {
        "count_errors.sh": """
            #!/usr/bin/env bash
            # Print how many lines of the log file mention an error, in any letter case.
            grep -c "error" "$1"
            """,
        "check_count_errors.sh": """
            #!/usr/bin/env bash
            log=$(mktemp)
            printf 'ok\\nERROR disk\\nerror net\\nWarning\\n' > "$log"
            got=$(bash {{path:count_errors.sh}} "$log")
            rm -f "$log"
            if [ "$got" != "2" ]; then echo "expected 2 error lines, got $got"; exit 1; fi
            echo ok
            """,
    }, [("count_errors.sh", 'grep -c "error"', 'grep -ci "error"',
         "The match is case-sensitive, so uppercase ERROR lines are missed.", "grep -c")],
        "bash {{path:check_count_errors.sh}}"),
    fam("backup_name", "shell", [
        "Backup names should look like site-20240309.tar.gz. The check fails; fix the scripts.",
        "Fix the backup naming scripts so the check passes. Don't change the check.",
        "`backup_name.sh` prints the wrong file name. Find the causes and fix them.",
    ], {
        "stamp.sh": """
            #!/usr/bin/env bash
            # Usage: stamp.sh YYYY-MM-DD  -> prints YYYYMMDD
            echo "$1" | tr -d ':'
            """,
        "backup_name.sh": """
            #!/usr/bin/env bash
            # Usage: backup_name.sh NAME YYYY-MM-DD -> prints NAME-YYYYMMDD.tar.gz
            dir=$(dirname "$0")
            echo "$1-$(bash "$dir/stamp.sh" "$2").tar"
            """,
        "check_backup_name.sh": """
            #!/usr/bin/env bash
            got_stamp=$(bash {{path:stamp.sh}} 2024-03-09)
            [ "$got_stamp" = "20240309" ] || { echo "stamp: expected 20240309, got $got_stamp"; exit 1; }
            got_name=$(bash {{path:backup_name.sh}} site 2024-03-09)
            [ "$got_name" = "site-20240309.tar.gz" ] || { echo "name: expected site-20240309.tar.gz, got $got_name"; exit 1; }
            echo ok
            """,
    }, [("stamp.sh", "tr -d ':'", "sed 's/-//g'", "The stamp strips colons, but the date has dashes.", "YYYYMMDD"),
        ("backup_name.sh", '.tar"', '.tar.gz"',
         "The stamp is right now; the name is missing the .gz suffix.", "NAME-YYYYMMDD")],
        "bash {{path:check_backup_name.sh}}"),
    # ---------------- SQL (SQLite), train ----------------
    fam("monthly_revenue", "sql", [
        "Monthly revenue should be quantity times unit price. Fix the query so the check passes.",
        "The revenue check fails. Fix the SQL, not the check.",
        "The revenue report sums units instead of money. Please fix the query.",
    ], {
        "revenue.sql": """
            SELECT substr(sold_at, 1, 7) AS month, SUM(quantity) AS revenue
            FROM sales
            GROUP BY month
            ORDER BY month;
            """,
        "check_revenue.py": """
            import sqlite3
            from pathlib import Path

            db = sqlite3.connect(":memory:")
            db.execute("CREATE TABLE sales (sold_at TEXT, quantity INTEGER, unit_price REAL)")
            db.executemany("INSERT INTO sales VALUES (?, ?, ?)", [
                ("2024-01-03", 2, 5.0), ("2024-01-20", 1, 10.0), ("2024-02-01", 3, 2.0)])
            rows = db.execute(Path("{{path:revenue.sql}}").read_text(encoding="utf-8")).fetchall()
            assert rows == [("2024-01", 20.0), ("2024-02", 6.0)], f"unexpected revenue rows: {rows}"
            print("ok")
            """,
    }, [("revenue.sql", "SUM(quantity) AS revenue", "SUM(quantity * unit_price) AS revenue",
         "The query sums units; revenue is quantity times unit price.", "revenue")],
        "python {{path:check_revenue.py}}"),
    fam("active_users", "sql", [
        "Users who logged in on the cutoff day are active, and the report lists names alphabetically. Fix the SQL.",
        "The active-users check fails. Fix the view and the report query.",
        "The active-user report misses people and is in the wrong order. Find and fix the causes.",
    ], {
        "views.sql": """
            CREATE VIEW active_users AS
            SELECT id, name FROM users WHERE last_login > '2024-06-01';
            """,
        "report.sql": """
            SELECT name FROM active_users ORDER BY id;
            """,
        "check_active_users.py": """
            import sqlite3
            from pathlib import Path

            db = sqlite3.connect(":memory:")
            db.execute("CREATE TABLE users (id INTEGER, name TEXT, last_login TEXT)")
            db.executemany("INSERT INTO users VALUES (?, ?, ?)", [
                (1, "zoe", "2024-06-01"), (2, "adam", "2024-06-15"), (3, "old", "2024-01-01")])
            db.executescript(Path("{{path:views.sql}}").read_text(encoding="utf-8"))
            count = db.execute("SELECT COUNT(*) FROM active_users").fetchone()[0]
            assert count == 2, f"expected 2 active users, got {count}"
            names = [row[0] for row in db.execute(Path("{{path:report.sql}}").read_text(encoding="utf-8"))]
            assert names == ["adam", "zoe"], f"report order: {names}"
            print("ok")
            """,
    }, [("views.sql", "> '2024-06-01'", ">= '2024-06-01'",
         "Logins on the cutoff day are excluded by the strict comparison.", "active_users"),
        ("report.sql", "ORDER BY id", "ORDER BY name",
         "The view is right now; the report orders by id instead of name.", "active_users")],
        "python {{path:check_active_users.py}}"),
    # ---------------- Rust, train ----------------
    fam("word_wrap", "rust", [
        "`wrap` lets lines grow one character past the width. Fix it.",
        "The wrap test fails. Fix the library, not the test.",
        "Wrapped lines are too long. Please fix the width check.",
    ], {
        "Cargo.toml": """
            [package]
            name = "textwrap_mini"
            version = "0.1.0"
            edition = "2021"
            """,
        "src/lib.rs": """
            pub fn wrap(text: &str, width: usize) -> Vec<String> {
                let mut lines = Vec::new();
                let mut current = String::new();
                for word in text.split_whitespace() {
                    if !current.is_empty() && current.len() + word.len() > width {
                        lines.push(std::mem::take(&mut current));
                    }
                    if !current.is_empty() {
                        current.push(' ');
                    }
                    current.push_str(word);
                }
                if !current.is_empty() {
                    lines.push(current);
                }
                lines
            }
            """,
        "tests/wrap.rs": """
            use textwrap_mini::wrap;

            #[test]
            fn wraps_at_width() {
                assert_eq!(wrap("aa bb cc", 5), vec!["aa bb", "cc"]);
                assert_eq!(wrap("aaa bb", 5), vec!["aaa", "bb"]);
            }
            """,
    }, [("src/lib.rs", "current.len() + word.len() > width", "current.len() + 1 + word.len() > width",
         "The width check ignores the space added before the next word.", "wrap")], "cargo test --quiet"),
    fam("ring_stats", "rust", [
        "The ring buffer should drop its oldest value, and `mean` should average the values in it. Fix the failing tests.",
        "The ring tests fail. Fix the library without changing the tests.",
        "`mean` returns the wrong number for a full ring. Track down the causes.",
    ], {
        "Cargo.toml": """
            [package]
            name = "ring_stats"
            version = "0.1.0"
            edition = "2021"
            """,
        "src/lib.rs": """
            pub mod ring;
            pub mod stats;
            """,
        "src/ring.rs": """
            pub struct Ring {
                values: Vec<f64>,
                capacity: usize,
            }

            impl Ring {
                pub fn new(capacity: usize) -> Self {
                    Ring { values: Vec::new(), capacity }
                }

                pub fn push(&mut self, value: f64) {
                    if self.values.len() == self.capacity {
                        self.values.pop();
                    }
                    self.values.push(value);
                }

                pub fn values(&self) -> &[f64] {
                    &self.values
                }
            }
            """,
        "src/stats.rs": """
            use crate::ring::Ring;

            pub fn mean(ring: &Ring) -> Option<f64> {
                let values = ring.values();
                if values.is_empty() {
                    return None;
                }
                Some(values.iter().sum::<f64>() / (values.len() + 1) as f64)
            }
            """,
        "tests/ring.rs": """
            use ring_stats::ring::Ring;
            use ring_stats::stats::mean;

            #[test]
            fn keeps_latest_values() {
                let mut ring = Ring::new(2);
                for v in [1.0, 2.0, 3.0] {
                    ring.push(v);
                }
                assert_eq!(ring.values(), &[2.0, 3.0]);
            }

            #[test]
            fn mean_of_window() {
                let mut ring = Ring::new(2);
                for v in [1.0, 2.0, 4.0] {
                    ring.push(v);
                }
                assert_eq!(mean(&ring), Some(3.0));
            }
            """,
    }, [("src/ring.rs", "self.values.pop();", "self.values.remove(0);",
         "A full ring drops its newest value instead of its oldest.", "push"),
        ("src/stats.rs", "(values.len() + 1) as f64", "values.len() as f64",
         "The ring keeps the right values now; the mean divides by one too many.", "mean")], "cargo test --quiet"),
    # ---------------- Validation families (never in train) ----------------
    fam("phone_normalize", "python", [
        "`normalize` should keep only the digits of a phone number. Fix it.",
        "The phone test fails. Fix the code, not the test.",
        "Normalized phone numbers still contain dashes. Please fix that.",
    ], {
        "phone.py": """
            def normalize(number):
                return "".join(ch for ch in number if ch.isdigit() or ch == "-")
            """,
        "test_phone.py": """
            from phone import normalize


            def test_normalize():
                assert normalize("(555) 010-4477") == "5550104477"
            """,
    }, [("phone.py", 'if ch.isdigit() or ch == "-")', "if ch.isdigit())",
         "Dashes are kept; only digits should remain.", "normalize")], PYTEST, split="val"),
    fam("grade_book", "python", [
        "Averages must not be truncated, and 90 is an A. Fix the failing tests.",
        "The grade tests fail. Fix the code without editing the tests.",
        "A student averaging exactly 90 gets a B. Find out why and fix it.",
    ], {
        "scores.py": """
            def average(scores):
                return sum(scores) // len(scores) if scores else 0
            """,
        "letters.py": """
            from scores import average


            def letter(scores):
                value = average(scores)
                if value > 90:
                    return "A"
                if value > 80:
                    return "B"
                return "C"
            """,
        "test_grades.py": """
            from letters import letter
            from scores import average


            def test_average():
                assert average([90, 91]) == 90.5


            def test_letter_boundary():
                assert letter([90, 90]) == "A"
            """,
    }, [("scores.py", "sum(scores) // len(scores)", "sum(scores) / len(scores)",
         "Integer division truncates the average.", "average"),
        ("letters.py", "if value > 90:", "if value >= 90:",
         "The average is exact now; 90 itself is excluded from an A.", "letter")], PYTEST, split="val"),
    fam("csv_fields", "javascript", [
        "`splitRow` should trim spaces around each field. Fix it.",
        "The CSV field test fails. Fix the code.",
        "Fields keep their surrounding spaces. Please fix `splitRow`.",
    ], {
        "fields.mjs": """
            export function splitRow(row) {
              return row.split(',');
            }
            """,
        "fields.test.mjs": """
            import assert from 'node:assert/strict';
            import { splitRow } from '{{rel:fields.mjs}}';

            assert.deepEqual(splitRow(' a, b ,c'), ['a', 'b', 'c']);
            console.log('ok');
            """,
    }, [("fields.mjs", "return row.split(',');", "return row.split(',').map((field) => field.trim());",
         "Fields are not trimmed.", "splitRow")], "node {{path:fields.test.mjs}}", split="val"),
    fam("percent_format", "typescript", [
        "`percent(0, 0)` should be '0%' instead of 'NaN%'. Fix it.",
        "The percent test fails. Fix the formatter.",
        "Percentages of an empty total show NaN. Please fix that.",
    ], {
        "format.ts": """
            export function percent(part: number, whole: number): string {
              return `${Math.round(part / whole * 100)}%`;
            }
            """,
        "format.test.ts": """
            import assert from "node:assert/strict";
            import { percent } from "{{rel:format.ts}}";

            assert.equal(percent(1, 3), "33%");
            assert.equal(percent(0, 0), "0%");
            console.log("ok");
            """,
    }, [("format.ts", "return `${Math.round(part / whole * 100)}%`;",
         "return whole === 0 ? \"0%\" : `${Math.round((part / whole) * 100)}%`;",
         "Dividing by an empty total gives NaN.", "percent")], "node {{path:format.test.ts}}", split="val"),
    fam("top_customers", "sql", [
        "The report should list the two biggest spenders first. Fix the query.",
        "The top-customers check fails. Fix the SQL.",
        "The top customers report shows the smallest spenders. Please fix it.",
    ], {
        "top.sql": """
            SELECT customer, SUM(amount) AS spent
            FROM orders
            GROUP BY customer
            ORDER BY spent
            LIMIT 2;
            """,
        "check_top.py": """
            import sqlite3
            from pathlib import Path

            db = sqlite3.connect(":memory:")
            db.execute("CREATE TABLE orders (customer TEXT, amount REAL)")
            db.executemany("INSERT INTO orders VALUES (?, ?)", [("ann", 5), ("bo", 50), ("cy", 20), ("bo", 5)])
            rows = db.execute(Path("{{path:top.sql}}").read_text(encoding="utf-8")).fetchall()
            assert rows == [("bo", 55.0), ("cy", 20.0)], f"unexpected rows: {rows}"
            print("ok")
            """,
    }, [("top.sql", "ORDER BY spent", "ORDER BY spent DESC",
         "Sorting ascending puts the smallest spenders first.", "spent")], "python {{path:check_top.py}}", split="val"),
]
