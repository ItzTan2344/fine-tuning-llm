"""Build a small, replay-verified v5 first-response training shard."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent


TASKS = [
    (
        "shipping_manifest_summary",
        "python",
        "manifest.py",
        "Replace the Python function below. It takes an iterable of shipment records "
        "with `depot`, `sku` and integer `units` keys. Combine units by depot and SKU, "
        "drop net-zero pairs, and return (depot, sku, units) tuples. Sort by depot, "
        "then by descending units, then by SKU ascending. Accept a one-shot iterator "
        "and leave input records intact. Return the complete function.",
        """
        def manifest_rows(records):
            totals = {}
            for row in records:
                totals[row["sku"]] = (row["depot"], row["units"])
            return [(depot, sku, units) for sku, (depot, units) in totals.items()]
        """,
        "Accumulate by both identifiers in one pass, then filter the net totals before sorting.",
        """
        def manifest_rows(records):
            totals = {}
            for row in records:
                key = (row["depot"], row["sku"])
                totals[key] = totals.get(key, 0) + row["units"]
            rows = [(depot, sku, units) for (depot, sku), units in totals.items() if units != 0]
            return sorted(rows, key=lambda row: (row[0], -row[2], row[1]))
        """,
        "check.py",
        """
        from manifest import manifest_rows

        rows = [
            dict(depot="west", sku="Q", units=6),
            dict(depot="east", sku="R", units=4),
            dict(depot="east", sku="Q", units=3),
            dict(depot="east", sku="Q", units=1),
            dict(depot="west", sku="S", units=2),
            dict(depot="west", sku="S", units=-2),
            dict(depot="east", sku="T", units=-1),
        ]
        original = [row.copy() for row in rows]
        assert manifest_rows(iter(rows)) == [
            ("east", "Q", 4), ("east", "R", 4), ("east", "T", -1), ("west", "Q", 6),
        ], "acceptance: manifest totals or order"
        assert rows == original, "acceptance: mutated input"
        assert manifest_rows(iter(())) == [], "acceptance: empty input"
        """,
    ),
    (
        "maintenance_window_gaps",
        "javascript",
        "windows.mjs",
        "Replace the JavaScript function below. Given a half-open time range "
        "`[start, end)` and an unsorted array of half-open reserved ranges, return "
        "the free ranges in order. Clip reservations to the time range, ignore empty "
        "or inverted reservations, and merge overlapping or touching reservations. "
        "Return an empty array when `start >= end`. Leave the input untouched. "
        "Return the complete ES module function.",
        """
        export function freeWindows(start, end, reservations) {
          const gaps = [];
          let cursor = start;
          for (const [from, to] of reservations) {
            if (from > cursor) gaps.push([cursor, from]);
            cursor = to;
          }
          if (cursor < end) gaps.push([cursor, end]);
          return gaps;
        }
        """,
        "Clip and sort a copy of the reservations. Advance a cursor monotonically so nested reservations cannot reopen a gap.",
        """
        export function freeWindows(start, end, reservations) {
          if (start >= end) return [];
          const occupied = reservations
            .map(([from, to]) => [Math.max(start, from), Math.min(end, to)])
            .filter(([from, to]) => from < to)
            .sort(([a], [b]) => a - b);
          const gaps = [];
          let cursor = start;
          for (const [from, to] of occupied) {
            if (from > cursor) gaps.push([cursor, from]);
            cursor = Math.max(cursor, to);
          }
          if (cursor < end) gaps.push([cursor, end]);
          return gaps;
        }
        """,
        "check.mjs",
        """
        import assert from "node:assert/strict";
        import { freeWindows } from "./windows.mjs";

        const ranges = Object.freeze(
          [[7, 9], [-4, 2], [4, 6], [5, 8], [12, 20], [9, 10], [6, 6], [4, 3]]
            .map(range => Object.freeze(range))
        );
        assert.deepEqual(freeWindows(0, 14, ranges), [[2, 4], [10, 12]], "acceptance: merged gaps");
        assert.deepEqual(freeWindows(2, 6, [[1, 8], [3, 4]]), [], "acceptance: full coverage");
        assert.deepEqual(freeWindows(2, 6, []), [[2, 6]], "acceptance: no reservations");
        assert.deepEqual(freeWindows(3, 3, ranges), [], "acceptance: empty range");
        """,
    ),
    (
        "asset_inventory_latest_event",
        "sql",
        "inventory.sql",
        "Replace the SQLite query below. `assets(id INTEGER PRIMARY KEY)` lists all assets. "
        "`asset_events(event_id INTEGER PRIMARY KEY, asset_id INTEGER, observed_at TEXT, state TEXT)` "
        "stores non-null UTC timestamps in a sortable ISO format. Return one row per asset "
        "with columns `id`, `state`, and `observed_at`. Use the latest event by timestamp, "
        "breaking timestamp ties by greatest event_id. Assets with no events must have NULL "
        "state and observed_at. Sort by asset ID ascending. Return the full query.",
        """
        SELECT a.id, e.state, e.observed_at
        FROM assets AS a
        JOIN asset_events AS e ON e.asset_id = a.id
        ORDER BY a.id;
        """,
        "Rank events within each asset by timestamp and event ID. Filter to rank one in the left join so assets without events survive.",
        """
        WITH ranked AS (
            SELECT asset_id, state, observed_at,
                   ROW_NUMBER() OVER (
                       PARTITION BY asset_id
                       ORDER BY observed_at DESC, event_id DESC
                   ) AS event_rank
            FROM asset_events
        )
        SELECT a.id, r.state, r.observed_at
        FROM assets AS a
        LEFT JOIN ranked AS r ON r.asset_id = a.id AND r.event_rank = 1
        ORDER BY a.id;
        """,
        "check.py",
        """
        import sqlite3
        from pathlib import Path

        db = sqlite3.connect(":memory:")
        db.executescript(
            "CREATE TABLE assets(id INTEGER PRIMARY KEY);"
            "CREATE TABLE asset_events(event_id INTEGER PRIMARY KEY, asset_id INTEGER,"
            " observed_at TEXT, state TEXT);"
            "INSERT INTO assets VALUES (3), (1), (2);"
        )
        db.executemany("INSERT INTO asset_events VALUES (?, ?, ?, ?)", [
            (9, 1, "2025-01-01T09:00:00Z", "old"),
            (2, 1, "2025-01-02T08:00:00Z", "idle"),
            (4, 1, "2025-01-02T08:00:00Z", "active"),
            (1, 3, "2025-01-03T08:00:00Z", "retired"),
            (8, 4, "2025-01-04T08:00:00Z", "orphan"),
        ])
        query = Path("inventory.sql").read_text(encoding="utf-8")
        cursor = db.execute(query)
        assert [column[0] for column in cursor.description] == ["id", "state", "observed_at"]
        assert cursor.fetchall() == [
            (1, "active", "2025-01-02T08:00:00Z"),
            (2, None, None),
            (3, "retired", "2025-01-03T08:00:00Z"),
        ], "acceptance: latest event, tie, or missing asset"
        """,
    ),
]


def replay(task: tuple) -> dict:
    name, language, source_file, request, before, reasoning, after, checker, checks = task
    before, after = (dedent(source).strip() for source in (before, after))
    with TemporaryDirectory() as folder:
        root = Path(folder)
        source_file = root / source_file
        (root / checker).write_text(dedent(checks).strip() + "\n", encoding="utf-8")
        command = ["node", checker] if checker.endswith(".mjs") else [sys.executable, "-B", checker]
        options = {"cwd": root, "text": True, "encoding": "utf-8", "capture_output": True, "timeout": 15}
        source_file.write_text(before + "\n", encoding="utf-8")
        failed = subprocess.run(command, **options)
        if failed.returncode != 1 or "acceptance:" not in failed.stderr:
            raise RuntimeError(f"{name}: expected acceptance failure before the fix\n{failed.stderr}")
        source_file.write_text(after + "\n", encoding="utf-8")
        passed = subprocess.run(command, **options)
        if passed.returncode != 0:
            raise RuntimeError(f"{name}: checker failed after the fix\n{passed.stderr}")
    return {
        "task_id": name,
        "mode": "dropped",
        "history": [{"role": "user", "content": f"{request}\n\n```{language}\n{before}\n```"}],
        "target": {"role": "assistant", "reasoning_content": reasoning, "content": f"```{language}\n{after}\n```"},
        "source": {"kind": "original_fixture", "language": language},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/processed_v5/first_response_pilot.jsonl"))
    args = parser.parse_args()
    rows = [replay(task) for task in TASKS]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    print(f"{len(rows)} first-response turns verified by fail-before/pass-after replay: {args.out}")


if __name__ == "__main__":
    main()
