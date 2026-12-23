"""Extend the v4 pilot with replayed multi-file and error-recovery tasks."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.v4.build_pilot import MODES, TOOLS, call
from data.v5.build_recovery import scrub

# Each check prints an identifying assertion message for every stage that fails.
# Patches are ordered so the next check confirms the first fix and exposes the next defect.
TRAIN = [
    ("catalog_artifact", "Keep the catalog ordering stable and have the CLI generate catalog.json with that ordering.",
     {"catalog.py": "def catalog(rows):\n    return sorted(rows, reverse=True)\n",
      "cli.py": "import json\nfrom pathlib import Path\nfrom catalog import catalog\nPath('catalog.tmp').write_text(json.dumps(catalog(['pear', 'apple'])))\n",
      "check.py": "import json, subprocess, sys\nfrom pathlib import Path\nfrom catalog import catalog\nassert catalog(['pear','apple']) == ['apple','pear'], 'ordering is reversed'\nsubprocess.run([sys.executable, '-B', 'cli.py'], check=True)\nassert Path('catalog.json').exists(), 'required catalog.json is missing'\nassert json.loads(Path('catalog.json').read_text()) == ['apple','pear'], 'wrong catalog contents'\n"},
     [("catalog.py", "sorted(rows, reverse=True)", "sorted(rows)", "The catalog sorts in reverse. Keep the sort ascending."),
      ("cli.py", "'catalog.tmp'", "'catalog.json'", "The sorted catalog passes its assertion. The CLI writes to the wrong output path.")]),
    ("warehouse_ids", "Preserve numeric IDs as integers and keep ID zero in the JSON payload.",
     {"records.py": "def ids(records):\n    return [str(record['id']) for record in records]\n",
      "payload.py": "import json\nfrom records import ids\ndef payload(records):\n    return json.dumps([value for value in ids(records) if value])\n",
      "check.py": "import json\nfrom records import ids\nfrom payload import payload\nrows = [{'id': 0}, {'id': 4}]\nassert ids(rows) == [0, 4], 'IDs have the wrong type'\nassert json.loads(payload(rows)) == [0, 4], 'payload lost ID zero'\n"},
     [("records.py", "str(record['id'])", "record['id']", "The loader converts integer IDs to text."),
      ("payload.py", "[value for value in ids(records) if value]", "ids(records)", "The payload's truthiness filter drops the valid ID zero.")]),
    ("markdown_index", "Generate index.md. Skip draft titles and render a Markdown link per published page.",
     {"pages.py": "def published(pages):\n    return [page for page in pages if page['draft']]\n",
      "indexer.py": "from pathlib import Path\nfrom pages import published\ndef build(pages):\n    Path('index.md').write_text('\\n'.join(page['title'] for page in published(pages)), encoding='utf-8')\n",
      "check.py": "from pathlib import Path\nfrom pages import published\nfrom indexer import build\npages = [{'title':'Start','path':'start.md','draft':False}, {'title':'WIP','path':'wip.md','draft':True}]\nassert [x['title'] for x in published(pages)] == ['Start'], 'published filter returned draft titles'\nbuild(pages)\nassert Path('index.md').read_text(encoding='utf-8') == '[Start](start.md)', 'index is missing Markdown links'\n"},
     [("pages.py", "if page['draft']", "if not page['draft']", "The filter selects drafts instead of published records."),
      ("indexer.py", "page['title'] for page in published(pages)", "f\"[{page['title']}]({page['path']})\" for page in published(pages)", "The index omits the required link destinations.")]),
    ("project_settings", "An unset window title should display Project. Preserve an explicitly empty title.",
     {"settings.py": "def title(settings):\n    return settings['title']\n",
      "window.py": "from settings import title\ndef caption(settings):\n    return title(settings) or 'Project'\n",
      "check.py": "from settings import title\nfrom window import caption\nassert title({}) == 'Project', 'missing title has no default'\nassert caption({'title':''}) == '', 'explicit empty title ignored'\nassert caption({'title':'Notes'}) == 'Notes'\n"},
     [("settings.py", "settings['title']", "settings.get('title', 'Project')", "Use the default only when the settings key is absent."),
      ("window.py", "title(settings) or 'Project'", "title(settings)", "The window layer overrides valid empty strings after settings resolution.")]),
    ("playlist_duration", "Show total duration as mm:ss. Preserve each track's full duration when crossing a minute boundary.",
     {"playlist.py": "def total(tracks):\n    return max(tracks, default=0)\n",
      "display.py": "from playlist import total\ndef duration(tracks):\n    minutes, seconds = divmod(total(tracks), 100)\n    return f'{minutes:02d}:{seconds:02d}'\n",
      "check.py": "from playlist import total\nfrom display import duration\nassert total([37, 34]) == 71, 'playlist keeps only the longest track'\nassert duration([37, 34]) == '01:11', 'seconds converted using a wrong minute size'\n"},
     [("playlist.py", "max(tracks, default=0)", "sum(tracks)", "The duration helper keeps only the longest track."),
      ("display.py", "divmod(total(tracks), 100)", "divmod(total(tracks), 60)", "Formatting divides by 100 seconds per minute. Use 60.")]),
    ("postal_label", "Remove a trailing comma in the input and format the postal code before the town.",
     {"address.py": "def fields(row):\n    town, code = row.split(',')\n    return town, code\n",
      "labels.py": "from address import fields\ndef label(row):\n    town, code = fields(row)\n    return f'{town} {code}'\n",
      "check.py": "from address import fields\nfrom labels import label\nassert fields('Westhaven,0042,') == ('Westhaven','0042'), 'terminal delimiter treated as another field'\nassert label('Westhaven,0042,') == '0042 Westhaven', 'label uses the wrong field order'\n"},
     [("address.py", "row.split(',')", "row.removesuffix(',').split(',')", "The terminal delimiter yields an extra empty field."),
      ("labels.py", "f'{town} {code}'", "f'{code} {town}'", "The output places the town before the postal code.")]),
    ("reader_clone", "Return a sorted copy of issue tags and display the tags separated by a comma and space.",
     {"tags.mjs": "export function sortedTags(tags) { return tags.sort(); }\n",
      "render.mjs": "import { sortedTags } from './tags.mjs';\nexport function render(tags) { return sortedTags(tags).join(','); }\n",
      "check.mjs": "import assert from 'node:assert/strict';\nimport { sortedTags } from './tags.mjs';\nimport { render } from './render.mjs';\nconst tags = ['z', 'a'];\nassert.deepEqual(sortedTags(tags), ['a','z']);\nassert.deepEqual(tags, ['z','a'], 'sort modified the original array');\nassert.equal(render(tags), 'a, z', 'render omitted spaces');\n"},
     [("tags.mjs", "tags.sort()", "[...tags].sort()", "Array.sort mutates its input. Sort a copy."),
      ("render.mjs", ".join(',')", ".join(', ')", "The renderer omits the required space after each comma.")]),
    ("archived_cards", "Keep user-owned archived cards and render an empty fallback when there are no cards.",
     {"cards.mjs": "export function owned(cards, user) { return cards.filter(card => card.user === user && !card.archived); }\n",
      "dashboard.mjs": "import { owned } from './cards.mjs';\nexport function summary(cards, user) { return owned(cards, user).map(c => c.title).join(' | '); }\n",
      "check.mjs": "import assert from 'node:assert/strict';\nimport { owned } from './cards.mjs';\nimport { summary } from './dashboard.mjs';\nconst card = {user: 'u', archived: true, title: 'Old'};\nassert.deepEqual(owned([card], 'u'), [card], 'archived owner card was excluded');\nassert.equal(summary([card], 'none'), 'No cards', 'missing empty fallback');\n"},
     [("cards.mjs", "card.user === user && !card.archived", "card.user === user", "The filter excludes archived cards even if the requested user owns them."),
      ("dashboard.mjs", ".join(' | ');", ".join(' | ') || 'No cards';", "The empty list joins to an empty string. Supply the requested fallback.")]),
]

VALIDATION = [
    ("duplicate_quotes", "Deduplicate quotes in order and wrap the displayed text in brackets.",
     {"quotes.py": "def unique(rows):\n    return sorted(set(rows))\n",
      "view.py": "from quotes import unique\ndef render(rows):\n    return ', '.join(unique(rows))\n",
      "check.py": "from quotes import unique\nfrom view import render\nassert unique(['z','b','z']) == ['z','b'], 'first-seen order was lost'\nassert render(['z','b','z']) == '[z, b]', 'missing bracketed wrapper'\n"},
     [("quotes.py", "sorted(set(rows))", "list(dict.fromkeys(rows))", "Deduplication should retain insertion order."),
      ("view.py", "return ', '.join(unique(rows))", "return '[' + ', '.join(unique(rows)) + ']'", "The display omits brackets.")]),
    ("sensor_bounds", "Return checked temperature readings and make the empty display use a dash.",
     {"sensors.mjs": "export function checked(records) { return records.filter(r => r.celsius > 0); }\n",
      "widget.mjs": "import { checked } from './sensors.mjs';\nexport function label(records) { return checked(records).map(r => r.celsius).join(' / '); }\n",
      "check.mjs": "import assert from 'node:assert/strict';\nimport { checked } from './sensors.mjs';\nimport { label } from './widget.mjs';\nconst freezing = {celsius: 0};\nassert.deepEqual(checked([freezing]), [freezing], 'freezing is excluded');\nassert.equal(label([]), '-', 'empty label is missing a dash');\n"},
     [("sensors.mjs", "r.celsius > 0", "r.celsius >= 0", "The boundary excludes zero degrees."),
      ("widget.mjs", ".join(' / ');", ".join(' / ') || '-';", "Supply a dash for an empty display.")]),
]


def replay(task, index: int) -> list[dict]:
    name, request, files, patches = task
    check = "check.py" if "check.py" in files else "check.mjs"
    argv = [sys.executable, "-B", check] if check.endswith(".py") else ["node", check]
    command = "python -B check.py" if check.endswith(".py") else "node check.mjs"
    pairs = []

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for path, text in files.items():
            (root / path).write_text(text, encoding="utf-8")

        def run(reason: str, should_pass: bool) -> str:
            proc = subprocess.run(argv, cwd=root, text=True, encoding="utf-8", capture_output=True, timeout=15)
            details = scrub(proc.stdout + proc.stderr, root).strip()
            assert (proc.returncode == 0) == should_pass, (name, reason, details)
            pairs.append((call(reason, "run_command", command=command), f"Exit code {proc.returncode}\n{details}".strip()))
            return details

        previous = run("Reproduce the reported problem with the existing project checker.", False)
        pairs.append((call("Inspect the checker to see which behavior failed and what else it verifies.", "read_file", path=check), files[check]))
        for i, (path, old, new, reason) in enumerate(patches):
            file = root / path
            contents = file.read_text(encoding="utf-8")
            assert contents.count(old) == 1, (name, path, old)
            pairs.append((call("Inspect the implementation named by the failing check.", "read_file", path=path), contents))
            pairs.append((call(reason, "edit_file", path=path, target=old, replacement=new), f"Updated {path}."))
            file.write_text(contents.replace(old, new, 1), encoding="utf-8")
            final = i == len(patches) - 1
            current = run("Rerun the checker against the workspace after this edit.", final)
            assert previous != current, (name, "edit did not change the failure")
            previous = current

    history = [{"role": "user", "content": f"{request} Verify by running `{command}`."}]
    changed = ", ".join(f"`{path}`" for path, *_ in patches)
    pairs.append(({"role": "assistant", "reasoning_content": "The final checker exited successfully after both edits.",
                   "content": f"Updated {changed}. `{command}` passed."}, None))
    rows = []
    for turn, (target, result) in enumerate(pairs):
        mode = MODES[(turn + index) % len(MODES)]
        rows.append({"task_id": name, "mode": mode, "history": list(history), "tools": TOOLS,
                     "target": {**target, "reasoning_content": "" if mode == "direct" else target["reasoning_content"]}})
        if result is not None:
            history.extend([target, {"role": "tool", "content": result}])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", type=Path, default=Path("data/processed_v4_pilot"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed_v4_expanded"))
    args = parser.parse_args()
    data = {}
    for split, tasks in (("train", TRAIN), ("val", VALIDATION)):
        with (args.pilot_dir / f"{split}.jsonl").open(encoding="utf-8") as source:
            original = [json.loads(line) for line in source if line.strip()]
        additional = [row for i, task in enumerate(tasks) for row in replay(task, i)]
        data[split] = original + additional
        print(f"{split}: {len(original)} pilot turns + {len(additional)} new replayed turns from {len(tasks)} tasks")
    assert not ({row["task_id"] for row in data["train"]} & {row["task_id"] for row in data["val"]})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in data.items():
        (args.out_dir / f"{split}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


if __name__ == "__main__":
    main()
