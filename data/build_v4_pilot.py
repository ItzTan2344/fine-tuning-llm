"""Replay independent Python repair fixtures and write Qwen v4 pilot turns."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

# Function signature, buggy body, fixed body, request, acceptance assertions.
TRAIN = [
    ("is_public(name)", "return not name.startswith('_')", "return bool(name) and not name.startswith('_')",
     "Reject an empty display name while preserving the underscore rule.",
     "assert not is_public('')\nassert not is_public('_draft')\nassert is_public('news')"),
    ("display_width(text)", "return len(text)", "return len(text.expandtabs(4))",
     "Measure tabs using four-column stops.",
     "assert display_width('a\\tb') == 5\nassert display_width('plain') == 5"),
    ("initials(name)", "return ''.join(part[0] for part in name.split(' '))", "return ''.join(part[0] for part in name.split())",
     "Extract initials when the name has repeated or leading whitespace.",
     "assert initials('  Ada  Lovelace') == 'AL'\nassert initials('') == ''"),
    ("format_count(count)", "return f'{count} items'", "return '1 item' if count == 1 else f'{count} items'",
     "Use the singular form for exactly one item.",
     "assert format_count(1) == '1 item'\nassert format_count(0) == '0 items'"),
    ("row_index(rows)", "return {row['id']: i for i, row in enumerate(rows, 1)}", "return {row['id']: i for i, row in enumerate(rows)}",
     "Return zero-based positions for JSON rows.",
     "assert row_index([{'id':'a'}, {'id':'b'}]) == {'a': 0, 'b': 1}\nassert row_index([]) == {}"),
    ("common_prefix(left, right)", "return left if right.startswith(left) else ''",
     "prefix = ''\nfor a, b in zip(left, right):\n    if a != b:\n        break\n    prefix += a\nreturn prefix",
     "Return the shared leading characters, even if neither input starts with the other.",
     "assert common_prefix('carton', 'carpet') == 'car'\nassert common_prefix('a', '') == ''"),
    ("total_minutes(hours, minutes)", "return hours * 100 + minutes", "return hours * 60 + minutes",
     "Convert a duration's hours and minutes to total minutes.",
     "assert total_minutes(2, 5) == 125\nassert total_minutes(0, 9) == 9"),
    ("included_tags(raw)", "return [tag.strip() for tag in raw.split(',')]",
     "return [tag for part in raw.split(',') if (tag := part.strip())]",
     "Ignore blank fields in the comma-separated tag list.",
     "assert included_tags('red, , blue,,,') == ['red', 'blue']\nassert included_tags('') == []"),
    ("chapter_number(label)", "return int(label.removeprefix('chapter-'))", "return int(label.lower().removeprefix('chapter-'))",
     "Accept mixed-case chapter labels.",
     "assert chapter_number('Chapter-08') == 8\nassert chapter_number('chapter-2') == 2"),
    ("replace_suffix(filename, suffix)", "return filename.split('.')[0] + suffix", "return filename.rsplit('.', 1)[0] + suffix",
     "Preserve earlier dots when replacing the extension of a filename.",
     "assert replace_suffix('draft.v2.md', '.txt') == 'draft.v2.txt'\nassert replace_suffix('a', '.txt') == 'a.txt'"),
    ("calendar_slot(weekday)", "return ['M','T','W','Th','F','Sa','Su'][weekday - 1]",
     "if not 1 <= weekday <= 7:\n    raise ValueError('invalid weekday')\nreturn ['M','T','W','Th','F','Sa','Su'][weekday - 1]",
     "Raise ValueError for indices outside 1 through 7.",
     "assert calendar_slot(1) == 'M'\ntry:\n    calendar_slot(0)\nexcept ValueError:\n    pass\nelse:\n    raise AssertionError('zero must be rejected')"),
    ("middle(values)", "return values[len(values) // 2]", "ordered = sorted(values)\nreturn ordered[len(ordered) // 2]",
     "Find the middle value of an odd-length list without modifying the caller's list.",
     "sample = [4, 1, 3]\nassert middle(sample) == 3\nassert sample == [4, 1, 3]"),
    ("is_hidden(path)", "return path.startswith('.')", "return path.rstrip('/').rsplit('/', 1)[-1].startswith('.')",
     "For slash-separated paths, classify the final component as hidden when it starts with a dot.",
     "assert is_hidden('docs/.draft')\nassert not is_hidden('.cache/readme')"),
    ("join_nonempty(left, right)", "return left + ' / ' + right", "return ' / '.join(part for part in (left, right) if part)",
     "Omit the separator when either side is empty.",
     "assert join_nonempty('', 'Title') == 'Title'\nassert join_nonempty('A', 'B') == 'A / B'"),
    ("palette(entries)", "return list(set(entries))", "return list(dict.fromkeys(entries))",
     "Deduplicate color names while keeping their first-seen order.",
     "assert palette(['zinc','azure','zinc','bronze']) == ['zinc','azure','bronze']\nassert palette([]) == []"),
    ("step_limit(offset, limit)", "return min(offset, limit)", "return max(0, min(offset, limit))",
     "Clamp the offset to the closed interval from zero to the supplied nonnegative limit.",
     "assert step_limit(-3, 8) == 0\nassert step_limit(10, 8) == 8\nassert step_limit(4, 8) == 4"),
    ("parse_mark(raw)", "return raw == 'yes'", "return raw.strip().casefold() == 'yes'",
     "Recognize affirmative marks despite case and surrounding whitespace.",
     "assert parse_mark(' YES  ')\nassert not parse_mark('yesterday')"),
    ("reminder_cycle(current, size)", "return current + 1", "return (current + 1) % size",
     "Wrap from the last zero-based reminder slot back to zero.",
     "assert reminder_cycle(3, 4) == 0\nassert reminder_cycle(1, 4) == 2"),
    ("is_square(canvas)", "return canvas['width'] == canvas['width']", "return canvas['width'] == canvas['height']",
     "Flag canvases as square only when their dimensions match.",
     "assert not is_square({'width': 5, 'height': 6})\nassert is_square({'width': 5, 'height': 5})"),
    ("room_capacity(rooms)", "return sum(rooms.values())", "return sum(capacity for capacity in rooms.values() if capacity is not None)",
     "Sum the known room capacities and skip rooms whose capacity is unknown.",
     "assert room_capacity({'a': 4, 'b': None, 'c': 6}) == 10\nassert room_capacity({}) == 0"),
    ("page_title(text)", "return text.capitalize()", "return text[:1].upper() + text[1:]",
     "Uppercase the first character without altering acronyms later in the title.",
     "assert page_title('the API') == 'The API'\nassert page_title('') == ''"),
    ("buffer_remaining(buffer, count)", "return buffer[count:]", "return buffer[max(0, count):]",
     "Treat a negative consumed-byte count like zero.",
     "assert buffer_remaining(b'abcd', -2) == b'abcd'\nassert buffer_remaining(b'abcd', 2) == b'cd'"),
    ("compose_status(state, note)", "return f'{state}: {note}'", "return f'{state}: {note}' if note else state",
     "Avoid a dangling separator when the status has no note.",
     "assert compose_status('Done', '') == 'Done'\nassert compose_status('Pending', 'review') == 'Pending: review'"),
    ("is_ascii_digit(value)", "return value.isdigit()", "return len(value) == 1 and '0' <= value <= '9'",
     "Accept exactly one ASCII digit.",
     "assert is_ascii_digit('5')\nassert not is_ascii_digit('12')\nassert not is_ascii_digit('²')"),
    ("duplicates(values)", "return set(values)", "seen = set()\nrepeated = set()\nfor value in values:\n    if value in seen:\n        repeated.add(value)\n    seen.add(value)\nreturn repeated",
     "Return just the values that appear at least twice.",
     "assert duplicates(['a', 'b', 'a']) == {'a'}\nassert duplicates(['a']) == set()"),
    ("grade_label(score)", "return 'pass' if score > 50 else 'review'", "return 'pass' if score >= 50 else 'review'",
     "Treat a score of 50 as a pass.",
     "assert grade_label(50) == 'pass'\nassert grade_label(49) == 'review'"),
    ("outer_brackets(text)", "return text.strip('[]')", "return text[1:-1] if text.startswith('[') and text.endswith(']') else text",
     "Remove one pair of surrounding brackets and preserve nested brackets.",
     "assert outer_brackets('[[x]]') == '[x]'\nassert outer_brackets('[unfinished') == '[unfinished'"),
    ("joined_sections(parts)", "return '\\n'.join(parts)", "return '\\n\\n'.join(parts)",
     "Join report sections with a blank line between them.",
     "assert joined_sections(['one','two']) == 'one\\n\\ntwo'\nassert joined_sections(['one']) == 'one'"),
]

VALIDATION = [
    ("template_vars(template)", "return template.count('{')", "return template.count('{}')",
     "Count anonymous placeholders while ignoring unmatched braces.",
     "assert template_vars('x{} y{') == 1\nassert template_vars('{}{}') == 2"),
    ("rotate_left(values)", "return values[-1:] + values[:-1]", "return values[1:] + values[:1]",
     "Move the first entry to the end without modifying the input.",
     "sample = [1, 2, 3]\nassert rotate_left(sample) == [2, 3, 1]\nassert sample == [1, 2, 3]"),
    ("merge_preferences(defaults, overrides)", "return {**overrides, **defaults}", "return {**defaults, **overrides}",
     "Make explicit preferences win over defaults while keeping unspecified defaults.",
     "assert merge_preferences({'color':'red','size':2}, {'color':'blue'}) == {'color':'blue','size':2}"),
    ("first_break(text)", "return text.index('\\n')", "return text.find('\\n')",
     "Return -1 when the paragraph has no newline.",
     "assert first_break('one line') == -1\nassert first_break('a\\nb') == 1"),
]

TOOL_PARAMS = {
    "read_file": ("Read a file in the workspace.", ("path",)),
    "run_command": ("Run a command in the workspace.", ("command",)),
    "edit_file": ("Replace one contiguous block in a file.", ("path", "target", "replacement")),
}
TOOLS = [
    {"type": "function", "function": {"name": name, "description": description,
     "parameters": {"type": "object", "properties": {key: {"type": "string"} for key in keys}, "required": list(keys)}}}
    for name, (description, keys) in TOOL_PARAMS.items()
]
MODES = ("kept", "dropped", "kept", "direct", "dropped", "kept", "dropped", "direct")


def call(reason: str, name: str, **arguments) -> dict:
    return {"role": "assistant", "content": "", "reasoning_content": reason,
            "tool_calls": [{"function": {"name": name, "arguments": arguments}}]}


def source(signature: str, body: str) -> str:
    return f"def {signature}:\n" + "\n".join(f"    {line}" for line in body.splitlines()) + "\n"


def replay(task: tuple[str, str, str, str, str], index: int) -> list[dict]:
    signature, before, after, request, checks = task
    name = signature.split("(", 1)[0]
    old, new = source(signature, before), source(signature, after)
    test_text = f"from solution import {name}\n\n{checks}\nprint('Acceptance checks passed')\n"
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        code = work / "solution.py"
        code.write_text(old, encoding="utf-8")
        (work / "check.py").write_text(test_text, encoding="utf-8")
        command = [sys.executable, "-B", "check.py"]
        options = {"cwd": work, "capture_output": True, "text": True, "encoding": "utf-8", "timeout": 10,
                   "env": {**os.environ, "PYTHONHASHSEED": "0"}}
        failed = subprocess.run(command, **options)
        if failed.returncode != 1 or "Traceback" not in failed.stderr:
            raise RuntimeError(f"Fixture {name} did not reproduce its failure: {failed.stdout} {failed.stderr}")
        code.write_text(new, encoding="utf-8")
        passed = subprocess.run(command, **options)
        if passed.returncode != 0 or passed.stdout.strip() != "Acceptance checks passed":
            raise RuntimeError(f"Fixture {name} did not pass: {passed.stdout} {passed.stderr}")
        error = failed.stderr.replace(str(work) + "/", "").replace(str(work) + "\\", "").strip()

    history = [{"role": "user", "content": f"Fix `{name}` in `solution.py`. {request} Verify with `python -B check.py`."}]
    read_code = (call(f"Inspect `{name}` before deciding what to change.", "read_file", path="solution.py"), old)
    read_check = (call("Read the acceptance checks to identify the failing requirement.", "read_file", path="check.py"), test_text)
    reproduce = (call("Run the existing checker to capture the failure before editing.", "run_command", command="python -B check.py"),
                 f"Exit code {failed.returncode}\n{error}")
    edit = (call(f"The current implementation conflicts with the failing check. {request}", "edit_file",
                 path="solution.py", target=old.rstrip("\n"), replacement=new.rstrip("\n")), "Updated solution.py.")
    verify = (call("Run the same checker against the updated workspace.", "run_command", command="python -B check.py"),
              f"Exit code {passed.returncode}\n{passed.stdout.strip()}")
    final = {"role": "assistant", "reasoning_content": "The checker passed after the edit.",
             "content": f"Updated `{name}` in `solution.py`. `python -B check.py` passed."}
    pairs = [read_code, read_check, reproduce] if index % 2 else [reproduce, read_code, read_check]
    rows = []
    for turn, (target, result) in enumerate([*pairs, edit, verify, (final, None)]):
        mode = MODES[(turn + index) % len(MODES)]
        rows.append({"task_id": name, "mode": mode, "history": list(history), "tools": TOOLS,
                     "target": {**target, "reasoning_content": "" if mode == "direct" else target["reasoning_content"]}})
        if result is not None:
            history.extend([target, {"role": "tool", "content": result}])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed_v4_pilot"))
    args = parser.parse_args()
    train_ids = {task[0].split("(", 1)[0] for task in TRAIN}
    val_ids = {task[0].split("(", 1)[0] for task in VALIDATION}
    if len(train_ids) != len(TRAIN) or len(val_ids) != len(VALIDATION) or train_ids & val_ids:
        raise RuntimeError("Duplicate task ids or cross-split leakage")
    splits = {split: [row for i, task in enumerate(tasks) for row in replay(task, i)]
              for split, tasks in (("train", TRAIN), ("val", VALIDATION))}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in splits.items():
        (args.out_dir / f"{split}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        print(f"{split}: {len(rows)} turns from {len(rows) // 6} replayed fixtures")


if __name__ == "__main__":
    main()
