"""Build verified short-answer and greeting turns with brief thinking, as the thinking shard for data/mix_v5.py.

Each target thinks in one or two sentences, closes </think> within a per-row token budget
(enforced by encode_turn), and answers in exactly the format the prompt asks for.
Answers are recomputed independently (Python operators, or running print() in a subprocess).
Prompts from evals/basic_diagnostic.py and the UI tests are rejected, and so are near-copies of their
templates (accents, case and numbers ignored), so those diagnostics still measure transfer.
"""
import argparse
import difflib
import json
import random
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from evals.basic_diagnostic import TASKS as HELD_OUT_TASKS  # noqa: E402

HELD_OUT_PROMPTS = {t[1] for t in HELD_OUT_TASKS} | {
    "Chỉ trả về số: 36 + 58 bằng bao nhiêu?", "Tính tổng của 58 và 36. Chỉ xuất số kết quả.",
    'print("window"[1:4])', "print(sum(range(2, 6)))", "Sắp xếp 12, 4, 9, 1 tăng dần. Chỉ trả về mảng JSON.",
}
HELD_OUT_PAIRS = {frozenset(p) for p in [(17, 26), (7, 8), (100, 37), (36, 58)]}
HELD_OUT_SNIPPETS = ['"planet"[1:4]', "len([3, 3, 8])", "bool([])", "[9, 2, 5]", "Mai owns", "Nam nuôi", "READY", "DONE"]
SIMPLE_BUDGET, GREETING_BUDGET = 40, 30
MAX_TEMPLATE_SIMILARITY = 0.7  # a held-out prompt with new numbers is still the held-out item


def norm(text):
    return re.sub(r"\s+", "", text).casefold()


def shape(text):
    """Accents, case and numbers removed, so "Chi tra loi bang so: 100 tru 37" matches its accented variants."""
    text = unicodedata.normalize("NFKD", text.replace("đ", "d").replace("Đ", "D"))
    return re.sub(r"\d+", "#", "".join(c for c in text if not unicodedata.combining(c)).casefold())


HELD_OUT_SHAPES = [shape(p) for p in HELD_OUT_PROMPTS]


def too_close_to_held_out(prompt):
    probe = shape(prompt)
    return any(difflib.SequenceMatcher(None, probe, h).ratio() >= MAX_TEMPLATE_SIMILARITY for h in HELD_OUT_SHAPES)


def run_print(expr):
    out = subprocess.run([sys.executable, "-I", "-c", f"print({expr})"], capture_output=True, text=True, timeout=10)
    if out.returncode:
        raise RuntimeError(f"{expr}: {out.stderr}")
    return out.stdout.rstrip("\n")


def operands(rng):
    while True:
        a, b = rng.randint(11, 99), rng.randint(2, 60)
        if frozenset((a, b)) not in HELD_OUT_PAIRS:
            return a, b


def arithmetic_en(rng):
    a, b = operands(rng)
    op, sym, value = rng.choice([("plus", "+", a + b), ("minus", "-", a - b), ("times", "*", a * b)])
    prompt = rng.choice([f"Answer with just the number: {a} {sym} {b}?", f"What is {a} {op} {b}? Number only.",
                         f"Compute {a} {sym} {b}. Reply with only the result."])
    think = rng.choice([f"{a} {sym} {b} = {value}. Only the number is wanted.",
                        f"Simple arithmetic: {value}. Output the bare number.", f"{a} {op} {b} is {value}."])
    return prompt, think, str(value)


def arithmetic_vi(rng):
    a, b = operands(rng)
    op, value = rng.choice([("cộng", a + b), ("trừ", a - b), ("nhân", a * b)])
    prompt = rng.choice([f"{a} {op} {b} bằng mấy? Chỉ ghi số.", f"Tính {a} {op} {b}, chỉ trả về con số.",
                         f"Cho mình kết quả của {a} {op} {b}, không cần giải thích."])
    think = rng.choice([f"{a} {op} {b} = {value}. Người dùng chỉ cần con số.",
                        f"Kết quả là {value}; trả lời đúng một số, không viết thành câu."])
    return prompt, think, str(value)


def sort_json(rng):
    items = rng.sample(range(1, 60), rng.randint(3, 5))
    order, key = rng.choice([("ascending", False), ("descending", True)])
    answer = json.dumps(sorted(items, reverse=key), separators=(",", ":"))
    prompt = f"Put these numbers in {order} order and answer with a JSON list, nothing else: {', '.join(map(str, items))}"
    return prompt, f"Sorted {order}: {answer}. Output just the array.", answer


def extract_field(rng):
    name = rng.choice(["Minh", "Hoa", "Tuan", "Linh", "Quang", "Thu"])
    record = {"name": name, "city": rng.choice(["Hue", "Da Nang", "Can Tho"]), "score": rng.randint(10, 99)}
    field = rng.choice(["city", "score"])
    answer = str(json.loads(json.dumps(record))[field])
    prompt = f"Given {json.dumps(record)}, reply with only the {field}."
    return prompt, f"The {field} field is {answer}. Return just that value.", answer


def echo_word(rng):
    word = rng.choice(["OK", "STARTED", "ACK", "PASS", "FINISHED", "SYNCED"])
    prompt = rng.choice([f"Output the single word {word} and nothing more.", f"Say only the word {word}.",
                         f"Trả lời đúng từ {word}, không thêm gì."])
    return prompt, f"Repeat {word} exactly, nothing else.", word


def unknown_fact(rng):
    person = rng.choice(["Binh", "Lan", "Khoa", "Vy", "Duc", "Ngoc"])
    pet = rng.choice(["dog", "parrot", "rabbit", "goldfish", "turtle"])
    attr = rng.choice(["name", "age", "color"])
    prompt = f"Only fact: {person} has a {pet}. What is the {pet}'s {attr}? Reply UNKNOWN if the fact is not given."
    return prompt, f"The {attr} is never stated, so the answer is UNKNOWN.", "UNKNOWN"


def yes_no(rng):
    thing = rng.choice(["glorps", "brindles", "vemmos", "tazzes", "quorbs", "lumens"])
    prop = rng.choice(["green", "fast", "round", "loud", "heavy"])
    member = rng.choice(["Tav", "Oki", "Pel", "Rin", "Zed"])
    if rng.random() < 0.5:
        prompt = f"All {thing} are {prop}. {member} is one of the {thing}. Is {member} {prop}? Answer yes or no only."
        return prompt, f"Every {thing[:-1]} is {prop} and {member} is one, so yes.", "yes"
    prompt = f"Some {thing} are {prop}. {member} is one of the {thing}. Must {member} be {prop}? Answer yes or no only."
    return prompt, f"Only some {thing} are {prop}, so it does not follow: no.", "no"


def python_print(rng):
    expr = rng.choice(['len("banana")', '"keyboard"[2:5]', "sum([4, 9, 2])", "max([7, 3, 11])", '"Ab".upper()',
                       "bool(0)", "bool([0])", "3 // 2", "10 % 4", '"a,b,c".split(",")', "list(range(3))",
                       "2 ** 5", '"hello"[-1]', 'len("")', "abs(-7)", "round(2.5)", '"x" * 3', "min(4, 1, 9)",
                       'sorted("cab")', "7 / 2", "int('12') + 1"])
    answer = run_print(expr)
    prompt = f"In Python, print({expr}) shows what? Give just the printed text."
    return prompt, f"print({expr}) outputs {answer}. Give only that output.", answer


GREETINGS = [("hi", "Hi! How can I help you today?"), ("hello", "Hello! What can I do for you?"),
             ("hey", "Hey! What do you need help with?"), ("good morning", "Good morning! How can I help?"),
             ("xin chào", "Xin chào! Mình có thể giúp gì cho bạn?"), ("chào bạn", "Chào bạn! Bạn cần mình giúp gì?"),
             ("thanks!", "You're welcome!"), ("cảm ơn nhé", "Không có gì, cần gì cứ hỏi mình nhé!")]


def greeting(rng):
    prompt, answer = rng.choice(GREETINGS)
    think = rng.choice(["A greeting. Reply briefly and offer help.", "Just a short greeting; answer warmly in one line.",
                        "Small talk only, no task yet. Keep the reply short."])
    return prompt, think, answer


# Families belong to one split, so validation loss measures transfer to unseen formats.
def max_min(rng):
    items = rng.sample(range(1, 90), 4)
    which, fn = rng.choice([("largest", max), ("smallest", min)])
    return f"Which is the {which} of {items}? Number only.", f"The {which} is {fn(items)}.", str(fn(items))


def count_words(rng):
    words = rng.sample(["red", "lamp", "river", "stone", "cloud", "paper", "seven"], rng.randint(2, 6))
    text = " ".join(words)
    return f'How many words are in "{text}"? Number only.', f"Counting gives {len(words)} words.", str(len(words))


def upper_text(rng):
    word = rng.choice(["delta", "tram", "nova", "pixel", "orbit", "maple", "cedar", "lunar", "quartz", "ember"])
    return f"Write {word} in uppercase. Output only the word.", f"Uppercase of {word} is {word.upper()}.", word.upper()


TRAIN = [arithmetic_en, arithmetic_vi, sort_json, extract_field, echo_word, unknown_fact, yes_no, python_print, greeting]
VALIDATION = [max_min, count_words, upper_text]


def build(families, per_family, rng, split):
    rows, seen = [], set()
    for family in families:
        made = 0
        for _ in range(per_family * 20):
            if made == per_family:
                break
            prompt, think, answer = family(rng)
            if norm(prompt) in seen:
                continue
            if too_close_to_held_out(prompt) or any(s in prompt for s in HELD_OUT_SNIPPETS):
                continue
            if family is not greeting and len(answer.split()) > 3:
                raise RuntimeError(f"{family.__name__}: answer is not short: {answer!r}")
            seen.add(norm(prompt))
            made += 1
            rows.append({"task_id": f"short_{split}_{family.__name__}_{made}", "family": f"short_{family.__name__}",
                         "source": {"kind": "short_answer"}, "mode": "dropped", "tools": [],
                         "max_reasoning_tokens": GREETING_BUDGET if family is greeting else SIMPLE_BUDGET,
                         "history": [{"role": "user", "content": prompt}],
                         "target": {"role": "assistant", "reasoning_content": think, "content": answer}})
        if made < per_family and family is not greeting:
            raise RuntimeError(f"{family.__name__}: only {made} distinct prompts")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed_v5_thinking"))
    parser.add_argument("--train-per-family", type=int, default=15)
    parser.add_argument("--val-per-family", type=int, default=8)
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split, families, count in [("train", TRAIN, args.train_per_family), ("val", VALIDATION, args.val_per_family)]:
        rows = build(families, count, rng, split)
        (args.out_dir / f"{split}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(f"{split}: {len(rows)} short-answer turns")


if __name__ == "__main__":
    main()
