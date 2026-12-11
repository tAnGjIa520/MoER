"""Build the pinned v1 benchmark and its core-only probe. Run on the Mac with --verify-self."""
import argparse
import ast
from collections import Counter, defaultdict
from itertools import combinations, permutations
import json
import math
from pathlib import Path
import random
import time

import httpx
import pyarrow.parquet as pq

from artifacts import atomic_file, json_bytes, read_jsonl
from verifiers import math_expr, validate_spec, verify

ROOT = Path(__file__).resolve().parents[1]
REVISIONS = {
    "cais/mmlu": "c30699e8356da336a370243923dbaf21066bb9fe",
    "allenai/ai2_arc": "210d026faf9955653af8916fad021475a3f00453",
    "openai/gsm8k": "740312add88f781978c0658806c59bc2815b9866",
    "HuggingFaceH4/MATH-500": "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
    "google-research-datasets/mbpp": "4bb6404fdc6cacfda99d4ac4205087b89d32030c",
    "openai/openai_humaneval": "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
    "ceval/ceval-exam": "617524a00b307ff6f9933702f724131fe12ca7ce",
}
DOMAINS = ("math", "code", "logic", "cn_nuance", "constraint")
DIFF = ("easy", "hard")


def dataset(repo, file):
    rev = REVISIONS[repo]
    path = ROOT / "data/raw_cache" / repo / rev / file
    if not path.exists():
        url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{file}"
        for attempt in range(3):
            try:
                response = httpx.get(url, follow_redirects=True, timeout=45)
                response.raise_for_status()
                with atomic_file(path) as out:
                    out.write(response.content)
                break
            except httpx.HTTPError:
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
    records = pq.read_table(path).to_pylist() if file.endswith(".parquet") else read_jsonl(path)
    return [(record, f"{repo}@{rev}/{file}#{i}") for i, record in enumerate(records)]


def item(domain, difficulty, prompt, spec, source, *, pair=None, topic=None):
    return dict(domain=domain, difficulty=difficulty, split_group="topic_pair" if pair else "core",
                pair_id=pair, topic=topic, prompt=prompt, verifier_type=domain, verifier_spec=spec, source=source)


def math_core(rng):
    gsm = dataset("openai/gsm8k", "main/test-00000-of-00001.parquet")
    rows = []
    for r, src in rng.sample(gsm, 30):
        answer = r["answer"].split("#### ")[-1].replace(",", "").strip()
        rows.append(item("math", "easy", r["question"] + "\nGive the final numeric answer.", {"answer": answer}, src))
    pool = []
    for r, src in dataset("HuggingFaceH4/MATH-500", "test.jsonl"):
        if str(r["level"])[-1] not in "45":
            continue
        try:
            value = math_expr(r["answer"])
        except (TypeError, ValueError, SyntaxError, ZeroDivisionError):
            continue
        if value.is_real and value.is_number:
            pool.append(item("math", "hard", r["problem"] + "\nGive your final answer in a box.", {"answer": r["answer"]}, src))
    return rows + rng.sample(pool, 30)


def code_core(rng):
    pool = []
    for r, src in dataset("google-research-datasets/mbpp", "sanitized/test-00000-of-00001.parquet"):
        if r.get("test_imports") or r.get("test_setup_code"):
            continue
        funcs = [f for f in ast.parse(r["code"]).body if isinstance(f, ast.FunctionDef)]
        if len(funcs) != 1:
            continue
        signature = f"{funcs[0].name}({ast.unparse(funcs[0].args)})"
        prompt = f"{r['prompt']}\nImplement {signature} in Python. Return the function definition."
        spec = {"tests": "\n".join(r["test_list"]), "reference": r["code"]}
        pool.append(item("code", "easy", prompt, spec, src))
    rows = rng.sample(pool, 30)
    # Multi-step HumanEval problems: graph/sequence reasoning, parsing, counting,
    # numerical algorithms and boundary conditions. IDs refer to the release above.
    ids = {3, 5, 6, 11, 12, 17, 19, 20, 30, 31, 32, 39, 46, 49, 53, 54, 55,
           57, 58, 63, 67, 70, 75, 79, 83, 86, 90, 116, 125, 129, 134, 139, 147, 151, 158, 160}
    candidates = []
    for r, src in dataset("openai/openai_humaneval", "openai_humaneval/test-00000-of-00001.parquet"):
        if int(r["task_id"].split("/")[-1]) in ids:
            spec = {"tests": r["test"] + f"\ncheck({r['entry_point']})", "reference": r["prompt"] + r["canonical_solution"]}
            candidates.append(item("code", "hard", "Complete this Python function. Return its full definition.\n" + r["prompt"], spec, src))
    return rows + rng.sample(candidates, 30)


def chinese_core(rng):
    groups = (("middle_school_history", "middle_school_politics", "middle_school_geography"),
              ("chinese_language_and_literature", "law", "art_studies"))
    rows = []
    for difficulty, subjects in zip(DIFF, groups):
        for subject in subjects:
            pool = dataset("ceval/ceval-exam", f"{subject}/val-00000-of-00001.parquet")
            for r, src in rng.sample(pool, 10):
                options = "\n".join(f"{c}. {r[c]}" for c in "ABCD")
                rows.append(item("cn_nuance", difficulty, f"{r['question']}\n{options}\n仅回答一个选项字母。",
                                 {"mode": "choice", "answer": r["answer"]}, src, topic=subject))
    return rows


def logic_question(i, hard, rng):
    # Ground truth is exhaustive over all possible worlds, independent of the clues' prose.
    names = rng.sample("A B C D E F G H I J K L".split(), 6)
    order = tuple(rng.sample(names, len(names)))
    precedes = [(a, b) for a, b in combinations(order, 2)]
    clues = rng.sample(precedes, 5 if hard else 1)
    index = rng.randrange(6)
    if hard:
        valid = [p for p in permutations(names) if all(p.index(a) < p.index(b) for a, b in clues)]
        answer = sum(p[index] == order[index] for p in valid)
        ask = f"How many complete orders satisfy the clues and have {order[index]} in position {index + 1}?"
    else:
        answer = 1
        # Ask about a specific order, sometimes reversing the witness.
        trial = order if i % 2 else tuple(reversed(order))
        answer = int(all(trial.index(a) < trial.index(b) for a, b in clues))
        ask = f"Does the order {' '.join(trial)} satisfy the clue? Give 1 for yes or 0 for no."
    facts = " ".join(f"{a} precedes {b}." for a, b in clues)
    prompt = f"Schedule {', '.join(names)} once each. {facts} {ask} Give one integer."
    return prompt, {"answer": str(answer), "mode": "integer"}


WORDS = "amber birch cedar dune elm fern glade haze iris jade kelp lime maple nest opal pine quartz reed spruce tide umber vale willow yew zinc".split()


def constraint_question(i, hard, word, other):
    fmt = i % 3
    if fmt == 0:
        schema = {"type": "object", "required": ["label"], "properties": {"label": {"const": word}}, "additionalProperties": False}
        payload = {"label": word}
        prompt = f'Return only a JSON object with "label" equal to "{word}"'
        if hard:
            schema["required"].append("steps")
            schema["properties"]["steps"] = {"type": "array", "prefixItems": [{"const": i}, {"const": i + 1}], "items": False, "minItems": 2}
            payload["steps"] = [i, i + 1]
            prompt += f' and "steps" equal to the two consecutive integers starting at {i}, in ascending order'
        prompt += ". No other keys."
        spec = {"schema": schema, "witness": json.dumps(payload, separators=(",", ":"))}
        if hard:
            prompt += " Use one line, no spaces, and no markdown."
            spec.update(lines=[1, 1], forbidden=[" ", "\x60"])
    elif fmt == 1:
        count = 5 + i % 7
        prompt = f"Write exactly {count} whitespace-separated words including the literal keyword {word}."
        words = [word] + ["sky"] * (count - 1)
        spec = {"words": [count, count], "required": [word]}
        if hard:
            prompt += f" Use exactly two lines, end with {other}, and avoid the substring 'red' (case-insensitive)."
            spec.update(lines=[2, 2], regex=rf"(?s).*{other}", forbidden=["red"])
            words[-1] = other
        spec["witness"] = " ".join(words)
        if hard:
            spec["witness"] = spec["witness"].replace(" ", "\n", 1)
    else:
        n = 2 + i % 6
        prompt = f"Return {word} followed immediately by {n} ASCII digits."
        pattern = rf"{word}[0-9]{{{n}}}"
        witness = word + "0" * n
        if hard:
            prompt += f" Append a second line consisting of {other}, a hyphen, then the same digits in reverse. All digits must equal {i % 10}."
            pattern = rf"{word}{i % 10}{{{n}}}\n{other}-{i % 10}{{{n}}}"
            witness = word + str(i % 10) * n + "\n" + other + "-" + str(i % 10) * n
        prompt += " Include no extra characters."
        spec = {"regex": pattern, "chars": [len(witness), len(witness)], "witness": witness}
    return prompt, spec


def generated_core(rng):
    rows = []
    for hard, difficulty in enumerate(DIFF):
        for i in range(30):
            prompt, spec = logic_question(i, hard, rng)
            rows.append(item("logic", difficulty, prompt, spec, f"generated:order-v1/{difficulty}/{i}"))
            word, other = rng.sample(WORDS, 2)
            prompt, spec = constraint_question(i, hard, word, other)
            rows.append(item("constraint", difficulty, prompt, spec, f"generated:format-v1/{difficulty}/{i}"))
    return rows



# Public-domain classical passages. Distractors and annotations are authored here.
CLASSICS = [
    ("温故而知新", "故", "旧有的知识", "故意", "缘故"),
    ("走送之，不敢稍逾约", "走", "跑", "步行", "离开"),
    ("率妻子邑人来此绝境", "妻子", "妻子和儿女", "妻子一人", "成年男子"),
    ("先帝不以臣卑鄙", "卑鄙", "身份低微、见识浅陋", "品行恶劣", "居处偏僻"),
    ("牺牲玉帛，弗敢加也", "牺牲", "祭祀用的牲畜", "献出生命", "损失财物"),
    ("阡陌交通，鸡犬相闻", "交通", "交错相通", "往来运输", "暗中勾结"),
    ("可怜九月初三夜", "可怜", "可爱", "值得怜悯", "可惜"),
    ("烈士暮年，壮心不已", "烈士", "有远大志向的人", "为国捐躯者", "武艺高强者"),
]

# Related operations on identical objects with different computational demands.
CODE_PAIRS = [
    ("brackets", "count opening parentheses", "return the maximum nesting depth of a balanced parenthesis string",
     "s.count('(')", "max([0]+[s[:i].count('(')-s[:i].count(')') for i in range(1,len(s)+1)])", ["", "()()", "((()))", "(()(()))"]),
    ("runs", "return the length of the string", "return the longest run of identical consecutive characters (zero for empty)",
     "len(s)", "max([0]+[len(list(g)) for _,g in __import__('itertools').groupby(s)])", ["", "ab", "aaabb", "bbaaaaaa"]),
    ("palindromes", "test whether the whole string is a palindrome", "count palindromic nonempty substrings by occurrence",
     "s==s[::-1]", "sum(s[i:j]==s[i:j][::-1] for i in range(len(s)) for j in range(i+1,len(s)+1))", ["", "ab", "aaa", "abba"]),
    ("inversions", "count the elements", "count all index pairs i<j whose values satisfy s[i]>s[j]",
     "len(s)", "sum(a>b for i,a in enumerate(s) for b in s[i+1:])", [[], [1], [4,3,2,1], [3,2,3,1]]),
    ("terrain", "return the highest height (zero for empty)", "return total trapped rainwater for unit-width bars of the given heights",
     "max(s,default=0)", "sum(min(max(s[:i+1]),max(s[i:]))-x for i,x in enumerate(s))", [[], [1], [4,0,2,0,4], [3,2,1,2]]),
    ("intervals", "count the integer intervals", "count distinct integers covered by at least one inclusive interval",
     "len(s)", "len({k for a,b in s for k in range(a,b+1)})", [[], [(1,1)], [(1,4),(3,6)], [(-2,0),(3,3),(0,1)]]),
    ("subsequences", "sum all the numbers", "return the maximum sum of a contiguous slice, allowing an empty slice",
     "sum(s)", "max([0]+[sum(s[i:j]) for i in range(len(s)) for j in range(i+1,len(s)+1)])", [[], [-3], [4,-1,5,-8,3], [1,2,3]]),
    ("binary words", "count ones in the binary string", "count nonempty substrings with the same number of zeros and ones",
     "s.count('1')", "sum(t.count('0')==t.count('1') for i in range(len(s)) for j in range(i+1,len(s)+1) for t in [s[i:j]])", ["", "01", "0011", "101010"]),
]


def topic_pairs(rng):
    rows = []
    for i in range(8):
        for domain in DOMAINS:
            pair = f"pair-{domain}-{i:02}"
            if domain == "math":
                prime = [7, 11, 13, 17, 19, 23, 29, 31][i]
                base = [3, 2, 2, 3, 2, 5, 2, 3][i]
                topic = f"powers of {base} modulo {prime}"
                stem = f"Consider the powers of {base} modulo {prime}. "
                easy = (stem + "What is the residue of the square?", {"answer": str(base**2 % prime)})
                order = next(n for n in range(1, prime) if pow(base, n, prime) == 1)
                hard = (stem + f"How many positive exponents at most {1001 + i * 37} give residue 1?",
                        {"answer": str((1001 + i * 37) // order)})
            elif domain == "code":
                topic, op1, op2, expr1, expr2, samples = CODE_PAIRS[i]
                variants = []
                for op, expr in [(op1, expr1), (op2, expr2)]:
                    # Compute gold for fixed curated pure expressions; the grader runs
                    # both implementations and tests in its sandbox. No model text here.
                    ref = "def solve(s):\n    return " + expr
                    # Separate the oracle name so an incorrect solve cannot pass by aliasing.
                    tests = ref.replace("def solve(", "def expected(") + f"\nfor x in {samples!r}:\n    assert solve(x) == expected(x)"
                    variants.append((f"For the {topic} task, implement solve(s) in Python to {op}. Return the function.",
                                     {"reference": ref, "tests": tests}))
                easy, hard = variants
            elif domain == "logic":
                names = rng.sample(list("ABCDEFGHIJKLMN"), 6)
                a, b, c, d, e, f = names
                topic = f"queue of {''.join(names)}"
                stem = f"Six people ({', '.join(sorted(names))}) form one queue. {a} precedes {b}; {c} precedes {d}; {e} precedes {f}. "
                order = list(names)
                if i % 2:
                    order.reverse()
                easy = (stem + f"Can {''.join(order)} be their order? Give 1 for yes or 0 for no.",
                        {"answer": str(int(i % 2 == 0)), "mode": "integer"})
                valid = sum(p.index(a) < p.index(b) and p.index(c) < p.index(d) and p.index(e) < p.index(f)
                            and abs(p.index(b) - p.index(c)) == 1 and p.index(f) == i % 6 for p in permutations(names))
                hard = (stem + f"How many orders put {b} next to {c} and {f} in position {i % 6 + 1}? Give an integer.",
                        {"answer": str(valid), "mode": "integer"})
            elif domain == "cn_nuance":
                verse, target, meaning, wrong1, wrong2 = CLASSICS[i]
                topic = verse
                choices = [target, wrong1, wrong2]
                variants = []
                for question, correct, options in [(f"以下哪个词出现在原句中", target, choices),
                                                    (f"句中“{target}”的含义是什么", meaning, [meaning, wrong1, wrong2])]:
                    rng.shuffle(options)
                    opts = " ".join(f"{c}. {s}" for c, s in zip("ABC", options))
                    variants.append((f"阅读原句「{verse}」。{question}？{opts}。仅回答选项字母。",
                                     {"answer": "ABC"[options.index(correct)], "mode": "choice"}))
                easy, hard = variants
            else:
                word, other = WORDS[i], WORDS[-i - 1]
                topic = f"{word} label"
                easy = constraint_question(i + 50, False, word, other)
                hard = constraint_question(i + 50, True, word, other)
            for difficulty, (prompt, spec) in zip(DIFF, (easy, hard)):
                rows.append(item(domain, difficulty, prompt, spec, f"curated:topic-pairs-v1/{domain}/{i}",
                                 pair=pair, topic=topic))
    return rows


def self_check(rows, probe):
    expected = {(domain, diff, group): n for domain in DOMAINS for diff in DIFF
                for group, n in [("core", 30), ("topic_pair", 8)]}
    if Counter((r["domain"], r["difficulty"], r["split_group"]) for r in rows) != expected:
        raise ValueError("benchmark strata differ from v1")
    if Counter((r["domain"], r["difficulty"]) for r in probe) != {(d, k): 3 for d in DOMAINS for k in DIFF}:
        raise ValueError("probe strata differ from v1")
    by_id = {r["id"]: r for r in rows}
    if len(by_id) != 380 or len({r["prompt"] for r in rows}) != 380 or len({r["id"] for r in probe}) != 30:
        raise ValueError("duplicate query")
    if any(r != by_id.get(r["id"]) or r["split_group"] != "core" for r in probe):
        raise ValueError("probe is not a core subset")
    pairs = defaultdict(list)
    for r in rows:
        if not r["prompt"].strip() or not r["source"] or r["domain"] != r["verifier_type"]:
            raise ValueError(r["id"])
        if r["split_group"] == "topic_pair":
            pairs[r["pair_id"]].append(r)
        elif r["pair_id"] is not None:
            raise ValueError(r["id"])
        spec = r["verifier_spec"]
        validate_spec(r["verifier_type"], spec)
        gold = spec.get("reference", spec.get("witness", spec.get("answer")))
        passed, reason = verify(r["verifier_type"], gold, spec)
        if not passed:
            raise ValueError(f"{r['id']} {r['source']}: reference failed: {reason}")
    if len(pairs) != 40 or any(not group[0]["topic"] or {r["difficulty"] for r in group} != set(DIFF)
                                or len(set(r["topic"] for r in group)) != 1 or len(group) != 2 for group in pairs.values()):
        raise ValueError("invalid diagnostic pairs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--verify-self", action="store_true")
    args = parser.parse_args()
    rng = random.Random(args.seed)
    rows = math_core(rng) + code_core(rng) + chinese_core(rng) + generated_core(rng) + topic_pairs(rng)
    for index, r in enumerate(rows):
        r["id"] = f"v1-{args.seed}-{index:03}"
    probe = []
    for domain in DOMAINS:
        for diff in DIFF:
            pool = [r for r in rows if (r["domain"], r["difficulty"], r["split_group"]) == (domain, diff, "core")]
            probe.extend(rng.sample(pool, 3))
    if args.verify_self:
        self_check(rows, probe)
    for name, records in [("benchmark_v1", rows), ("probe_30", probe)]:
        file = args.output_dir / (name + ".jsonl")
        with atomic_file(file) as out:
            for r in records:
                out.write(json_bytes(r))
        if read_jsonl(file) != records:
            raise IOError(file)
        print(file, len(records))
    if args.verify_self:
        print("Verified 380 specs, including 76 sandboxed code references; probe membership and strata verified.")


if __name__ == "__main__":
    main()
