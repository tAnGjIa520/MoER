"""Build OpenSpec from immutable dataset revisions. Emit gold locally and prompts separately."""

import argparse
import ast
from collections import Counter
import random
import re

from common import LOCAL, fingerprint, prompts_only, save_json, write_rows
from itertools import combinations, product

from build_benchmark import dataset, logic_question, math_expr, constraint_question, WORDS, REVISIONS
from verifiers import validate_spec
from grade_openspec import verify_openspec


def reference(task):
    s = task["verifier_spec"]
    return next(s[k] for k in ("reference", "witness", "answer") if k in s)


def logic_puzzle(i, hard, rng):
    if i % 3 == 0:
        return logic_question(i, hard, rng)
    names = rng.sample(list("ABCDEFGHIJKL"), 6)
    if i % 3 == 1:
        edges = [(a, b) for a, b in combinations(range(6), 2) if rng.random() < 0.45]
        paths = [1, 0, 0, 0, 0, 0]
        for a, b in edges:
            paths[b] += paths[a]
        arcs = ", ".join(f"{names[a]}->{names[b]}" for a, b in edges) or "none"
        if hard:
            question = f"How many distinct directed paths lead from {names[0]} to {names[-1]}?"
            answer = paths[-1]
        else:
            question = f"How many outgoing edges start at {names[0]}?"
            answer = sum(a == 0 for a, b in edges)
        prompt = f"Directed graph on {', '.join(names)}. Its complete edge list is {arcs}. {question} Answer with one integer."
    else:
        values = [rng.randrange(2) for _ in names]
        pairs = rng.sample(list(combinations(range(6), 2)), 5 if hard else 2)
        clues = [
            f"{names[a]} and {names[b]} have "
            + ("equal" if values[a] == values[b] else "different")
            + " values"
            for a, b in pairs
        ]
        fixed = [0] if hard else [0, 2, 4]
        clues += [f"{names[j]} equals {values[j]}" for j in fixed]
        answer = sum(
            all(v[j] == values[j] for j in fixed)
            and all((v[a] == v[b]) == (values[a] == values[b]) for a, b in pairs)
            for v in product(range(2), repeat=6)
        )
        prompt = (
            f"Each of {', '.join(names)} is either zero or one. "
            + ". ".join(clues)
            + ". How many assignments satisfy every clue? Answer with one integer."
        )
    return prompt, {"answer": str(answer), "mode": "integer"}

DOMAINS = ("math", "code", "chinese", "science", "logic_constraint")
DIFF = ("easy", "hard")
MMLU = (
    "clinical_knowledge",
    "college_medicine",
    "professional_medicine",
    "anatomy",
    "medical_genetics",
    "college_biology",
    "virology",
    "formal_logic",
    "college_physics",
    "jurisprudence",
)
# Clinical presentation, public health and population statistics.
VIROLOGY_IDS = {7, 14, 62, 103, 117, 144, 154, 161}
CN = {
    "humanities": (
        ("middle_school_history", "high_school_chinese", "modern_chinese_history"),
        ("chinese_language_and_literature", "law", "legal_professional"),
    ),
    "stem": (
        ("middle_school_mathematics", "high_school_mathematics", "high_school_physics"),
        (
            "discrete_mathematics",
            "college_physics",
            "college_programming",
            "computer_architecture",
            "advanced_mathematics",
        ),
    ),
}


def task(domain, diff, subject, prompt, verifier, spec, source):
    return dict(
        id="os-" + fingerprint([source, prompt])[:20],
        domain=domain,
        difficulty=diff,
        subject=subject,
        prompt=prompt,
        verifier_type=verifier,
        verifier_spec=spec,
        source=source,
    )


def multiple_choice(domain, diff, subject, question, options, answer, src):
    if (
        len(options) != 4
        or answer not in "ABCD"
        or any(not str(v).strip() for v in options)
    ):
        raise ValueError(src)
    lines = [
        question.strip(),
        *[f"{k}. {v}" for k, v in zip("ABCD", options)],
        "仅回答一个选项字母。"
        if domain == "chinese"
        else "Answer with one option letter.",
    ]
    return task(
        domain,
        diff,
        subject,
        "\n".join(lines),
        "logic",
        dict(mode="choice", answer=answer),
        src,
    )


def math_code(rng):
    out = []
    for r, src in rng.sample(
        dataset("openai/gsm8k", "main/test-00000-of-00001.parquet"), 100
    ):
        gold = r["answer"].split("#### ")[-1].replace(",", "").strip()
        out.append(
            task(
                "math",
                "easy",
                "GSM8K",
                r["question"] + "\nGive the final numeric answer.",
                "math",
                dict(answer=gold),
                src,
            )
        )
    pool = []
    for r, src in dataset("HuggingFaceH4/MATH-500", "test.jsonl"):
        if str(r["level"])[-1] not in "345" or "[asy]" in r["problem"]:
            continue
        try:
            value = math_expr(r["answer"])
        except (ValueError, TypeError, SyntaxError, ZeroDivisionError):
            continue
        if value.is_number and value.is_real and value.is_finite:
            pool.append(
                task(
                    "math",
                    "hard",
                    f"MATH L{r['level']}",
                    r["problem"] + "\nBox the final answer.",
                    "math",
                    dict(answer=r["answer"]),
                    src,
                )
            )
    out.extend(rng.sample(pool, 100))
    for diff, repo, file in [
        (
            "easy",
            "google-research-datasets/mbpp",
            "sanitized/test-00000-of-00001.parquet",
        ),
        (
            "hard",
            "openai/openai_humaneval",
            "openai_humaneval/test-00000-of-00001.parquet",
        ),
    ]:
        pool = []
        for r, src in dataset(repo, file):
            if diff == "easy":
                funcs = [
                    n
                    for n in ast.parse(r["code"]).body
                    if isinstance(n, ast.FunctionDef)
                ]
                if len(funcs) != 1 or r.get("test_imports") or r.get("test_setup_code"):
                    continue
                fn = funcs[0]
                entry = fn.name
                prompt = f"{r['prompt']}\nImplement {entry}({ast.unparse(fn.args)}) in Python. Return its full definition."
                ref = r["code"]
                tests = "\n".join(r["test_list"])
            else:
                entry = r["entry_point"]
                ref = r["prompt"] + r["canonical_solution"]
                prompt = (
                    "Complete this Python function. Return its full definition.\n"
                    + r["prompt"]
                )
                tests = r["test"] + f"\ncheck({entry})"
            if any(x in ref + tests for x in ("numpy", "scipy", "matplotlib", "sympy")):
                continue
            spec = dict(
                reference=ref,
                tests="import random as _rng\n_rng.seed(42)\n" + tests,
                entry=entry,
            )
            pool.append(
                task("code", diff, repo.split("/")[-1], prompt, "code", spec, src)
            )
        out.extend(rng.sample(pool, 100))
    return out


def usable(q):
    return not re.search(
        r"如图|下图|见图|图中|如下图|如表|下表|所示|\[asy\]|diagram (below|above)|figure (below|above)|<image>|\[image\]",
        q,
        re.I,
    )


def cn_rows(subject):
    pairs = dataset("ceval/ceval-exam", f"{subject}/val-00000-of-00001.parquet")
    return [
        (r, src)
        for r, src in pairs
        if usable(r["question"]) and r["answer"] in list("ABCD")
    ]


def exam_items(rng):
    out = []

    def add_cn(diff, subject, pair):
        r, src = pair
        out.append(
            multiple_choice(
                "chinese",
                diff,
                subject,
                r["question"],
                [r[c] for c in "ABCD"],
                r["answer"],
                src,
            )
        )

    for subjects in CN.values():
        for diff, group in zip(DIFF, subjects):
            banks = [rng.sample(bank, len(bank)) for bank in map(cn_rows, group)]
            # Subject-balanced with deterministic redistribution if a bank is exhausted.
            for i in range(35):
                j = i % len(group)
                while not banks[j]:
                    j = (j + 1) % len(group)
                add_cn(diff, group[j], banks[j].pop())
    for sub in ("basic_medicine", "physician", "clinical_medicine"):
        bank = sorted(cn_rows(sub), key=lambda v: (len(v[0]["question"]), v[1]))
        # Allocate 14 basic, 26 physician and 20 clinical questions.
        count = {"basic_medicine": 7, "physician": 13, "clinical_medicine": 10}[sub]
        half = len(bank) // 2
        for diff, data in zip(DIFF, (bank[:half], bank[half:])):
            for pair in rng.sample(data, count):
                add_cn(diff, sub, pair)
    for subject in MMLU:
        pairs = dataset("cais/mmlu", f"{subject}/test-00000-of-00001.parquet")
        bank = [
            (r, src)
            for i, (r, src) in enumerate(pairs)
            if usable(r["question"]) and (subject != "virology" or i in VIROLOGY_IDS)
        ]
        bank.sort(key=lambda v: (len(v[0]["question"].split()), v[1]))
        n = 4 if subject == "virology" else 8
        for diff, half in zip(DIFF, (bank[: len(bank) // 2], bank[len(bank) // 2 :])):
            for r, src in rng.sample(half, n):
                out.append(
                    multiple_choice(
                        "science",
                        diff,
                        subject,
                        r["question"],
                        r["choices"],
                        "ABCD"[r["answer"]],
                        src,
                    )
                )
    bank = []
    for r, src in dataset(
        "allenai/ai2_arc", "ARC-Challenge/test-00000-of-00001.parquet"
    ):
        labels = r["choices"]["label"]
        if len(labels) == 4 and r["answerKey"] in labels and usable(r["question"]):
            bank.append((r, src))
    bank.sort(key=lambda v: (len(v[0]["question"].split()), v[1]))
    for diff, half in zip(DIFF, (bank[: len(bank) // 2], bank[len(bank) // 2 :])):
        for r, src in rng.sample(half, 24):
            gold = "ABCD"[r["choices"]["label"].index(r["answerKey"])]
            out.append(
                multiple_choice(
                    "science",
                    diff,
                    "ARC-Challenge",
                    r["question"],
                    r["choices"]["text"],
                    gold,
                    src,
                )
            )
    return out


def build(seed=42):
    rng = random.Random(seed)
    rows = math_code(rng) + exam_items(rng)
    seen = set()
    for hard, diff in enumerate(DIFF):
        for i in range(100):
            while True:
                if i < 50:
                    prompt, spec = logic_puzzle(i, hard, rng)
                    kind = "logic"
                elif i % 4 == 0:
                    word = "".join(
                        rng.sample("ABCDEFGHIJKLMNOPQRSTUVWXYZ", 6 if hard else 3)
                    )
                    end = "xy" if hard else ""
                    prompt = (
                        f"Use {len(word)} lines. Their first letters must spell {word}. "
                        + (
                            "Each line must consist of that capital letter followed by xy."
                            if hard
                            else "Each line must be one capital letter."
                        )
                    )
                    spec = dict(
                        witness="\n".join(c + end for c in word),
                        regex="\n".join(c + end for c in word),
                        lines=[len(word)] * 2,
                    )
                    kind = "constraint"
                else:
                    prompt, spec = constraint_question(i, hard, *rng.sample(WORDS, 2))
                    kind = "constraint"
                if prompt not in seen:
                    break
            seen.add(prompt)
            rows.append(
                task(
                    "logic_constraint",
                    diff,
                    kind,
                    prompt,
                    kind,
                    spec,
                    f"generated:v1/{seed}/{diff}/{i}",
                )
            )
    probe = [
        r
        for d in DOMAINS
        for h in DIFF
        for r in rng.sample(
            [v for v in rows if (v["domain"], v["difficulty"]) == (d, h)], 6
        )
    ]
    return rows, probe


def verify_self(rows, probe):
    for data, n in ((rows, 100), (probe, 6)):
        if Counter((r["domain"], r["difficulty"]) for r in data) != {
            (d, h): n for d in DOMAINS for h in DIFF
        }:
            raise ValueError("strata")
        for key in ("id", "source", "prompt"):
            if len({str(r[key]).strip() for r in data}) != len(data):
                raise ValueError(f"duplicate {key}")
    by_id = {r["id"]: r for r in rows}
    if any(by_id.get(r["id"]) != r for r in probe):
        raise ValueError("probe mismatch")
    for r in rows:
        kind, spec = r["verifier_type"], r["verifier_spec"]
        validate_spec(kind, spec)
        gold = reference(r)
        if kind == "code":
            wrong = f"def {spec['entry']}(*args, **kwargs): return object()"
        elif spec.get("mode") == "choice":
            wrong = "ABCD"[("ABCD".index(gold) + 1) % 4]
        elif kind in ("logic", "math"):
            wrong = (
                "100000000000000000000007"
                if gold != "100000000000000000000007"
                else "3"
            )
        else:
            wrong = "wrong output"
        for content, expect in (
            (gold, True),
            ("", False),
            ("pass" if kind == "code" else "{}", False),
            (wrong, False),
        ):
            ok, why = verify_openspec(kind, content, spec)
            if ok != expect:
                raise ValueError(f"{r['source']} expected {expect}: {why}")
    return dict(
        unique=len(rows),
        reference_pass=len(rows),
        negative_pass=0,
        negative_controls=3 * len(rows),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=type(LOCAL), default=LOCAL)
    p.add_argument("--verify-self", action="store_true")
    a = p.parse_args()
    rows, probe = build(a.seed)
    stats = verify_self(rows, probe) if a.verify_self else {}
    for tag, data in (("1000", rows), ("probe_60", probe)):
        write_rows(
            a.out
            / (
                f"openspec_{tag}_tasks.jsonl"
                if tag == "1000"
                else "openspec_probe_60.jsonl"
            ),
            data,
        )
        write_rows(a.out / f"openspec_{tag}_prompts.jsonl", prompts_only(data))
    save_json(
        a.out / "benchmark_manifest.json",
        dict(
            seed=a.seed,
            revisions=REVISIONS,
            subjects=Counter(r["subject"] for r in rows),
            rows_hash=fingerprint(rows),
            probe_hash=fingerprint(probe),
            **stats,
        ),
    )
    print(stats)


if __name__ == "__main__":
    main()
