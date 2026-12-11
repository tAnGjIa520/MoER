"""Deterministic graders. Specs and assertions come from the trusted benchmark only."""
import ast
import json
import math
import os
from pathlib import Path
import re
import secrets
import signal
import subprocess
import sys
import tempfile
import unicodedata

import jsonschema
import sympy as sp


def final_answer(text):
    """Prefer the last explicit answer marker; permit prose followed by a final line."""
    text = re.split(r"(?i)(?:\b(?:final answer|answer)\s*(?:is\b|[:：=])|(?:最终答案|答案)\s*[:：为是]|####)", text)[-1].strip()
    if r"\boxed{" in text:
        tail = text.rsplit(r"\boxed{", 1)[1]
        depth = 1
        for index, char in enumerate(tail):
            depth += (char == "{") - (char == "}")
            if depth == 0:
                return tail[:index].strip()
        return ""
    return text.splitlines()[-1].strip() if text else ""


def canon(text):
    return unicodedata.normalize("NFKC", text).strip().strip("*\x60$").strip().removesuffix("。").removesuffix(".").strip().casefold()


def math_expr(text):
    """Translate a small LaTeX arithmetic grammar into bounded, explicitly built SymPy nodes."""
    expr = canon(text).replace("−", "-").replace(r"\left", "").replace(r"\right", "")
    expr = expr.replace(r"\,", "").replace(r"\!", "").replace(r"\cdot", "*").replace(r"\times", "*")
    expr = expr.replace(r"\pi", "pi").replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    expr = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", expr)
    expr = re.sub(r"\\frac\s*(\d)\s*(\d)", r"\\frac{\1}{\2}", expr)
    for _ in range(12):
        prev = expr
        expr = re.sub(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"((\1)/(\2))", expr)
        expr = re.sub(r"\\sqrt\s*\{([^{}]+)\}", r"sqrt(\1)", expr)
        expr = re.sub(r"\^\{([^{}]+)\}", r"^(\1)", expr)
        if expr == prev:
            break
    expr = re.sub(r"(?<=\d)(?=pi|sqrt|[a-z]\b|\()", "*", expr)
    expr = expr.replace("^", "**").replace(r"\%", "%")
    if expr.endswith("%"):
        expr = "(" + expr[:-1] + ")/100"
    if len(expr) > 160 or not re.fullmatch(r"[a-z0-9.+*/() \-]+", expr):
        raise ValueError("unsupported expression")
    tree = ast.parse(expr, mode="eval")
    if len(list(ast.walk(tree))) > 65:
        raise ValueError("expression too large")

    def visit(n):
        if isinstance(n, ast.Constant) and type(n.value) in (float, int):
            return sp.Rational(ast.get_source_segment(expr, n))
        if isinstance(n, ast.Name):
            if n.id == "pi":
                return sp.pi
            if len(n.id) == 1:
                return sp.Symbol(n.id)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            return (-1 if isinstance(n.op, ast.USub) else 1) * visit(n.operand)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "sqrt" and len(n.args) == 1 and not n.keywords:
            return sp.sqrt(visit(n.args[0]))
        if isinstance(n, ast.BinOp):
            a, b = visit(n.left), visit(n.right)
            if isinstance(n.op, ast.Add):
                return a + b
            if isinstance(n.op, ast.Sub):
                return a - b
            if isinstance(n.op, ast.Mult):
                return a * b
            if isinstance(n.op, ast.Div) and b != 0:
                return a / b
            if isinstance(n.op, ast.Pow) and b.is_Rational and abs(b) <= 32 and b.q <= 8 and not a.has(sp.Pow):
                value = a**b
                if value.is_Integer and int(value).bit_length() > 1024:
                    raise ValueError("power too large")
                return value
        raise ValueError("unsupported expression")
    return visit(tree.body)


def math_equal(candidate, gold):
    if canon(candidate) == canon(gold) and canon(gold):
        return True
    try:
        a, b = math_expr(candidate), math_expr(gold)
        if a == b:
            return True
        if a.free_symbols or b.free_symbols:
            return sp.cancel(a - b) == 0
        return a.is_real and b.is_real and math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-9)
    except (ValueError, TypeError, SyntaxError, OverflowError, ZeroDivisionError):
        return False


def sandbox_prelude():
    """AxonHub evaluation runs on macOS. Allow the isolated interpreter and stdlib only."""
    if sys.platform != "darwin":
        raise RuntimeError("Code grading requires the macOS Seatbelt evaluator")
    paths = [sys.base_prefix, "/usr/lib", "/System/Library"]
    rules = " ".join("(subpath " + json.dumps(str(p)) + ")" for p in paths)
    profile = (
        "(version 1)(deny default)(allow sysctl-read)"
        "(allow file-read* file-map-executable " + rules + ' (literal "/dev/urandom"))'
    )
    # The kernel policy is irreversible for this process. Install after Python starts
    # so dyld does not need wider startup permissions during candidate execution.
    return ("import ctypes\nlib = ctypes.CDLL('/usr/lib/libsandbox.dylib')\n"
            f"if lib.sandbox_init({profile.encode()!r}, 0, None) != 0: raise RuntimeError('seatbelt')\n")


def verify_code(content, spec):
    blocks = re.findall(r"\x60{3}(?:python3?|py)?[ \t]*\n(.*?)\x60{3}", content, re.S | re.I)
    code = blocks[-1] if blocks else content
    marker = secrets.token_hex(24)
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory).resolve()
        # Keep trusted tests and candidate source in separate compilation units.
        runner = (
            "import resource\n"
            "resource.setrlimit(resource.RLIMIT_CPU, (4,5))\n"
            "resource.setrlimit(resource.RLIMIT_FSIZE, (1048576,1048576))\n"
            "resource.setrlimit(resource.RLIMIT_NOFILE, (32,32))\n"
            + sandbox_prelude() + "import os\n"
            "ns = {'__name__': 'candidate'}\n"
            "emit = os.write\n"
            f"exec(compile({code!r}, 'candidate.py', 'exec'), ns)\n"
            f"exec(compile({spec['tests']!r}, 'tests.py', 'exec'), ns.copy())\n"
            f"emit(1, {marker.encode()!r})\n"
        )
        (work / "runner.py").write_text(runner)
        with tempfile.TemporaryFile() as output, tempfile.TemporaryFile() as errors:
            proc = subprocess.Popen([sys.executable, "-I", "-S", "-B", "runner.py"], cwd=work, env={"LC_ALL": "C"},
                                    stdin=subprocess.DEVNULL, stdout=output, stderr=errors,
                                    start_new_session=True)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                return False, "timeout"
            output.seek(0, os.SEEK_END)
            if output.tell() >= len(marker):
                output.seek(-len(marker), os.SEEK_END)
                if proc.returncode == 0 and output.read() == marker.encode():
                    return True, "assertions passed"
            # Only report candidate/test frames. Never send the trusted runner source back.
            errors.seek(0, os.SEEK_END)
            errors.seek(max(0, errors.tell()-8192))
            trace = errors.read().decode("utf-8", errors="replace")
            frames = re.findall(r'File "(candidate|tests)\.py", line (\d+)', trace)
            if frames:
                kind = trace.rstrip().splitlines()[-1][:180]
                file, line = frames[-1]
                detail = f"Traceback: {file}.py line {line}: {kind}"
                if file == "tests" and 0 < int(line) <= len(spec["tests"].splitlines()):
                    detail += " | " + spec["tests"].splitlines()[int(line)-1].strip()[:180]
                return False, detail
            return False, f"assertions did not complete (exit {proc.returncode})"


def constraint_failures(content, spec):
    failures = []
    if "schema" in spec:
        def unique(pairs):
            if len(dict(pairs)) != len(pairs):
                raise ValueError("duplicate keys")
            return dict(pairs)
        try:
            value = json.loads(content, object_pairs_hook=unique, parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
            jsonschema.Draft202012Validator(spec["schema"]).validate(value)
        except (ValueError, jsonschema.ValidationError, RecursionError):
            failures.append("schema")
    for key, size in (("words", len(content.split())), ("chars", len(content)), ("lines", len(content.splitlines()))):
        if key in spec and not spec[key][0] <= size <= spec[key][1]:
            failures.append(key)
    for word in spec.get("required", []):
        if word not in content:
            failures.append("required:" + word)
    for word in spec.get("forbidden", []):
        if word.casefold() in content.casefold():
            failures.append("forbidden:" + word)
    if "regex" in spec and not re.fullmatch(spec["regex"], content):
        failures.append("regex")
    return failures


def validate_spec(kind, spec):
    if not isinstance(spec, dict) or not spec:
        raise ValueError("empty spec")
    if kind == "code":
        ast.parse(spec["reference"])
        if not any(isinstance(n, ast.Assert) for n in ast.walk(ast.parse(spec["tests"]))):
            raise ValueError("code spec needs assertions")
    elif kind == "constraint":
        keys = {"schema", "words", "chars", "lines", "required", "forbidden", "regex", "witness"}
        if spec.keys() - keys or not spec.keys() - {"witness"}:
            raise ValueError("unknown or missing constraints")
        if "schema" in spec:
            jsonschema.Draft202012Validator.check_schema(spec["schema"])
        for key in ("words", "chars", "lines"):
            if key in spec and not (len(spec[key]) == 2 and all(type(n) is int for n in spec[key]) and 0 <= spec[key][0] <= spec[key][1]):
                raise ValueError(key)
        if "regex" in spec:
            re.compile(spec["regex"])
        if not isinstance(spec.get("witness"), str) or constraint_failures(spec["witness"], spec):
            raise ValueError("invalid witness")
    elif kind in ("math", "logic", "cn_nuance"):
        if not isinstance(spec.get("answer"), str) or not spec["answer"].strip():
            raise ValueError("missing answer")
        if spec.get("mode", "canonical") not in ("integer", "choice", "canonical"):
            raise ValueError("invalid answer mode")
    else:
        raise ValueError(f"unknown verifier {kind}")


def verify(kind, content, spec):
    if not isinstance(content, str) or not content.strip():
        return False, "empty answer"
    if kind == "code":
        return verify_code(content, spec)
    if kind == "constraint":
        failures = constraint_failures(content, spec)
        return not failures, ", ".join(failures) or "all constraints satisfied"
    answer = final_answer(content)
    if kind == "math":
        ok = bool(math_equal(answer, spec["answer"]))
    elif kind in ("logic", "cn_nuance"):
        value, gold = canon(answer), canon(spec["answer"])
        if spec.get("mode") == "choice":
            match = re.fullmatch(r"(?:选项\s*)?[\(\[]?([a-h])[\)\]]?", value)
            ok = bool(match and match[1] == gold)
        elif spec.get("mode") == "integer":
            ok = bool(re.fullmatch(r"[+-]?\d{1,100}", value) and int(value) == int(gold))
        else:
            ok = value == gold
    else:
        raise ValueError(f"unknown verifier {kind}")
    return ok, "match" if ok else "answer mismatch"
