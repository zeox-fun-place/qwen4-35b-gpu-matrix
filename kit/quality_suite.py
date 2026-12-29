#!/usr/bin/env python3
"""Deterministic quality suite for Qwen4-35B-A3B quantization variants.

Every prompt in prompts.json has machine-checkable ground truth; scoring uses
no LLM judge, so results are reproducible run-to-run at a fixed temperature.
See README.md for the methodology. Stdlib only (Python 3.10+).

Usage:
  python3 quality_suite.py --base-url http://127.0.0.1:47900/v1 --model <served-id> \
      --prompts prompts.json --effort high --max-tokens 8192 --temp 0 \
      --out results.json
  python3 quality_suite.py --self-test          # scorer unit checks + prompt validation
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

# ---------------------------------------------------------------- extraction

NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def extract_json_block(text):
    """First balanced {...} or [...] block, string/escape aware."""
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        if start == -1:
            continue
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(text)):
            c = text[i]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
                continue
            if c == '"':
                in_str = True
            elif c == opener:
                depth += 1
            elif c == closer:
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        return None
    return None


def extract_code_block(text):
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    if m:
        return m.group(1)
    return text


def extract_math_answer(text):
    # LaTeX \boxed{N} — canonical answer wrapper; most specific, checked first
    boxed = re.findall(r"\\boxed\s*\{([^{}]*)\}", text)
    cand = boxed[-1] if boxed else None
    if cand is None:
        m = re.search(r"(?:final answer|answer)(?:\s+is|\s*:)\s*([^\n.]*)", text, re.I)
        cand = m.group(1) if m else None
    if cand is None:
        # bold/underscored final answer (**21**, __21__); last one wins
        bolds = re.findall(r"(?:\*\*|__)(-?\d[\d,]*(?:\.\d+)?)(?:\*\*|__)", text)
        cand = bolds[-1] if bolds else None
    if cand is None:
        m = re.search(r"x\s*=\s*(-?\d[\d,]*(?:\.\d+)?)", text)
        cand = m.group(1) if m else None
    if cand is None:
        nums = NUM_RE.findall(text)
        cand = nums[-1] if nums else None
    if cand is None:
        return None
    cand = cand.replace(",", "").replace("$", "").replace("%", "").replace("*", "").strip()
    try:
        return float(cand)
    except ValueError:
        return None


def norm_string(s):
    s = s.lower().strip()
    s = re.sub(r"[€$£]", "", s)
    s = s.replace(",", "")
    s = re.sub(r"\s+", " ", s)
    return s.strip(" .!?:;\"'")


def json_normalize(obj):
    if isinstance(obj, dict):
        return {k: json_normalize(v) for k, v in sorted(obj.items())}
    if isinstance(obj, list):
        return [json_normalize(v) for v in obj]
    if isinstance(obj, float):
        return round(obj, 6)
    return obj


# ---------------------------------------------------------------- scorers

def score_numeric(scoring, content):
    got = extract_math_answer(content)
    if got is None:
        return {"ok": False, "got": None}
    exp = float(scoring["expected"])
    ok = abs(got - exp) <= max(1e-6, 1e-9 * abs(exp))
    return {"ok": ok, "got": got}


DRIVER = '''
import sys, json, resource, importlib.util
resource.setrlimit(resource.RLIMIT_AS, (2_000_000_000, 2_000_000_000))
resource.setrlimit(resource.RLIMIT_CPU, (10, 12))
spec = importlib.util.spec_from_file_location("candidate", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
tests = json.load(open(sys.argv[2]))
out = []
for t in tests:
    try:
        got = getattr(mod, t["func"])(*t["args"])
        if isinstance(got, float) and isinstance(t["expected"], (int, float)):
            ok = abs(got - t["expected"]) < 1e-9
        else:
            ok = got == t["expected"]
        out.append({"id": t["id"], "ok": bool(ok), "got": repr(got)[:160]})
    except Exception as e:
        out.append({"id": t["id"], "ok": False, "got": "ERROR %s: %s" % (type(e).__name__, e)})
print(json.dumps(out))
'''


def score_code(scoring, content):
    code = extract_code_block(content)
    total = len(scoring["tests"])
    with tempfile.TemporaryDirectory() as td:
        cand = os.path.join(td, "candidate.py")
        tests = os.path.join(td, "tests.json")
        drv = os.path.join(td, "driver.py")
        with open(cand, "w") as f:
            f.write(code)
        with open(tests, "w") as f:
            json.dump(scoring["tests"], f)
        with open(drv, "w") as f:
            f.write(DRIVER)
        try:
            r = subprocess.run([sys.executable, drv, cand, tests],
                               capture_output=True, text=True, timeout=30)
        except subprocess.TimeoutExpired:
            return {"ok": False, "passed": 0, "total": total, "note": "runner timeout"}
        try:
            results = json.loads(r.stdout.strip().splitlines()[-1])
        except Exception:
            return {"ok": False, "passed": 0, "total": total,
                    "note": (r.stderr or r.stdout or "")[:300]}
        passed = sum(1 for x in results if x["ok"])
        return {"ok": passed == total, "passed": passed, "total": total, "tests": results}


def score_json_exact(expected, content):
    got = extract_json_block(content)
    if got is None:
        return {"ok": False, "got": None}
    ok = json_normalize(got) == json_normalize(expected)
    return {"ok": ok, "got": got}


def score_string_match(scoring, content):
    exps = [norm_string(e) for e in scoring["expected"]]
    whole = norm_string(content)
    first = ""
    for line in content.splitlines():
        if line.strip():
            first = norm_string(line)
            break
    if whole in exps:
        return {"ok": True, "match": "whole"}
    if first and first in exps:
        return {"ok": True, "match": "first_line"}
    for e in exps:
        if len(e) >= 2 and e in whole:
            return {"ok": True, "match": "contains"}
    return {"ok": False, "got": content[:200]}


def _is_prime(n):
    if n < 2:
        return False
    for d in range(2, int(n ** 0.5) + 1):
        if n % d == 0:
            return False
    return True


def check_exact_string(content, sc):
    ok = content.strip() == sc["expected"]
    return {"ok": ok, "got": content.strip()[:100]}


def check_lines_lowercase_alpha(content, sc):
    lines = [l for l in content.splitlines() if l.strip()]
    ok = len(lines) == sc["expected"] and all(re.fullmatch(r"[a-z]+", l.strip()) for l in lines)
    return {"ok": ok, "lines": len(lines)}


def check_csv(content, sc):
    lines = [l for l in content.splitlines() if l.strip()]
    if not lines or lines[0].strip() != sc["header"]:
        return {"ok": False, "got": lines[:1]}
    data = lines[1:]
    ok = len(data) == sc["rows"] and all(len(l.split(",")) == sc["fields"] for l in data)
    return {"ok": ok, "rows": len(data)}


def check_primes_in_range(content, sc):
    lines = [l.strip() for l in content.splitlines() if l.strip()]
    vals = []
    for l in lines:
        try:
            vals.append(int(l))
        except ValueError:
            return {"ok": False, "got": l[:50]}
    ok = (len(vals) == sc["count"] and len(set(vals)) == sc["count"]
          and all(sc["lo"] <= v <= sc["hi"] and _is_prime(v) for v in vals))
    return {"ok": ok, "got": vals}


def check_json_exact(content, sc):
    return score_json_exact(sc["expected"], content)


CHECKERS = {
    "json_exact": check_json_exact,
    "exact_string": check_exact_string,
    "lines_lowercase_alpha": check_lines_lowercase_alpha,
    "csv": check_csv,
    "primes_in_range": check_primes_in_range,
}


def score_prompt(scoring, content):
    t = scoring["type"]
    if t == "numeric":
        return score_numeric(scoring, content)
    if t == "code":
        return score_code(scoring, content)
    if t == "json_exact":
        return score_json_exact(scoring["expected"], content)
    if t == "string_match":
        return score_string_match(scoring, content)
    if t == "tool_call":
        got = extract_json_block(content)
        if not isinstance(got, dict):
            return {"ok": False, "got": content[:200]}
        name = got.get("name")
        args = got.get("arguments")
        name_ok = name == scoring["expected"]["name"]
        args_ok = isinstance(args, dict) and json_normalize(args) == json_normalize(scoring["expected"]["arguments"])
        return {"ok": name_ok and args_ok, "name_ok": name_ok, "args_ok": args_ok, "got": got}
    if t == "checker":
        fn = CHECKERS.get(scoring["checker"])
        if fn is None:
            return {"ok": False, "note": "unknown checker"}
        return fn(content, scoring)
    return {"ok": False, "note": "unknown scoring type"}


# ---------------------------------------------------------------- client

def stream_chat(base_url, model, messages, effort, max_tokens, temp,
                top_p=None, top_k=None, timeout=900):
    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": max_tokens,
        "temperature": temp,
    }
    if effort:
        payload["reasoning_effort"] = effort
    if top_p is not None:
        payload["top_p"] = top_p
    if top_k is not None:
        payload["top_k"] = top_k
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    ttft = None
    content = ""
    reasoning = ""
    usage = None
    chunks = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            chunks += 1
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            c = delta.get("content")
            r = delta.get("reasoning_content")
            if c or r:
                if ttft is None:
                    ttft = time.time() - t0
            if c:
                content += c
            if r:
                reasoning += r
    total = time.time() - t0
    comp = None
    reason_tok = None
    if usage:
        comp = usage.get("completion_tokens")
        details = usage.get("completion_tokens_details") or {}
        reason_tok = details.get("reasoning_tokens")
    decode = None
    if comp:
        decode = comp / max(total - (ttft or 0.0), 1e-6)
    return {
        "content": content,
        "reasoning_chars": len(reasoning),
        "usage": usage,
        "completion_tokens": comp,
        "reasoning_tokens": reason_tok,
        "ttft_s": round(ttft, 4) if ttft is not None else None,
        "decode_tok_s": round(decode, 2) if decode is not None else None,
        "total_s": round(total, 2),
        "chunks": chunks,
    }


# ---------------------------------------------------------------- run

def load_prompts(path):
    with open(path) as f:
        return json.load(f)


def validate_prompts(suite):
    problems = []
    seen = set()
    for p in suite["prompts"]:
        pid = p.get("id")
        if not pid or pid in seen:
            problems.append(f"duplicate/missing id: {pid}")
        seen.add(pid)
        sc = p.get("scoring") or {}
        if not sc.get("type"):
            problems.append(f"{pid}: missing scoring type")
        if sc.get("type") == "numeric" and not isinstance(sc.get("expected"), (int, float)):
            problems.append(f"{pid}: numeric expected must be a number")
        if sc.get("type") == "code":
            tests = sc.get("tests") or []
            if not tests:
                problems.append(f"{pid}: code prompt has no tests")
            for t in tests:
                if not t.get("func") or "expected" not in t:
                    problems.append(f"{pid}: bad test {t.get('id')}")
        if sc.get("type") == "string_match" and not sc.get("expected"):
            problems.append(f"{pid}: string_match needs expected list")
    return problems


def run_suite(args):
    suite = load_prompts(args.prompts)
    problems = validate_prompts(suite)
    if problems:
        print("PROMPT VALIDATION FAILED:")
        for p in problems:
            print("  -", p)
        sys.exit(2)
    prompts = suite["prompts"]
    if args.only:
        prompts = [p for p in prompts if p["category"] in args.only]
    if args.limit:
        prompts = prompts[:args.limit]

    results = []
    for i, p in enumerate(prompts, 1):
        rec = {"id": p["id"], "category": p["category"], "prompt": p["prompt"]}
        t_start = time.time()
        try:
            out = stream_chat(args.base_url, args.model,
                              [{"role": "user", "content": p["prompt"]}],
                              args.effort, args.max_tokens, args.temp,
                              top_p=args.top_p, top_k=args.top_k,
                              timeout=args.request_timeout)
            rec.update({k: out[k] for k in ("content", "reasoning_chars", "usage",
                                            "completion_tokens", "reasoning_tokens",
                                            "ttft_s", "decode_tok_s", "total_s", "chunks")})
            rec["truncated"] = bool(out["completion_tokens"] and out["completion_tokens"] >= args.max_tokens)
            rec["score"] = score_prompt(p["scoring"], out["content"])
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"
            rec["score"] = {"ok": False, "note": "request failed"}
        rec["ok"] = bool(rec["score"].get("ok"))
        rec["wall_s"] = round(time.time() - t_start, 2)
        results.append(rec)
        detail = rec["score"].get("passed", "")
        print(f"[{i}/{len(prompts)}] {rec['id']:10s} {'PASS' if rec['ok'] else 'FAIL'}"
              f"{' ' + str(detail) + '/' + str(rec['score'].get('total', '')) if detail != '' else ''}"
              f"  ttft={rec.get('ttft_s')}s decode={rec.get('decode_tok_s')}tok/s"
              f"{' TRUNC' if rec.get('truncated') else ''}", flush=True)

    # summary
    cats = {}
    for r in results:
        c = cats.setdefault(r["category"], {"n": 0, "ok": 0, "truncated": 0})
        c["n"] += 1
        c["ok"] += 1 if r["ok"] else 0
        c["truncated"] += 1 if r.get("truncated") else 0
    overall = {"n": len(results), "ok": sum(1 for r in results if r["ok"]),
               "truncated": sum(1 for r in results if r.get("truncated"))}
    summary = {"by_category": cats, "overall": overall}

    doc = {
        "suite_version": suite.get("suite_version"),
        "model": args.model,
        "base_url": args.base_url,
        "params": {"effort": args.effort, "max_tokens": args.max_tokens,
                   "temp": args.temp, "top_p": args.top_p, "top_k": args.top_k,
                   "card_sampling": args.card_sampling},
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "results": results,
        "summary": summary,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(doc, f, indent=2, ensure_ascii=False)
    print(f"\n== SUMMARY ({args.model}) ==")
    for cat, c in sorted(cats.items()):
        print(f"  {cat:18s} {c['ok']}/{c['n']}  truncated={c['truncated']}")
    print(f"  {'OVERALL':18s} {overall['ok']}/{overall['n']}  truncated={overall['truncated']}")
    print(f"results written: {args.out}")


# ---------------------------------------------------------------- rescore

def rescore(args):
    """Re-score a captured results.json with the current scorers. Writes
    <stem>-rescored.json next to the input; the original is never touched."""
    with open(args.rescore) as f:
        doc = json.load(f)
    suite = load_prompts(args.prompts)
    scoring_by_id = {p["id"]: p["scoring"] for p in suite["prompts"]}
    results = doc.get("results", [])
    flipped = 0
    for rec in results:
        sc = scoring_by_id.get(rec["id"])
        if sc is None or "content" not in rec:
            continue
        old_ok = bool((rec.get("score") or {}).get("ok"))
        new_score = score_prompt(sc, rec["content"])
        if bool(new_score.get("ok")) != old_ok:
            flipped += 1
        rec["score_original"] = rec.get("score")
        rec["score"] = new_score
        rec["ok"] = bool(new_score.get("ok"))
    cats = {}
    for r in results:
        c = cats.setdefault(r["category"], {"n": 0, "ok": 0, "truncated": 0})
        c["n"] += 1
        c["ok"] += 1 if r["ok"] else 0
        c["truncated"] += 1 if r.get("truncated") else 0
    overall = {"n": len(results), "ok": sum(1 for r in results if r["ok"]),
               "truncated": sum(1 for r in results if r.get("truncated"))}
    doc["summary"] = {"by_category": cats, "overall": overall}
    with open(args.prompts, "rb") as f:
        prompts_sha = hashlib.sha256(f.read()).hexdigest()
    doc["rescored"] = {"from": os.path.abspath(args.rescore),
                       "prompts_sha256": prompts_sha,
                       "flipped": flipped,
                       "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    stem, ext = os.path.splitext(args.rescore)
    out_path = stem + "-rescored" + ext
    with open(out_path, "w") as f:
        json.dump(doc, f, indent=2, ensure_ascii=False)
    print(f"== RESCORE ({doc.get('model')}) flipped={flipped} ==")
    for cat, c in sorted(cats.items()):
        print(f"  {cat:18s} {c['ok']}/{c['n']}")
    print(f"  {'OVERALL':18s} {overall['ok']}/{overall['n']}  truncated={overall['truncated']}")
    print(f"written: {out_path}")


# ---------------------------------------------------------------- self-test

def self_test():
    failures = []

    def check(name, cond):
        print(f"  {'PASS' if cond else 'FAIL'}  {name}")
        if not cond:
            failures.append(name)

    print("== extraction ==")
    check("math 'The answer is 1006.'", extract_math_answer("The answer is 1006.") == 1006)
    check("math 'x = 21'", extract_math_answer("So x = 21") == 21)
    check("math bold '**42**'", extract_math_answer("Final answer: **42**") == 42)
    check("math last-resort number", extract_math_answer("I compute 7 * 6 = 42") == 42)
    check("math bold-only beats trailing number",
          extract_math_answer("**21**\n\nCheck: 3(21) - 17 = 46") == 21)
    check("math bold beats prompt-echo numbers",
          extract_math_answer("**90.5**\n\nSince 1086 / 12 = 90.5, it prints 1086 pages.") == 90.5)
    check("json block with prose", extract_json_block('Sure!\n{"a": 1}\nHope that helps.') == {"a": 1})
    check("json nested", extract_json_block('{"o": {"k": [1, 2]}}') == {"o": {"k": [1, 2]}})
    check("code block", "def f():" in extract_code_block("Here:\n```python\ndef f():\n    pass\n```"))
    check("norm_string currency", norm_string("€85,000") == "85000")
    check("norm_string time keeps colon", norm_string("09:02") == "09:02")

    print("== scorers ==")
    check("numeric ok", score_numeric({"expected": 1006}, "The answer is 1006.")["ok"])
    check("numeric wrong", not score_numeric({"expected": 1006}, "The answer is 1005.")["ok"])
    check("numeric tolerance", score_numeric({"expected": 37.2}, "37.2")["ok"])
    check("json_exact ok", score_json_exact({"a": 7}, '{"a": 7, "b": "x"}' .replace(', "b": "x"', ""))["ok"])
    check("json_exact wrong", not score_json_exact({"a": 7}, '{"a": 8}')["ok"])
    check("string whole", score_string_match({"expected": ["2011"]}, "2011")["ok"])
    check("string contains", score_string_match({"expected": ["penicillin"]}, "The recorded allergy is penicillin.")["ok"])
    check("string wrong", not score_string_match({"expected": ["2011"]}, "1998")["ok"])
    check("exact_string", check_exact_string("CONFIRMED", {"expected": "CONFIRMED"})["ok"])
    check("exact_string punct fail", not check_exact_string("CONFIRMED.", {"expected": "CONFIRMED"})["ok"])
    check("lines_lowercase_alpha", check_lines_lowercase_alpha("red\nblue\ngreen\nblack\nwhite", {"expected": 5})["ok"])
    check("lines count fail", not check_lines_lowercase_alpha("red\nblue", {"expected": 5})["ok"])
    check("csv", check_csv("id,name,score\n1,a,5\n2,b,7\n3,c,9", {"header": "id,name,score", "rows": 3, "fields": 3})["ok"])
    check("csv bad header", not check_csv("ID,NAME\n1,a\n2,b\n3,c", {"header": "id,name,score", "rows": 3, "fields": 3})["ok"])
    check("primes", check_primes_in_range("11\n13\n17", {"lo": 10, "hi": 30, "count": 3})["ok"])
    check("primes non-prime fail", not check_primes_in_range("11\n13\n15", {"lo": 10, "hi": 30, "count": 3})["ok"])
    check("primes dup fail", not check_primes_in_range("11\n11\n13", {"lo": 10, "hi": 30, "count": 3})["ok"])
    check("checker json_exact via dispatch",
          score_prompt({"type": "checker", "checker": "json_exact", "expected": {"a": 7, "b": 7}},
                       '{"a": 7, "b": 7}')['ok'])
    check("checker unknown still fails",
          not score_prompt({"type": "checker", "checker": "nope"}, "x")['ok'])
    check("tool_call ok", score_prompt({"type": "tool_call", "expected": {"name": "get_weather", "arguments": {"city": "Paris", "units": "c"}}},
                                       '{"name": "get_weather", "arguments": {"city": "Paris", "units": "c"}}')["ok"])
    check("tool_call wrong args", not score_prompt({"type": "tool_call", "expected": {"name": "get_weather", "arguments": {"city": "Paris", "units": "c"}}},
                                                   '{"name": "get_weather", "arguments": {"city": "London", "units": "c"}}')["ok"])

    print("== code runner (live) ==")
    good_code = "def fizzbuzz_upto(n):\n    out = []\n    for i in range(1, n + 1):\n        s = ('fizz' if i % 3 == 0 else '') + ('buzz' if i % 5 == 0 else '')\n        out.append(s if s else str(i))\n    return out\n"
    sc = {"type": "code", "tests": [{"id": "t1", "func": "fizzbuzz_upto", "args": [15],
          "expected": ["1", "2", "fizz", "4", "buzz", "fizz", "7", "8", "fizz", "buzz", "11", "fizz", "13", "14", "fizzbuzz"]},
         {"id": "t2", "func": "fizzbuzz_upto", "args": [0], "expected": []}]}
    r = score_code(sc, "```python\n" + good_code + "```")
    check("code runner good code", r["ok"] and r["passed"] == 2)
    bad_code = "def fizzbuzz_upto(n):\n    return []\n"
    r2 = score_code(sc, bad_code)
    check("code runner bad code fails", not r2["ok"] and r2["passed"] < 2)

    print("== prompts.json validation ==")
    here = os.path.dirname(os.path.abspath(__file__))
    suite_path = os.path.join(here, "prompts.json")
    if os.path.exists(suite_path):
        suite = load_prompts(suite_path)
        problems = validate_prompts(suite)
        check(f"prompts.json valid ({len(suite['prompts'])} prompts)", not problems)
        for p in problems:
            print("    -", p)
    else:
        print("  SKIP  prompts.json not next to script")

    print(f"\n{'ALL PASS' if not failures else 'FAILURES: ' + str(failures)}")
    sys.exit(1 if failures else 0)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="Deterministic quality suite (no LLM judge)")
    ap.add_argument("--base-url", help="OpenAI-compatible base URL (…/v1)")
    ap.add_argument("--model")
    ap.add_argument("--prompts", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts.json"))
    ap.add_argument("--effort", default="high", help="reasoning_effort (high/low/off) or '' to omit")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--card-sampling", action="store_true", help="use Qwen4 card sampling (temp 1.0, top_p 0.95, top_k 20)")
    ap.add_argument("--only", nargs="*", help="filter categories")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--request-timeout", type=float, default=900.0)
    ap.add_argument("--out")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--rescore", metavar="RESULTS_JSON",
                    help="re-score a captured results.json with the current scorers "
                         "(writes <stem>-rescored.json; original untouched)")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    if args.rescore:
        rescore(args)
        return
    missing = [name for name, val in (("--base-url", args.base_url), ("--model", args.model),
                                      ("--out", args.out)) if not val]
    if missing:
        ap.error("required for a run: " + ", ".join(missing))
    if args.card_sampling:
        args.temp, args.top_p, args.top_k = 1.0, 0.95, 20
    run_suite(args)


if __name__ == "__main__":
    main()