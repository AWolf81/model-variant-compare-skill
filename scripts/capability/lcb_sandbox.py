"""LiveCodeBench grader that runs INSIDE the sandbox (Docker or sandbox.py process mode); never run it
on its own on a machine you care about. lcb.py copies it into the job dir.

usage (by lcb.py only): python3 -I lcb_sandbox.py JOB_DIR SCRATCH_DIR
  JOB_DIR      read-only: job.json + prelude_solution.py      (Docker: /w)
  SCRATCH_DIR  writable, small: stdout/stderr capture files   (Docker: /tmp tmpfs)
Prints one line `LCB_RESULT <json>` on stdout.

Grading follows LiveCodeBench lcb_runner/evaluation/testing_util.py (commit 28fef95):
- the same `import_string` prelude is prepended to the solution;
- stdin problems: the program gets the test input on stdin; output lines are stripped and compared
  line by line, falling back to Decimal comparison of whitespace-split tokens;
- functional (LeetCode) problems: `Solution().<fn_name>(*args)` with args json-decoded one per input
  line, tuple -> list, `==` against the json-decoded expected output;
- stop at the first failing test; per-test timeout (LCB default 6 s).
Differences from LCB: stdin tests run each test in a fresh `python3` subprocess (LCB execs in-process
with mocked stdin), so the timeout includes interpreter start-up (~50 ms), and a non-zero exit without
a traceback (e.g. sys.exit(1)) is ignored like LCB swallows SystemExit.
Adapted from the runpod-supermuse-glimmer harness (paths are arguments instead of /w and /tmp).
"""
import json
import os
import subprocess
import sys
import time
from decimal import Decimal

IMPORT_STRING = "from string import *\nfrom re import *\nfrom datetime import *\nfrom collections import *\nfrom heapq import *\nfrom bisect import *\nfrom copy import *\nfrom math import *\nfrom random import *\nfrom statistics import *\nfrom itertools import *\nfrom functools import *\nfrom operator import *\nfrom io import *\nfrom sys import *\nfrom json import *\nfrom builtins import *\nfrom typing import *\nimport string\nimport re\nimport datetime\nimport collections\nimport heapq\nimport bisect\nimport copy\nimport math\nimport random\nimport statistics\nimport itertools\nimport functools\nimport operator\nimport io\nimport sys\nimport json\nsys.setrecursionlimit(50000)\n"


def trunc(s, n=300):
    s = s if isinstance(s, str) else repr(s)
    return s if len(s) <= n else s[: n // 2] + "...(truncated)..." + s[-n // 2:]


def stripped_lines(v):
    return [x.strip() for x in v.strip().split("\n")]


def to_decimals(line):
    try:
        return True, [Decimal(e) for e in line.split()]
    except Exception:
        return False, []


def stdio_equal(pred, exp):
    p, e = stripped_lines(pred), stripped_lines(exp)
    if len(p) != len(e):
        return False, "mismatched output length"
    for i, (a, b) in enumerate(zip(p, e)):
        if a == b:
            continue
        ok1, da = to_decimals(a)
        ok2, db = to_decimals(b)
        if not (ok1 and ok2 and da == db):
            return False, f"line {i}: {trunc(a, 120)} != {trunc(b, 120)}"
    return True, ""


def grade_stdio(job, prog_path, scratch, timeout):
    total = 0.0
    out_p, err_p = os.path.join(scratch, "out"), os.path.join(scratch, "err")
    for i, t in enumerate(job["tests"]):
        start = time.time()
        # stdout/stderr go to files in the size-limited scratch dir, not into our memory
        with open(out_p, "w+b") as fo, open(err_p, "w+b") as fe:
            try:
                r = subprocess.run([sys.executable, "-I", prog_path], input=t["input"].encode(),
                                   stdout=fo, stderr=fe, timeout=timeout, cwd=scratch)
            except subprocess.TimeoutExpired:
                return {"passed": False, "error": "timeout", "failed_test": i, "n_run": i + 1}
            total += time.time() - start
            fo.seek(0)
            out = fo.read(64 << 20)
            fe.seek(0, 2)
            fe.seek(max(0, fe.tell() - 4096))
            err = fe.read().decode(errors="replace")
        if r.returncode < 0 or (r.returncode != 0 and "Traceback (most recent call last)" in err):
            return {"passed": False, "error": "runtime_error", "failed_test": i, "n_run": i + 1,
                    "detail": trunc(err.strip().splitlines()[-1] if err.strip() else f"signal {-r.returncode}")}
        ok, why = stdio_equal(out.decode(errors="replace"), t["output"])
        if not ok:
            return {"passed": False, "error": "wrong_answer", "failed_test": i, "n_run": i + 1, "detail": why}
    return {"passed": True, "error": None, "n_run": len(job["tests"]), "exec_seconds": round(total, 3)}


CHILD = r'''
import json, os, signal, sys, time
job_dir = sys.argv[1]
res_fd = os.dup(1)
nul = os.open(os.devnull, os.O_WRONLY)
os.dup2(nul, 1)
class TO(Exception): pass
def on_alarm(*a): raise TO()
signal.signal(signal.SIGALRM, on_alarm)
def emit(d):
    os.write(res_fd, (json.dumps(d) + "\n").encode())
job = json.load(open(os.path.join(job_dir, "job.json")))
timeout = job["timeout"]
src = open(os.path.join(job_dir, "prelude_solution.py")).read()
ns = {"__name__": "tmp_sol"}
signal.alarm(timeout)
try:
    exec(compile(src, "solution.py", "exec"), ns)
    sol = ns["Solution"]() if "class Solution" in src else None
    fn = getattr(sol, job["fn_name"]) if sol is not None else ns[job["fn_name"]]
    signal.alarm(0)
except BaseException as e:
    signal.alarm(0)
    emit({"compile_error": "timeout" if isinstance(e, TO) else repr(e)[:300]})
    sys.exit(0)
for i, t in enumerate(job["tests"]):
    args = [json.loads(line) for line in t["input"].split("\n")]
    exp = json.loads(t["output"])
    signal.alarm(timeout)
    try:
        pred = fn(*args)
        signal.alarm(0)
    except TO:
        emit({"i": i, "error": "timeout"}); sys.exit(0)
    except BaseException as e:
        signal.alarm(0)
        emit({"i": i, "error": "runtime_error", "detail": repr(e)[:300]}); sys.exit(0)
    if isinstance(pred, tuple):
        pred = list(pred)
    if pred != exp:
        emit({"i": i, "error": "wrong_answer", "detail": "got " + repr(pred)[:150] + " expected " + repr(exp)[:150]})
        sys.exit(0)
    emit({"i": i, "ok": True})
'''


def grade_functional(job, job_dir, scratch, timeout):
    n = len(job["tests"])
    out_p, err_p = os.path.join(scratch, "out"), os.path.join(scratch, "err")
    with open(out_p, "w+b") as fo, open(err_p, "w+b") as fe:
        try:
            r = subprocess.run([sys.executable, "-I", "-c", CHILD, job_dir], stdout=fo, stderr=fe, cwd=scratch,
                               timeout=(timeout + 1) * (n + 1) + 5)
        except subprocess.TimeoutExpired:
            r = None
        fo.seek(0)
        lines = fo.read(16 << 20).decode(errors="replace").splitlines()
        fe.seek(0, 2)
        fe.seek(max(0, fe.tell() - 4096))
        err = fe.read().decode(errors="replace")
    recs = []
    for ln in lines:
        try:
            recs.append(json.loads(ln))
        except ValueError:
            pass
    if recs and "compile_error" in recs[0]:
        return {"passed": False, "error": "compile_error", "n_run": 0, "detail": recs[0]["compile_error"]}
    oks = [x for x in recs if x.get("ok")]
    bad = [x for x in recs if "error" in x]
    if bad:
        b = bad[0]
        return {"passed": False, "error": b["error"], "failed_test": b["i"], "n_run": b["i"] + 1,
                "detail": b.get("detail")}
    if len(oks) == n:
        return {"passed": True, "error": None, "n_run": n}
    # child died without reporting (segfault, OOM kill, rlimit, global timeout)
    detail = "global timeout" if r is None else f"exit {r.returncode}: " + trunc(err[-300:])
    return {"passed": False, "error": "timeout" if r is None else "runtime_error",
            "failed_test": len(oks), "n_run": len(oks) + 1, "detail": detail}


def main():
    job_dir, scratch = (sys.argv[1:3] + ["/w", "/tmp"][len(sys.argv[1:3]):])
    job = json.load(open(os.path.join(job_dir, "job.json")))
    timeout = int(job["timeout"])
    prog = os.path.join(job_dir, "prelude_solution.py")
    if job["fn_name"]:
        res = grade_functional(job, job_dir, scratch, timeout)
    else:
        try:
            compile(open(prog).read(), "solution.py", "exec")
        except SyntaxError as e:
            res = {"passed": False, "error": "compile_error", "n_run": 0, "detail": repr(e)[:300]}
        else:
            res = grade_stdio(job, prog, scratch, timeout)
    res["n_tests"] = len(job["tests"])
    sys.stdout.write("LCB_RESULT " + json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
