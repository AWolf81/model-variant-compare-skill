#!/usr/bin/env python3
"""LiveCodeBench v6 (pinned set from lcb_select.py) against a llama-server: generate, grade every
answer in a sandbox, write per-item labels without any model text or code.

usage:
  lcb.py run PROBLEMS.json OUTPUTS.jsonl LABELS.jsonl [--base URL] [--max-tokens 32768] [--effort low]
         [--temperature 0] [--top-p 1.0] [--top-k 0] [--seed 1234] [--parallel 8] [--limit N]
         [--only id,id] [--sandbox auto|docker|process] [--allow-same-user] [--no-grade]
  lcb.py regrade PROBLEMS.json OUTPUTS.jsonl LABELS.jsonl [--sandbox ...]   # re-grade stored code
  lcb.py grade-file PROBLEMS.json SOLUTIONS.json [--sandbox ...]           # {question_id: code}, no model

OUTPUTS.jsonl holds the answers and extracted code (model text): it stays on the machine, like
gen.py's outputs. It makes the run resumable (ids already there are skipped; request errors are not
stored, so they are retried). LABELS.jsonl is rewritten at the end, one row per problem:
  {"id", "bench": "lcb", "passed", "finish", "completion_tokens", "reasoning_chars", "difficulty",
   "platform", "error", "n_run", "n_tests"}
error is a category (wrong_answer, runtime_error, timeout, compile_error, no_code, truncated,
missing, ...), never a message. A reply cut by --max-tokens (finish "length") counts as failed
("truncated") without grading; a problem without any reply after all retries is "missing" (failed)
and the exit code is 3. Then: paired_stats.py binary A.jsonl B.jsonl --key passed --positive true

Prompt: LiveCodeBench's own chat format for API models (LMStyle.OpenAIChat, lcb_runner @ 28fef95):
system = SYSTEM_MESSAGE_GENERIC, user = question + format instructions (+ starter code for LeetCode
functional problems). Code = the LAST fenced block of the final answer (message.content; reasoning is
not searched). Greedy by default (temperature 0, as the rest of this skill); one sample per problem.

Sandbox (see sandbox.py): Docker (`--network none`, read-only, no capabilities, uid 65534, 1 GB,
1 CPU, 128 pids) where a daemon is reachable, else process mode (allowlisted env, uid 65534 when
root, rlimits, killpg on timeout). LCB's 6 s per-test timeout, stop at the first failing test.
"""
import argparse
import concurrent.futures as cf
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sandbox  # noqa: E402
from lcb_sandbox import IMPORT_STRING  # noqa: E402  (same prelude LCB prepends)

SYSTEM_MESSAGE_GENERIC = "You are an expert Python programmer. You will be given a question (problem specification) and will generate a correct Python program that matches the specification and passes all tests."
FORMATTING_MESSAGE_WITH_STARTER_CODE = "You will use the following starter code to write the solution to the problem and enclose your code within delimiters."
FORMATTING_WITHOUT_STARTER_CODE = "Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on the sample inputs). Enclose your code within delimiters as follows. Ensure that when the python program runs, it reads the inputs, runs the algorithm and writes output to STDOUT."
IMAGE = "python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14"
TEST_TIMEOUT = 6  # seconds per test, LCB default
THINK_RE = re.compile(r"^\s*<think>(.*?)</think>", re.S)


class Fatal(Exception):
    """The server rejects the request itself (e.g. the chat template rejects the reasoning effort)."""


class ServerDown(Exception):
    pass


def build_messages(p):
    prompt = f"### Question:\n{p['question_content']}\n\n"
    if p["starter_code"]:
        prompt += f"### Format: {FORMATTING_MESSAGE_WITH_STARTER_CODE}\n"
        prompt += f"```python\n{p['starter_code']}\n```\n\n"
    else:
        prompt += f"### Format: {FORMATTING_WITHOUT_STARTER_CODE}\n"
        prompt += "```python\n# YOUR CODE HERE\n```\n\n"
    prompt += "### Answer: (use the provided format with backticks)\n\n"
    return [{"role": "system", "content": SYSTEM_MESSAGE_GENERIC}, {"role": "user", "content": prompt}]


def extract_code(text):
    lines = text.split("\n")
    idx = [i for i, ln in enumerate(lines) if "```" in ln]
    if len(idx) < 2:
        return ""
    return "\n".join(lines[idx[-2] + 1: idx[-1]])


# ---------------------------------------------------------------- grading
def _job_files(p, code):
    tests = p["public_tests"] + p["private_tests"]
    job = {"fn_name": p["fn_name"], "timeout": TEST_TIMEOUT, "tests": tests}
    return tests, {"job.json": json.dumps(job), "prelude_solution.py": IMPORT_STRING + "\n" + code,
                   "lcb_sandbox.py": open(os.path.join(HERE, "lcb_sandbox.py")).read()}


def grade(p, code, info):
    if not code.strip():
        return {"passed": False, "error": "no_code", "n_run": 0}
    tests, files = _job_files(p, code)
    budget = (TEST_TIMEOUT + 1) * (len(tests) + 1) + 60
    work = tempfile.mkdtemp(prefix="lcb-")
    try:
        os.chmod(work, 0o755)
        job = os.path.join(work, "job")
        scratch = os.path.join(work, "scratch")
        os.mkdir(job, 0o755)
        os.mkdir(scratch, 0o700)
        for fn, data in files.items():
            with open(os.path.join(job, fn), "w") as f:
                f.write(data)
            os.chmod(os.path.join(job, fn), 0o644)
        if info["mode"] == "docker":
            name = f"lcb-{uuid.uuid4().hex[:12]}"
            cmd = ["docker", "--context", "default", "run", "--rm", "--name", name,
                   "--network", "none", "--memory", "1g", "--memory-swap", "1g", "--cpus", "1",
                   "--pids-limit", "128", "--read-only", "--tmpfs", "/tmp:rw,size=128m",
                   "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--user", "65534:65534",
                   "-e", "PYTHONDONTWRITEBYTECODE=1", "-v", f"{job}:/w:ro", IMAGE,
                   "python3", "-I", "/w/lcb_sandbox.py", "/w", "/tmp"]
            try:
                r = subprocess.run(cmd, capture_output=True, timeout=budget)
            except subprocess.TimeoutExpired:
                subprocess.run(["docker", "--context", "default", "kill", name], capture_output=True)
                return {"passed": False, "error": "timeout", "n_run": 0}
        else:
            sandbox.give_to_nobody(scratch, info)
            limits = dict(mem_mb=2048, cpu_s=budget, nproc=512, fsize_mb=128, nofile=256)
            try:
                r = sandbox.run([sys.executable, "-I", os.path.join(job, "lcb_sandbox.py"), job, scratch], info,
                                home=scratch, timeout=budget, limits=limits, capture_output=True, cwd=scratch)
            except subprocess.TimeoutExpired:
                return {"passed": False, "error": "timeout", "n_run": 0}
        out = r.stdout.decode(errors="replace")
        m = [ln for ln in out.splitlines() if ln.startswith("LCB_RESULT ")]
        if not m:
            return {"passed": False, "error": "sandbox_error",
                    "detail": f"exit {r.returncode}: {r.stderr.decode(errors='replace')[-400:]}"}
        return json.loads(m[-1][len("LCB_RESULT "):])
    finally:
        shutil.rmtree(work, ignore_errors=True)


def ensure_image(info):
    if info["mode"] != "docker":
        return
    d = ["docker", "--context", "default"]
    if subprocess.run(d + ["image", "inspect", IMAGE], capture_output=True).returncode != 0:
        print(f"[lcb] pulling {IMAGE}", flush=True)
        subprocess.run(d + ["pull", IMAGE], check=True)


# ---------------------------------------------------------------- generation
def chat(a, messages, dead):
    body = {"messages": messages, "max_tokens": a.max_tokens, "temperature": a.temperature, "top_p": a.top_p,
            "top_k": a.top_k, "seed": a.seed, "stream": False}
    if a.effort and a.effort != "none":
        body["chat_template_kwargs"] = {"reasoning_effort": a.effort}
    url = a.base.rstrip("/") + "/v1/chat/completions"
    headers = {"Content-Type": "application/json", "User-Agent": "model-variant-compare/1"}
    if os.environ.get("LLAMA_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["LLAMA_API_KEY"]
    last = None
    for attempt in range(3):
        if dead.is_set():
            raise ServerDown("server down")
        try:
            req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
            with urllib.request.urlopen(req, timeout=a.request_timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            msg = e.read()[:600].decode(errors="replace")
            if e.code < 500 or "template" in msg.lower() or "reasoning_effort" in msg:
                raise Fatal(f"HTTP {e.code}: {msg}")
            last = e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last = e
            reason = getattr(e, "reason", e)
            if isinstance(reason, ConnectionRefusedError) or isinstance(e, ConnectionRefusedError):
                time.sleep(5)
                try:
                    urllib.request.urlopen(a.base.rstrip("/") + "/health", timeout=10)
                except Exception:
                    dead.set()
                    raise ServerDown("llama-server is not answering /health")
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"request failed: {last!r}")


def solve(a, p, info, grade_sem, dead):
    t0 = time.time()
    resp = chat(a, build_messages(p), dead)
    secs = time.time() - t0
    ch = resp["choices"][0]
    msg = ch.get("message") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    m = THINK_RE.match(content)
    if m and not reasoning:  # template left <think> inline
        reasoning, content = m.group(1), content[m.end():]
    usage = resp.get("usage") or {}
    finish = ch.get("finish_reason")
    code = extract_code(content)
    if a.no_grade:
        g = {"passed": None, "error": "not_graded"}
    elif finish == "length":  # cut by the token cap: counts as failed, not graded
        g = {"passed": False, "error": "truncated", "n_run": 0}
    else:
        with grade_sem:
            g = grade(p, code, info)
    return {"id": p["question_id"], "finish": finish, "completion_tokens": usage.get("completion_tokens"),
            "prompt_tokens": usage.get("prompt_tokens"), "reasoning_chars": len(reasoning),
            "seconds": round(secs, 1), "grade": g, "content": content, "code": code}


# ---------------------------------------------------------------- files
def load_outputs(path):
    rows = {}
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                rows[r["id"]] = r  # last row per id wins (regrade appends nothing; rewrite instead)
    return rows


def write_labels(problems, outputs, path):
    n_missing = 0
    with open(path + ".tmp", "w") as f:
        for p in sorted(problems, key=lambda p: p["question_id"]):
            o = outputs.get(p["question_id"])
            base = {"id": p["question_id"], "bench": "lcb", "difficulty": p["difficulty"], "platform": p["platform"]}
            if o is None:
                n_missing += 1
                row = {**base, "passed": False, "finish": "missing", "completion_tokens": None,
                       "reasoning_chars": None, "error": "missing", "n_run": 0, "n_tests": None}
            else:
                g = o["grade"]
                row = {**base, "passed": g.get("passed"), "finish": o["finish"],
                       "completion_tokens": o["completion_tokens"], "reasoning_chars": o["reasoning_chars"],
                       "error": g.get("error"), "n_run": g.get("n_run"), "n_tests": g.get("n_tests")}
            f.write(json.dumps(row) + "\n")
    os.replace(path + ".tmp", path)
    return n_missing


def summary(labels_path):
    rows = [json.loads(line) for line in open(labels_path)]
    n = len(rows)
    ok = sum(r["passed"] is True for r in rows)
    by = {}
    for r in rows:
        if not r["passed"]:
            by[r["error"]] = by.get(r["error"], 0) + 1
    toks = [r["completion_tokens"] for r in rows if r["completion_tokens"] is not None]
    return f"{ok}/{n} passed; failures {by}; completion tokens {sum(toks)} (mean {sum(toks) / max(len(toks), 1):.0f})"


def select(a):
    data = json.load(open(a.problems))
    problems = data["problems"]
    if a.only:
        want = set(a.only.split(","))
        problems = [p for p in problems if p["question_id"] in want]
    if a.limit:
        problems = problems[: a.limit]
    return problems


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "regrade", "grade-file"])
    ap.add_argument("problems")
    ap.add_argument("outputs", help="OUTPUTS.jsonl (run/regrade) or SOLUTIONS.json (grade-file)")
    ap.add_argument("labels", nargs="?")
    ap.add_argument("--base", default=os.environ.get("BASE_URL", "http://127.0.0.1:8080"))
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--effort", default=None, help="chat_template_kwargs.reasoning_effort; none = not sent")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--grade-parallel", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--limit", type=int, help="only the first N problems (smoke tests)")
    ap.add_argument("--only", help="comma-separated question_ids")
    ap.add_argument("--request-timeout", type=int, default=7200)
    ap.add_argument("--sandbox", default=os.environ.get("CAP_SANDBOX", "auto"), choices=["auto", "docker", "process"])
    ap.add_argument("--allow-same-user", action="store_true", default=os.environ.get("CAP_ALLOW_SAME_USER") == "1")
    ap.add_argument("--no-grade", action="store_true", help="generate only; grade later with `regrade`")
    a = ap.parse_args()

    problems = select(a)
    info = None if a.no_grade else sandbox.pick(a.sandbox, a.allow_same_user)
    if info:
        print(f"[lcb] sandbox: {json.dumps(info)}", flush=True)
        ensure_image(info)

    if a.cmd == "grade-file":
        sols = json.load(open(a.outputs))
        byid = {p["question_id"]: p for p in json.load(open(a.problems))["problems"]}
        for qid, code in sols.items():
            g = grade(byid[qid.split("#")[0]], code, info)
            print(qid, json.dumps({k: v for k, v in g.items() if k != "detail"}), flush=True)
        return
    if not a.labels:
        sys.exit("need LABELS.jsonl")

    if a.cmd == "regrade":
        outs = load_outputs(a.outputs)
        byid = {p["question_id"]: p for p in problems}
        sem = threading.Semaphore(a.grade_parallel)

        def rg(o):
            if o["finish"] == "length":
                return o
            with sem:
                o["grade"] = grade(byid[o["id"]], o.get("code") or "", info)
            return o
        with cf.ThreadPoolExecutor(a.grade_parallel) as ex:
            outs = {o["id"]: o for o in ex.map(rg, [o for o in outs.values() if o["id"] in byid])}
        with open(a.outputs + ".tmp", "w", encoding="utf-8") as f:
            for o in outs.values():
                f.write(json.dumps(o, ensure_ascii=False) + "\n")
        os.replace(a.outputs + ".tmp", a.outputs)
        miss = write_labels(problems, outs, a.labels)
        print(f"[lcb] regraded: {summary(a.labels)}")
        sys.exit(3 if miss else 0)

    os.makedirs(os.path.dirname(os.path.abspath(a.outputs)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.labels)), exist_ok=True)
    outs = load_outputs(a.outputs)
    todo = [p for p in problems if p["question_id"] not in outs]
    print(f"[lcb] {len(problems) - len(todo)} done, {len(todo)} to run, parallel {a.parallel}", flush=True)
    lock, sem, dead = threading.Lock(), threading.Semaphore(a.grade_parallel), threading.Event()
    failures, fatal, t0, toks = 0, None, time.time(), 0
    with open(a.outputs, "a", encoding="utf-8") as fo, cf.ThreadPoolExecutor(a.parallel) as ex:
        futs = {ex.submit(solve, a, p, info, sem, dead): p for p in todo}
        for i, fut in enumerate(cf.as_completed(futs), 1):
            p = futs[fut]
            try:
                r = fut.result()
            except Fatal as e:
                fatal = e
                dead.set()  # stop the others quickly
                continue
            except Exception as e:  # not stored -> retried next run
                failures += 1
                if not isinstance(e, ServerDown):
                    print(f"[lcb] ERR {p['question_id']}: {e!r}", flush=True)
                continue
            with lock:
                outs[r["id"]] = r
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
                fo.flush()
                toks += r["completion_tokens"] or 0
            g = r["grade"]
            print(f"[lcb] {i}/{len(todo)} {p['question_id']:>10} {p['difficulty']:<6} "
                  f"{'PASS' if g['passed'] else ('----' if g['passed'] is None else 'fail')} {g.get('error') or '':<14} "
                  f"tok={r['completion_tokens']} fin={r['finish']} {r['seconds']}s  "
                  f"[{toks / max(time.time() - t0, 1):.0f} tok/s aggregate]", flush=True)
    miss = write_labels(problems, outs, a.labels)
    print(f"[lcb] {summary(a.labels)} in {time.time() - t0:.0f}s -> {a.labels}", flush=True)
    if fatal:
        print(f"[lcb] FATAL: the server rejected the request: {fatal}\n"
              "  If it names the template or reasoning_effort, the chat template does not accept this effort "
              "value: set CAP_EFFORT to one it accepts (e.g. medium) or to none.", flush=True)
        sys.exit(2)
    if dead.is_set():
        print("[lcb] llama-server went down during the run; rerun to resume", flush=True)
        sys.exit(4)
    if miss:
        print(f"[lcb] {miss} problems without a reply ({failures} request errors); rerun to retry", flush=True)
        sys.exit(3)


if __name__ == "__main__":
    main()
