#!/usr/bin/env python3
"""run.lock.json: everything that determines a run's numbers, so it can be repeated and checked.

usage:
  lockfile.py verify DIR --files F1,F2,... [--sha256 H1[,H2...]]
      Hashes the downloaded files once (cached in DIR/.sha256-cache.json, keyed by size and mtime, so
      `write` does not hash 100+ GB a second time) and checks them: --sha256 values against the files in
      order, and DIR/SHA256SUMS (if the repo ships one) against every file it lists. Exit 1 on a missing
      file or any mismatch. pod_run.sh calls this for every model it downloads.
  lockfile.py write OUT.json --workspace /workspace [--model a=PATH ...] [--judge PATH] [--judge2 PATH]
                    [--template a=PATH ...] [--scripts DIR ...] [--llama-server PATH] [--prompts DIR]
                    [--capability DIR] [--compare-with SRC.json [--allow-models]]
      Records: the run's env knobs (the variables pod_run.sh reads), sha256 of every model file (give
      --model a=... once per shard of a split GGUF: the shards are stored as model:a, model:a.1, ...),
      judge files, chat-template override files, every file under each --scripts DIR, the llama-server
      binary sha256 + --version, prompt files sha256 (+ SOURCES.json), and, as environment (not inputs),
      GPU name and driver, kernel and python version. --capability DIR (pod_run.sh passes it only when
      CAPABILITY is on) adds the capability pack's data files and its SOURCES.json.
      --compare-with SRC (a replay): refuses to write OUT if it is SRC, then compares SRC with OUT.
  lockfile.py compare A.json B.json [--allow-models]
      Lists every difference. Exit 1 if an input differs (models, judges, scripts, templates, binary,
      prompts, knobs); with --allow-models the model fields may differ. Machine fields (GPU, driver,
      kernel, python) are reported as environment and never fail: a replay on another host is allowed and
      the report says what differed. A lock written before scripts were recorded (schema 1) is compared
      on what it has; the script hashes are reported as unverified.
  lockfile.py env LOCK.json
      Prints `export VAR=value` lines that make pod_run.sh repeat the locked run
      (pod_run.sh does this itself when REPLAY=LOCK.json is set).
"""
import argparse
import datetime
import hashlib
import json
import os
import platform
import shlex
import subprocess
import sys

SCHEMA = 2
# The variables pod_run.sh reads. A replay sets exactly these.
ENV_KEYS = ["A_REPO", "A_REV", "A_FILES", "A_SHA256", "A_TEMPLATE_FILE",
            "B_REPO", "B_REV", "B_FILES", "B_SHA256", "B_TEMPLATE_FILE",
            "C_REPO", "C_REV", "C_FILES", "C_SHA256", "C_TEMPLATE_FILE",
            "LCPP", "EFFORT", "CTX", "NP", "MAX_TOKENS", "GSM_N", "GSM_MAX_TOKENS", "TESTS", "NOISE",
            "GUARD_REPO", "GUARD_REV", "GUARD_FILE", "GUARD_SHA256", "EXTRA_ARGS",
            # second judge (recorded only when on; JUDGE2=0 is treated as unset, like CAPABILITY=off)
            "JUDGE2", "JUDGE2_REPO", "JUDGE2_REV", "JUDGE2_FILE", "JUDGE2_SHA256", "JUDGE2_EFFORT",
            # capability pack (recorded only when set; CAPABILITY=off is treated as unset, so a lock of
            # a run without the pack is identical to one written before the pack existed)
            "CAPABILITY", "CAP_BENCHES", "CAP_TBENCH", "CAP_GSM_N", "CAP_LCB_SET", "CAP_NP", "CAP_CTX",
            "CAP_MAX_TOKENS", "CAP_EFFORT", "CAP_TEMPERATURE", "CAP_LIMIT", "CAP_SANDBOX", "CAP_SERVER_ARGS",
            "AIDER_KEYWORDS", "TBENCH_TASKS", "TBENCH_TIMEOUT_MULT", "TBENCH_CONCURRENT"]
OFF_VALUES = {"CAPABILITY": "off", "JUDGE2": "0"}
# What a schema-1 lock (written before this knob existed) implicitly ran with (gsm8k.py's default).
SCHEMA1_IMPLIED_ENV = {"GSM_MAX_TOKENS": "8192"}
SCHEMA2_ONLY = ("scripts.", "templates.")
MODEL_PREFIXES = ("A_", "B_", "C_", "model:")
ENVIRONMENT_PREFIXES = ("machine.",)
IGNORE = ("created_utc", "schema")
CACHE = ".sha256-cache.json"


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def sha256_cached(path):
    """sha256 of a file, reusing DIR/.sha256-cache.json when size and mtime still match."""
    d, name = os.path.split(os.path.abspath(path))
    cpath = os.path.join(d, CACHE)
    st = os.stat(path)
    try:
        cache = json.load(open(cpath))
    except (OSError, ValueError):
        cache = {}
    e = cache.get(name)
    if e and e.get("bytes") == st.st_size and e.get("mtime_ns") == st.st_mtime_ns:
        return e["sha256"]
    h = sha256(path)
    cache[name] = {"sha256": h, "bytes": st.st_size, "mtime_ns": st.st_mtime_ns}
    try:
        tmp = cpath + f".{os.getpid()}"
        json.dump(cache, open(tmp, "w"), indent=1)
        os.replace(tmp, cpath)
    except OSError:  # read-only dir: no cache, still correct
        pass
    return h


def read_sha256sums(path):
    out = {}
    for line in open(path):
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and len(parts[0]) == 64:
            out[parts[1].lstrip("*").removeprefix("./")] = parts[0].lower()
    return out


def verify(a):
    files = [f for f in a.files.split(",") if f]
    expected = [h.lower() for h in (a.sha256 or "").split(",") if h]
    sums_path = os.path.join(a.dir, "SHA256SUMS")
    sums = read_sha256sums(sums_path) if os.path.exists(sums_path) else {}
    bad = 0
    for i, f in enumerate(files):
        p = os.path.join(a.dir, f)
        if not os.path.isfile(p):
            print(f"[verify] MISSING {p}")
            bad += 1
            continue
        h = sha256_cached(p)
        checks = []
        if i < len(expected):
            checks.append(("pinned", expected[i]))
        if f in sums:
            checks.append(("SHA256SUMS", sums[f]))
        if not checks:
            print(f"[verify] recorded {h}  {f} (no expected hash: pin it with *_SHA256)")
            continue
        for src, want in checks:
            ok = h == want
            bad += not ok
            print(f"[verify] {'OK' if ok else 'MISMATCH'} ({src}) {f}" + ("" if ok else f": got {h}, want {want}"))
    if bad:
        sys.exit(f"[verify] {bad} problem(s) in {a.dir}")


def run(cmd):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        return (p.stdout + p.stderr).strip()
    except Exception as e:  # tool missing on this machine
        return f"unavailable: {e}"


def hash_tree(d):
    base = os.path.basename(os.path.normpath(d))
    out = {}
    for root, dirs, files in os.walk(d):
        dirs[:] = sorted(x for x in dirs if x != "__pycache__" and not x.startswith("."))
        for f in sorted(files):
            if f.endswith((".pyc", ".pyo")) or f.startswith("."):
                continue
            p = os.path.join(root, f)
            out[os.path.join(base, os.path.relpath(p, d))] = sha256(p)
    return out


def write(a):
    if a.compare_with and os.path.exists(a.out) and os.path.samefile(a.out, a.compare_with):
        sys.exit(f"[lock] refusing to overwrite {a.out}: it is the lock being replayed")
    env = {k: os.environ[k] for k in ENV_KEYS if os.environ.get(k)}
    for k, off in OFF_VALUES.items():
        if env.get(k) == off:
            del env[k]
    lock = {"schema": SCHEMA, "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "env": env, "files": {}}
    shards = {}
    for spec in a.model or []:
        name, path = spec.split("=", 1)
        k = shards[name] = shards.get(name, -1) + 1
        key = f"model:{name}" if k == 0 else f"model:{name}.{k}"
        lock["files"][key] = {"path": os.path.basename(path), "sha256": sha256_cached(path),
                              "bytes": os.path.getsize(path)}
    if a.judge:
        lock["files"]["judge"] = {"path": os.path.basename(a.judge), "sha256": sha256_cached(a.judge)}
    if a.judge2:
        lock["files"]["judge2"] = {"path": os.path.basename(a.judge2), "sha256": sha256_cached(a.judge2)}
    for spec in a.template or []:
        name, path = spec.split("=", 1)
        lock.setdefault("templates", {})[name] = {"path": os.path.basename(path), "sha256": sha256(path)}
    for d in a.scripts or []:
        lock.setdefault("scripts", {}).update(hash_tree(d))
    if a.llama_server:
        lock["llama"] = {"binary_sha256": sha256(a.llama_server),
                         "version": run([a.llama_server, "--version"])[-400:]}
    if a.prompts:
        lock["prompts"] = {f: sha256(os.path.join(a.prompts, f)) for f in sorted(os.listdir(a.prompts))
                           if f.endswith(".jsonl")}
        src = os.path.join(a.prompts, "SOURCES.json")
        if os.path.exists(src):
            lock["prompt_sources"] = {k: {"url": v["url"], "sha256": v["sha256"]}
                                      for k, v in json.load(open(src))["sources"].items()}
    if a.capability:
        d = a.capability
        lock["capability"] = {"files": {f: sha256(os.path.join(d, f)) for f in sorted(os.listdir(d))
                                        if f.endswith((".json", ".jsonl")) and f != "SOURCES.json"}}
        src = os.path.join(d, "SOURCES.json")
        if os.path.exists(src):
            lock["capability"]["sources"] = json.load(open(src))
    # Environment, not inputs: recorded so a report can name it, never a reason to refuse a replay.
    gpu = run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])
    lock["machine"] = {"gpu": gpu, "python": platform.python_version(), "os": platform.platform()}
    json.dump(lock, open(a.out, "w"), indent=1, sort_keys=True)
    print(f"[lock] wrote {a.out}")
    if a.compare_with:
        a.a, a.b = a.compare_with, a.out
        compare(a)


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


def load_flat(path):
    lock = json.load(open(path))
    flat = flatten(lock)
    implied = dict(OFF_VALUES, **(SCHEMA1_IMPLIED_ENV if lock.get("schema", 1) < 2 else {}))
    for k, v in implied.items():
        flat.setdefault(f"env.{k}", v)
    return lock.get("schema", 1), flat


def compare(a):
    (sx, x), (sy, y) = load_flat(a.a), load_flat(a.b)
    old = min(sx, sy) < 2
    diffs, envdiffs, unverified = [], [], []
    for k in sorted(set(x) | set(y)):
        if k.endswith(IGNORE) or x.get(k) == y.get(k):
            continue
        if k.startswith(ENVIRONMENT_PREFIXES):
            envdiffs.append((k, x.get(k), y.get(k)))
            continue
        if old and k.startswith(SCHEMA2_ONLY) and (k not in x or k not in y):
            unverified.append(k)
            continue
        leaf = k.split(".", 1)[1] if k.startswith(("env.", "files.")) else k
        diffs.append((k, x.get(k), y.get(k), leaf.startswith(MODEL_PREFIXES)))
    blocking = [d for d in diffs if not (a.allow_models and d[3])]
    for k, u, v, m in diffs:
        tag = "model (allowed)" if (m and a.allow_models) else "DIFFERS"
        print(f"{tag:16} {k}: {str(u)[:70]} | {str(v)[:70]}")
    for k, u, v in envdiffs:
        print(f"{'environment':16} {k}: {str(u)[:70]} | {str(v)[:70]}")
    if unverified:
        print(f"[lock] {len(unverified)} script/template hash(es) not checked: one lock predates them (schema 1)")
    if envdiffs:
        print(f"[lock] {len(envdiffs)} environment difference(s) (GPU, driver, kernel, python): allowed; "
              "name them in the report, they can move results slightly")
    if not diffs:
        print("[lock] identical inputs")
    if blocking:
        print(f"[lock] {len(blocking)} input difference(s): these runs are not comparable as a paired study")
        sys.exit(1)


def env(a):
    lock = json.load(open(a.lock))
    e = dict(lock.get("env", {}))
    if lock.get("schema", 1) < 2:
        for k, v in SCHEMA1_IMPLIED_ENV.items():
            e.setdefault(k, v)
    for k in OFF_VALUES:  # unset in the lock = off in the run; don't let a newer default switch it on
        e.setdefault(k, OFF_VALUES[k])
    for k, v in e.items():
        print(f"export {k}={shlex.quote(v)}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify")
    v.add_argument("dir")
    v.add_argument("--files", required=True)
    v.add_argument("--sha256")
    w = sub.add_parser("write")
    w.add_argument("out")
    w.add_argument("--workspace")
    w.add_argument("--model", action="append")
    w.add_argument("--judge")
    w.add_argument("--judge2")
    w.add_argument("--template", action="append")
    w.add_argument("--scripts", action="append")
    w.add_argument("--llama-server")
    w.add_argument("--prompts")
    w.add_argument("--capability")
    w.add_argument("--compare-with")
    w.add_argument("--allow-models", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--allow-models", action="store_true")
    e = sub.add_parser("env")
    e.add_argument("lock")
    a = ap.parse_args()
    {"verify": verify, "write": write, "compare": compare, "env": env}[a.cmd](a)


if __name__ == "__main__":
    main()
