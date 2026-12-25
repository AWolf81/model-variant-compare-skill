#!/usr/bin/env python3
"""Run model-written code with as little reach as the machine allows. Used by lcb.py and aider_bench.sh.

Two modes, chosen by `pick()` (or forced with --sandbox / CAP_SANDBOX):

docker   Local machines with a Docker daemon: `docker run --network none --read-only --cap-drop ALL
         --user 65534 --memory ...` (lcb.py) or the pinned Aider image (aider_bench.sh). Preferred
         wherever it works.
process  RunPod pods (containers without Docker). Layers, each cheap:
         - environment allowlist: the child gets PATH, LANG, HOME/TMPDIR (a scratch dir) and what the
           caller passes explicitly, nothing else. RunPod puts RUNPOD_API_KEY (pod-scoped), PUBLIC_KEY,
           RUNPOD_* and every template secret (RUNPOD_SECRET_*, HF_TOKEN, ...) into the environment;
           none of it reaches the child.
         - uid/gid 65534 (nobody) via setpriv when started as root, which a pod is. Without this the
           child could read /proc/1/environ, where the container's original environment, including
           RUNPOD_API_KEY, stays readable to root. As nobody it cannot, nor root-only files (~/.ssh,
           ~/.cache/huggingface/token).
         - no_new_privs, a new session (the whole process group is killed on timeout), and rlimits:
           address space, CPU seconds, processes, file size, open files, no core dumps.
         - a network namespace (`unshare -n`) when the host allows it (usually not inside a pod);
           otherwise the child keeps network access. Acceptable on a disposable pod that holds no
           readable secret; recorded as "netns": false in the run's SOURCES.json.
         As a non-root user (a local machine without Docker) process mode cannot drop to another uid,
         so the child could read your home directory; it refuses unless --allow-same-user is given.

usage:
  sandbox.py probe [--sandbox auto|docker|process] [--allow-same-user]   # JSON: the mode that would be used
  sandbox.py exec [--mem MB] [--cpu S] [--nproc N] [--fsize MB] [--setenv K=V ...] [--home DIR]
                  [--allow-same-user] -- CMD ...                     # run CMD in process mode
  sandbox.py selftest [--allow-same-user]                            # show what a child can see
"""
import argparse
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile

NOBODY = 65534
SAFE_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"


def docker_ok():
    if not shutil.which("docker"):
        return False
    try:
        r = subprocess.run(["docker", "--context", "default", "info", "--format", "{{.ServerVersion}}"],
                           capture_output=True, timeout=20)
        return r.returncode == 0
    except Exception:
        return False


def netns_ok():
    """Only as root: `unshare -n` needs CAP_SYS_ADMIN, which most pods (unprivileged containers) lack."""
    if os.geteuid() != 0 or not shutil.which("unshare"):
        return False
    try:
        return subprocess.run(["unshare", "-n", "--", "true"], capture_output=True, timeout=10).returncode == 0
    except Exception:
        return False


def pick(want="auto", allow_same_user=False):
    """-> {"mode": "docker"|"process", "drop_uid": bool, "netns": bool}; exits if nothing safe is available."""
    want = want or "auto"
    if want in ("auto", "docker") and docker_ok():
        return {"mode": "docker", "drop_uid": True, "netns": True}
    if want == "docker":
        sys.exit("[sandbox] --sandbox docker, but no Docker daemon is reachable")
    root = os.geteuid() == 0
    if not root and not allow_same_user:
        sys.exit("[sandbox] process mode as a non-root user would run model code as you (it could read "
                 "your home directory). Use Docker (start the daemon, CAP_SANDBOX=auto|docker), or pass "
                 "--allow-same-user (CAP_ALLOW_SAME_USER=1) on a throwaway machine.")
    if root and not shutil.which("setpriv"):
        sys.exit("[sandbox] root but no setpriv (util-linux) to drop to uid 65534")
    return {"mode": "process", "drop_uid": root, "netns": netns_ok()}


def child_env(home, extra=None):
    env = {"PATH": SAFE_PATH, "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8", "HOME": home, "TMPDIR": home,
           "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1", "PYTHONHASHSEED": "0"}
    env.update(extra or {})
    return env


def wrap(cmd, info):
    pre = []
    if info.get("netns"):
        pre += ["unshare", "-n", "--"]
    if info.get("drop_uid"):
        pre += ["setpriv", f"--reuid={NOBODY}", f"--regid={NOBODY}", "--clear-groups", "--no-new-privs", "--"]
    return pre + list(cmd)


def limiter(mem_mb=2048, cpu_s=120, nproc=512, fsize_mb=256, nofile=256):
    def apply():
        os.setsid()
        for res, val in ((resource.RLIMIT_AS, mem_mb << 20), (resource.RLIMIT_CPU, cpu_s),
                         (resource.RLIMIT_NPROC, nproc), (resource.RLIMIT_FSIZE, fsize_mb << 20),
                         (resource.RLIMIT_NOFILE, nofile), (resource.RLIMIT_CORE, 0)):
            if val:
                resource.setrlimit(res, (val, val))
    return apply


def give_to_nobody(path, info):
    """Make a scratch dir writable for the child (chown when we drop to nobody)."""
    if info.get("drop_uid"):
        for root, dirs, files in os.walk(path):
            os.chown(root, NOBODY, NOBODY)
            for f in files:
                os.chown(os.path.join(root, f), NOBODY, NOBODY)


def run(cmd, info, *, home, extra_env=None, timeout=None, limits=None, capture_output=False, **kw):
    """subprocess.run in process mode; kills the whole session on timeout. Raises TimeoutExpired."""
    if capture_output:
        kw.update(stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    p = subprocess.Popen(wrap(cmd, info), env=child_env(home, extra_env), preexec_fn=limiter(**(limits or {})),
                         close_fds=True, **kw)
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, 9)
        except ProcessLookupError:
            pass
        p.communicate()
        raise
    return subprocess.CompletedProcess(p.args, p.returncode, out, err)


SELFTEST = r'''
import json, os, socket
r = {"uid": os.getuid(), "env_keys": sorted(os.environ)}
try:
    open("/proc/1/environ", "rb").read(); r["proc1_environ"] = "READABLE"
except Exception as e:
    r["proc1_environ"] = "blocked (" + type(e).__name__ + ")"
try:
    s = socket.create_connection(("1.1.1.1", 53), timeout=3); s.close(); r["network"] = "reachable"
except Exception as e:
    r["network"] = "blocked (" + type(e).__name__ + ")"
print(json.dumps(r))
'''


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["probe", "exec", "selftest"])
    ap.add_argument("--sandbox", default=os.environ.get("CAP_SANDBOX", "auto"))
    ap.add_argument("--allow-same-user", action="store_true", default=os.environ.get("CAP_ALLOW_SAME_USER") == "1")
    ap.add_argument("--mem", type=int, default=8192)
    ap.add_argument("--cpu", type=int, default=0, help="CPU seconds (0 = no limit)")
    ap.add_argument("--nproc", type=int, default=1024)
    ap.add_argument("--fsize", type=int, default=1024)
    ap.add_argument("--nofile", type=int, default=4096)
    ap.add_argument("--setenv", action="append", default=[])
    ap.add_argument("--home")
    argv = sys.argv[1:]
    cmd = []
    if "--" in argv:  # everything after the first -- is the command, untouched by argparse
        i = argv.index("--")
        argv, cmd = argv[:i], argv[i + 1:]
    a = ap.parse_args(argv)

    if a.cmd == "probe":
        print(json.dumps(pick(a.sandbox, a.allow_same_user)))
        return
    if a.cmd == "selftest":
        info = pick("process", a.allow_same_user)
        home = tempfile.mkdtemp(prefix="sbx-")
        os.chmod(home, 0o755)
        give_to_nobody(home, info)
        r = run([sys.executable, "-I", "-c", SELFTEST], info, home=home, timeout=30, capture_output=True)
        shutil.rmtree(home, ignore_errors=True)
        res = json.loads(r.stdout.decode().strip().splitlines()[-1])
        leaked = [k for k in res["env_keys"] if k.startswith(("RUNPOD", "HF_", "HUGGING", "OPENAI", "AWS", "GH_", "GITHUB"))
                  or "KEY" in k or "TOKEN" in k or "SECRET" in k or "PASSWORD" in k]
        print(json.dumps({"sandbox": info, **res, "secret_like_env_leaked": leaked}))
        if leaked or (info["drop_uid"] and res["proc1_environ"] == "READABLE"):
            sys.exit(1)
        return
    # exec
    info = pick("process", a.allow_same_user)
    if not cmd:
        sys.exit("exec needs a command after --")
    home = a.home or tempfile.mkdtemp(prefix="sbx-home-")
    os.makedirs(home, exist_ok=True)
    give_to_nobody(home, info)
    extra = dict(kv.split("=", 1) for kv in a.setenv)
    lim = dict(mem_mb=a.mem, cpu_s=a.cpu, nproc=a.nproc, fsize_mb=a.fsize, nofile=a.nofile)
    p = subprocess.Popen(wrap(cmd, info), env=child_env(home, extra), preexec_fn=limiter(**lim), close_fds=True)
    try:
        sys.exit(p.wait())
    except KeyboardInterrupt:
        os.killpg(p.pid, 15)
        sys.exit(130)


if __name__ == "__main__":
    main()
