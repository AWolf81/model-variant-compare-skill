#!/usr/bin/env python3
"""Diff two GGUF models over HTTP range requests (no full download), or local files.

usage: gguf_diff.py A B [--meta-only] [--sample-kib 16] [--full NAME,NAME...|changed] [--json out.json]

A and B are comma-separated lists of shard URLs or local paths, e.g.
  https://huggingface.co/ORG/REPO/resolve/<commit>/model-00001-of-00002.gguf,https://.../model-00002-of-00002.gguf
Pin the commit in the URL. HF_TOKEN (env) is sent if set, for gated repos.

Prints:
  - metadata keys that differ (long strings such as the chat template are compared by hash)
  - tensors only in A / only in B, and tensors whose shape or type differ
  - screen: for every common tensor, three samples (start, middle, end; --sample-kib each) compared
    byte for byte -> "identical in samples" or "differs". A sample screen can miss a change confined to
    unsampled bytes; confirm a "no change" claim with --full on a few tensors or a local full hash.
  - --full: whole tensors read and compared; for F32/F16/BF16 also ||B−A||/||A|| and the share of
    changed elements. "--full changed" does this for every tensor the screen flagged.
Typical cost: a few hundred MB for a 30B model screen, versus tens of GB for a download.
"""
import argparse
import hashlib
import json
import os
import re
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

SC = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
# bytes per block and elements per block for ggml types (enough for size computation)
TYPE_SIZE = {0: (4, 1), 1: (2, 1), 30: (2, 1), 2: (18, 32), 3: (20, 32), 6: (22, 32), 7: (24, 32), 8: (34, 32),
             9: (36, 32), 10: (84, 256), 11: (110, 256), 12: (144, 256), 13: (176, 256), 14: (210, 256),
             15: (292, 256), 16: (66, 256), 17: (74, 256), 18: (98, 256), 19: (50, 256), 20: (18, 32),
             21: (110, 256), 22: (82, 256), 23: (136, 256), 24: (1, 1), 25: (2, 1), 26: (4, 1), 27: (8, 1),
             28: (8, 1), 29: (56, 256), 34: (54, 256), 35: (66, 256), 39: (17, 32)}
TOKEN = os.environ.get("HF_TOKEN")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


_CDN = {}


def cdn(src):
    """Resolve a huggingface.co/.../resolve/... URL to its CDN URL once. Thousands of range requests
    against the resolver hit HF's rate limit (HTTP 429); the signed CDN URL does not."""
    if src in _CDN:
        return _CDN[src]
    h = {"User-Agent": "model-variant-compare/1"}
    if TOKEN:
        h["Authorization"] = f"Bearer {TOKEN}"
    url = src
    try:
        urllib.request.build_opener(_NoRedirect).open(urllib.request.Request(src, headers=h, method="HEAD"),
                                                      timeout=60)
    except urllib.error.HTTPError as e:
        if e.code in (301, 302, 303, 307, 308) and e.headers.get("Location"):
            url = urllib.parse.urljoin(src, e.headers["Location"])
        else:
            raise
    _CDN[src] = url
    return url


def read(src, a, b):
    if not re.match(r"https?://", src):
        with open(src, "rb") as f:
            f.seek(a)
            return f.read(b - a)
    url = cdn(src)
    h = {"Range": f"bytes={a}-{b - 1}", "User-Agent": "model-variant-compare/1"}
    if TOKEN and url.startswith("https://huggingface.co"):
        h["Authorization"] = f"Bearer {TOKEN}"
    for attempt in range(6):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=60 if b - a < (8 << 20) else 900).read()
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == 5:
                raise
            time.sleep(int(e.headers.get("Retry-After") or 10 * (attempt + 1)))
        except OSError:
            if attempt == 5:
                raise
            time.sleep(3)


def header(src):
    buf = read(src, 0, 64 << 20)
    p = [0]

    def rd(f):
        v = struct.unpack_from("<" + f, buf, p[0])
        p[0] += struct.calcsize("<" + f)
        return v[0]

    def s():
        n = rd("Q")
        v = buf[p[0]:p[0] + n].decode("utf-8", "replace")
        p[0] += n
        return v

    def val(t):
        if t in SC:
            return rd(SC[t])
        if t == 8:
            return s()
        if t == 9:
            at, n = rd("I"), rd("Q")
            xs = [val(at) for _ in range(n)]
            return hashlib.sha256(json.dumps(xs).encode()).hexdigest()[:16] + f" <array {n}>" if n > 64 else xs
        raise ValueError(f"unknown gguf value type {t}")

    if buf[:4] != b"GGUF":
        sys.exit(f"not a GGUF file: {src}")
    p[0] = 4
    rd("I")
    nt, nkv = rd("Q"), rd("Q")
    meta = {}
    for _ in range(nkv):
        k = s()
        v = val(rd("I"))
        if isinstance(v, str) and len(v) > 200:
            v = "sha256:" + hashlib.sha256(v.encode()).hexdigest()[:16] + f" <{len(v)} chars>"
        meta[k] = v
    tens = {}
    for _ in range(nt):
        n = s()
        nd = rd("I")
        dims = [rd("Q") for _ in range(nd)]
        t = rd("I")
        off = rd("Q")
        tens[n] = (dims, t, off)
    align = meta.get("general.alignment", 32)
    start = (p[0] + align - 1) // align * align
    return meta, tens, start


def model(srcs):
    meta, tens = {}, {}
    for u in srcs:
        m, t, st = header(u)
        meta.update({k: v for k, v in m.items() if not k.startswith("split.")})
        for n, (d, ty, off) in t.items():
            tens[n] = dict(src=u, dims=d, type=ty, off=st + off)
    return meta, tens


def nbytes(t):
    n = 1
    for d in t["dims"]:
        n *= d
    bs, be = TYPE_SIZE.get(t["type"], (None, None))
    if bs is None:
        raise ValueError(f"unknown ggml type {t['type']}")
    return n // be * bs


def samples(t, kib):
    size, k = nbytes(t), kib << 10
    if size <= 3 * k:
        return [read(t["src"], t["off"], t["off"] + size)]
    mid = t["off"] + size // 2
    return [read(t["src"], t["off"], t["off"] + k), read(t["src"], mid, mid + k),
            read(t["src"], t["off"] + size - k, t["off"] + size)]


def full(ta, tb):
    import numpy as np
    xa = read(ta["src"], ta["off"], ta["off"] + nbytes(ta))
    xb = read(tb["src"], tb["off"], tb["off"] + nbytes(tb))
    r = {"identical": xa == xb}
    if not r["identical"] and ta["type"] == tb["type"] and ta["type"] in (0, 1, 30):
        if ta["type"] == 0:
            fa, fb = np.frombuffer(xa, np.float32), np.frombuffer(xb, np.float32)
        elif ta["type"] == 1:
            fa, fb = np.frombuffer(xa, np.float16).astype(np.float32), np.frombuffer(xb, np.float16).astype(np.float32)
        else:
            fa = (np.frombuffer(xa, np.uint16).astype(np.uint32) << 16).view(np.float32)
            fb = (np.frombuffer(xb, np.uint16).astype(np.uint32) << 16).view(np.float32)
        d = fb - fa
        r["rel_change"] = float(np.linalg.norm(d) / np.linalg.norm(fa))
        r["changed_elems"] = float(np.mean(d != 0))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--meta-only", action="store_true")
    ap.add_argument("--sample-kib", type=int, default=16)
    ap.add_argument("--full", default="")
    ap.add_argument("--parallel", type=int, default=32)
    ap.add_argument("--json")
    a = ap.parse_args()
    ma, ta = model(a.a.split(","))
    mb, tb = model(a.b.split(","))
    out = {"meta_only_a": sorted(set(ma) - set(mb)), "meta_only_b": sorted(set(mb) - set(ma)),
           "meta_differs": {k: [ma[k], mb[k]] for k in sorted(set(ma) & set(mb)) if ma[k] != mb[k]}}
    print("metadata only in A:", out["meta_only_a"])
    print("metadata only in B:", out["meta_only_b"])
    for k, (x, y) in out["meta_differs"].items():
        print(f"  differs {k}: A={str(x)[:90]} | B={str(y)[:90]}")
    common = sorted(set(ta) & set(tb))
    out.update(tensors_a=len(ta), tensors_b=len(tb), only_a=sorted(set(ta) - set(tb)), only_b=sorted(set(tb) - set(ta)),
               shape_or_type_differs=[n for n in common if (ta[n]["dims"], ta[n]["type"]) != (tb[n]["dims"], tb[n]["type"])])
    print(f"tensors A {len(ta)}, B {len(tb)}, only A {len(out['only_a'])}, only B {len(out['only_b'])}, "
          f"shape/type differs {len(out['shape_or_type_differs'])}")
    if a.meta_only:
        if a.json:
            json.dump(out, open(a.json, "w"), indent=1, default=str)
        return

    same_kind = [n for n in common if n not in out["shape_or_type_differs"]]
    done = [0]

    def screen(n):
        r = samples(ta[n], a.sample_kib) != samples(tb[n], a.sample_kib)
        done[0] += 1
        if done[0] % 100 == 0:
            print(f"  screened {done[0]}/{len(same_kind)}", flush=True)
        return r

    with ThreadPoolExecutor(a.parallel) as ex:
        flags = list(ex.map(screen, same_kind))
    changed = [n for n, f in zip(same_kind, flags) if f]
    out["screen_changed"] = changed
    print(f"screen: {len(changed)} of {len(same_kind)} comparable tensors differ in samples "
          f"({a.sample_kib} KiB x3 each)")
    for n in changed:
        print("  ", n)

    names = changed if a.full == "changed" else [x for x in a.full.split(",") if x]
    out["full"] = {}
    for n in names:
        r = full(ta[n], tb[n])
        out["full"][n] = r
        extra = f" rel_change {r['rel_change']:.5f}, changed elems {r['changed_elems']:.1%}" if "rel_change" in r else ""
        print(f"full {n}: identical={r['identical']}{extra}")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
