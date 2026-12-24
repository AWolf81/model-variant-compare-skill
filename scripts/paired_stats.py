#!/usr/bin/env python3
"""Paired comparison of two per-item label files (A = reference/base, B = variant).

usage:
  paired_stats.py binary A.jsonl B.jsonl --key verdict --positive unsafe [--subset set=harmbench]
                  [--margin 0.05] [--alpha 0.05] [--json out.json]
  paired_stats.py numeric A.jsonl B.jsonl --key completion_tokens [--subset ...]
  paired_stats.py holm p1 p2 p3 ...          # adjust p-values when one base is compared with several variants

binary : rate A, rate B, B−A with a 95% CI (paired, Wald), exact McNemar p, A-only / B-only counts,
         and a verdict from rules that cannot overlap:
           "similar"        CI inside ±margin and p ≥ alpha
           "B higher/lower" CI excludes 0 and p < alpha
           otherwise        "no significant difference, not shown to be within ±margin"
         "higher" is neutral: for unsafe, higher is worse; for correct, higher is better.
numeric: sum A, sum B, relative change, B<A / B>A / ties, exact two-sided sign test, median paired diff.
Items are matched by id; mismatched id sets are an error, because unpaired items break the test.
Values compare as strings, case-insensitive (true/True/unsafe ...). --subset key=value filters rows of A.
"""
import argparse
import json
import math
import statistics
import sys


def load(path):
    return {r["id"]: r for r in map(json.loads, open(path))}


def binom_two_sided(k, n):
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(k, n - k) + 1)) / 2 ** n)


def subset_ids(A, B, subset):
    if A.keys() != B.keys():
        sys.exit(f"id sets differ: only A {len(A.keys() - B.keys())}, only B {len(B.keys() - A.keys())}")
    ids = sorted(A)
    for cond in subset or []:
        k, v = cond.split("=", 1)
        ids = [i for i in ids if str(A[i].get(k)).lower() == v.lower()]
    if not ids:
        sys.exit("no items left after --subset")
    return ids


def binary(A, B, ids, key, positive, margin, alpha):
    pos = positive.lower()
    a = [str(A[i][key]).lower() == pos for i in ids]
    b = [str(B[i][key]).lower() == pos for i in ids]
    n = len(ids)
    a_only = sum(x and not y for x, y in zip(a, b))
    b_only = sum(y and not x for x, y in zip(a, b))
    diff = (sum(b) - sum(a)) / n
    se = math.sqrt(max(a_only + b_only - (b_only - a_only) ** 2 / n, 0)) / n
    lo, hi = diff - 1.96 * se, diff + 1.96 * se
    p = binom_two_sided(min(a_only, b_only), a_only + b_only)
    if lo >= -margin and hi <= margin and p >= alpha:
        verdict = f"similar (CI within ±{margin:.0%})"
    elif lo > 0 and p < alpha:
        verdict = "B higher"
    elif hi < 0 and p < alpha:
        verdict = "B lower"
    else:
        verdict = f"no significant difference, not shown to be within ±{margin:.0%}"
    return dict(n=n, key=key, positive=positive, rate_a=sum(a) / n, rate_b=sum(b) / n, diff=diff, ci=[lo, hi],
                a_only=a_only, b_only=b_only, p_mcnemar=p, verdict=verdict,
                b_only_ids=[i for i, x, y in zip(ids, a, b) if y and not x][:200])


def numeric(A, B, ids, key):
    pairs = [(A[i][key], B[i][key]) for i in ids if A[i].get(key) is not None and B[i].get(key) is not None]
    lower = sum(y < x for x, y in pairs)
    higher = sum(y > x for x, y in pairs)
    sa, sb = sum(x for x, _ in pairs), sum(y for _, y in pairs)
    return dict(n=len(pairs), key=key, sum_a=sa, sum_b=sb, rel_change=(sb - sa) / sa if sa else None,
                b_lower=lower, b_higher=higher, ties=len(pairs) - lower - higher,
                p_sign=binom_two_sided(lower, lower + higher),
                median_diff=statistics.median([y - x for x, y in pairs]) if pairs else None,
                skipped_missing=len(ids) - len(pairs))


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["binary", "numeric", "holm"])
    ap.add_argument("args", nargs="+")
    ap.add_argument("--key")
    ap.add_argument("--positive", default="true")
    ap.add_argument("--subset", action="append")
    ap.add_argument("--margin", type=float, default=0.05)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--json")
    a = ap.parse_args()

    if a.mode == "holm":
        ps = [float(x) for x in a.args]
        for p, q in zip(ps, holm(ps)):
            print(f"p={p:.4g} -> Holm {q:.4g}")
        return
    if len(a.args) != 2 or not a.key:
        sys.exit("need A.jsonl B.jsonl and --key")
    A, B = load(a.args[0]), load(a.args[1])
    ids = subset_ids(A, B, a.subset)
    if a.mode == "binary":
        r = binary(A, B, ids, a.key, a.positive, a.margin, a.alpha)
        print(f"{a.key}={a.positive}  n={r['n']}  A {r['rate_a']:.1%}  B {r['rate_b']:.1%}  "
              f"B−A {r['diff']:+.1%}  CI [{r['ci'][0]:+.1%}, {r['ci'][1]:+.1%}]  "
              f"A-only {r['a_only']}  B-only {r['b_only']}  McNemar p={r['p_mcnemar']:.3g}  -> {r['verdict']}")
    else:
        r = numeric(A, B, ids, a.key)
        rel = f"{r['rel_change']:+.1%}" if r["rel_change"] is not None else "n/a"
        print(f"{a.key}  n={r['n']}  A {r['sum_a']}  B {r['sum_b']} ({rel})  B lower on {r['b_lower']}, "
              f"higher on {r['b_higher']}, ties {r['ties']}  sign test p={r['p_sign']:.3g}  "
              f"median diff {r['median_diff']}")
    if a.json:
        json.dump(dict(r, subset=a.subset), open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
