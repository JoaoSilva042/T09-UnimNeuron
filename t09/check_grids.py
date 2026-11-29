"""Structural check of the grid rule (PROTOCOL.md, section 7) BEFORE the grids are frozen.

Only structure is measured (rules kept / removed); accuracy is NOT computed, so the
grid rule cannot be adjusted to favour a variant. Pass criteria, fixed beforehand:
  1. every configuration prunes (n_pruned > 0 in every seed);
  2. S1: lower H -> not more rules on average (monotone, allowing 2 % noise);
  3. S1 useful range: compression (rules / B0 rules) at the largest H < 0.95 and at
     least 0.10 above the compression at the smallest H;
  4. reported only: compression, removals and recreations of every configuration.
Criteria 1-3 apply to streams where P(x) changes (A-B-A, slide); on Agrawal (negative
control, only P(y|x) changes) there are no obsolete rules and they are only reported.

Usage (repository root):
    uv run python -m t09.check_grids --stream aba --seeds 100 101 102 103 --check-seeds 100 101
"""
from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from t09 import pilot
from t09.grids import N, build_grids, theta_percentiles
from t09.pilot import WARMUP_FIXED, time_scales
from t09.prunning import B0Counted, S1Fixed, S2Adaptive, S3EMA
from t09.streams import STREAMS

OUT = Path("results/check_grids")
CLS = {"B0": B0Counted, "S1": S1Fixed, "S2": S2Adaptive, "S3": S3EMA}


def _b0_shadow(stream, n, seed):
    pilot.OUT = OUT / "b0"
    f = OUT / "b0" / "phase1" / f"{stream}_N{n}_seed{seed}.npz"
    if not f.exists():
        pilot._phase1_one(stream, n, seed)
    return str(f)


def _run(stream, n, seed, variant, params):
    X, y, info = STREAMS[stream](n, seed)
    m = CLS[variant](n_features=info["n_features"], n_classes=info["n_classes"],
                     max_rules=1000, **params)
    rules = np.empty(n)
    for i in range(n):
        m.predict(X[i:i + 1])
        m.partial_fit(X[i:i + 1], y[i:i + 1])
        rules[i] = m.n_rules_
    return (variant, tuple(sorted(params.items())), seed,
            float(rules[WARMUP_FIXED:].mean()), m.n_pruned_, m.n_recreated)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[100, 101, 102, 103])
    ap.add_argument("--check-seeds", nargs="+", type=int, default=[100, 101])
    ap.add_argument("--variants", nargs="+", default=["S1", "S2", "S3"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    st, n = a.stream, N[a.stream]

    with ProcessPoolExecutor(a.workers) as ex:
        files = list(ex.map(_b0_shadow, [st] * len(a.seeds), [n] * len(a.seeds), a.seeds))
    runs = [np.load(f) for f in files]
    s, d_med = time_scales(runs, WARMUP_FIXED)
    thetas = theta_percentiles(runs, WARMUP_FIXED, s)
    grid = build_grids(st, thetas)
    print(f"{st}: s = {s:.1f}  d_med = {d_med:.1f}  theta p1/p2/p5 = {list(thetas.values())}")

    jobs = [(st, n, seed, "B0", {}) for seed in a.check_seeds]
    jobs += [(st, n, seed, v, c["params"]) for v in a.variants
             for c in grid[v] for seed in a.check_seeds]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(_run, *zip(*jobs)))

    b0 = {seed: r for v, _, seed, r, _, _ in res if v == "B0"}
    table = {}
    for v, p, seed, r, pr, rc in res:
        if v == "B0":
            continue
        e = table.setdefault((v, p), {"comp": [], "pruned": [], "recr": []})
        e["comp"].append(r / b0[seed]); e["pruned"].append(pr); e["recr"].append(rc)

    ok = True
    print(f"\nB0 mean rules: {np.mean(list(b0.values())):.1f}")
    print(f"{'var':3} {'params':46} {'comp':>6} {'pruned':>7} {'recr':>5}")
    for v in a.variants:
        comps = []
        for c in grid[v]:
            e = table[(v, tuple(sorted(c["params"].items())))]
            comp = float(np.mean(e["comp"]))
            print(f"{v:3} {str(c['params']):46} "
                  f"{comp:6.3f} {np.mean(e['pruned']):7.0f} {np.mean(e['recr']):5.0f}")
            if min(e["pruned"]) == 0:
                ok = False; print("   -> criterion 1 FAILED (no pruning)")
            comps.append((0, comp))
        if v == "S1":
            cs = [x for _, x in comps]
            if any(cs[i] > cs[i + 1] * 1.02 for i in range(len(cs) - 1)):
                ok = False; print("   -> criterion 2 FAILED (not monotone)")
            if not (cs[-1] < 0.95 and cs[-1] - cs[0] >= 0.10):
                ok = False; print(f"   -> criterion 3 FAILED (range {cs[0]:.3f} .. {cs[-1]:.3f})")
    print("\nALL STRUCTURAL CRITERIA PASSED" if ok else "\nSOME CRITERIA FAILED")


if __name__ == "__main__":
    main()
