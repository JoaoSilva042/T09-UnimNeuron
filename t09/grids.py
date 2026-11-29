"""Step 1 of the protocol: hyperparameter grids (PROTOCOL.md, section 7).

The grids are written by hand, per stream and per variant, in each variant's own
parameters. They were chosen using ONLY B0 information (s, typical gap, usage of
live rules) and before any accuracy of a variant was seen. Every variant has the
same budget: 9 configurations per stream.

    S1: H (9 values)          from ~1.5-2 x s (below it live rules would be removed)
                              to ~half a segment (even the most conservative prunes
                              within the phase)
    S2: k x H0 (3 x 3)        k in {6, 8, 10}: a live rule with mean gap D has
                              P(gap > k D) ~ e^-k, so over a phase it is wrongly removed
                              at least once with probability ~45 % / 8 % / 1 % (A-B-A);
                              H0 in the upper part of [s/2, 6 x d_med]: below ~s/2 new
                              rules (tolerance = H0 only) die and are recreated (churn);
                              above 6 x d_med the adaptive term stops mattering (S2 ~ S1)
    S3: memory m x theta      alpha = 1/m, grace period G = m (the EMA has warmed up);
        (3 x 3)               theta = p1 / p2 / p5 of ema / mean(ema) of LIVE rules
                              (inactive <= s) in B0's shadow monitoring: remove a rule
                              when its usage falls below what a live rule rarely reaches

This script runs B0 (shadow monitoring, nothing is pruned) on the development seeds,
measures s, d_med and the theta percentiles, and writes the frozen grids.

Usage (repository root):
    uv run python -m t09.grids run   --streams aba slide agrawal elec2
    uv run python -m t09.grids build
Results: results/grids/b0/*.npz (B0 runs), results/grids/grids.json (frozen grids).
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from t09 import pilot
from t09.pilot import WARMUP_FIXED, time_scales

OUT = Path("results/grids")
N = {"aba": 5000, "slide": 20000, "agrawal": 20000, "elec2": 45312}
DEV_SEEDS = {"aba": list(range(100, 120)), "slide": list(range(100, 120)),
             "agrawal": list(range(100, 110)), "elec2": [0]}
EVAL_SEEDS = list(range(1, 11))

K_S2 = [6, 8, 10]
THETA_Q = [1, 2, 5]            # percentiles of the usage of live rules (S3)

GRIDS = {
    "aba":     {"S1_H": [50, 75, 100, 150, 200, 300, 400, 600, 800],
                "S2_H0": [20, 30, 40], "S3_mem": [50, 100, 200]},
    "slide":   {"S1_H": [60, 100, 150, 250, 400, 600, 1000, 1600, 3000],
                "S2_H0": [20, 30, 45], "S3_mem": [60, 120, 250]},
    "agrawal": {"S1_H": [25, 40, 60, 100, 150, 250, 400, 600, 1000],
                "S2_H0": [10, 13, 16], "S3_mem": [30, 60, 120]},
}


def theta_percentiles(runs, warmup, s, qs=THETA_Q):
    """ema / mean(ema) of LIVE rules (inactive <= s) in B0's shadow monitoring,
    averaged over the shadow alphas; returns {q: percentile q}."""
    S = np.concatenate([r["snapshots"][r["snapshots"][:, 1] > warmup] for r in runs])
    ratio = S[:, 6:].mean(axis=1)          # columns 6.. = ema / mean(ema) per shadow alpha
    live = ratio[S[:, 3] <= s]
    return {q: round(float(np.percentile(live, q)), 4) for q in qs}


def build_grids(stream, thetas):
    g = GRIDS[stream]
    grid = {"S1": [{"params": {"H": H}} for H in g["S1_H"]],
            "S2": [{"k": k, "H0": h0, "params": {"H": h0, "k": k}}       # H0 is passed as H
                   for h0, k in product(g["S2_H0"], K_S2)],
            "S3": [{"memory": m, "theta_q": q,
                    "params": {"alpha": round(1.0 / m, 6), "theta": thetas[q], "G": m}}
                   for m, q in product(g["S3_mem"], THETA_Q)]}
    assert all(len(v) == 9 for v in grid.values())
    return grid


def _run_one(stream, n, seed):
    pilot.OUT = OUT / "b0_tmp"            # pilot writes to OUT/phase1
    msg = pilot._phase1_one(stream, n, seed)
    src = OUT / "b0_tmp" / "phase1" / f"{stream}_N{n}_seed{seed}.npz"
    dst = OUT / "b0" / src.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    src.replace(dst)
    return msg


def run(streams, workers):
    jobs = [(s, N[s], seed) for s in streams for seed in DEV_SEEDS[s]
            if not (OUT / "b0" / f"{s}_N{N[s]}_seed{seed}.npz").exists()]
    print(f"{len(jobs)} B0 runs on {workers} workers")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for msg in ex.map(_run_one, *zip(*jobs)) if jobs else []:
            print(msg, flush=True)


def build():
    out = {"warmup": WARMUP_FIXED, "eval_seeds": EVAL_SEEDS, "streams": {}}
    for stream, n in N.items():
        files = [OUT / "b0" / f"{stream}_N{n}_seed{seed}.npz" for seed in DEV_SEEDS[stream]]
        if not all(f.exists() for f in files):
            print(f"{stream}: missing B0 runs, skipped")
            continue
        runs = [np.load(f) for f in files]
        s, d_med = time_scales(runs, WARMUP_FIXED)
        thetas = theta_percentiles(runs, WARMUP_FIXED, s)
        acc = [float(r["correct"][WARMUP_FIXED:].mean()) for r in runs]
        entry = {"n": n, "dev_seeds": DEV_SEEDS[stream], "s_p99_gap": round(s, 2),
                 "d_med": round(d_med, 2), "theta_percentiles": thetas,
                 "b0_acc_mean": round(float(np.mean(acc)), 4),
                 "b0_max_rules": int(max(r["rules"].max() for r in runs)),
                 "capacity_deletions": int(sum(int(r["capacity_deletions"]) for r in runs))}
        if stream in GRIDS:
            entry["grid"] = build_grids(stream, thetas)
        out["streams"][stream] = entry
        print(f"{stream}: s={s:.1f} d_med={d_med:.1f} theta p1/p2/p5={list(thetas.values())} "
              f"B0 acc={np.mean(acc):.4f} max rules={entry['b0_max_rules']}")
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "grids.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"-> {OUT / 'grids.json'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["run", "build"])
    ap.add_argument("--streams", nargs="+", default=list(N))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    run(a.streams, a.workers) if a.step == "run" else build()


if __name__ == "__main__":
    main()
