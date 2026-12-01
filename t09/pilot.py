"""Pilot study (DECISIONS_LOG.md, "Piloto"). DONE - kept to reproduce the pilot.
NOTE: the grid rule below (1.5*s to 48*s) is the pilot version; the final grids
are built by t09/grids.py (PROTOCOL.md, section 7).

Phase 1 - B0 with shadow monitoring (nothing is pruned), pilot seeds:
    accuracy curve -> warm-up; max rules -> max_rules check; cost;
    gaps between relevant activations -> stream time scale s and typical gap;
    -> hyperparameter grids built by hand-written rules (common unit T).
Phase 2 - S1, S2, S3 at the middle configuration of their grid
    -> paired variance vs B0 -> n_dev and n_eval.

Common unit: T = number of observations an abandoned rule survives before
being removed. S1: T = H. S2: T = k * typical gap (floor H0). S3: T ~ -ln(theta)/alpha.
All grids cover the same T levels, from 1.5*s to 48*s, where s = p99 of the gaps.

Usage (repository root):
    uv run python -m t09.pilot phase1 --streams aba rbf agrawal
    uv run python -m t09.pilot phase2 --streams aba rbf agrawal
    uv run python -m t09.pilot analyze
    (optional) add --n 15000 with --streams aba to compare stream lengths
Results in results/pilot/.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from t09.prunning import B0Counted
from t09.run_batch import run_jobs
from t09.streams import STREAMS

OUT = Path("results/pilot")         # the only pilot run (its phase 2 used an older intermediate config)
DEFAULT_N = {"aba": 5000, "rbf": 20000, "agrawal": 20000, "elec2": 45312}
PILOT_SEEDS = list(range(100, 110))

# monitoring definition (same as the variants)
BETA, ACT_MIN, DIST_F, N_MIN = 0.90, 0.30, 3.0, 6
ALPHAS = (0.005, 0.01, 0.02, 0.05, 0.1)
G_S3 = int(round(1 / min(ALPHAS)))          # G = largest 1/alpha of the grid
SNAP_EVERY = 100

# hand-written grid rules (common unit T = c * s)
C9 = [round(float(c), 2) for c in np.geomspace(1.5, 48, 9)]     # S1: 9 tolerance levels
C3 = [round(float(c), 2) for c in np.geomspace(1.5, 48, 3)]     # S2/S3: 3 tolerance levels
F_S2 = [0.25, 0.5, 1.0]        # S2: H0 = f * T  (f <= 1 -> adaptive term always matters)
R_S3 = [0.25, 0.5, 1.0]        # S3: EMA memory 1/alpha = r * T, theta = exp(-1/r), G = 1/alpha

# warm-up (fixed, PROTOCOL.md section 4); the old rule is kept only as a diagnostic
WARMUP_FIXED = 200
WARM_WIN, WARM_TOL = 100, 0.03


# ---------------------------------------------------------------------------
# Phase 1: B0 with shadow monitoring
# ---------------------------------------------------------------------------

class B0Shadow(B0Counted):
    """B0 (unchanged) + monitoring state of every rule, as S1/S2/S3 would see it."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.snapshots = []   # rows: rule_id, t, age, inactive, n_act, mean_gap, ratio_alpha...
        self._next_id = 0
        self.gaps = []        # (t, gap) of every re-activation

    def _update_one(self, x, y):
        x = np.asarray(x, dtype=float).ravel()
        t = self.K + 1
        if self.n_rules_ > 0:
            acts, dists = self._compute_rule_activations_and_dists(x)
            a_max = float(acts.max())
            sig = np.array([r.sigma for r in self.rules])
            rel = (a_max >= ACT_MIN) & (acts >= BETA * a_max) & (dists <= DIST_F * sig)
            s = float(acts.sum())
            u = acts / s if s > 0 else np.zeros_like(acts)
            for r, is_rel, u_r in zip(self.rules, rel, u):
                if is_rel:
                    if r.n_act >= 1:
                        gap = r.inactive + 1
                        r.mean_gap += (gap - r.mean_gap) / r.n_act
                        self.gaps.append((t, gap))
                    r.n_act += 1
                    r.inactive = 0
                else:
                    r.inactive += 1
                r.ema = [(1 - a) * e + a * float(u_r) for a, e in zip(ALPHAS, r.ema)]
        super()._update_one(x, y)
        for r in self.rules:
            if not hasattr(r, "born_t"):
                old = [q.ema for q in self.rules if hasattr(q, "ema")]
                r.born_t, r.inactive, r.n_act, r.mean_gap = t, 0, 0, 0.0
                r.rid = self._next_id
                self._next_id += 1
                r.ema = list(np.mean(old, axis=0)) if old else [1.0] * len(ALPHAS)
        if t % SNAP_EVERY == 0:
            E = np.array([r.ema for r in self.rules])
            ratio = E / E.mean(axis=0)
            for r, rr in zip(self.rules, ratio):
                self.snapshots.append([r.rid, t, t - r.born_t, r.inactive, r.n_act, r.mean_gap, *rr])


def _phase1_one(stream, n, seed):
    X, y, info = STREAMS[stream](n, seed)
    m = B0Shadow(n_features=info["n_features"], n_classes=info["n_classes"], max_rules=1000)
    correct = np.zeros(n, dtype=np.int8)
    rules = np.zeros(n, dtype=np.int32)
    t0 = time.perf_counter()
    for i in range(n):
        correct[i] = int(m.predict(X[i:i + 1])[0] == y[i])
        m.partial_fit(X[i:i + 1], y[i:i + 1])
        rules[i] = m.n_rules_
    dt = time.perf_counter() - t0
    f = OUT / "phase1" / f"{stream}_N{n}_seed{seed}.npz"
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, correct=correct, rules=rules, snapshots=np.array(m.snapshots),
                        gaps=np.array(m.gaps),
                        drift_points=np.array(info["drift_points"]), time_s=dt,
                        capacity_deletions=m.capacity_deletions)
    return f"{f.name}: acc={correct.mean():.4f} max_rules={rules.max()} {dt:.0f}s"


def phase1(streams, seeds, n_override, workers):
    jobs = []
    for s in streams:
        n = n_override or DEFAULT_N[s]
        for seed in seeds:
            if not (OUT / "phase1" / f"{s}_N{n}_seed{seed}.npz").exists():
                jobs.append((s, n, seed))
    print(f"phase 1: {len(jobs)} runs on {workers} workers")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for msg in ex.map(_phase1_one, *zip(*jobs)) if jobs else []:
            print(msg, flush=True)


# ---------------------------------------------------------------------------
# Analysis of phase 1
# ---------------------------------------------------------------------------

def _load_phase1(stream, n):
    files = sorted((OUT / "phase1").glob(f"{stream}_N{n}_seed*.npz"))
    return [np.load(f, allow_pickle=False) for f in files]


def warmup_rule(runs):
    """Warm-up = first t at which the forward-window accuracy of B0 (window
    WARM_WIN, mean over seeds) reaches the stable level minus WARM_TOL.
    Stable level = median window accuracy between 10 % and 30 % of the stream."""
    C = np.mean([r["correct"] for r in runs], axis=0)
    n = len(C)
    win = np.convolve(C, np.ones(WARM_WIN) / WARM_WIN, "valid")    # win[t] = acc of obs t..t+W-1
    level = float(np.median(win[int(0.1 * n):int(0.3 * n)]))
    hit = np.flatnonzero(win >= level - WARM_TOL)
    return (int(hit[0]) if hit.size else None), level


def time_scales(runs, warmup):
    """s = p99 of all gaps after the warm-up; d_med = median typical gap of rules
    with enough activations (n_act >= N_MIN). Pooled over seeds."""
    gaps = np.concatenate([r["gaps"][r["gaps"][:, 0] > warmup, 1] for r in runs])
    snaps = np.concatenate([r["snapshots"][r["snapshots"][:, 1] > warmup] for r in runs])
    typical = snaps[snaps[:, 4] >= N_MIN, 5]
    return float(np.percentile(gaps, 99)), float(np.median(typical))


def build_grids(s, d_med):
    s1 = [{"params": {"H": int(round(c * s))}, "c": c} for c in C9]
    s2, s3 = [], []
    for c in C3:
        T = c * s
        for f in F_S2:
            s2.append({"params": {"H": int(round(f * T)), "k": round(T / d_med, 3)}, "c": c, "f": f})
        for r in R_S3:
            alpha = 1.0 / (r * T)
            s3.append({"params": {"alpha": round(alpha, 6), "theta": round(float(np.exp(-1 / r)), 4),
                                  "G": int(round(1 / alpha))}, "c": c, "r": r})
    return {"S1": s1, "S2": s2, "S3": s3}


def shadow_intensity(runs, warmup, variant, params):
    """Check only: expected compression in shadow (fraction of rule-time after the
    warm-up that would no longer exist) for S1/S2 configurations."""
    vals = []
    for r in runs:
        S = r["snapshots"]
        S = S[S[:, 1] > warmup]
        S = S[np.lexsort((S[:, 1], S[:, 0]))]
        rid = S[:, 0].astype(int)
        start = np.maximum.accumulate(np.where(np.r_[True, rid[1:] != rid[:-1]], np.arange(len(rid)), 0))
        inact, n_act, gap = S[:, 3], S[:, 4], S[:, 5]
        if variant == "S1":
            mask = inact > params["H"]
        else:
            mask = inact > np.where(n_act < N_MIN, params["H"], np.maximum(params["H"], params["k"] * gap))
        c = np.cumsum(mask)
        before = np.where(start > 0, c[start - 1], 0)
        vals.append(float(((c - before) > 0).mean()))
    return round(float(np.mean(vals)), 4)


def analyze_phase1(stream, n):
    runs = _load_phase1(stream, n)
    if not runs:
        return None
    w_rule, level = warmup_rule(runs)          # diagnostic only
    w = WARMUP_FIXED                            # PROTOCOL.md section 4
    s_scale, d_med = time_scales(runs, w)
    grids = build_grids(s_scale, d_med)
    for v in ("S1", "S2"):
        for g in grids[v]:
            g["shadow_intensity"] = shadow_intensity(runs, w, v, g["params"])
    ref = {"S1": grids["S1"][4]["params"],                 # middle level
           "S2": grids["S2"][4]["params"],                 # c = middle, f = 0.5
           "S3": grids["S3"][4]["params"]}                 # c = middle, r = 0.5
    out = {
        "stream": stream, "n": n, "seeds": len(runs),
        "warmup": int(w), "warmup_rule_diagnostic": w_rule, "stable_level": round(level, 4),
        "s_p99_gap": round(s_scale, 2), "typical_gap_median": round(d_med, 2),
        "b0_acc_after_warmup_mean": round(float(np.mean([r["correct"][w:].mean() for r in runs])), 4),
        "b0_acc_after_warmup_sd": round(float(np.std([r["correct"][w:].mean() for r in runs], ddof=1)), 4),
        "max_rules": int(max(r["rules"].max() for r in runs)),
        "capacity_deletions": int(sum(int(r["capacity_deletions"]) for r in runs)),
        "time_s_mean": round(float(np.mean([float(r["time_s"]) for r in runs])), 1),
        "grids": grids,
        "reference_config": {v: {"params": p} for v, p in ref.items()},
    }
    (OUT / "analysis").mkdir(parents=True, exist_ok=True)
    with open(OUT / "analysis" / f"phase1_{stream}_N{n}.json", "w") as f:
        json.dump(out, f, indent=2)
    return out


# ---------------------------------------------------------------------------
# Phase 2: variants at the reference configuration
# ---------------------------------------------------------------------------

def phase2(streams, seeds, n_override, workers):
    jobs = []
    for s in streams:
        n = n_override or DEFAULT_N[s]
        a = analyze_phase1(s, n)
        if a is None:
            print(f"{s} N={n}: run phase1 first"); continue
        for seed in seeds:
            jobs.append({"stream": s, "variant": "B0", "seed": seed, "n": n, "params": {},
                         "warmup": a["warmup"]})
            for v in ("S1", "S2", "S3"):
                jobs.append({"stream": s, "variant": v, "seed": seed, "n": n,
                             "params": a["reference_config"][v]["params"], "warmup": a["warmup"]})
    out = OUT / "phase2"
    by_n = {}
    for j in jobs:
        by_n.setdefault(j["n"], []).append(j)
    for n, js in by_n.items():
        run_jobs(js, out_dir=str(out / f"N{n}"), workers=workers)


def analyze_phase2(stream, n, a1):
    folder = OUT / "phase2" / f"N{n}" / stream
    if not folder.exists():
        return None
    w = a1["warmup"]
    acc, rules = {}, {}
    for js in folder.glob("*.json"):
        d = json.load(open(js))
        csv = np.genfromtxt(js.with_suffix(".csv"), delimiter=",", names=True)
        acc.setdefault(d["variant"], {})[d["seed"]] = float(np.mean(csv["y_true"][w:] == csv["y_pred"][w:]))
        rules.setdefault(d["variant"], {})[d["seed"]] = float(np.mean(csv["n_rules"]))
    if "B0" not in acc:
        return None
    rows, sds = {}, []
    for v in ("B0", "S1", "S2", "S3"):
        if v not in acc:
            continue
        seeds = sorted(acc[v])
        a = np.array([acc[v][s] for s in seeds]) * 100
        row = {"acc_mean": round(a.mean(), 2), "acc_sd": round(a.std(ddof=1), 2),
               "rules_mean": round(float(np.mean([rules[v][s] for s in seeds])), 1), "n_seeds": len(seeds)}
        if v != "B0":
            d = a - np.array([acc["B0"][s] for s in seeds]) * 100
            sd = float(d.std(ddof=1))
            sds.append(sd)
            row.update({"diff_mean": round(d.mean(), 2), "diff_sd": round(sd, 2),
                        "compression": round(row["rules_mean"] / np.mean(list(rules["B0"].values())), 3)})
        rows[v] = row
    sd_max = max(sds) if sds else float("nan")
    n_dev = int(np.ceil((sd_max / 0.5) ** 2))
    n_eval = max(10, int(np.ceil(((1.96 + 0.84) * sd_max / 1.0) ** 2)))
    return {"variants": rows, "diff_sd_max": round(sd_max, 2), "n_dev_rule": n_dev,
            "n_eval_rule": n_eval,
            "mde_pp_with_10_seeds": round((1.96 + 0.84) * sd_max / np.sqrt(10), 2)}


def analyze():
    report = {}
    for f in sorted((OUT / "phase1").glob("*.npz")):
        stream, n = f.stem.split("_N")[0], int(f.stem.split("_N")[1].split("_")[0])
        key = f"{stream}_N{n}"
        if key in report:
            continue
        a1 = analyze_phase1(stream, n)
        report[key] = {"phase1": {k: v for k, v in a1.items() if k != "grids"}, "grids": a1["grids"],
                       "phase2": analyze_phase2(stream, n, a1)}
    with open(OUT / "analysis" / "pilot_report.json", "w") as f:
        json.dump(report, f, indent=2)
    for key, r in report.items():
        p1, p2 = r["phase1"], r["phase2"]
        print(f"\n=== {key} ({p1['seeds']} seeds) ===")
        print(f"warm-up={p1['warmup']}  stable level={p1['stable_level']:.3f}  "
              f"B0 acc={p1['b0_acc_after_warmup_mean']:.4f} (sd {p1['b0_acc_after_warmup_sd']:.4f})  "
              f"max_rules={p1['max_rules']}  capacity_del={p1['capacity_deletions']}  "
              f"~{p1['time_s_mean']}s/run")
        print(f"time scale s (p99 gaps) = {p1['s_p99_gap']}  typical gap = {p1['typical_gap_median']}")
        print("reference configs (middle of each grid):",
              {v: c["params"] for v, c in p1["reference_config"].items()})
        if p2:
            for v, row in p2["variants"].items():
                print(f"  {v}: {row}")
            print(f"  max sd of paired diff = {p2['diff_sd_max']} pp -> n_dev (SE<=0.5) = "
                  f"{p2['n_dev_rule']}, n_eval (1pp, power 80%) = {p2['n_eval_rule']}, "
                  f"MDE with 10 seeds = {p2['mde_pp_with_10_seeds']} pp")
    print(f"\nfull report: {OUT / 'analysis' / 'pilot_report.json'}; grids: "
          f"{OUT / 'analysis'}/phase1_<stream>_N<n>.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["phase1", "phase2", "analyze"])
    ap.add_argument("--streams", nargs="+", default=["aba", "rbf", "agrawal"])
    ap.add_argument("--seeds", nargs="+", type=int, default=PILOT_SEEDS)
    ap.add_argument("--n", type=int, default=None, help="override N (e.g. 15000 for aba)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    if a.phase == "phase1":
        phase1(a.streams, a.seeds, a.n, a.workers)
    elif a.phase == "phase2":
        phase2(a.streams, a.seeds, a.n, a.workers)
    else:
        analyze()


if __name__ == "__main__":
    main()
