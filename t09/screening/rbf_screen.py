"""Screen RandomRBFDrift configurations with B0 only (PROTOCOL.md, section 3).

A stream is eligible if B0's accuracy after the warm-up beats the majority-class
accuracy by at least MARGIN p.p. (mean over seeds). Only B0 is run, so the choice
cannot favour any pruning variant.

Usage (repository root):
    uv run python -m t09.screening.rbf_screen
    uv run python -m t09.screening.rbf_screen --n 20000 --seeds 100 101 102
Results in results/rbf_screen/.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from t09.prunning import B0Counted
from t09.streams import rbf

OUT = Path("results/rbf_screen")
WARMUP = 200
MARGIN = 5.0   # p.p. above the majority class

# candidate configurations, from closest to the original (10 features) to simplest
CANDIDATES = [
    # first screen (all failed: B0 at the majority-class level)
    # f10/f4/f2 with 50 or 20 centroids, change_speed 0.001 or 0.0001
    # second screen: few, large centroids
    {"n_features": 2, "n_centroids": 2, "change_speed": 0.001},
    {"n_features": 2, "n_centroids": 3, "change_speed": 0.001},
    {"n_features": 2, "n_centroids": 5, "change_speed": 0.001},
    {"n_features": 4, "n_centroids": 3, "change_speed": 0.001},
    {"n_features": 4, "n_centroids": 5, "change_speed": 0.001},
]


def _name(cfg):
    return f"f{cfg['n_features']}_c{cfg['n_centroids']}_s{cfg['change_speed']}"


def _one(cfg, n, seed):
    f = OUT / f"{_name(cfg)}_N{n}_seed{seed}.json"
    if f.exists():
        return json.loads(f.read_text())
    X, y, info = rbf(n, seed, change_speed=cfg["change_speed"], n_features=cfg["n_features"],
                     n_centroids=cfg["n_centroids"], n_drift_centroids=cfg["n_centroids"])
    m = B0Counted(n_features=info["n_features"], n_classes=info["n_classes"], max_rules=1000)
    pred = np.zeros(n, dtype=int)
    t0 = time.perf_counter()
    for i in range(n):
        pred[i] = int(m.predict(X[i:i + 1])[0])
        m.partial_fit(X[i:i + 1], y[i:i + 1])
    yt, yp = y[WARMUP:], pred[WARMUP:]
    acc = float(np.mean(yt == yp)) * 100
    maj = float(np.bincount(yt).max() / len(yt)) * 100
    top_pred_share = float(np.bincount(yp).max() / len(yp)) * 100
    res = {"config": cfg, "seed": seed, "n": n, "acc": round(acc, 2), "majority": round(maj, 2),
           "gain_pp": round(acc - maj, 2), "most_predicted_class_share": round(top_pred_share, 1),
           "rules_final": m.n_rules_, "capacity_deletions": m.capacity_deletions,
           "time_s": round(time.perf_counter() - t0, 1)}
    OUT.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(res, indent=2))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seeds", nargs="+", type=int, default=[100, 101, 102])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    jobs = [(c, a.n, s) for c in CANDIDATES for s in a.seeds]
    print(f"{len(jobs)} B0 runs on {a.workers} workers (warm-up {WARMUP}, margin {MARGIN} p.p.)")
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        results = list(ex.map(_one, *zip(*jobs)))
    print()
    for c in CANDIDATES:
        rs = [r for r in results if r["config"] == c]
        gain = np.mean([r["gain_pp"] for r in rs])
        ok = "ELIGIBLE" if gain >= MARGIN else "not eligible"
        print(f"{_name(c):24s} acc={np.mean([r['acc'] for r in rs]):.1f}%  "
              f"majority={np.mean([r['majority'] for r in rs]):.1f}%  gain={gain:+.1f} p.p.  "
              f"most-predicted class={np.mean([r['most_predicted_class_share'] for r in rs]):.0f}%  "
              f"rules={np.mean([r['rules_final'] for r in rs]):.0f}  "
              f"~{np.mean([r['time_s'] for r in rs]):.0f}s/run  -> {ok}")
        for r in rs:
            print(f"    seed {r['seed']}: acc={r['acc']}%  majority={r['majority']}%  gain={r['gain_pp']:+.1f}")


if __name__ == "__main__":
    main()
