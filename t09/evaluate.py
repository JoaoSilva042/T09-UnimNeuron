"""Step 5 of the protocol: final evaluation (PROTOCOL.md, sections 6 and 8.2).

Reads the chosen configurations (results/chosen.json, written by `t09.choose`) and
runs B0, S1, S2 and S3 on the evaluation seeds (1-10) of each synthetic stream.
The evaluation seeds are used ONCE: run this only after the configurations are
committed. Interrupted runs are resumed (a run whose CSV exists is skipped).
The order of the runs is shuffled, so every model runs under the same average load
(fair timing, PROTOCOL.md, 9).

Usage (repository root):
    uv run python -m t09.evaluate --dry-run
    uv run python -m t09.evaluate
    uv run python -m t09.evaluate --timing   # same runs, recreation bookkeeping off
Results: results/eval/<stream>/<variant>[_<params>]_seed<k>.csv (+ .json)
         results/timing/... with --timing: runtime only (same predictions, checked in
         t09.analysis); every other metric comes from results/eval.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from t09.run_batch import run_jobs

GRIDS = Path("results/grids/grids.json")
CHOSEN = Path("results/chosen.json")
OUT = "results/eval"
OUT_TIMING = "results/timing"


def build_jobs(track_recreation=True):
    g = json.loads(GRIDS.read_text())
    chosen = json.loads(CHOSEN.read_text())["chosen"]
    jobs = []
    for stream, variants in chosen.items():
        n = g["streams"][stream]["n"]
        for seed in g["eval_seeds"]:
            jobs.append({"stream": stream, "variant": "B0", "seed": seed, "n": n,
                         "params": {}, "warmup": g["warmup"],
                         "track_recreation": track_recreation})
            for v in ("S1", "S2", "S3"):
                jobs.append({"stream": stream, "variant": v, "seed": seed, "n": n,
                             "params": variants[v]["params"], "warmup": g["warmup"],
                             "track_recreation": track_recreation})
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--timing", action="store_true",
                    help="runtime runs without recreation bookkeeping -> results/timing")
    a = ap.parse_args()
    for f in (GRIDS, CHOSEN):
        if not f.exists():
            raise SystemExit(f"{f} not found")
    jobs = build_jobs(track_recreation=not a.timing)
    for st in sorted({j["stream"] for j in jobs}):
        print(f"{st}: {sum(j['stream'] == st for j in jobs)} runs")
    print(f"total: {len(jobs)} runs")
    if not a.dry_run:
        run_jobs(jobs, out_dir=OUT_TIMING if a.timing else OUT, workers=a.workers)


if __name__ == "__main__":
    main()
