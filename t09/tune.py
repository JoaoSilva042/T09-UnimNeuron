"""Step 3 of the protocol: tuning runs (PROTOCOL.md, sections 7 and 8.1).

Reads the frozen grids (results/grids/grids.json, written by `t09.grids build`) and
runs, in every development seed of each synthetic stream, B0 and the 9 configurations
of each variant (28 runs per seed). Same budget, same seeds and same warm-up for all.
Interrupted runs are resumed: a run whose CSV already exists is skipped.

Usage (repository root):
    uv run python -m t09.tune --dry-run                 # only count the runs
    uv run python -m t09.tune --streams aba             # one stream
    uv run python -m t09.tune                           # all synthetic streams
Results: results/tuning/<stream>/<variant>[_<params>]_seed<k>.csv (+ .json)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from t09.run_batch import run_jobs

GRIDS = Path("results/grids/grids.json")
OUT = "results/tuning"
SYNTHETIC = ["aba", "agrawal", "slide"]       # Elec2 has no tuning (PROTOCOL.md, 7)


def build_jobs(streams):
    g = json.loads(GRIDS.read_text())
    warmup = g["warmup"]
    jobs = []
    for st in streams:
        e = g["streams"][st]
        for seed in e["dev_seeds"]:
            jobs.append({"stream": st, "variant": "B0", "seed": seed, "n": e["n"],
                         "params": {}, "warmup": warmup})
            for v in ("S1", "S2", "S3"):
                assert len(e["grid"][v]) == 9, (st, v)
                for c in e["grid"][v]:
                    jobs.append({"stream": st, "variant": v, "seed": seed, "n": e["n"],
                                 "params": c["params"], "warmup": warmup})
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", nargs="+", default=SYNTHETIC, choices=SYNTHETIC)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if not GRIDS.exists():
        raise SystemExit(f"{GRIDS} not found: run `t09.grids run` and `t09.grids build` first")
    jobs = build_jobs(a.streams)
    for st in a.streams:
        print(f"{st}: {sum(j['stream'] == st for j in jobs)} runs")
    if not a.dry_run:
        run_jobs(jobs, out_dir=OUT, workers=a.workers)


if __name__ == "__main__":
    main()
