"""Run many experiments in parallel.

Each job is a dict accepted by t09.run_experiment.run:
    {"stream": "aba", "variant": "S1", "seed": 100, "n": 5000, "params": {"H": 100}, "warmup": 200}

Jobs whose CSV already exists are skipped, so an interrupted batch can be resumed
by running the same command again. The order is shuffled (fixed seed) so that
every model runs under the same average machine load (fair timing).
"""
from __future__ import annotations

import os
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from t09.run_experiment import output_name, run


def _job_done(job, out_dir):
    folder, name = output_name(job["stream"], job["variant"], job["seed"],
                               job.get("params", {}), out_dir)
    return (folder / f"{name}.csv").exists()


def _run_job(job, out_dir):
    t0 = time.perf_counter()
    path, summary = run(job["stream"], job["variant"], job["seed"], job["n"],
                        max_rules=job.get("max_rules", 1000), params=job.get("params", {}),
                        warmup=job.get("warmup", 0), out_dir=out_dir,
                        track_recreation=job.get("track_recreation", True))
    return job, str(path), summary, time.perf_counter() - t0


def run_jobs(jobs, out_dir="results", workers=None, shuffle_seed=0):
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    todo = [j for j in jobs if not _job_done(j, out_dir)]
    random.Random(shuffle_seed).shuffle(todo)
    print(f"{len(jobs)} jobs, {len(jobs) - len(todo)} already done, {len(todo)} to run "
          f"on {workers} workers")
    results, t_start = [], time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_job, j, out_dir) for j in todo]
        for i, f in enumerate(as_completed(futs), 1):
            job, path, s, dt = f.result()
            results.append((job, path, s))
            flag = "" if s["valid"] else "  INVALID (capacity deletions)"
            print(f"[{i}/{len(todo)}] {path}  acc={s['accuracy_after_warmup']:.4f} "
                  f"rules_mean={s['rules_mean_after_warmup']:.1f}  {dt:.0f}s{flag}", flush=True)
    print(f"done in {time.perf_counter() - t_start:.0f}s")
    return results
