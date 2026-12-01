"""Step 4 of the protocol: choose one configuration per variant and stream
(PROTOCOL.md, section 8.1), from the tuning runs on the development seeds.

For each configuration c of a variant (paired by seed with B0):
    d_i = acc(c, seed i) - acc(B0, seed i)      [p.p., after the warm-up]
    LI  = mean(d) - t(0.975, n-1) * sd(d) / sqrt(n)
    eligible if LI >= -1 p.p.
    churn if early recreations / removals > 0.5  (pooled over seeds)
Choice: among eligible non-churn configurations, fewest rules on average (after the
warm-up); tie -> higher accuracy. If none, among eligible churn configurations (same
rule). If none eligible, the configuration with the highest LI.

Only the JSON summaries are read (no model is run), so this needs no extra packages.

Usage (repository root):
    uv run python -m t09.choose
Writes results/tuning/summary.csv (every configuration) and results/chosen.json.
"""
from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path

TUNING = Path("results/tuning")
GRIDS = Path("results/grids/grids.json")
OUT_CHOSEN = Path("results/chosen.json")
OUT_TABLE = TUNING / "summary.csv"
MARGIN = -1.0          # p.p. (PROTOCOL.md, 8.1)
CHURN = 0.5            # early recreation rate (PROTOCOL.md, 8.1 and 9)
T975 = {9: 2.2622, 19: 2.0930}   # t(0.975, n-1) for n = 10 and n = 20 seeds


def load(stream):
    """{(variant, params_key): {seed: summary}} for one stream."""
    runs = {}
    for f in (TUNING / stream).glob("*.json"):
        d = json.loads(f.read_text())
        key = (d["variant"], json.dumps(d["params"], sort_keys=True))
        runs.setdefault(key, {})[d["seed"]] = d["summary"]
    return runs


def evaluate(cfg_runs, b0_runs, seeds):
    missing = [s for s in seeds if s not in cfg_runs or s not in b0_runs]
    if missing:
        raise SystemExit(f"missing runs for seeds {missing}")
    d = [100 * (cfg_runs[s]["accuracy_after_warmup"] - b0_runs[s]["accuracy_after_warmup"])
         for s in seeds]
    n = len(d)
    mean_d, sd_d = statistics.mean(d), statistics.stdev(d)
    li = mean_d - T975[n - 1] * sd_d / math.sqrt(n)
    pruned = sum(cfg_runs[s]["n_pruned"] for s in seeds)
    early = sum(cfg_runs[s]["n_recreated_early"] or 0 for s in seeds)
    recr = sum(cfg_runs[s]["n_recreated"] for s in seeds)
    rules = statistics.mean(cfg_runs[s]["rules_mean_after_warmup"] for s in seeds)
    b0_rules = statistics.mean(b0_runs[s]["rules_mean_after_warmup"] for s in seeds)
    acc = statistics.mean(100 * cfg_runs[s]["accuracy_after_warmup"] for s in seeds)
    return {"acc_mean": acc, "diff_mean": mean_d, "diff_sd": sd_d, "LI": li,
            "eligible": li >= MARGIN, "rules_mean": rules, "compression": rules / b0_rules,
            "removed": pruned, "recreated": recr, "recreated_early": early,
            "early_rate": (early / pruned) if pruned else 0.0,
            "churn": pruned > 0 and early / pruned > CHURN}


def choose(rows):
    pick = lambda rs: min(rs, key=lambda r: (r["rules_mean"], -r["acc_mean"]))
    ok = [r for r in rows if r["eligible"] and not r["churn"]]
    if ok:
        return pick(ok), "eligible"
    ok = [r for r in rows if r["eligible"]]
    if ok:
        return pick(ok), "eligible (only churn configurations were eligible)"
    return max(rows, key=lambda r: r["LI"]), "none eligible: highest LI"


def main():
    g = json.loads(GRIDS.read_text())
    chosen, table = {}, []
    for stream, e in g["streams"].items():
        if "grid" not in e:            # Elec2: excluded (PROTOCOL.md, 3)
            continue
        runs = load(stream)
        b0 = runs[("B0", json.dumps({}, sort_keys=True))]
        seeds = e["dev_seeds"]
        b0_acc = statistics.mean(100 * b0[s]["accuracy_after_warmup"] for s in seeds)
        b0_rules = statistics.mean(b0[s]["rules_mean_after_warmup"] for s in seeds)
        print(f"\n=== {stream} ({len(seeds)} seeds) — B0: acc {b0_acc:.2f} %, "
              f"rules {b0_rules:.1f} ===")
        print(f"{'var':3} {'params':44} {'acc':>6} {'d':>6} {'LI':>6} {'rules':>6} "
              f"{'comp':>5} {'early':>5}  flags")
        chosen[stream] = {}
        for v in ("S1", "S2", "S3"):
            rows = []
            for c in e["grid"][v]:
                key = (v, json.dumps(c["params"], sort_keys=True))
                r = evaluate(runs[key], b0, seeds)
                r.update({"stream": stream, "variant": v, "params": c["params"]})
                rows.append(r)
            best, why = choose(rows)
            for r in rows:
                flags = ("eleg" if r["eligible"] else "") + (" churn" if r["churn"] else "") + \
                        ("  <- escolhida" if r is best else "")
                print(f"{v:3} {json.dumps(r['params']):44} {r['acc_mean']:6.2f} "
                      f"{r['diff_mean']:+6.2f} {r['LI']:+6.2f} {r['rules_mean']:6.1f} "
                      f"{r['compression']:5.2f} {r['early_rate']:5.2f}  {flags}")
                table.append({k: (json.dumps(x) if k == "params" else x) for k, x in r.items()})
            grid_pos = next(i for i, c in enumerate(e["grid"][v]) if c["params"] == best["params"])
            chosen[stream][v] = {"params": best["params"], "grid_index": grid_pos,
                                 "at_grid_edge": grid_pos in (0, len(e["grid"][v]) - 1)
                                 if v == "S1" else None,
                                 "reason": why,
                                 **{k: round(best[k], 4) for k in
                                    ("acc_mean", "diff_mean", "LI", "rules_mean",
                                     "compression", "early_rate")}}
            print(f"    -> {v}: {json.dumps(best['params'])} ({why})")
    OUT_CHOSEN.write_text(json.dumps({"margin_pp": MARGIN, "churn_threshold": CHURN,
                                      "chosen": chosen}, indent=2))
    with OUT_TABLE.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    print(f"\n-> {OUT_CHOSEN}, {OUT_TABLE}")


if __name__ == "__main__":
    main()
