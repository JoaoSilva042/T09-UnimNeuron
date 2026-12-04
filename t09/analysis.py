"""Step 6 of the protocol: analysis of the final evaluation (PROTOCOL.md, 8.2, 9-11).

Reads results/eval (seeds 1-10) and computes, per stream:
  - accuracy and macro-F1 after the warm-up, rules (mean after warm-up), compression,
    removals, recreations (total and early), time per observation, model size;
  - paired differences vs B0 and LI (lower bound of the 95 % CI), non-inferiority;
  - Friedman + Nemenyi (accuracy and rules), Wilcoxon signed-rank (exact) vs B0
    with Holm over the 3 comparisons of each metric;
  - recovery after known drifts (window accuracy, 500 obs);
  - the "best" variant (PROTOCOL.md 8.2) and the robustness checks that need no new
    runs (margin 0.5 / 2 p.p., warm-up 100 / 400);
  - post-results check (DECISIONS_LOG.md, 03/12): B0 against classifiers that ignore x
    (global majority class and majority of the last W labels) and the agreement of
    each variant's predictions with B0's.
Pure Python (no numpy/scipy) so it runs anywhere.

Usage (repository root):
    uv run python -m t09.analysis
Writes results/analysis/summary.csv, stats.json and report.md.
"""
from __future__ import annotations

import csv
import itertools
import json
import math
import statistics
from pathlib import Path

EVAL = Path("results/eval")
# runtime runs without the recreation bookkeeping (t09.evaluate --timing); if present,
# time per observation comes from here (same predictions, checked below)
TIMING = Path("results/timing")
GRIDS = Path("results/grids/grids.json")
CHOSEN = Path("results/chosen.json")
OUT = Path("results/analysis")
MODELS = ["B0", "S1", "S2", "S3"]
T975 = {9: 2.2622, 19: 2.0930}
WIN = 500
# per-rule monitoring state: S1 inactive, born_t; S2 + n_act, mean_gap; S3 ema, born_t
MONITOR_STATE = {"B0": 0, "S1": 2, "S2": 4, "S3": 2}
# post-results check: windows (in labels) of the "recent majority" reference
RECENT_WINDOWS = (100, 500)


# ------------------------------------------------------------------ loading
def load_run(csv_path):
    with open(csv_path) as f:
        r = csv.DictReader(f)
        rows = [(int(x["y_true"]), int(x["y_pred"]), int(x["n_rules"]), float(x["time_s"]))
                for x in r]
    return rows


def run_files(stream, root=EVAL):
    """{model: {seed: (json, csv_path)}}"""
    out = {}
    for j in (root / stream).glob("*.json"):
        d = json.loads(j.read_text())
        out.setdefault(d["variant"], {})[d["seed"]] = (d, j.with_suffix(".csv"))
    return out


# ------------------------------------------------------------------ metrics
def macro_f1(pairs):
    classes = sorted({y for y, _ in pairs} | {p for _, p in pairs})
    f1s = []
    for c in classes:
        tp = sum(1 for y, p in pairs if y == c and p == c)
        fp = sum(1 for y, p in pairs if y != c and p == c)
        fn = sum(1 for y, p in pairs if y == c and p != c)
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return statistics.mean(f1s)


def window_acc(correct, t):
    """accuracy of observations (t - WIN, t], t is a 1-based count."""
    lo = max(0, t - WIN)
    seg = correct[lo:t]
    return sum(seg) / len(seg) if seg else float("nan")


def recovery(correct, ref_t, start_t, n):
    """reference = window acc at ref_t; after start_t: minimum window acc and the
    number of observations until it is back to >= 95 % of the reference (after the
    minimum); None if it never comes back."""
    ref = window_acc(correct, ref_t)
    ts = list(range(start_t + 100, n + 1, 100))
    accs = [window_acc(correct, t) for t in ts]
    i_min = min(range(len(accs)), key=lambda i: accs[i])
    back = next((ts[i] - start_t for i in range(i_min, len(ts)) if accs[i] >= 0.95 * ref), None)
    return {"ref": ref, "min": accs[i_min], "t_min": ts[i_min] - start_t, "recovery_obs": back}


def run_metrics(d, rows, warmup, stream_info):
    n = len(rows)
    ev = rows[warmup:]
    correct_all = [int(y == p) for y, p, _, _ in rows]
    m = {"acc": 100 * sum(correct_all[warmup:]) / len(ev),
         "f1": 100 * macro_f1([(y, p) for y, p, _, _ in ev]),
         "rules_mean": statistics.mean(r for _, _, r, _ in ev),
         "rules_max": max(r for _, _, r, _ in rows),
         "rules_final": rows[-1][2],
         "time_ms_per_obs": 1000 * sum(t for *_, t in rows) / n,
         "removed": d["summary"]["n_pruned"],
         "recreated": d["summary"]["n_recreated"],
         "recreated_early": d["summary"]["n_recreated_early"] or 0}
    nf, nc = stream_info["n_features"], stream_info["n_classes"]
    per_rule = 2 * nf + nc + 2 + MONITOR_STATE[d["variant"]]   # center, w, counts, sigma, support
    m["model_size"] = per_rule * m["rules_mean"]
    dp = stream_info["drift_points"]
    rec = []
    if stream_info["generator"] == "slide":      # reference: first third; start: end of drift
        rec.append(recovery(correct_all, dp[0], dp[1], n))
    else:
        for p in dp:
            rec.append(recovery(correct_all, p, p, n))
    m["recovery"] = rec
    m["correct"] = correct_all
    m["y"] = [y for y, _, _, _ in rows]
    m["pred"] = [p for _, p, _, _ in rows]
    return m


# ------------------------------------------------------------------ references without x
def global_majority_acc(y, warmup):
    """accuracy (%) of always predicting the most frequent class of the evaluated part
    (the reference of the eligibility rule, PROTOCOL.md 3). Uses hindsight."""
    ev = y[warmup:]
    return 100 * max(ev.count(c) for c in set(ev)) / len(ev)


def recent_majority_acc(y, warmup, w):
    """accuracy (%) of a prequential classifier that ignores x: it predicts the most
    frequent class among the last w labels (ties -> smallest class), then sees y_t."""
    counts = {}
    hits = 0
    for t, yt in enumerate(y):
        if t >= warmup:
            pred = max(sorted(counts), key=counts.get)
            hits += pred == yt
        counts[yt] = counts.get(yt, 0) + 1
        if t >= w:
            counts[y[t - w]] -= 1
    return 100 * hits / (len(y) - warmup)


def agreement(pred_a, pred_b, warmup):
    """% of evaluated observations where two models predict the same class."""
    a, b = pred_a[warmup:], pred_b[warmup:]
    return 100 * sum(x == z for x, z in zip(a, b)) / len(a)


# ------------------------------------------------------------------ statistics
def li(d):
    n = len(d)
    return statistics.mean(d) - T975[n - 1] * statistics.stdev(d) / math.sqrt(n)


def mde(d, n):
    """smallest detectable mean difference (two-sided 5 %, power 80 %), normal approx."""
    return (1.96 + 0.8416) * statistics.stdev(d) / math.sqrt(n)


def wilcoxon_exact(d):
    """two-sided exact signed-rank p-value; zeros dropped, ties get average ranks."""
    d = [x for x in d if abs(x) > 1e-12]
    n = len(d)
    if n == 0:
        return 1.0, 0.0
    absd = sorted((abs(x), i) for i, x in enumerate(d))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(absd[j + 1][0] - absd[i][0]) < 1e-12:
            j += 1
        for k in range(i, j + 1):
            ranks[absd[k][1]] = (i + j) / 2 + 1
        i = j + 1
    w_plus = sum(r for r, x in zip(ranks, d) if x > 0)
    total = sum(ranks)
    mean = total / 2
    obs = abs(w_plus - mean)
    count = 0
    for signs in itertools.product((0, 1), repeat=n):
        w = sum(r for r, s in zip(ranks, signs) if s)
        if abs(w - mean) >= obs - 1e-9:
            count += 1
    return count / 2 ** n, w_plus


def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj, running = [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


def chi2_sf_df3(x):
    return math.erfc(math.sqrt(x / 2)) + math.sqrt(2 * x / math.pi) * math.exp(-x / 2)


def friedman(blocks, higher_is_better):
    """blocks: list of [value per model]; returns mean ranks, statistic, p (df = 3)."""
    k, n = len(blocks[0]), len(blocks)
    ranks_sum = [0.0] * k
    for b in blocks:
        vals = [(-v if higher_is_better else v) for v in b]
        order = sorted(range(k), key=lambda i: vals[i])
        r = [0.0] * k
        i = 0
        while i < k:
            j = i
            while j + 1 < k and abs(vals[order[j + 1]] - vals[order[i]]) < 1e-12:
                j += 1
            for q in range(i, j + 1):
                r[order[q]] = (i + j) / 2 + 1
            i = j + 1
        ranks_sum = [a + b for a, b in zip(ranks_sum, r)]
    mean_ranks = [s / n for s in ranks_sum]
    stat = 12 * n / (k * (k + 1)) * sum((r - (k + 1) / 2) ** 2 for r in mean_ranks)
    cd = 2.569 * math.sqrt(k * (k + 1) / (6 * n))           # Nemenyi, k = 4, alpha 0.05
    return {"mean_ranks": dict(zip(MODELS, [round(r, 2) for r in mean_ranks])),
            "chi2": round(stat, 3), "p": chi2_sf_df3(stat), "nemenyi_cd": round(cd, 3)}


def best_variant(rows, margin, churn=0.5):
    """PROTOCOL.md 8.2; rows: {variant: {'LI', 'rules_mean', 'early_rate'}}"""
    ok = {v: r for v, r in rows.items() if r["LI"] >= margin}
    clean = {v: r for v, r in ok.items() if r["early_rate"] <= churn}
    pool = clean or ok
    if pool:
        return min(pool, key=lambda v: pool[v]["rules_mean"]), \
            "non-inferior" + ("" if clean else " (only churn variants)")
    return max(rows, key=lambda v: rows[v]["LI"]), "none non-inferior: highest LI"


# ------------------------------------------------------------------ main
def main():
    g = json.loads(GRIDS.read_text())
    seeds = g["eval_seeds"]
    warmup = g["warmup"]
    OUT.mkdir(parents=True, exist_ok=True)
    summary, stats, report = [], {}, ["# Resultados da avaliação final (seeds 1–10)\n"]
    for stream in json.loads(CHOSEN.read_text())["chosen"]:
        files = run_files(stream)
        info = files["B0"][seeds[0]][0]["stream_info"]
        M = {m: {s: run_metrics(files[m][s][0], load_run(files[m][s][1]), warmup, info)
                 for s in seeds} for m in MODELS}
        timing = run_files(stream, TIMING)
        if timing:
            for m in MODELS:
                for s in seeds:
                    if s not in timing.get(m, {}):
                        raise SystemExit(f"{TIMING}/{stream}: missing {m} seed {s}")
                    t_rows = load_run(timing[m][s][1])
                    e_rows = load_run(files[m][s][1])
                    if [r[:3] for r in t_rows] != [r[:3] for r in e_rows]:
                        raise SystemExit(f"{stream} {m} seed {s}: timing run differs from eval run")
                    M[m][s]["time_ms_per_obs"] = 1000 * sum(r[3] for r in t_rows) / len(t_rows)
            print(f"{stream}: time per observation from {TIMING} (predictions identical)")
        st = {"per_model": {}, "vs_B0": {}, "robustness": {}}
        b0_rules = statistics.mean(M["B0"][s]["rules_mean"] for s in seeds)
        for m in MODELS:
            agg = {}
            for key in ("acc", "f1", "rules_mean", "rules_max", "rules_final",
                        "time_ms_per_obs", "model_size", "removed", "recreated",
                        "recreated_early"):
                vals = [M[m][s][key] for s in seeds]
                agg[key] = (statistics.mean(vals), statistics.stdev(vals))
            agg["compression"] = agg["rules_mean"][0] / b0_rules
            rem = sum(M[m][s]["removed"] for s in seeds)
            agg["early_rate"] = (sum(M[m][s]["recreated_early"] for s in seeds) / rem) if rem else 0.0
            recs = [M[m][s]["recovery"] for s in seeds]
            agg["recovery"] = [{"min_mean": statistics.mean(r[i]["min"] for r in recs),
                                "t_min_mean": statistics.mean(r[i]["t_min"] for r in recs),
                                "recovered": sum(r[i]["recovery_obs"] is not None for r in recs),
                                "recovery_obs_median": (statistics.median(
                                    [r[i]["recovery_obs"] for r in recs if r[i]["recovery_obs"] is not None])
                                    if any(r[i]["recovery_obs"] is not None for r in recs) else None)}
                               for i in range(len(recs[0]))]
            st["per_model"][m] = agg
            summary.append({"stream": stream, "model": m,
                            **{k: round(v[0], 4) for k, v in agg.items() if isinstance(v, tuple)},
                            **{k + "_sd": round(v[1], 4) for k, v in agg.items() if isinstance(v, tuple)},
                            "compression": round(agg["compression"], 4),
                            "early_rate": round(agg["early_rate"], 4)})
        # paired tests vs B0
        for metric, higher in (("acc", True), ("rules_mean", False)):
            ps, rows = [], {}
            for v in MODELS[1:]:
                d = [M[v][s][metric] - M["B0"][s][metric] for s in seeds]
                p, w = wilcoxon_exact(d)
                ps.append(p)
                rows[v] = {"diff_mean": statistics.mean(d), "diff_sd": statistics.stdev(d),
                           "LI": li(d), "wilcoxon_p": p, "W_plus": w, "mde": mde(d, len(d))}
            for v, padj in zip(MODELS[1:], holm(ps)):
                rows[v]["holm_p"] = padj
            st["vs_B0"][metric] = rows
            st.setdefault("friedman", {})[metric] = friedman(
                [[M[m][s][metric] for m in MODELS] for s in seeds], higher)
        # best variant + robustness (margin, warm-up)
        def rows_for(acc_key_fn):
            out = {}
            for v in MODELS[1:]:
                d = [acc_key_fn(v, s) - acc_key_fn("B0", s) for s in seeds]
                out[v] = {"LI": li(d), "rules_mean": st["per_model"][v]["rules_mean"][0],
                          "early_rate": st["per_model"][v]["early_rate"]}
            return out
        base = rows_for(lambda m, s: M[m][s]["acc"])
        st["best"] = dict(zip(("variant", "reason"), best_variant(base, -1.0)))
        for margin in (-0.5, -2.0):
            st["robustness"][f"margin_{-margin}"] = dict(zip(("variant", "reason"),
                                                             best_variant(base, margin)))
        for w in (100, 400):
            acc_w = lambda m, s, w=w: 100 * statistics.mean(M[m][s]["correct"][w:])
            st["robustness"][f"warmup_{w}"] = dict(zip(("variant", "reason"),
                                                       best_variant(rows_for(acc_w), -1.0)))
        # post-results check: does B0 beat classifiers that ignore x?
        refs = {"global": [global_majority_acc(M["B0"][s]["y"], warmup) for s in seeds]}
        for w in RECENT_WINDOWS:
            refs[f"recent_{w}"] = [recent_majority_acc(M["B0"][s]["y"], warmup, w) for s in seeds]
        st["without_x"] = {"B0_acc": statistics.mean(M["B0"][s]["acc"] for s in seeds), "references": {}}
        for name, accs in refs.items():
            gain = [M["B0"][s]["acc"] - a for s, a in zip(seeds, accs)]
            st["without_x"]["references"][name] = {
                "acc": statistics.mean(accs), "B0_gain_mean": statistics.mean(gain),
                "B0_gain_sd": statistics.stdev(gain), "B0_gain_min": min(gain)}
        st["without_x"]["agreement_with_B0"] = {
            v: statistics.mean(agreement(M[v][s]["pred"], M["B0"][s]["pred"], warmup) for s in seeds)
            for v in MODELS[1:]}
        stats[stream] = st
        # report
        report.append(f"\n## {stream}\n")
        report.append("| Modelo | Accuracy (%) | Macro-F1 (%) | Regras | Compressão | Removidas | "
                      "Recriadas (precoces) | Taxa precoce | ms/obs |")
        report.append("|---|---|---|---|---|---|---|---|---|")
        for m in MODELS:
            a = st["per_model"][m]
            report.append(f"| {m} | {a['acc'][0]:.2f} ± {a['acc'][1]:.2f} | {a['f1'][0]:.2f} ± {a['f1'][1]:.2f} | "
                          f"{a['rules_mean'][0]:.1f} ± {a['rules_mean'][1]:.1f} | {a['compression']:.2f} | "
                          f"{a['removed'][0]:.0f} | {a['recreated'][0]:.0f} ({a['recreated_early'][0]:.0f}) | "
                          f"{a['early_rate']:.2f} | {a['time_ms_per_obs'][0]:.2f} |")
        report.append("\n| Variante | Δ accuracy (p.p.) | LI | Wilcoxon p (Holm) | Δ regras | Wilcoxon p (Holm) | MDE accuracy |")
        report.append("|---|---|---|---|---|---|---|")
        for v in MODELS[1:]:
            a, r = st["vs_B0"]["acc"][v], st["vs_B0"]["rules_mean"][v]
            report.append(f"| {v} | {a['diff_mean']:+.2f} ± {a['diff_sd']:.2f} | {a['LI']:+.2f} | "
                          f"{a['wilcoxon_p']:.4f} ({a['holm_p']:.4f}) | {r['diff_mean']:+.1f} | "
                          f"{r['wilcoxon_p']:.4f} ({r['holm_p']:.4f}) | {a['mde']:.2f} |")
        for metric in ("acc", "rules_mean"):
            f = st["friedman"][metric]
            report.append(f"\nFriedman ({metric}): χ² = {f['chi2']}, p = {f['p']:.2g}; "
                          f"rankings médios {f['mean_ranks']}; Nemenyi CD = {f['nemenyi_cd']}")
        report.append(f"\n**Melhor (8.2):** {st['best']['variant']} ({st['best']['reason']}). "
                      f"Robustez: " + "; ".join(f"{k} → {v['variant']}" for k, v in st["robustness"].items()))
        rec_lines = []
        for m in MODELS:
            for i, rc in enumerate(st["per_model"][m]["recovery"]):
                rec_lines.append(f"{m} drift {i + 1}: mínimo {100 * rc['min_mean']:.1f} % "
                                 f"(≈ {rc['t_min_mean']:.0f} obs depois), recuperou em "
                                 f"{rc['recovered']}/10 seeds, mediana {rc['recovery_obs_median']} obs")
        report.append("\nRecuperação (janela de 500, 95 % do valor antes do drift):\n- " + "\n- ".join(rec_lines))
        wx = st["without_x"]
        names = {"global": "classe maioritária global (regra de elegibilidade)",
                 **{f"recent_{w}": f"classe maioritária das últimas {w} labels" for w in RECENT_WINDOWS}}
        report.append("\n**Verificação depois dos resultados (03/12): o B0 ganha a classificadores que "
                      "não usam x?**\n")
        report.append("| Referência (não usa x) | Accuracy (%) | B0 − referência (p.p.) | Mínimo nas seeds |")
        report.append("|---|---|---|---|")
        for name, r in wx["references"].items():
            report.append(f"| {names[name]} | {r['acc']:.2f} | {r['B0_gain_mean']:+.2f} ± {r['B0_gain_sd']:.2f} | "
                          f"{r['B0_gain_min']:+.2f} |")
        report.append("\nPrevisões iguais às do B0 (% das observações depois do warm-up): " +
                      "; ".join(f"{v} {a:.2f} %" for v, a in wx["agreement_with_B0"].items()))
    with (OUT / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        return round(o, 6) if isinstance(o, float) else o
    (OUT / "stats.json").write_text(json.dumps(clean(stats), indent=2))
    (OUT / "report.md").write_text("\n".join(report) + "\n")
    print("\n".join(report))


if __name__ == "__main__":
    main()
