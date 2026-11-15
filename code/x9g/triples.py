"""Ensemble competence and error concordance across model triples (version x9g; no model calls). Added 6 November 2026.
Exploratory; nothing here touches the registered analysis. Jev is excluded.

Question: as a three-model ensemble's members become more accurate on average (top-1), what happens to the concordance
of their errors, and to what the ensemble adds over its members?

Unit: every triple of models drawn from three different lineages among the 26 comparison models and the frontier
trio (OpenRouter records primary; native records as a sensitivity). For each triple, on the case-steps where all three
answered:
  mean_acc            mean member top-1 accuracy (the competence axis)
  best_acc            accuracy of the member that is most accurate on those items
  plurality_acc       plurality vote; when all three disagree, the most accurate member's answer (primary) or the least
                      accurate member's answer (sensitivity)
  gain_vs_mean        plurality_acc - mean_acc (what the ensemble adds over a typical member)
  gain_vs_best        plurality_acc - best_acc (whether the ensemble beats its best member)
  oracle_gain         share of items any member gets right, minus best_acc (ceiling a perfect arbiter would reach)
  maj_correct         share of items with at least two members correct; maj_correct_indep is the same quantity if the
                      members' correctness were independent at their observed accuracies; shortfall = observed - indep
  conc_given_2wrong   among items with at least two members wrong, the share where two or more chose the same wrong
                      option (the route by which a vote turns shared error into a confident wrong answer)
  unanimity_rate      share of items on which all three give the same answer
  silent_error        share of items on which all three give the same wrong answer (an error no disagreement flags)
  silent_share_of_errors  silent_error as a share of the ensemble's (plurality) errors
  silent_excess       on all-wrong items, observed three-way agreement minus that expected if the three drew their
                      wrong options from the other missers' choices for that item (hypergeometric, items with at least
                      three other missers), expressed per item of the triple
  same_wrong          mean over the three pairs of the raw same-wrong-option rate on double misses
  excess              mean over the three pairs of the leave-pair-out excess same-wrong rate (x9f null, all other models)

Across triples each quantity is regressed on mean_acc; gain_vs_mean and gain_minus_indep are also regressed on mean_acc with the spread of
member accuracy (SD) and with excess added, to ask how much of any decline concordance accounts for. Triples share
models and items, so no triple-level independence is assumed: every interval is from the case bootstrap (300 cases
reweighted with A.boot_weights; item nulls held at full-data values; regressions refitted in every resample). Models
are treated as fixed. Sensitivities: native frontier records; Google lineages (Gemini, Gemma) treated as one lab;
same-era triples only; triples without the two 8B Llama models; the least-accurate fallback.

  python triples.py --cases CASES --native Q2_MAIN --openrouter G2G_MAIN --gen G2_MAIN --slate slate.json --out-dir OUT [--B 2000]

Outputs: triples.csv, triple_bins.csv, triple_summary.json, fig_triples.png.
"""
import argparse
import itertools
import json
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd

_h = os.path.dirname(os.path.abspath(__file__))
for _p in (_h, os.path.join(_h, "..", "x9f"), os.path.join(_h, "..", "x9"), os.path.join(_h, "..", "x7")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import analyze2 as A  # noqa: E402
import generations as G  # noqa: E402
import revision as RV  # noqa: E402

TRIO = list(G.FRONTIER)
SMALL = {"llama-3.1-8b", "aion-rp-llama-3.1-8b"}
LAB = {"google_gemma": "google", "google_gemini": "google"}


def ci(bt):
    return A.ci95(bt)


def slope_draws(x, y):
    """OLS slope of y on x per row (rows = resamples, columns = triples)."""
    xm = x - x.mean(1, keepdims=True)
    ym = y - y.mean(1, keepdims=True)
    return (xm * ym).sum(1) / (xm * xm).sum(1)


def multi_draws(cols, y):
    """OLS coefficients per resample; cols is a list of (B x T) arrays, intercept added."""
    B, T = y.shape
    out = np.empty((B, len(cols) + 1))
    for b in range(B):
        X = np.column_stack([np.ones(T)] + [c[b] for c in cols])
        out[b] = np.linalg.lstsq(X, y[b], rcond=None)[0]
    return out


def build(AG, names, meta_of, panel, cases, items, item_ci, n, W):
    """Pair cache and triple case-level sums for one universe of agents."""
    cnt = RV.panel_counts(AG, panel)
    WT = W.astype(np.float32)

    def draws(num, den):
        return (WT @ num.astype(np.float32)) / np.maximum(WT @ den.astype(np.float32), 1e-9)

    pair = {}
    for a, b in itertools.combinations(names, 2):
        r = RV.pair_items(AG, a, b, panel, cnt)
        ia, ib = AG.wrong(a), AG.wrong(b)
        both = np.where(ia & ib)[0]
        same_raw = np.array([float(AG.top[a][t] == AG.top[b][t]) for t in both])
        pair[(a, b)] = {
            "ex_num": np.bincount(item_ci[r["idx"]], weights=r["same"] - r["null"], minlength=n),
            "ex_den": np.bincount(item_ci[r["idx"]], minlength=n).astype(float),
            "sw_num": np.bincount(item_ci[both], weights=same_raw, minlength=n),
            "sw_den": np.bincount(item_ci[both], minlength=n).astype(float),
            "excess": float((r["same"] - r["null"]).mean()) if len(r["idx"]) else np.nan,
            "same_wrong": float(same_raw.mean()) if len(both) else np.nan,
        }
    for k, v in pair.items():
        v["ex_draw"] = draws(v["ex_num"][:, None], v["ex_den"][:, None])[:, 0]
        v["sw_draw"] = draws(v["sw_num"][:, None], v["sw_den"][:, None])[:, 0]

    lin = lambda x: meta_of(x)["lineage"]  # noqa: E731
    trip = [t for t in itertools.combinations(names, 3) if len({lin(x) for x in t}) == 3]
    keys = ["n", "c0", "c1", "c2", "plur_best", "plur_worst", "oracle", "ge2c", "ge2w", "conc2w", "unan", "silent", "aw_n", "aw_obs", "aw_exp"]
    S = {k: np.zeros((n, len(trip))) for k in keys}
    rows = []
    for j, t in enumerate(trip):
        ok = np.all([~np.isnan(AG.cor[x]) for x in t], axis=0)
        ids = np.where(ok)[0]
        cor = np.stack([AG.cor[x][ids] for x in t])
        top = np.stack([AG.top[x][ids] for x in t])
        accs = cor.mean(1)
        order = np.argsort(-accs)  # members by accuracy on these items, best first
        cor, top = cor[order], top[order]
        tt = tuple(np.array(t)[order])
        corr_opt = np.array([cases[items[i][0]]["correct"] for i in ids], dtype=object)
        L = len(ids)
        pb, pw, c2w, unan, silent = np.zeros(L), np.zeros(L), np.zeros(L), np.zeros(L), np.zeros(L)
        aw_n, aw_obs, aw_exp = np.zeros(L), np.zeros(L), np.zeros(L)
        for k in range(L):
            c = Counter(top[:, k])
            o, m = c.most_common(1)[0]
            unan[k] = float(m == 3)
            if cor[:, k].sum() == 0:
                silent[k] = float(m == 3)
                # expected three-way agreement if the three drew their wrong options from the other missers' choices
                ref = Counter(cnt[ids[k]])
                for i in range(3):
                    ref[top[i, k]] -= 1
                nr = sum(v for v in ref.values() if v > 0)
                if nr >= 3:
                    aw_n[k], aw_obs[k] = 1.0, float(m == 3)
                    aw_exp[k] = sum(v * (v - 1) * (v - 2) for v in ref.values() if v > 0) / (nr * (nr - 1) * (nr - 2))
            if m >= 2:
                pb[k] = pw[k] = float(o == corr_opt[k])
            else:
                pb[k], pw[k] = cor[0, k], cor[2, k]
            wrong = [top[i, k] for i in range(3) if cor[i, k] == 0]
            if len(wrong) >= 2:
                c2w[k] = float(max(Counter(wrong).values()) >= 2)
        ncor = cor.sum(0)
        vals = {"n": np.ones(len(ids)), "c0": cor[0], "c1": cor[1], "c2": cor[2], "plur_best": pb, "plur_worst": pw,
                "oracle": (ncor >= 1).astype(float), "ge2c": (ncor >= 2).astype(float), "ge2w": (ncor <= 1).astype(float), "conc2w": c2w,
                "unan": unan, "silent": silent, "aw_n": aw_n, "aw_obs": aw_obs, "aw_exp": aw_exp}
        for k in keys:
            S[k][:, j] = np.bincount(item_ci[ids], weights=vals[k], minlength=n)
        p = accs[order]
        pr = [tuple(sorted(q, key=names.index)) for q in itertools.combinations(tt, 2)]
        rows.append({"models": "|".join(tt), "eras": "|".join(meta_of(x)["era"] for x in tt), "lineages": "|".join(lin(x) for x in tt),
                     "frontier_triple": set(x.split("@")[0] for x in t) == set(TRIO), "n_items": int(len(ids)),
                     "acc_best_member": p[0], "acc_mid_member": p[1], "acc_worst_member": p[2], "mean_acc": p.mean(), "acc_sd": p.std(),
                     "plurality_acc": pb.mean(), "plurality_acc_worst_fallback": pw.mean(),
                     "gain_vs_mean": pb.mean() - p.mean(), "gain_vs_best": pb.mean() - p[0], "oracle_gain": (ncor >= 1).mean() - p[0],
                     "maj_correct": (ncor >= 2).mean(),
                     "maj_correct_indep": p[0] * p[1] + p[0] * p[2] + p[1] * p[2] - 2 * p.prod(),
                     "conc_given_2wrong": c2w.sum() / max((ncor <= 1).sum(), 1),
                     "unanimity_rate": unan.mean(), "silent_error": silent.mean(),
                     "silent_share_of_errors": silent.sum() / max((1 - pb).sum(), 1),
                     "silent_excess": (aw_obs.sum() - aw_exp.sum()) / L,
                     "same_wrong": np.nanmean([pair[q]["same_wrong"] for q in pr]), "excess": np.nanmean([pair[q]["excess"] for q in pr]),
                     "_pairs": pr})
    T = pd.DataFrame(rows)
    T["shortfall"] = T.maj_correct - T.maj_correct_indep
    T["gain_indep"] = T.maj_correct_indep - T.mean_acc
    T["gain_minus_indep"] = T.plurality_acc - T.maj_correct_indep
    # resample draws (B x triples)
    D = {k: (WT @ S[k].astype(np.float32)) for k in keys}
    nn = np.maximum(D["n"], 1e-9)
    c = [D[f"c{i}"] / nn for i in range(3)]
    d = {"mean_acc": (c[0] + c[1] + c[2]) / 3, "best_acc": np.maximum(np.maximum(c[0], c[1]), c[2]),
         "acc_sd": np.std(np.stack(c), axis=0)}
    d["plurality_acc"] = D["plur_best"] / nn
    d["gain_vs_mean"] = d["plurality_acc"] - d["mean_acc"]
    d["gain_vs_best"] = d["plurality_acc"] - d["best_acc"]
    d["gain_vs_mean_worst_fallback"] = D["plur_worst"] / nn - d["mean_acc"]
    d["oracle_gain"] = D["oracle"] / nn - d["best_acc"]
    d["maj_correct"] = D["ge2c"] / nn
    indep = c[0] * c[1] + c[0] * c[2] + c[1] * c[2] - 2 * c[0] * c[1] * c[2]
    d["shortfall"] = d["maj_correct"] - indep
    d["gain_indep"] = indep - d["mean_acc"]
    d["gain_minus_indep"] = d["plurality_acc"] - indep
    d["conc_given_2wrong"] = D["conc2w"] / np.maximum(D["ge2w"], 1e-9)
    d["unanimity_rate"] = D["unan"] / nn
    d["silent_error"] = D["silent"] / nn
    d["silent_share_of_errors"] = D["silent"] / np.maximum(D["n"] - D["plur_best"], 1e-9)
    d["silent_excess"] = (D["aw_obs"] - D["aw_exp"]) / nn
    d["excess"] = np.stack([np.nanmean(np.stack([pair[q]["ex_draw"] for q in pr]), 0) for pr in T._pairs], 1)
    d["same_wrong"] = np.stack([np.nanmean(np.stack([pair[q]["sw_draw"] for q in pr]), 0) for pr in T._pairs], 1)
    return T.drop(columns="_pairs"), d


OUTCOMES = ["gain_vs_mean", "gain_indep", "gain_minus_indep", "gain_vs_best", "oracle_gain", "shortfall", "conc_given_2wrong", "same_wrong", "excess",
            "unanimity_rate", "silent_error", "silent_share_of_errors", "silent_excess", "gain_vs_mean_worst_fallback"]


def analyse(T, d, sel, label):
    """Slopes on mean accuracy and the decomposition, for the triples in boolean mask sel."""
    j = np.where(sel)[0]
    x, xb = T.mean_acc.values[j], d["mean_acc"][:, j]
    res = {"label": label, "n_triples": int(len(j)), "mean_acc_range": [float(x.min()), float(x.max())]}
    for y in OUTCOMES:
        if y == "gain_vs_mean_worst_fallback":
            yv = T.plurality_acc_worst_fallback.values[j] - x
        else:
            yv = T[y].values[j]
        b = float(np.polyfit(x, yv, 1)[0])
        bt = slope_draws(xb.astype(float), d[y][:, j].astype(float))
        res[f"slope_{y}"] = {"estimate": b, "ci95": ci(bt), "per_10_points": b / 10}
    # decomposition: does concordance account for the competence trend in the ensemble's gain?
    sd, sdb = T.acc_sd.values[j], d["acc_sd"][:, j].astype(float)
    ex, exb = T.excess.values[j], d["excess"][:, j].astype(float)
    for yname in ("gain_vs_mean", "gain_minus_indep"):
        y, yb = T[yname].values[j], d[yname][:, j].astype(float)
        full = lambda cols: np.linalg.lstsq(np.column_stack([np.ones(len(j))] + cols), y, rcond=None)[0]  # noqa: E731
        m1, m2 = full([x, sd]), full([x, sd, ex])
        b1 = multi_draws([xb, sdb], yb)
        b2 = multi_draws([xb, sdb, exb], yb)
        res[f"{yname}_on_acc_and_spread"] = {"acc": {"estimate": float(m1[1]), "ci95": ci(b1[:, 1])}, "spread": {"estimate": float(m1[2]), "ci95": ci(b1[:, 2])}}
        res[f"{yname}_on_acc_spread_excess"] = {"acc": {"estimate": float(m2[1]), "ci95": ci(b2[:, 1])}, "spread": {"estimate": float(m2[2]), "ci95": ci(b2[:, 2])},
                                                "excess": {"estimate": float(m2[3]), "ci95": ci(b2[:, 3])}}
        res[f"{yname}_share_of_acc_slope_accounted_for_by_excess"] = {"estimate": float(1 - m2[1] / m1[1]), "ci95": ci(1 - b2[:, 1] / b1[:, 1]),
                                                                       "note": "only meaningful when the acc slope without excess is clearly non-zero"}
    return res


def bins(T, d, nb=5):
    q = pd.qcut(T.mean_acc, nb, labels=False)
    rows = []
    for k in range(nb):
        j = np.where(q.values == k)[0]
        r = {"bin": k + 1, "n_triples": int(len(j)), "mean_acc_lo": float(T.mean_acc.values[j].min()), "mean_acc_hi": float(T.mean_acc.values[j].max())}
        for y in ["mean_acc", "best_acc", "plurality_acc", "gain_vs_mean", "gain_indep", "gain_minus_indep", "gain_vs_best", "oracle_gain", "shortfall", "conc_given_2wrong", "same_wrong", "excess", "silent_error", "silent_share_of_errors", "silent_excess"]:
            col = T[y] if y in T else (T.acc_best_member if y == "best_acc" else None)
            r[y] = float(col.values[j].mean())
            lo, hi = ci(np.nanmean(d[y][:, j].astype(float), 1))
            r[f"{y}_lo"], r[f"{y}_hi"] = lo, hi
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    for k in ("cases", "native", "openrouter", "gen", "slate", "out-dir"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--min-coverage", type=float, default=0.8)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    cases, order = A.load_cases(a.cases)
    n = len(order)
    meta = dict(G.FRONTIER)
    for e in json.load(open(a.slate)):
        meta[e["label"]] = {"era": str(e["era"]), "lineage": e["lineage"], "base": e.get("base"), "label": e["label"]}
    comp_all = [m for m in meta if m not in G.FRONTIER]
    Dn, _ = RV.load(a.native, cases, set(TRIO))
    Do, _ = RV.load(a.openrouter, cases, set(TRIO))
    Dg, _ = RV.load(a.gen, cases, set(comp_all))
    items = [(c, s) for c in order for s in cases[c]["steps"] if s != "0"]
    I = len(items)
    AG = RV.Agents(items, cases)
    for m in TRIO:
        AG.add(f"{m}@or", Do[Do.model == m])
        AG.add(f"{m}@nat", Dn[Dn.model == m])
    comp = []
    for m in comp_all:
        g = Dg[Dg.model == m]
        if len(g) / I >= a.min_coverage:
            AG.add(m, g)
            comp.append(m)
    meta_of = lambda x: meta[x.split("@")[0]]  # noqa: E731
    item_ci = np.array([order.index(c) for c, _ in items])
    W = A.boot_weights(n, a.B)
    print(f"{I} items; {len(comp)} comparison models; B = {a.B}", flush=True)

    out = {"B": a.B, "n_cases": n, "n_items": I, "comparison_models": comp}
    F = [f"{m}@or" for m in TRIO]
    FN = [f"{m}@nat" for m in TRIO]
    T, d = build(AG, comp + F, meta_of, comp + F, cases, items, item_ci, n, W)
    print(f"{len(T)} cross-lineage triples (OpenRouter frontier records)", flush=True)
    labs = T.lineages.str.split("|").apply(lambda L: len({LAB.get(x, x) for x in L}) == 3)
    same_era = T.eras.str.split("|").apply(lambda L: len(set(L)) == 1)
    no_small = T.models.str.split("|").apply(lambda L: not (set(L) & SMALL))
    allm = np.ones(len(T), bool)
    res = {"primary": analyse(T, d, allm, "all cross-lineage triples, OpenRouter frontier records"),
           "google_one_lab": analyse(T, d, labs.values, "Gemini and Gemma treated as one lab"),
           "same_era": analyse(T, d, same_era.values, "triples whose three members share an era"),
           "without_8b_llamas": analyse(T, d, no_small.values, "triples without Llama 3.1 8B or its Aion fine-tune")}
    print("  native-record sensitivity ...", flush=True)
    Tn, dn = build(AG, comp + FN, meta_of, comp + FN, cases, items, item_ci, n, W)
    res["native_frontier_records"] = analyse(Tn, dn, np.ones(len(Tn), bool), "all cross-lineage triples, native frontier records")
    out["analyses"] = res

    # the frontier triple against the fitted lines and its nearest-competence neighbours
    fr = np.where(T.frontier_triple.values)[0][0]
    ft = {"models": T.models.iloc[fr], "n_items": int(T.n_items.iloc[fr])}
    for y in ["mean_acc", "acc_best_member", "plurality_acc", "gain_vs_mean", "gain_vs_best", "oracle_gain", "maj_correct", "maj_correct_indep",
              "shortfall", "gain_indep", "gain_minus_indep", "conc_given_2wrong", "same_wrong", "excess", "unanimity_rate", "silent_error",
              "silent_share_of_errors", "silent_excess"]:
        ft[y] = float(T[y].iloc[fr])
    for y in ["gain_vs_mean", "gain_minus_indep", "gain_vs_best", "conc_given_2wrong", "excess", "silent_share_of_errors", "silent_excess"]:
        b1, b0 = np.polyfit(T.mean_acc, T[y], 1)
        bt = []
        for b in range(a.B):
            xb, yb = d["mean_acc"][b].astype(float), d[y][b].astype(float)
            s = np.polyfit(xb, yb, 1)
            bt.append(yb[fr] - (s[0] * xb[fr] + s[1]))
        ft[f"{y}_residual_from_line"] = {"estimate": float(T[y].iloc[fr] - (b1 * T.mean_acc.iloc[fr] + b0)), "ci95": ci(np.array(bt))}
    top = T.sort_values("mean_acc", ascending=False).head(20)
    ft["rank_by_mean_acc"] = int((T.mean_acc > T.mean_acc.iloc[fr]).sum() + 1)
    ft["top20_by_mean_acc_mean_gain_vs_mean"] = float(top.gain_vs_mean.mean())
    out["frontier_triple"] = ft

    T.to_csv(f"{a.out_dir}/triples.csv", index=False)
    Bn = bins(T, d)
    Bn.to_csv(f"{a.out_dir}/triple_bins.csv", index=False)
    json.dump(out, open(f"{a.out_dir}/triple_summary.json", "w"), indent=1, default=float)

    P = res["primary"]
    print("\nPrimary: slopes on mean member accuracy (per unit accuracy; 95% case-bootstrap CI)", flush=True)
    for y in OUTCOMES:
        s = P[f"slope_{y}"]
        print(f"  {y:30s} {s['estimate']:+.3f}  ({s['ci95'][0]:+.3f} to {s['ci95'][1]:+.3f})", flush=True)
    for yname in ("gain_vs_mean", "gain_minus_indep"):
        for suf in ("on_acc_and_spread", "on_acc_spread_excess", "share_of_acc_slope_accounted_for_by_excess"):
            print(f"  {yname} {suf}:", json.dumps(P[f"{yname}_{suf}"], default=float), flush=True)
    print("\nBy quintile of mean member accuracy:", flush=True)
    print(Bn[["bin", "n_triples", "mean_acc_lo", "mean_acc_hi", "gain_vs_mean", "gain_vs_mean_lo", "gain_vs_mean_hi", "gain_indep", "gain_minus_indep", "gain_minus_indep_lo", "gain_minus_indep_hi", "gain_vs_best",
              "conc_given_2wrong", "excess", "shortfall", "silent_share_of_errors", "silent_excess"]].round(3).to_string(index=False), flush=True)
    print("\nSensitivities, slope of gain_vs_mean and of excess on mean accuracy:", flush=True)
    for k, r in res.items():
        g, e, gi = r["slope_gain_vs_mean"], r["slope_excess"], r["slope_gain_minus_indep"]
        print(f"  {k:26s} n={r['n_triples']:5d}  gain {g['estimate']:+.3f} ({g['ci95'][0]:+.3f} to {g['ci95'][1]:+.3f})"
              f"  gain-indep {gi['estimate']:+.3f} ({gi['ci95'][0]:+.3f} to {gi['ci95'][1]:+.3f})"
              f"  excess {e['estimate']:+.3f} ({e['ci95'][0]:+.3f} to {e['ci95'][1]:+.3f})", flush=True)
    print("\nFrontier triple:", json.dumps(ft, indent=1, default=float), flush=True)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
        o = ~T.frontier_triple
        for k, (y, lab) in enumerate([("gain_vs_mean", "Plurality accuracy minus mean member accuracy"),
                                      ("silent_share_of_errors", "Share of ensemble errors on which all three agree"),
                                      ("excess", "Excess same-wrong rate (mean of the three pairs)")]):
            sc = ax[k].scatter(T.mean_acc[o], T[y][o], c=T.excess[o] if k == 0 else T.acc_sd[o], s=6, alpha=0.5, cmap="viridis")
            ax[k].scatter(T.mean_acc[~o], T[y][~o], marker="*", s=220, c="#d62728", edgecolor="k", label="frontier trio", zorder=5)
            xs = np.linspace(T.mean_acc.min(), T.mean_acc.max(), 50)
            b1, b0 = np.polyfit(T.mean_acc, T[y], 1)
            ax[k].plot(xs, b1 * xs + b0, "k--", lw=1)
            mids = (Bn.mean_acc_lo + Bn.mean_acc_hi) / 2
            ax[k].errorbar(mids, Bn[y], yerr=[Bn[y] - Bn[f"{y}_lo"], Bn[f"{y}_hi"] - Bn[y]], fmt="o-", color="k", ms=4, lw=1, capsize=2)
            ax[k].axhline(0, color="grey", lw=0.6)
            ax[k].set_xlabel("Mean member top-1 accuracy")
            ax[k].set_title(lab, fontsize=10)
            fig.colorbar(sc, ax=ax[k], label="triple excess" if k == 0 else "SD of member accuracy")
        ax[0].legend(loc="lower left", fontsize=8)
        fig.tight_layout()
        fig.savefig(f"{a.out_dir}/fig_triples.png", dpi=150)
    except Exception as e:  # figure is optional
        print("figure skipped:", e, flush=True)


if __name__ == "__main__":
    main()
