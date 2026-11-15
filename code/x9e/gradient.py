"""Frontier gradient regression and weak-end checks (version x9e; no model calls). Added 6 November 2026.
Exploratory; nothing here touches the registered analysis. Jev is excluded.

Three things x9c left open.

  1. Self-inclusion in the null. x9c's item-specific null counts the wrong options of EVERY model that missed the
     item, including the two models in the pair being scored. A pair that agrees adds to the same option's count and
     so inflates its own null, biasing its excess downward, and the bias is larger on items with few missers. This
     script recomputes every pair's null leaving that pair out (counts over the other missers only, items with fewer
     than two other missers dropped) and reports both nulls side by side.
  2. The gradient. Each comparison model's mean excess against the three frontier models is regressed on the model's
     own top-1 accuracy: linear and quadratic fits, case-bootstrap intervals on the slope, the quadratic term and
     the zero crossing, a jackknife over models, and a split-half version in which accuracy is measured on one half
     of the cases and the excess on the other half (the naive fit shares item noise between the two axes). The
     frontier trio's own excess is compared with what the line predicts at its accuracy.
  3. The weak end. Whether the small positive excess among low-accuracy pairs survives the leave-pair-out null, and
     whether it is reproducible at all: pair excess is computed on two random halves of the cases and correlated
     across pairs within each accuracy tercile (Spearman-Brown corrected), so a tercile whose reliability is near
     zero is measuring noise. Also a jackknife over models on the weak tercile mean.

  python gradient.py --cases CASES --frontier FRONTIER --gen G2_MAIN --slate slate.json --out-dir OUT [--B 2000] [--splits 200]

Outputs: pairs5.csv, curves5.csv, gradient5.csv, gradient5_summary.json, fig_gradient.png.
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

_h = os.path.dirname(os.path.abspath(__file__))
for _p in (_h, os.path.join(_h, "..", "x9b"), os.path.join(_h, "..", "x9"), os.path.join(_h, "..", "x7")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import analyze2 as A  # noqa: E402
import generations as G  # noqa: E402
import generations2 as G2  # noqa: E402

PRNG = np.random.default_rng(A.SEED + 23)


def fit(x, y, deg):
    return np.polyfit(x, y, deg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--frontier", required=True)
    ap.add_argument("--gen", required=True)
    ap.add_argument("--slate", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--splits", type=int, default=200)
    ap.add_argument("--min-coverage", type=float, default=0.8)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    cases, order = A.load_cases(a.cases)
    n = len(order)
    meta = dict(G.FRONTIER)
    for e in json.load(open(a.slate)):
        meta[e["label"]] = {"era": str(e["era"]), "lineage": e["lineage"], "base": e.get("base"), "label": e["label"]}
    D = pd.concat([G2.load_long_top(a.frontier, cases, set(G.FRONTIER)),
                   G2.load_long_top(a.gen, cases, set(meta) - set(G.FRONTIER))],
                  ignore_index=True).drop_duplicates(["model", "case_id", "step"], keep="last")
    items = sorted({(c, s) for c, s in zip(D.case_id, D.step)}, key=lambda t: (order.index(t[0]), A.STEP_ORDER.index(t[1])))
    item_ix = {t: i for i, t in enumerate(items)}
    I = len(items)
    cov = D.groupby("model").size() / I
    models = [m for m in meta if m in set(D.model) and cov[m] >= a.min_coverage]
    Mn = len(models)
    mi = {m: k for k, m in enumerate(models)}
    item_ci = np.array([order.index(c) for c, _ in items])
    Y = np.full((Mn, I), np.nan)
    TOP = np.full((Mn, I), None, dtype=object)
    for r in D.itertuples():
        if r.model in mi:
            j = item_ix[(r.case_id, r.step)]
            Y[mi[r.model], j] = 1.0 - r.miss
            TOP[mi[r.model], j] = r.top
    mask = ~np.isnan(Y)
    has_top = np.array([[t is not None for t in row] for row in TOP])
    wrong = (Y == 0) & mask & has_top
    acc = np.nanmean(Y, axis=1)
    print(f"{I} items, {Mn} models", flush=True)

    # per-item wrong-option counts: n_t missers, S_t = sum c_o (c_o - 1), CNT[k,t] = count of model k's option
    nt = np.zeros(I)
    St = np.zeros(I)
    CNT = np.zeros((Mn, I))
    for t in range(I):
        ks = np.where(wrong[:, t])[0]
        if len(ks) < 2:
            continue
        opts = [TOP[k, t] for k in ks]
        vals, counts = np.unique(opts, return_counts=True)
        cmap = dict(zip(vals, counts))
        nt[t] = len(ks)
        St[t] = float((counts * (counts - 1)).sum())
        for k, o in zip(ks, opts):
            CNT[k, t] = cmap[o]

    W = A.boot_weights(n, a.B)
    # per-model accuracy bootstrap draws
    accb = {}
    for i in range(Mn):
        ok = mask[i]
        w = W[:, item_ci[ok]]
        accb[models[i]] = (w * Y[i, ok][None, :]).sum(1) / w.sum(1)

    rows, draws, halves, cache = [], {}, {}, {}
    split_sets = [PRNG.permutation(n) for _ in range(a.splits)]
    inA = np.zeros((a.splits, n), dtype=bool)  # inA[s, case] = case in the first half of split s
    for s_, perm in enumerate(split_sets):
        inA[s_, perm[: n // 2]] = True
    for i, j in itertools.combinations(range(Mn), 2):
        mA, mB = models[i], models[j]
        idx = np.where(wrong[i] & wrong[j])[0]
        if len(idx) == 0:
            continue
        same = np.array([float(TOP[i, t] == TOP[j, t]) for t in idx])
        n_self = nt[idx]
        null_self = St[idx] / (n_self * (n_self - 1))
        ca, cb = CNT[i, idx], CNT[j, idx]
        S_ex = St[idx] - 2 * (ca - 1) - 2 * (cb - 1 - same)
        n_ex = n_self - 2
        keep = n_ex >= 2
        null_lpo = np.full(len(idx), np.nan)
        null_lpo[keep] = S_ex[keep] / (n_ex[keep] * (n_ex[keep] - 1))
        ex_self = same - null_self
        ex_lpo = (same - null_lpo)[keep]
        ci_all, ci_keep = item_ci[idx], item_ci[idx[keep]]
        w1, w2 = W[:, ci_all], W[:, ci_keep]
        bt_self = (w1 * ex_self[None, :]).sum(1) / w1.sum(1)
        bt_lpo = (w2 * ex_lpo[None, :]).sum(1) / w2.sum(1) if keep.sum() else np.full(a.B, np.nan)
        draws[(mA, mB)] = bt_lpo
        lo, hi = A.ci95(bt_lpo)
        # split-half excess (leave-pair-out), for reliability
        hA, hB = [], []
        for s_ in range(a.splits):
            selA = inA[s_, ci_keep]
            hA.append(ex_lpo[selA].mean() if selA.any() else np.nan)
            hB.append(ex_lpo[~selA].mean() if (~selA).any() else np.nan)
        halves[(mA, mB)] = (np.array(hA), np.array(hB))
        cache[(mA, mB)] = (idx[keep], ex_lpo)
        ea, eb = meta[mA]["era"], meta[mB]["era"]
        rows.append({"model_a": mA, "model_b": mB, "same_lab": meta[mA]["lineage"] == meta[mB]["lineage"],
                     "era_a": ea, "era_b": eb, "same_era": ea == eb,
                     "shared_base": bool(meta[mA]["base"] and meta[mA]["base"] == meta[mB]["base"]),
                     "frontier_pair": mA in G.FRONTIER and mB in G.FRONTIER,
                     "with_frontier": (mA in G.FRONTIER) != (mB in G.FRONTIER),
                     "mean_accuracy": float((acc[i] + acc[j]) / 2),
                     "n_both_wrong": int(len(idx)), "n_scored_lpo": int(keep.sum()),
                     "same_wrong_rate": float(same.mean()),
                     "null_self": float(np.mean(null_self)), "null_lpo": float(np.nanmean(null_lpo)),
                     "excess_self": float(ex_self.mean()), "excess": float(ex_lpo.mean()) if keep.sum() else np.nan,
                     "excess_lo": lo, "excess_hi": hi})
    PT = pd.DataFrame(rows)
    PT.to_csv(f"{a.out_dir}/pairs5.csv", index=False)
    print(f"leave-pair-out scored {PT.n_scored_lpo.sum()} of {PT.n_both_wrong.sum()} double-miss items", flush=True)

    def gmean(sel, col="excess"):
        s = PT[sel]
        if not len(s):
            return {"n_pairs": 0, "estimate": np.nan, "ci95": [np.nan, np.nan]}
        bt = np.nanmean(np.stack([draws[(r.model_a, r.model_b)] for r in s.itertuples()]), axis=0)
        lo, hi = A.ci95(bt)
        return {"n_pairs": int(len(s)), "estimate": float(np.nanmean(s[col])), "ci95": [lo, hi]}

    cross = (~PT.same_lab) & (~PT.shared_base)
    PT["acc_tercile"] = pd.qcut(PT.mean_accuracy, 3, labels=["weak", "mid", "strong"])
    eras = sorted({meta[m]["era"] for m in models})
    curves = []
    groups = [("cross_lab_same_era", era, cross & (PT.era_a == era) & (PT.era_b == era)) for era in eras]
    groups += [("cross_lab_2026_non_frontier", "2026", cross & (PT.era_a == "2026") & (PT.era_b == "2026") & (~PT.frontier_pair)),
               ("within_lab_same_era", "all", PT.same_lab & PT.same_era & (~PT.shared_base)),
               ("shared_base", "all", PT.shared_base), ("frontier_trio_pairs", "2026", PT.frontier_pair)]
    for t in ("weak", "mid", "strong"):
        groups.append(("cross_lab_by_accuracy_tercile", t, cross & (PT.acc_tercile == t)))
    for name, grp, sel in groups:
        g = gmean(sel)
        row = {"curve": name, "group": grp, "n_pairs": g["n_pairs"], "excess_lpo": g["estimate"],
               "excess_lo": g["ci95"][0], "excess_hi": g["ci95"][1],
               "excess_self": float(PT[sel].excess_self.mean()) if sel.any() else np.nan,
               "same_wrong_rate": float(PT[sel].same_wrong_rate.mean()) if sel.any() else np.nan,
               "null_lpo": float(PT[sel].null_lpo.mean()) if sel.any() else np.nan}
        curves.append(row)
    CT = pd.DataFrame(curves)
    CT.to_csv(f"{a.out_dir}/curves5.csv", index=False)

    # ---- weak end: reliability of the pair excess within each tercile, and a jackknife over models
    rel = {}
    for t in ("weak", "mid", "strong"):
        sel = PT[cross & (PT.acc_tercile == t)]
        hA = np.stack([halves[(r.model_a, r.model_b)][0] for r in sel.itertuples()])
        hB = np.stack([halves[(r.model_a, r.model_b)][1] for r in sel.itertuples()])
        rs = []
        for s in range(a.splits):
            u, v = hA[:, s], hB[:, s]
            ok = ~np.isnan(u) & ~np.isnan(v)
            if ok.sum() > 3 and u[ok].std() > 0 and v[ok].std() > 0:
                rs.append(np.corrcoef(u[ok], v[ok])[0, 1])
        r = float(np.mean(rs)) if rs else np.nan
        rel[t] = {"n_pairs": int(len(sel)), "half_half_r": r, "spearman_brown": float(2 * r / (1 + r)) if r > -1 else np.nan,
                  "sd_across_splits": float(np.std(rs)) if rs else np.nan}
    jack = {}
    for t in ("weak", "mid", "strong"):
        sel = cross & (PT.acc_tercile == t)
        vals = {}
        for m in models:
            keep = sel & (PT.model_a != m) & (PT.model_b != m)
            if keep.sum() >= 5:
                vals[m] = float(PT[keep].excess.mean())
        full = float(PT[sel].excess.mean())
        worst = max(vals, key=lambda k: abs(vals[k] - full))
        jack[t] = {"full": full, "min_leave_one_model_out": min(vals.values()), "max_leave_one_model_out": max(vals.values()),
                   "most_influential_model": worst, "value_without_it": vals[worst]}
    wk = gmean(cross & (PT.acc_tercile == "weak"))
    st = gmean(cross & (PT.acc_tercile == "strong"))
    bw = np.nanmean(np.stack([draws[(r.model_a, r.model_b)] for r in PT[cross & (PT.acc_tercile == "weak")].itertuples()]), axis=0)
    bs = np.nanmean(np.stack([draws[(r.model_a, r.model_b)] for r in PT[cross & (PT.acc_tercile == "strong")].itertuples()]), axis=0)
    dlo, dhi = A.ci95(bw - bs)
    md = gmean(cross & (PT.acc_tercile == "mid"))
    bm = np.nanmean(np.stack([draws[(r.model_a, r.model_b)] for r in PT[cross & (PT.acc_tercile == "mid")].itertuples()]), axis=0)
    mlo, mhi = A.ci95(bw - bm)
    weak_end = {"weak": wk, "mid": md, "strong": st,
                "weak_minus_mid": {"estimate": wk["estimate"] - md["estimate"], "ci95": [mlo, mhi]},
                "weak_minus_strong": {"estimate": wk["estimate"] - st["estimate"], "ci95": [dlo, dhi]},
                "reliability": rel, "jackknife": jack}

    # ---- gradient: each comparison model's mean excess against the frontier trio
    comp = [m for m in models if m not in G.FRONTIER]
    grows = []
    for m in comp:
        sel = PT[PT.with_frontier & ((PT.model_a == m) | (PT.model_b == m))]
        if len(sel) < 2:
            continue
        bt = np.nanmean(np.stack([draws[(r.model_a, r.model_b)] for r in sel.itertuples()]), axis=0)
        lo, hi = A.ci95(bt)
        grows.append({"model": m, "era": meta[m]["era"], "lineage": meta[m]["lineage"], "accuracy": float(acc[mi[m]]),
                      "n_frontier_pairs": int(len(sel)), "excess": float(sel.excess.mean()), "lo": lo, "hi": hi})
    GT = pd.DataFrame(grows).sort_values("accuracy")
    GT.to_csv(f"{a.out_dir}/gradient5.csv", index=False)
    x, y = GT.accuracy.values, GT.excess.values
    lin, quad = fit(x, y, 1), fit(x, y, 2)

    def r2(p):
        return float(1 - ((y - np.polyval(p, x)) ** 2).sum() / ((y - y.mean()) ** 2).sum())

    ybt = {r.model: np.nanmean(np.stack([draws[(p.model_a, p.model_b)] for p in
                                         PT[PT.with_frontier & ((PT.model_a == r.model) | (PT.model_b == r.model))].itertuples()]), axis=0)
           for r in GT.itertuples()}
    slopes, quads, zeros = [], [], []
    for b in range(a.B):
        xb = np.array([accb[m][b] for m in GT.model])
        yb = np.array([ybt[m][b] for m in GT.model])
        p1 = np.polyfit(xb, yb, 1)
        p2 = np.polyfit(xb, yb, 2)
        slopes.append(p1[0])
        zeros.append(-p1[1] / p1[0] if p1[0] != 0 else np.nan)
        quads.append(p2[0])
    slopes, quads, zeros = np.array(slopes), np.array(quads), np.array(zeros)
    # frontier trio versus the line's prediction at its own accuracy
    facc = float(np.mean([acc[mi[m]] for m in G.FRONTIER if m in mi]))
    fobs = float(PT[PT.frontier_pair].excess.mean())
    fbt = np.nanmean(np.stack([draws[(r.model_a, r.model_b)] for r in PT[PT.frontier_pair].itertuples()]), axis=0)
    resid_bt = []
    for b in range(a.B):
        xb = np.array([accb[m][b] for m in GT.model])
        yb = np.array([ybt[m][b] for m in GT.model])
        p1 = np.polyfit(xb, yb, 1)
        fb = float(np.mean([accb[m][b] for m in G.FRONTIER if m in accb]))
        resid_bt.append(fbt[b] - np.polyval(p1, fb))
    rlo, rhi = A.ci95(np.array(resid_bt))
    # jackknife over models and a sensitivity dropping the three odd models
    jk = []
    for m in GT.model:
        s = GT[GT.model != m]
        jk.append(float(np.polyfit(s.accuracy, s.excess, 1)[0]))
    drop = GT[~GT.model.str.contains("8b") & (GT.model != "qwen3.8-max-0902")]
    # split-half: accuracy on one half of the cases, excess on the other
    fpairs = {r.model: [(p.model_a, p.model_b) for p in
                        PT[PT.with_frontier & ((PT.model_a == r.model) | (PT.model_b == r.model))].itertuples()]
              for r in GT.itertuples()}
    sh = []
    for s_ in range(a.splits):
        selA = inA[s_, item_ci]
        xs, ys = [], []
        for m in GT.model:
            okm = mask[mi[m]] & selA
            xs.append(float(Y[mi[m], okm].mean()) if okm.any() else np.nan)
            vals = []
            for key in fpairs[m]:
                ids, ex = cache[key]
                hold = ~selA[ids]
                if hold.any():
                    vals.append(float(ex[hold].mean()))
            ys.append(float(np.mean(vals)) if vals else np.nan)
        xs, ys = np.array(xs), np.array(ys)
        ok = ~np.isnan(xs) & ~np.isnan(ys)
        sh.append(np.polyfit(xs[ok], ys[ok], 1)[0])
    sh = np.array(sh)

    grad = {"n_models": int(len(GT)), "linear": {"slope": float(lin[0]), "intercept": float(lin[1]), "r2": r2(lin),
                                                 "slope_ci95": list(A.ci95(slopes)),
                                                 "zero_crossing_accuracy": float(-lin[1] / lin[0]), "zero_ci95": list(A.ci95(zeros))},
            "quadratic": {"coef": [float(v) for v in quad], "r2": r2(quad), "quad_term_ci95": list(A.ci95(quads))},
            "jackknife_slope": {"min": float(min(jk)), "max": float(max(jk))},
            "sensitivity_drop_8b_and_qwen38max": {"n": int(len(drop)), "slope": float(np.polyfit(drop.accuracy, drop.excess, 1)[0])},
            "split_half_slope": {"mean": float(sh.mean()), "ci95": [float(np.percentile(sh, 2.5)), float(np.percentile(sh, 97.5))],
                                 "naive_slope": float(lin[0]), "splits": a.splits},
            "frontier_vs_line": {"frontier_accuracy": facc, "observed_excess": fobs,
                                 "predicted_by_line": float(np.polyval(lin, facc)),
                                 "residual": fobs - float(np.polyval(lin, facc)), "residual_ci95": [rlo, rhi]}}

    out = {"B": a.B, "splits": a.splits, "n_items": I, "models": models, "curves": curves, "weak_end": weak_end, "gradient": grad}
    json.dump(out, open(f"{a.out_dir}/gradient5_summary.json", "w"), indent=1, default=float)
    figure(PT, GT, lin, cross, f"{a.out_dir}/fig_gradient.png")

    print("\nGroup means, leave-pair-out null beside the self-inclusive one:", flush=True)
    print(CT[["curve", "group", "n_pairs", "same_wrong_rate", "null_lpo", "excess_self", "excess_lpo", "excess_lo", "excess_hi"]].round(3).to_string(index=False), flush=True)
    print("\nWeak end:", json.dumps(weak_end, indent=1, default=float), flush=True)
    print("\nGradient:", json.dumps(grad, indent=1, default=float), flush=True)
    print("\nPer model against the frontier trio:", flush=True)
    print(GT[["model", "era", "accuracy", "excess", "lo", "hi"]].round(3).to_string(index=False), flush=True)


def figure(PT, GT, lin, cross, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ax[0].errorbar(GT.accuracy, GT.excess, yerr=[GT.excess - GT.lo, GT.hi - GT.excess], fmt="o", ms=5, color="#4477AA",
                   elinewidth=0.6, label="comparison model vs the frontier trio")
    xs = np.linspace(GT.accuracy.min(), max(GT.accuracy.max(), 0.70), 50)
    ax[0].plot(xs, np.polyval(lin, xs), color="black", lw=1.2, label=f"fit: {lin[0]:.2f} x {lin[1]:+.2f}")
    f = PT[PT.frontier_pair]
    ax[0].scatter([f.mean_accuracy.mean()] * 1, [f.excess.mean()], s=60, color="crimson", zorder=3, label="frontier trio, internal")
    ax[0].axhline(0, color="grey", lw=0.8)
    ax[0].set_xlabel("model top-1 accuracy")
    ax[0].set_ylabel("excess same-wrong rate vs the frontier trio")
    ax[0].set_title("Agreement with the frontier's errors rises with capability")
    ax[0].legend(fontsize=8)
    s = PT[cross]
    ax[1].scatter(s.mean_accuracy, s.excess, s=14, alpha=0.5, color="#4477AA", label="cross-lab pairs")
    for t, c in (("weak", "#EE6677"), ("mid", "#CCBB44"), ("strong", "#228833")):
        d = s[s.acc_tercile == t]
        ax[1].errorbar(d.mean_accuracy.mean(), d.excess.mean(), yerr=[[d.excess.mean() - d.excess.quantile(0.25)], [d.excess.quantile(0.75) - d.excess.mean()]],
                       fmt="s", ms=9, color=c, zorder=3, label=f"{t} tercile mean")
    ax[1].axhline(0, color="grey", lw=0.8)
    ax[1].set_xlabel("mean top-1 accuracy of the pair")
    ax[1].set_ylabel("excess, leave-pair-out null")
    ax[1].set_title("Excess same-wrong rate under the leave-pair-out null")
    ax[1].legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(path, dpi=160)


if __name__ == "__main__":
    main()
