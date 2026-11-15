"""Generational monoculture, robustness and mechanism checks (version x9b; no model calls). Added 5 November 2026.
Exploratory; nothing here touches the registered analysis. Jev is excluded.

x9 found a U-shaped relation between pair accuracy and Rasch-residual error correlation: pairs of weak models (top-1
accuracy near 0.35) show positive excess correlation, as do pairs of strong models, with a minimum near 0.5. Two readings
compete: weak models share a failure mode of their own (defaulting to the same answer when they do not know), or the
one-parameter Rasch model misfits at the floor and manufactures the pattern. This script separates them.

  python generations2.py --cases CASES --frontier Q2_MAIN --gen G2_MAIN --slate slate.json --out-dir OUT [--B 1000]

  1. Two-parameter IRT (2PL): P(correct | m, i) = sigmoid(a_i (theta_m - b_i)), item discrimination a_i = exp(la_i)
     with a ridge prior on la_i (29 responses per item identify a_i only weakly). Residual correlations centred on a
     refitted parametric null as in x9. If the U disappears under 2PL it was misfit.
  2. Stratified residual correlation, no parametric model: for each pair, items are binned into deciles of leave-pair-out
     difficulty (mean correctness of the other models), the phi correlation of the two models' correctness is computed
     within each decile and pooled by item count, and the null is the same statistic after permuting one model's
     responses within each decile (NPERM draws). This is the assumption-light estimate of excess correlation.
  3. Same-wrong-option rate per pair (both models wrong and choosing the same option) against the exact null of
     1/(K-1) averaged over those items, grouped by pair-accuracy tercile among cross-lab pairs.
  4. Modal-wrong-answer concentration per item: among the weakest third of models and among the strongest third, the
     share of the models that miss an item which pick the item's most popular wrong option, against a uniform-wrong
     simulation null. A "default answer" mechanism for weak models shows up here; shared confusion among strong models
     shows up here too, and the two can be compared on the same scale.
The era curve, the frontier-triple rank and the accuracy slope are recomputed under estimators 1 and 2 beside x9's 1PL.

Outputs: pairs2.csv, curves2.csv, modal_wrong.csv, generations2_summary.json, fig_generations2.png.
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

_h = os.path.dirname(os.path.abspath(__file__))
for _p in (_h, os.path.join(_h, "..", "x9"), os.path.join(_h, "..", "x7")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import analyze2 as A  # noqa: E402
import generations as G  # noqa: E402

NSIM = 100
NPERM = 200
NSTRATA = 10
PRNG = np.random.default_rng(A.SEED + 19)


def load_long_top(path, cases, keep):
    """As G.load_long but also keeps each record's top-1 choice."""
    ok, _ = A.latest_ok(path)
    rows = []
    for (m, cid, st), r in ok.items():
        if cid not in cases or st == "0" or m in G.EXCLUDE or m not in keep:
            continue
        case = cases[cid]
        if r.get("probs"):
            s = A.score(r["probs"], case)
            top = max(r["probs"], key=r["probs"].get)
            rows.append({"model": m, "case_id": cid, "step": st, "miss": 1.0 - s["top1"], "top": top, "K": len(case["options"])})
        elif r.get("top_key") is not None:
            rows.append({"model": m, "case_id": cid, "step": st, "miss": float(r["top_key"] != case["correct"]),
                         "top": r["top_key"], "K": len(case["options"])})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 2PL
def twopl(Y, mask, iters=150, ridge_la=2.0, ridge=1e-3, lr=0.5):
    """Joint ML for a 2PL model with a Gaussian ridge on log-discrimination (precision ridge_la) and a tiny ridge on the
    other parameters. Newton on theta given items; damped Newton on (la, b) per item. a is clamped to [0.25, 4]."""
    M, I = Y.shape
    theta, b, la = np.zeros(M), np.zeros(I), np.zeros(I)
    for _ in range(iters):
        a = np.exp(la)
        z = a[None, :] * (theta[:, None] - b[None, :])
        p = G.sigmoid(z) * mask
        w = p * (1 - p)
        g_t = ((Y - p) * a[None, :] * mask).sum(1) - ridge * theta
        h_t = (w * a[None, :] ** 2).sum(1) + ridge
        theta += g_t / h_t
        z = a[None, :] * (theta[:, None] - b[None, :])
        p = G.sigmoid(z) * mask
        w = p * (1 - p)
        r = (Y - p) * mask
        g_b = -(r * a[None, :]).sum(0) - ridge * b
        h_b = (w * a[None, :] ** 2).sum(0) + ridge
        b += lr * g_b / h_b
        g_la = (r * z).sum(0) - ridge_la * la
        h_la = (w * z ** 2).sum(0) + ridge_la
        la += lr * g_la / h_la
        la = np.clip(la, np.log(0.25), np.log(4.0))
        b -= b.mean()
    a = np.exp(la)
    p = G.sigmoid(a[None, :] * (theta[:, None] - b[None, :]))
    return theta, b, a, p


# ---------------------------------------------------------------- stratified
def strata_of(d, n=NSTRATA):
    """Decile bins of a difficulty vector by rank (ties broken by position)."""
    order = np.argsort(d, kind="stable")
    s = np.empty(len(d), dtype=int)
    s[order] = (np.arange(len(d)) * n) // len(d)
    return s


def pooled_phi(ya, yb, s):
    num = den = 0.0
    for k in np.unique(s):
        sel = s == k
        xa, xb = ya[sel], yb[sel]
        if xa.std() > 0 and xb.std() > 0 and sel.sum() >= 5:
            num += sel.sum() * np.corrcoef(xa, xb)[0, 1]
            den += sel.sum()
    return num / den if den else np.nan


def strat_corr(ya, yb, d, rng):
    s = strata_of(d)
    est = pooled_phi(ya, yb, s)
    null = []
    idx = [np.where(s == k)[0] for k in np.unique(s)]
    for _ in range(NPERM):
        yp = yb.copy()
        for ix in idx:
            yp[ix] = yb[rng.permutation(ix)]
        null.append(pooled_phi(ya, yp, s))
    null = np.array(null, dtype=float)
    return est, float(np.nanmean(null)), float(np.nanstd(null))


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--frontier", required=True)
    ap.add_argument("--gen", required=True)
    ap.add_argument("--slate", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--min-coverage", type=float, default=0.8)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    cases, order = A.load_cases(a.cases)
    n = len(order)
    meta = dict(G.FRONTIER)
    for e in json.load(open(a.slate)):
        meta[e["label"]] = {"era": str(e["era"]), "lineage": e["lineage"], "base": e.get("base"), "label": e["label"]}
    D = pd.concat([load_long_top(a.frontier, cases, set(G.FRONTIER)), load_long_top(a.gen, cases, set(meta) - set(G.FRONTIER))],
                  ignore_index=True).drop_duplicates(["model", "case_id", "step"], keep="last")
    items = sorted({(c, s) for c, s in zip(D.case_id, D.step)}, key=lambda t: (order.index(t[0]), A.STEP_ORDER.index(t[1])))
    item_ix = {t: i for i, t in enumerate(items)}
    I = len(items)
    cov = D.groupby("model").size() / I
    models = [m for m in meta if m in set(D.model) and cov[m] >= a.min_coverage]
    Mn = len(models)
    mi = {m: k for k, m in enumerate(models)}
    item_ci = np.array([order.index(c) for c, _ in items])
    Kvec = np.zeros(I)
    Y = np.full((Mn, I), np.nan)
    TOP = np.full((Mn, I), None, dtype=object)
    for r in D.itertuples():
        if r.model in mi:
            j = item_ix[(r.case_id, r.step)]
            Y[mi[r.model], j] = 1.0 - r.miss
            TOP[mi[r.model], j] = r.top
            Kvec[j] = r.K
    mask = ~np.isnan(Y)
    Yz = np.nan_to_num(Y)
    acc = np.nanmean(Y, axis=1)
    print(f"{I} items, {Mn} models", flush=True)

    # 1PL (as x9) and 2PL fits with refit nulls
    _, _, p1 = G.rasch(Yz, mask.astype(float))
    theta2, b2, a2, p2 = twopl(Yz, mask.astype(float))
    R1 = np.where(mask, Y - p1, np.nan)
    R2 = np.where(mask, Y - p2, np.nan)
    print(f"2PL discrimination: median {np.median(a2):.2f}, IQR [{np.percentile(a2, 25):.2f}, {np.percentile(a2, 75):.2f}]", flush=True)
    sims1, sims2 = [], []
    for _ in range(NSIM):
        Ys = (PRNG.random(p1.shape) < p1).astype(float) * mask
        _, _, ps = G.rasch(Ys, mask.astype(float), iters=30)
        sims1.append(np.where(mask, Ys - ps, np.nan))
        Ys = (PRNG.random(p2.shape) < p2).astype(float) * mask
        _, _, _, ps = twopl(Ys, mask.astype(float), iters=60)
        sims2.append(np.where(mask, Ys - ps, np.nan))

    def null_stats(sims, i, j):
        ok = mask[i] & mask[j]
        vals = [np.corrcoef(Rs[i, ok], Rs[j, ok])[0, 1] for Rs in sims if Rs[i, ok].std() > 0 and Rs[j, ok].std() > 0]
        return (float(np.mean(vals)), float(np.std(vals))) if vals else (np.nan, np.nan)

    W = A.boot_weights(n, a.B)
    rows, draws = [], {}
    for i, j in itertools.combinations(range(Mn), 2):
        mA, mB = models[i], models[j]
        ok = mask[i] & mask[j]
        ci = item_ci[ok]
        r1, r1b = G.boot_corr(ci, R1[i, ok], R1[j, ok], n, W)
        r2, r2b = G.boot_corr(ci, R2[i, ok], R2[j, ok], n, W)
        mu1, sd1 = null_stats(sims1, i, j)
        mu2, sd2 = null_stats(sims2, i, j)
        others = [k for k in range(Mn) if k not in (i, j)]
        d = np.nanmean(Y[others][:, ok], axis=0)
        rs, mus, sds = strat_corr(Y[i, ok], Y[j, ok], d, PRNG)
        both = ok & (Y[i] == 0) & (Y[j] == 0)
        same = np.array([TOP[i, t] == TOP[j, t] for t in np.where(both)[0]], dtype=float) if both.any() else np.array([])
        null_same = (1.0 / (Kvec[both] - 1)).mean() if both.any() else np.nan
        ea, eb = meta[mA]["era"], meta[mB]["era"]
        draws[(mA, mB)] = {"r1": r1b - mu1, "r2": r2b - mu2}
        rows.append({"model_a": mA, "model_b": mB, "same_lab": meta[mA]["lineage"] == meta[mB]["lineage"], "same_era": ea == eb,
                     "era_a": ea, "era_b": eb, "shared_base": bool(meta[mA]["base"] and meta[mA]["base"] == meta[mB]["base"]),
                     "frontier_pair": mA in G.FRONTIER and mB in G.FRONTIER, "mean_accuracy": float((acc[i] + acc[j]) / 2),
                     "n_items": int(ok.sum()),
                     "rho_1pl": r1 - mu1, "rho_1pl_lo": A.ci95(r1b - mu1)[0], "rho_1pl_hi": A.ci95(r1b - mu1)[1], "z_1pl": (r1 - mu1) / sd1 if sd1 else np.nan,
                     "rho_2pl": r2 - mu2, "rho_2pl_lo": A.ci95(r2b - mu2)[0], "rho_2pl_hi": A.ci95(r2b - mu2)[1], "z_2pl": (r2 - mu2) / sd2 if sd2 else np.nan,
                     "rho_strat": rs - mus, "rho_strat_raw": rs, "null_mean_strat": mus, "z_strat": (rs - mus) / sds if sds else np.nan,
                     "n_both_wrong": int(both.sum()), "same_wrong_rate": float(same.mean()) if len(same) else np.nan,
                     "same_wrong_null": float(null_same), "same_wrong_ratio": float(same.mean() / null_same) if len(same) and null_same else np.nan})
    PT = pd.DataFrame(rows)
    PT.to_csv(f"{a.out_dir}/pairs2.csv", index=False)

    def gmean(sel, col, key=None):
        s = PT[sel]
        if not len(s):
            return {"n_pairs": 0, "estimate": np.nan, "ci95": [np.nan, np.nan]}
        est = float(np.nanmean(s[col]))
        if key is None:
            return {"n_pairs": int(len(s)), "estimate": est, "ci95": [np.nan, np.nan]}
        bt = np.nanmean(np.stack([draws[(r.model_a, r.model_b)][key] for r in s.itertuples()]), axis=0)
        lo, hi = A.ci95(bt)
        return {"n_pairs": int(len(s)), "estimate": est, "ci95": [lo, hi]}

    eras = sorted({meta[m]["era"] for m in models})
    curves = []
    groups = [("cross_lab_same_era", era, (~PT.same_lab) & (PT.era_a == era) & (PT.era_b == era) & (~PT.shared_base)) for era in eras]
    groups += [("within_lab_same_era", "all", PT.same_lab & PT.same_era & (~PT.shared_base)), ("shared_base", "all", PT.shared_base),
               ("frontier_trio_pairs", "2026", PT.frontier_pair)]
    PT["acc_tercile"] = pd.qcut(PT.mean_accuracy, 3, labels=["weak", "mid", "strong"])
    for t in ("weak", "mid", "strong"):
        groups.append(("cross_lab_by_accuracy_tercile", t, (~PT.same_lab) & (~PT.shared_base) & (PT.acc_tercile == t)))
    for name, grp, sel in groups:
        row = {"curve": name, "group": grp, "n_pairs": int(sel.sum())}
        for col, key in (("rho_1pl", "r1"), ("rho_2pl", "r2"), ("rho_strat", None), ("same_wrong_ratio", None), ("same_wrong_rate", None)):
            g = gmean(sel, col, key)
            row[col] = g["estimate"]
            row[f"{col}_lo"], row[f"{col}_hi"] = g["ci95"]
        row["acc_range"] = [float(PT[sel].mean_accuracy.min()), float(PT[sel].mean_accuracy.max())] if sel.any() else None
        curves.append(row)
    CT = pd.DataFrame(curves)
    CT.to_csv(f"{a.out_dir}/curves2.csv", index=False)

    # frontier triple rank under each estimator among cross-lab 2026 triples
    ranks = {}
    ms26 = [m for m in models if meta[m]["era"] == "2026"]
    trip = []
    for t in itertools.combinations(ms26, 3):
        if len({meta[m]["lineage"] for m in t}) < 3:
            continue
        pr = [PT[((PT.model_a == x) & (PT.model_b == y)) | ((PT.model_a == y) & (PT.model_b == x))].iloc[0] for x, y in itertools.combinations(t, 2)]
        trip.append({"models": "|".join(t), "frontier": set(t) == set(G.FRONTIER),
                     **{c: float(np.mean([p[c] for p in pr])) for c in ("rho_1pl", "rho_2pl", "rho_strat")}})
    TT = pd.DataFrame(trip)
    for c in ("rho_1pl", "rho_2pl", "rho_strat"):
        TT[f"rank_{c}"] = TT[c].rank(ascending=False, method="min")
        f = TT[TT.frontier].iloc[0]
        ranks[c] = {"frontier": float(f[c]), "rank": int(f[f"rank_{c}"]), "of": int(len(TT)), "era_median": float(TT[c].median())}
    TT.to_csv(f"{a.out_dir}/triples2.csv", index=False)

    # accuracy slope under each estimator, cross-lab pairs, plus a quadratic term to quantify the U
    sel = (~PT.same_lab) & (~PT.shared_base)
    x = PT.loc[sel, "mean_accuracy"].values
    xm = x - x.mean()
    X = np.column_stack([np.ones_like(xm), xm, xm ** 2])
    slopes = {}
    for c in ("rho_1pl", "rho_2pl", "rho_strat"):
        y = PT.loc[sel, c].values
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        lin = float(np.polyfit(xm, y, 1)[0])
        slopes[c] = {"linear_slope": lin, "quadratic_fit": {"intercept": float(beta[0]), "linear": float(beta[1]), "quadratic": float(beta[2])},
                     "min_of_parabola_at_accuracy": float(x.mean() - beta[1] / (2 * beta[2])) if beta[2] > 0 else None}

    # modal wrong answer concentration, weak vs strong thirds
    order_acc = np.argsort(acc)
    third = Mn // 3
    sets = {"weak_third": order_acc[:third], "strong_third": order_acc[-third:]}
    mrows = []
    for name, ks in sets.items():
        obs, nul, cnt = [], [], 0
        for t in range(I):
            miss = [k for k in ks if mask[k, t] and Y[k, t] == 0 and TOP[k, t] is not None]
            if len(miss) < 3:
                continue
            tops = [TOP[k, t] for k in miss]
            vals, counts = np.unique(tops, return_counts=True)
            obs.append(counts.max() / len(miss))
            Kw = int(Kvec[t]) - 1
            sim = PRNG.integers(0, Kw, size=(200, len(miss)))
            nul.append(np.mean([np.bincount(s, minlength=Kw).max() / len(miss) for s in sim]))
            cnt += 1
        mrows.append({"group": name, "models": [models[k] for k in ks], "n_items": cnt, "modal_wrong_share": float(np.mean(obs)),
                      "null_uniform_wrong": float(np.mean(nul)), "ratio": float(np.mean(obs) / np.mean(nul))})
    MW = pd.DataFrame(mrows)
    MW.to_csv(f"{a.out_dir}/modal_wrong.csv", index=False)

    out = {"B": a.B, "n_items": I, "models": models, "twopl_discrimination": {"median": float(np.median(a2)), "q25": float(np.percentile(a2, 25)),
           "q75": float(np.percentile(a2, 75))}, "curves": curves, "frontier_rank_2026": ranks, "accuracy_dependence": slopes,
           "modal_wrong": mrows}
    json.dump(out, open(f"{a.out_dir}/generations2_summary.json", "w"), indent=1, default=float)
    figure(PT, CT, f"{a.out_dir}/fig_generations2.png")

    print("\nExcess correlation by group (1PL as x9; 2PL; stratified with permutation null):", flush=True)
    print(CT[["curve", "group", "n_pairs", "rho_1pl", "rho_2pl", "rho_strat", "same_wrong_rate", "same_wrong_ratio"]].round(3).to_string(index=False), flush=True)
    print("\nFrontier triple among cross-lab 2026 triples:", json.dumps(ranks, indent=1), flush=True)
    print("\nAccuracy dependence (cross-lab pairs):", json.dumps(slopes, indent=1), flush=True)
    print("\nModal wrong answer concentration:", flush=True)
    print(MW[["group", "n_items", "modal_wrong_share", "null_uniform_wrong", "ratio"]].round(3).to_string(index=False), flush=True)


def figure(PT, CT, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    cross = (~PT.same_lab) & (~PT.shared_base)
    for k, (col, title) in enumerate((("rho_2pl", "2PL residual correlation"), ("rho_strat", "Stratified (decile) excess correlation"))):
        s = PT[cross]
        ax[k].scatter(s.mean_accuracy, s[col], s=16, alpha=0.6, color="#4477AA", label="cross-lab")
        s = PT[PT.same_lab & (~PT.shared_base)]
        ax[k].scatter(s.mean_accuracy, s[col], s=16, alpha=0.7, color="#EE6677", label="within-lab")
        s = PT[PT.shared_base]
        ax[k].scatter(s.mean_accuracy, s[col], s=24, color="#228833", label="shared base")
        s = PT[PT.frontier_pair]
        ax[k].scatter(s.mean_accuracy, s[col], s=30, color="black", label="frontier trio", zorder=3)
        ax[k].axhline(0, color="grey", lw=0.8)
        ax[k].set_xlabel("mean top-1 accuracy of the pair")
        ax[k].set_title(title)
        ax[k].legend(fontsize=8)
    s = PT[cross]
    ax[2].scatter(s.mean_accuracy, s.same_wrong_ratio, s=16, alpha=0.6, color="#4477AA", label="cross-lab")
    s = PT[PT.frontier_pair]
    ax[2].scatter(s.mean_accuracy, s.same_wrong_ratio, s=30, color="black", label="frontier trio", zorder=3)
    ax[2].axhline(1, color="grey", lw=0.8)
    ax[2].set_xlabel("mean top-1 accuracy of the pair")
    ax[2].set_title("Same wrong option, observed / exact null")
    ax[2].legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(path, dpi=160)


if __name__ == "__main__":
    main()
