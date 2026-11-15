"""Generational monoculture analysis (version x9; no model calls). Added 4 November 2026. Exploratory; nothing here
touches the registered analysis. Jev is excluded throughout.

Question: is the error correlation among the frontier trio (Fable, Astra, Argon; q2 run) a property of the frontier, or
does every generation of models share it? Reads the Study 2 main arm for the frontier trio and for the generational
slate (g2 runs: OpenAI snapshots, Llama, Qwen, Mistral, DeepSeek, Gemma, Claude Sonnet 4.5, Gemini 2.5 Pro, plus two
shared-base fine-tune pairs), steps 1 to final.

  python generations.py --cases CASES_FINAL_TEST --frontier Q2_MAIN.jsonl --gen G2_MAIN.jsonl --slate slate.json
                        --out-dir OUT [--B 2000] [--min-coverage 0.8]

The difficulty confound. Two models that are both weak miss the same hard items without sharing anything; raw error
correlation therefore rises mechanically with accuracy differences across the slate. Every comparison here is made
after removing item difficulty and model ability:
  Top-1 miss (available for every model, including top_only fallback records): a one-parameter logistic (Rasch) model
    P(correct | model m, item i) = sigmoid(theta_m - b_i), fitted by joint maximum likelihood on the observed cells
    (missing cells allowed), items = case-steps. Residuals r = y - p. The pairwise Pearson correlation of residuals
    across shared items, minus its mean under a parametric null (NSIM draws from the fitted p with the Rasch model
    refitted on each draw, which absorbs the small negative bias of residual correlations after fitting item effects),
    is the excess correlation beyond difficulty ("rho_resid"); the null sd gives a z-score per pair. The
    observed probability that both models miss divided by the Rasch-predicted probability is the difficulty-aware
    analogue of the all-miss ratio in x7 (1 under conditional independence).
  Log loss (models with probability vectors only): two-way fixed effects ll = a_m + d_i + e, residual correlation.
Case bootstrap (B resamples of cases, fits held fixed) gives 95% intervals for every correlation and every mean of
correlations across pairs; pairs share cases, so means over pairs are bootstrapped jointly.

Outputs: models.csv (per-model accuracy, log loss, Rasch ability, coverage); pairs.csv (every pair: raw phi, residual
correlation with CI and z, both-miss ratio, log-loss residual correlation, same-lab, same-era, shared-base flags);
curves.csv (cross-lab same-era pairs by era; within-lab pairs by era gap; shared-base pairs against their same-era
cross-lab reference); triples.csv (n_eff for every cross-lab triple within an era, raw and residual, with the frontier
triple's rank); generations_summary.json; fig_generations.png.
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

_h = os.path.dirname(os.path.abspath(__file__))
for _p in (_h, os.path.join(_h, "..", "x7")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import analyze2 as A  # noqa: E402

STEPS = [s for s in A.STEP_ORDER if s != "0"]
FRONTIER = {"fable": {"era": "2026", "lineage": "anthropic_claude", "base": None, "label": "fable"},
            "astra": {"era": "2026", "lineage": "openai_gpt", "base": None, "label": "astra"},
            "argon": {"era": "2026", "lineage": "google_gemini", "base": None, "label": "argon"}}
EXCLUDE = {"jev"}
NSIM = 200
PRNG = np.random.default_rng(A.SEED + 9)


# ---------------------------------------------------------------- loading
def load_long(path, cases, keep=None):
    """One row per latest ok (model, case, step): miss (0/1), ll (nan without probs), has_probs."""
    ok, _ = A.latest_ok(path)
    rows = []
    for (m, cid, st), r in ok.items():
        if cid not in cases or st == "0" or m in EXCLUDE or (keep is not None and m not in keep):
            continue
        case = cases[cid]
        if r.get("probs"):
            s = A.score(r["probs"], case)
            rows.append({"model": m, "case_id": cid, "step": st, "miss": 1.0 - s["top1"], "ll": s["ll"], "has_probs": True})
        elif r.get("top_key") is not None:
            rows.append({"model": m, "case_id": cid, "step": st, "miss": float(r["top_key"] != case["correct"]), "ll": np.nan,
                         "has_probs": False})
    return pd.DataFrame(rows)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


# ---------------------------------------------------------------- 1. Rasch difficulty null
def rasch(Y, mask, iters=60, ridge=1e-3):
    """Joint ML for a 1PL model on a models x items matrix Y (1 = correct) with an observation mask.
    Alternating Newton steps; a small ridge keeps perfect scores finite; mean item difficulty fixed at 0."""
    M, I = Y.shape
    theta, b = np.zeros(M), np.zeros(I)
    for _ in range(iters):
        p = sigmoid(theta[:, None] - b[None, :]) * mask
        w = p * (1 - p)
        g_t = ((Y - p) * mask).sum(1) - ridge * theta
        h_t = w.sum(1) + ridge
        theta += g_t / h_t
        p = sigmoid(theta[:, None] - b[None, :]) * mask
        w = p * (1 - p)
        g_b = -((Y - p) * mask).sum(0) - ridge * b
        h_b = w.sum(0) + ridge
        b += g_b / h_b
        b -= b.mean()
    p = sigmoid(theta[:, None] - b[None, :])
    return theta, b, p


def twoway_residual(X, mask, iters=50):
    """Residuals of X (models x items, nan where unobserved) after model and item fixed effects, alternating means."""
    Xf = np.where(mask, X, 0.0)
    a, d = np.zeros(X.shape[0]), np.zeros(X.shape[1])
    cm, ci = np.maximum(mask.sum(1), 1), np.maximum(mask.sum(0), 1)
    for _ in range(iters):
        a = ((Xf - d[None, :]) * mask).sum(1) / cm
        d = ((Xf - a[:, None]) * mask).sum(0) / ci
    return np.where(mask, Xf - a[:, None] - d[None, :], np.nan)


# ---------------------------------------------------------------- bootstrap helpers (from x7, generalised)
def boot_corr(ci, x, y, n, W):
    c = np.bincount(ci, minlength=n).astype(float)
    S = {k: np.bincount(ci, weights=v, minlength=n) for k, v in dict(x=x, y=y, xx=x * x, yy=y * y, xy=x * y).items()}

    def corr(w):
        with np.errstate(invalid="ignore", divide="ignore"):
            N = np.maximum(w @ c, 1e-12)
            mx, my = (w @ S["x"]) / N, (w @ S["y"]) / N
            vx, vy = (w @ S["xx"]) / N - mx ** 2, (w @ S["yy"]) / N - my ** 2
            return ((w @ S["xy"]) / N - mx * my) / np.sqrt(np.maximum(vx * vy, 1e-300))

    return float(corr(np.ones(n))), corr(W.astype(float))


def boot_ratio(ci, num, den, n, W):
    """Ratio of means (sum num / sum den) with case-bootstrap draws."""
    sn, sd = np.bincount(ci, weights=num, minlength=n), np.bincount(ci, weights=den, minlength=n)
    return float(sn.sum() / max(sd.sum(), 1e-12)), (W @ sn) / np.maximum(W @ sd, 1e-12)


def summ(est, boot):
    lo, hi = A.ci95(boot)
    return {"estimate": est, "ci95": [lo, hi]}


def n_eff(rho_bar, m):
    return m / (1 + (m - 1) * rho_bar)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--frontier", required=True)
    ap.add_argument("--gen", required=True)
    ap.add_argument("--slate", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--min-coverage", type=float, default=0.8, help="drop models answering fewer than this share of items")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    cases, order = A.load_cases(a.cases)
    n = len(order)
    meta = dict(FRONTIER)
    for e in json.load(open(a.slate)):
        meta[e["label"]] = {"era": str(e["era"]), "lineage": e["lineage"], "base": e.get("base"), "label": e["label"]}
    D = pd.concat([load_long(a.frontier, cases, keep=set(FRONTIER)), load_long(a.gen, cases, keep=set(meta) - set(FRONTIER))],
                  ignore_index=True)
    D = D.drop_duplicates(["model", "case_id", "step"], keep="last")
    items = sorted({(c, s) for c, s in zip(D.case_id, D.step)}, key=lambda t: (order.index(t[0]), A.STEP_ORDER.index(t[1])))
    item_ix = {t: i for i, t in enumerate(items)}
    I = len(items)
    cov = D.groupby("model").size() / I
    models = [m for m in meta if m in set(D.model) and cov[m] >= a.min_coverage]
    dropped = {m: float(cov.get(m, 0.0)) for m in meta if m not in models}
    Mn = len(models)
    print(f"{I} items (case-steps), {Mn} models kept, dropped for coverage < {a.min_coverage}: {dropped}", flush=True)
    item_ci = np.array([order.index(c) for c, _ in items])

    # matrices
    mi = {m: k for k, m in enumerate(models)}
    Y = np.full((Mn, I), np.nan)
    LL = np.full((Mn, I), np.nan)
    for r in D.itertuples():
        if r.model in mi:
            Y[mi[r.model], item_ix[(r.case_id, r.step)]] = 1.0 - r.miss
            LL[mi[r.model], item_ix[(r.case_id, r.step)]] = r.ll
    mask = ~np.isnan(Y)
    maskL = ~np.isnan(LL)
    theta, b, p = rasch(np.nan_to_num(Y), mask.astype(float))
    R = np.where(mask, Y - p, np.nan)            # Rasch residuals (positive = better than expected)
    RL = twoway_residual(LL, maskL)
    W = A.boot_weights(n, a.B)

    # parametric null of residual correlations under conditional independence given difficulty and ability: simulate
    # from the fitted p, REFIT the Rasch model on each draw (so the small negative bias of residual correlations after
    # fitting item effects is part of the null), and take the mean and sd per pair.
    sims = []
    for _ in range(NSIM):
        Ys = (PRNG.random(p.shape) < p).astype(float) * mask
        _, _, ps = rasch(Ys, mask.astype(float), iters=30)
        sims.append(np.where(mask, Ys - ps, np.nan))
    def null_stats(i, j):
        vals = []
        ok = mask[i] & mask[j]
        for Rs in sims:
            x, y = Rs[i, ok], Rs[j, ok]
            if x.std() > 0 and y.std() > 0:
                vals.append(np.corrcoef(x, y)[0, 1])
        return (float(np.mean(vals)), float(np.std(vals))) if vals else (np.nan, np.nan)

    # per-model table
    mrows = []
    for m in models:
        k = mi[m]
        mrows.append({"model": m, "era": meta[m]["era"], "lineage": meta[m]["lineage"], "base": meta[m]["base"],
                      "coverage": float(cov[m]), "n_items": int(mask[k].sum()), "n_with_probs": int(maskL[k].sum()),
                      "accuracy": float(np.nanmean(Y[k])), "log_loss": float(np.nanmean(LL[k])) if maskL[k].any() else np.nan,
                      "rasch_ability": float(theta[k])})
    MT = pd.DataFrame(mrows)
    MT.to_csv(f"{a.out_dir}/models.csv", index=False)

    # pairwise table with bootstrap draws kept for joint means
    prow, draws = [], {}
    for i, j in itertools.combinations(range(Mn), 2):
        mA, mB = models[i], models[j]
        ok = mask[i] & mask[j]
        ci = item_ci[ok]
        phi, phi_b = boot_corr(ci, Y[i, ok], Y[j, ok], n, W)
        rr, rr_b = boot_corr(ci, R[i, ok], R[j, ok], n, W)
        both = (1 - Y[i, ok]) * (1 - Y[j, ok])
        exp_both = (1 - p[i, ok]) * (1 - p[j, ok])
        ratio, ratio_b = boot_ratio(ci, both, exp_both, n, W)
        okL = maskL[i] & maskL[j]
        if okL.sum() >= 30:
            ciL = item_ci[okL]
            lr, lr_b = boot_corr(ciL, LL[i, okL], LL[j, okL], n, W)
            lrr, lrr_b = boot_corr(ciL, RL[i, okL], RL[j, okL], n, W)
        else:
            lr = lrr = np.nan
            lr_b = lrr_b = np.full(a.B, np.nan)
        mu0, sd0 = null_stats(i, j)
        ea, eb = meta[mA]["era"], meta[mB]["era"]
        key = (mA, mB)
        draws[key] = {"phi": phi_b, "resid": rr_b - mu0, "ratio": ratio_b, "ll_raw": lr_b, "ll_resid": lrr_b}
        prow.append({"model_a": mA, "model_b": mB, "lineage_a": meta[mA]["lineage"], "lineage_b": meta[mB]["lineage"],
                     "era_a": ea, "era_b": eb, "same_lab": meta[mA]["lineage"] == meta[mB]["lineage"], "same_era": ea == eb,
                     "era_gap": abs(int(ea) - int(eb)),
                     "shared_base": bool(meta[mA]["base"] and meta[mA]["base"] == meta[mB]["base"]),
                     "frontier_pair": mA in FRONTIER and mB in FRONTIER,
                     "n_items": int(ok.sum()), "mean_accuracy": float((np.nanmean(Y[i]) + np.nanmean(Y[j])) / 2),
                     "phi_raw": phi, "phi_lo": A.ci95(phi_b)[0], "phi_hi": A.ci95(phi_b)[1],
                     "rho_resid_uncorrected": rr, "null_mean_resid": mu0, "null_sd_resid": sd0,
                     "rho_resid": rr - mu0, "rho_resid_lo": A.ci95(rr_b - mu0)[0], "rho_resid_hi": A.ci95(rr_b - mu0)[1],
                     "z_resid": (rr - mu0) / sd0 if sd0 and sd0 > 0 else np.nan,
                     "both_miss_ratio": ratio, "both_miss_lo": A.ci95(ratio_b)[0], "both_miss_hi": A.ci95(ratio_b)[1],
                     "n_items_ll": int(okL.sum()), "ll_corr_raw": lr, "ll_corr_resid": lrr,
                     "ll_resid_lo": A.ci95(lrr_b)[0], "ll_resid_hi": A.ci95(lrr_b)[1]})
    PT = pd.DataFrame(prow)
    PT.to_csv(f"{a.out_dir}/pairs.csv", index=False)

    def group_mean(sel, field):
        keys = [(r.model_a, r.model_b) for r in PT[sel].itertuples()]
        if not keys:
            return {"n_pairs": 0}
        est = float(np.nanmean(PT.loc[sel, {"phi": "phi_raw", "resid": "rho_resid", "ratio": "both_miss_ratio",
                                              "ll_raw": "ll_corr_raw", "ll_resid": "ll_corr_resid"}[field]]))
        bt = np.nanmean(np.stack([draws[k][field] for k in keys]), axis=0)
        return {"n_pairs": len(keys), **summ(est, bt)}

    # curves
    eras = sorted({meta[m]["era"] for m in models})
    curves = []
    for era in eras:
        sel = (~PT.same_lab) & (PT.era_a == era) & (PT.era_b == era) & (~PT.shared_base)
        row = {"curve": "cross_lab_same_era", "group": era}
        for f in ("phi", "resid", "ratio", "ll_resid"):
            g = group_mean(sel, f)
            row.update({f"{f}": g.get("estimate", np.nan), f"{f}_lo": g.get("ci95", [np.nan, np.nan])[0],
                        f"{f}_hi": g.get("ci95", [np.nan, np.nan])[1], "n_pairs": g["n_pairs"]})
        curves.append(row)
    for gap in sorted(PT[PT.same_lab].era_gap.unique()):
        sel = PT.same_lab & (PT.era_gap == gap) & (~PT.shared_base)
        row = {"curve": "within_lab_by_era_gap", "group": str(int(gap))}
        for f in ("phi", "resid", "ratio", "ll_resid"):
            g = group_mean(sel, f)
            row.update({f"{f}": g.get("estimate", np.nan), f"{f}_lo": g.get("ci95", [np.nan, np.nan])[0],
                        f"{f}_hi": g.get("ci95", [np.nan, np.nan])[1], "n_pairs": g["n_pairs"]})
        curves.append(row)
    for r in PT[PT.shared_base].itertuples():
        curves.append({"curve": "shared_base_pair", "group": f"{r.model_a}|{r.model_b}", "phi": r.phi_raw, "phi_lo": r.phi_lo,
                       "phi_hi": r.phi_hi, "resid": r.rho_resid, "resid_lo": r.rho_resid_lo, "resid_hi": r.rho_resid_hi,
                       "ratio": r.both_miss_ratio, "ratio_lo": r.both_miss_lo, "ratio_hi": r.both_miss_hi,
                       "ll_resid": r.ll_corr_resid, "ll_resid_lo": r.ll_resid_lo, "ll_resid_hi": r.ll_resid_hi, "n_pairs": 1})
    fr = PT[PT.frontier_pair]
    if len(fr):
        row = {"curve": "frontier_trio_pairs", "group": "2026"}
        for f in ("phi", "resid", "ratio", "ll_resid"):
            g = group_mean(PT.frontier_pair, f)
            row.update({f"{f}": g.get("estimate", np.nan), f"{f}_lo": g.get("ci95", [np.nan, np.nan])[0],
                        f"{f}_hi": g.get("ci95", [np.nan, np.nan])[1], "n_pairs": g["n_pairs"]})
        curves.append(row)
    CT = pd.DataFrame(curves)
    CT.to_csv(f"{a.out_dir}/curves.csv", index=False)

    # triples: n_eff for every cross-lab triple within an era (raw and residual), frontier rank
    null_mu = {(r.model_a, r.model_b): r.null_mean_resid for r in PT.itertuples()}
    null_mu.update({(b_, a_): v for (a_, b_), v in list(null_mu.items())})
    trows = []
    for era in eras:
        ms = [m for m in models if meta[m]["era"] == era]
        for t in itertools.combinations(ms, 3):
            if len({meta[m]["lineage"] for m in t}) < 3:
                continue
            ks = [mi[m] for m in t]
            ok = mask[ks[0]] & mask[ks[1]] & mask[ks[2]]
            raw = [np.corrcoef(Y[i, ok], Y[j, ok])[0, 1] for i, j in itertools.combinations(ks, 2)]
            res = [np.corrcoef(R[i, ok], R[j, ok])[0, 1] - null_mu[(models[i], models[j])] for i, j in itertools.combinations(ks, 2)]
            all3 = ((1 - Y[ks[0], ok]) * (1 - Y[ks[1], ok]) * (1 - Y[ks[2], ok])).mean()
            exp3 = ((1 - p[ks[0], ok]) * (1 - p[ks[1], ok]) * (1 - p[ks[2], ok])).mean()
            trows.append({"era": era, "models": "|".join(t), "frontier": set(t) == set(FRONTIER), "n_items": int(ok.sum()),
                          "mean_accuracy": float(np.mean([np.nanmean(Y[k]) for k in ks])),
                          "rho_bar_raw": float(np.mean(raw)), "n_eff_raw": float(n_eff(np.mean(raw), 3)),
                          "rho_bar_resid": float(np.mean(res)), "n_eff_resid": float(n_eff(np.mean(res), 3)),
                          "all_three_miss_ratio_rasch": float(all3 / exp3) if exp3 > 0 else np.nan})
    TT = pd.DataFrame(trows)
    if len(TT):
        TT["rank_resid_within_era"] = TT.groupby("era")["rho_bar_resid"].rank(ascending=False, method="min")
        TT["n_triples_in_era"] = TT.groupby("era")["rho_bar_resid"].transform("size")
    TT.to_csv(f"{a.out_dir}/triples.csv", index=False)

    # accuracy dependence among cross-lab pairs: slope of residual rho on mean accuracy, case bootstrap
    sel = (~PT.same_lab) & (~PT.shared_base)
    xs = PT.loc[sel, "mean_accuracy"].values
    keys = [(r.model_a, r.model_b) for r in PT[sel].itertuples()]
    def slope(y):
        xm = xs - xs.mean()
        return float((xm * (y - np.nanmean(y))).sum() / max((xm ** 2).sum(), 1e-12))
    s_est = slope(PT.loc[sel, "rho_resid"].values)
    Yb = np.stack([draws[k]["resid"] for k in keys])  # pairs x B
    s_b = np.array([slope(Yb[:, bb]) for bb in range(a.B)])
    acc_dep = {"n_pairs": int(sel.sum()), "slope_rho_resid_per_unit_accuracy": summ(s_est, s_b),
               "corr_rho_resid_vs_accuracy": float(np.corrcoef(xs, PT.loc[sel, "rho_resid"].values)[0, 1])}

    # summary
    out = {"B": int(a.B), "n_items": I, "n_cases": n, "models": models, "dropped_for_coverage": dropped,
           "rasch": {"ability": {m: float(theta[mi[m]]) for m in models}, "difficulty_sd": float(b.std()),
                     "mean_predicted_accuracy": float(np.nanmean(np.where(mask, p, np.nan)))},
           "curves": curves, "accuracy_dependence_cross_lab": acc_dep,
           "frontier_triple": TT[TT.frontier].to_dict("records") if len(TT) else [],
           "cross_lab_triples_by_era": {era: {"n": int((TT.era == era).sum()),
                                              "rho_bar_resid_median": float(TT[TT.era == era].rho_bar_resid.median()),
                                              "rho_bar_resid_min": float(TT[TT.era == era].rho_bar_resid.min()),
                                              "rho_bar_resid_max": float(TT[TT.era == era].rho_bar_resid.max()),
                                              "n_eff_resid_median": float(TT[TT.era == era].n_eff_resid.median())}
                                        for era in eras if (TT.era == era).any()} if len(TT) else {}}
    json.dump(out, open(f"{a.out_dir}/generations_summary.json", "w"), indent=1, default=float)
    figure(MT, PT, CT, models, R, mask, meta, f"{a.out_dir}/fig_generations.png")

    print("\nPer-model accuracy and Rasch ability:", flush=True)
    print(MT[["model", "era", "lineage", "accuracy", "log_loss", "rasch_ability", "coverage"]].round(3).to_string(index=False), flush=True)
    print("\nCurves (mean over pairs; resid = correlation of Rasch residuals, ratio = both-miss observed / Rasch-expected):", flush=True)
    print(CT[["curve", "group", "n_pairs", "phi", "resid", "resid_lo", "resid_hi", "ratio", "ll_resid"]].round(3).to_string(index=False), flush=True)
    if len(TT):
        f = TT[TT.frontier]
        if len(f):
            f = f.iloc[0]
            print(f"\nFrontier triple: rho_bar raw {f.rho_bar_raw:.3f} (n_eff {f.n_eff_raw:.2f}); residual {f.rho_bar_resid:.3f} "
                  f"(n_eff {f.n_eff_resid:.2f}); all-three-miss ratio vs Rasch {f.all_three_miss_ratio_rasch:.2f}; rank "
                  f"{int(f.rank_resid_within_era)} of {int(f.n_triples_in_era)} cross-lab triples in its era.", flush=True)
        for era in eras:
            s = TT[TT.era == era]
            if len(s):
                print(f"  era {era}: {len(s)} cross-lab triples, residual rho_bar median {s.rho_bar_resid.median():.3f} "
                      f"[{s.rho_bar_resid.min():.3f}, {s.rho_bar_resid.max():.3f}], n_eff median {s.n_eff_resid.median():.2f}", flush=True)
    print(f"\nAccuracy dependence (cross-lab pairs): slope of residual rho per unit accuracy "
          f"{acc_dep['slope_rho_resid_per_unit_accuracy']['estimate']:.3f} {acc_dep['slope_rho_resid_per_unit_accuracy']['ci95']}", flush=True)


def figure(MT, PT, CT, models, R, mask, meta, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.cluster.hierarchy import dendrogram, linkage
    from scipy.spatial.distance import squareform
    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    # a. residual rho vs mean accuracy, cross-lab vs within-lab vs shared base
    for lab, sel, c in (("cross-lab", (~PT.same_lab) & (~PT.shared_base), "#4477AA"), ("within-lab", PT.same_lab & (~PT.shared_base), "#EE6677"),
                        ("shared base", PT.shared_base, "#228833"), ("frontier trio", PT.frontier_pair, "#000000")):
        s = PT[sel]
        ax[0].scatter(s.mean_accuracy, s.rho_resid, s=18, alpha=0.7, label=lab, color=c, zorder=3 if lab == "frontier trio" else 2)
    ax[0].axhline(0, color="grey", lw=0.8)
    ax[0].set_xlabel("mean top-1 accuracy of the pair")
    ax[0].set_ylabel("residual error correlation (Rasch)")
    ax[0].set_title("Excess correlation beyond difficulty")
    ax[0].legend(fontsize=8)
    # b. era curve
    c1 = CT[CT.curve == "cross_lab_same_era"]
    x = np.arange(len(c1))
    ax[1].errorbar(x, c1.resid, yerr=[c1.resid - c1.resid_lo, c1.resid_hi - c1.resid], fmt="o-", color="#4477AA", label="cross-lab, same era")
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(c1.group)
    f = CT[CT.curve == "frontier_trio_pairs"]
    if len(f):
        ax[1].errorbar([len(c1) - 0.8], f.resid, yerr=[f.resid - f.resid_lo, f.resid_hi - f.resid], fmt="s", color="black", label="frontier trio")
    ax[1].axhline(0, color="grey", lw=0.8)
    ax[1].set_ylabel("mean residual correlation")
    ax[1].set_title("By era")
    ax[1].legend(fontsize=8)
    # c. clustering on residual correlation distance
    Mn = len(models)
    Cm = np.eye(Mn)
    for r in PT.itertuples():
        i, j = models.index(r.model_a), models.index(r.model_b)
        Cm[i, j] = Cm[j, i] = r.rho_resid if np.isfinite(r.rho_resid) else 0.0
    Dm = np.clip(1 - Cm, 0, 2)
    np.fill_diagonal(Dm, 0)
    Z = linkage(squareform(Dm, checks=False), "average")
    dendrogram(Z, labels=[f"{m} ({meta[m]['era']})" for m in models], ax=ax[2], orientation="right", leaf_font_size=7)
    ax[2].set_title("Average linkage on 1 - residual correlation")
    plt.tight_layout()
    fig.savefig(path, dpi=160)


if __name__ == "__main__":
    main()
