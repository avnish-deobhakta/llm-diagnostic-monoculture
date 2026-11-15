"""Error floor and complement candidates (version x9h; no model calls). Added 7 November 2026.
Exploratory; nothing here touches the registered analysis. Jev is excluded.

Question: how much frontier error is open to any second reader at all, and which models come closest to being a
complement to the frontier (right where the frontier is wrong, in agreement where it is right)?

1  Floor. Over the 2,070 case-steps: the share every model missed (all 26 comparison models and the frontier trio,
   items with at least 20 models answering), overall and by disclosure stage (early steps 1 to 3, middle 4 to 8, final).
   Of the case-steps all three frontier models missed, the share that at least one comparison model got right, and the
   distribution of how many did. The floor is the error no model in this slate can rescue.
2  Complement score for each comparison model, against the frontier trio's plurality (OpenRouter records; ties to the
   most accurate frontier model, as in x9f):
     acc                    overall top-1 accuracy on the case-steps it answered
     rescue_plural          accuracy on case-steps where the frontier plurality is wrong
     rescue_all3            accuracy on case-steps all three frontier models missed
     agree_when_right       share agreeing with the frontier plurality where the plurality is right
     independence_ratio     rescue_plural / acc (1 if the model's correctness were unrelated to the frontier's)
     complement_residual    rescue_plural minus the value the cross-model line of rescue_plural on acc predicts at that
                            model's accuracy; positive means it rescues more than its competence alone predicts
     refer rule             the model as a second reader to the frontier plurality, referring every disagreement:
                            referral rate, undetected error (agree and wrong), errors caught, and accuracy if referred
                            cases were resolved correctly whenever either reader was right (an upper bound)
   The line is refitted in every case-bootstrap resample (300 cases, A.boot_weights); models are treated as fixed.
   Lineage means of the residual are reported descriptively.

  python complement.py --cases CASES --native Q2_MAIN --openrouter G2G_MAIN --gen G2_MAIN --slate slate.json --out-dir OUT [--B 2000]

Outputs: floor.csv, complement_models.csv, complement_lineages.csv, complement_summary.json, fig_complement.png.
"""
import argparse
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


def plurality(AG, F, cases, items):
    """Frontier plurality answer per item (ties to the most accurate member); NaN where any member is missing."""
    I = len(items)
    ok = np.all([~np.isnan(AG.cor[x]) for x in F], axis=0)
    acc = {x: float(np.nanmean(AG.cor[x])) for x in F}
    best = max(acc, key=acc.get)
    top = np.full(I, None, dtype=object)
    cor = np.full(I, np.nan)
    for t in np.where(ok)[0]:
        o, m = Counter(AG.top[x][t] for x in F).most_common(1)[0]
        top[t] = o if m >= 2 else AG.top[best][t]
        cor[t] = float(top[t] == cases[items[t][0]]["correct"])
    return top, cor, ok


def main():
    ap = argparse.ArgumentParser()
    for k in ("cases", "native", "openrouter", "gen", "slate", "out-dir"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--min-coverage", type=float, default=0.8)
    ap.add_argument("--min-models", type=int, default=20)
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
    F = [f"{m}@or" for m in TRIO]
    FN = [f"{m}@nat" for m in TRIO]
    item_ci = np.array([order.index(c) for c, _ in items])
    stage = np.array([RV.STAGE[s] for _, s in items])
    W = A.boot_weights(n, a.B).astype(np.float64)
    print(f"{I} items; {len(comp)} comparison models; B = {a.B}", flush=True)

    def csum(mask, vals=None):
        v = np.ones(I) if vals is None else vals
        return np.bincount(item_ci[mask], weights=v[mask], minlength=n)

    def rate(num_mask, den_mask):
        """Estimate and bootstrap draws of P(num | den) over items."""
        nu, de = csum(num_mask & den_mask), csum(den_mask)
        est = nu.sum() / max(de.sum(), 1)
        bt = (W @ nu) / np.maximum(W @ de, 1e-9)
        return float(est), bt

    def e(v, bt):
        lo, hi = A.ci95(bt)
        return {"estimate": v, "ci95": [lo, hi]}

    out = {"B": a.B, "n_cases": n, "n_items": I, "comparison_models": comp}

    # ---- 1 floor
    allm = comp + F
    C = np.stack([AG.cor[x] for x in allm])
    answered = (~np.isnan(C)).sum(0)
    ncorrect = np.nansum(C, 0)
    elig = answered >= a.min_models
    floor = elig & (ncorrect == 0)
    frows = []
    for sname in ["all", "early", "middle", "final"]:
        sm = elig if sname == "all" else elig & (stage == sname)
        v, bt = rate(floor, sm)
        frows.append({"stage": sname, "eligible_case_steps": int(sm.sum()), "missed_by_every_model": int((floor & sm).sum()), "floor": v,
                      "floor_lo": A.ci95(bt)[0], "floor_hi": A.ci95(bt)[1]})
    FL = pd.DataFrame(frows)
    FL.to_csv(f"{a.out_dir}/floor.csv", index=False)
    Fc = np.stack([AG.cor[x] for x in F])
    fok = ~np.isnan(Fc).any(0)
    all3 = fok & (np.nansum(Fc, 0) == 0)
    Cc = np.stack([AG.cor[x] for x in comp])
    comp_right = np.nansum(Cc, 0)
    open_ = all3 & (comp_right >= 1)
    v_open, bt_open = rate(open_, all3)
    pl_top, pl_cor, pl_ok = plurality(AG, F, cases, items)
    plw = pl_ok & (pl_cor == 0)
    v_plopen, bt_plopen = rate(plw & (comp_right >= 1), plw)
    dist = Counter(int(k) for k in comp_right[all3])
    out["1_floor"] = {
        "by_stage": frows,
        "frontier_all_three_missed": int(all3.sum()),
        "share_of_those_some_comparison_model_got_right": e(v_open, bt_open),
        "frontier_plurality_wrong": int(plw.sum()),
        "share_of_plurality_errors_some_comparison_model_got_right": e(v_plopen, bt_plopen),
        "number_of_comparison_models_right_on_all_three_missed": {str(k): dist[k] for k in sorted(dist)},
        "note": "a rescue by one of 26 models on an item may be luck; the distribution shows how many models rescue each item"}
    print("\n1. Floor (missed by every model):", flush=True)
    print(FL.round(3).to_string(index=False), flush=True)
    print(f"   all three frontier missed {int(all3.sum())} case-steps; some comparison model right on {v_open:.3f} "
          f"({A.ci95(bt_open)[0]:.3f} to {A.ci95(bt_open)[1]:.3f})", flush=True)
    print("   comparison models right per such case-step:", dict(sorted(dist.items())), flush=True)

    # ---- 2 complement scores
    rows, draws = [], {"acc": [], "rescue_plural": []}
    for m in comp:
        ok = ~np.isnan(AG.cor[m]) & pl_ok
        right = AG.cor[m] == 1
        agree = np.array([AG.top[m][t] == pl_top[t] for t in range(I)]) & ok
        acc_v, acc_bt = rate(right & ok, ok)
        r_pl, r_pl_bt = rate(right, ok & (pl_cor == 0))
        r_a3, r_a3_bt = rate(right, ok & all3)
        a_r, a_r_bt = rate(agree, ok & (pl_cor == 1))
        ref, ref_bt = rate(~agree & ok, ok)
        und, und_bt = rate(agree & (pl_cor == 0), ok)
        caught, caught_bt = rate(~agree, ok & (pl_cor == 0))
        ub, ub_bt = rate((pl_cor == 1) | (right & ~agree), ok)
        rows.append({"model": m, "era": meta[m]["era"], "lineage": meta[m]["lineage"], "n_items": int(ok.sum()),
                     "acc": acc_v, "acc_lo": A.ci95(acc_bt)[0], "acc_hi": A.ci95(acc_bt)[1],
                     "rescue_plural": r_pl, "rescue_plural_lo": A.ci95(r_pl_bt)[0], "rescue_plural_hi": A.ci95(r_pl_bt)[1],
                     "n_plurality_errors": int((ok & (pl_cor == 0)).sum()),
                     "rescue_all3": r_a3, "rescue_all3_lo": A.ci95(r_a3_bt)[0], "rescue_all3_hi": A.ci95(r_a3_bt)[1],
                     "agree_when_right": a_r, "independence_ratio": r_pl / acc_v if acc_v else np.nan,
                     "refer_rate": ref, "undetected_error": und, "errors_caught": caught,
                     "accuracy_upper_bound_if_referrals_resolved": ub, "frontier_plurality_acc_same_items": float(pl_cor[ok].mean())})
        draws["acc"].append(acc_bt)
        draws["rescue_plural"].append(r_pl_bt)
    M = pd.DataFrame(rows)
    xa, ya = np.stack(draws["acc"], 1), np.stack(draws["rescue_plural"], 1)  # B x models
    b1, b0 = np.polyfit(M.acc, M.rescue_plural, 1)
    xm, ym = xa - xa.mean(1, keepdims=True), ya - ya.mean(1, keepdims=True)
    sb = (xm * ym).sum(1) / (xm * xm).sum(1)
    ib = ya.mean(1) - sb * xa.mean(1)
    resid_bt = ya - (sb[:, None] * xa + ib[:, None])
    M["complement_residual"] = M.rescue_plural - (b1 * M.acc + b0)
    M["complement_residual_lo"] = [A.ci95(resid_bt[:, k])[0] for k in range(len(M))]
    M["complement_residual_hi"] = [A.ci95(resid_bt[:, k])[1] for k in range(len(M))]
    M = M.sort_values("complement_residual", ascending=False)
    M.to_csv(f"{a.out_dir}/complement_models.csv", index=False)
    L = M.groupby("lineage").agg(n_models=("model", "size"), mean_acc=("acc", "mean"), mean_rescue=("rescue_plural", "mean"),
                                 mean_residual=("complement_residual", "mean")).sort_values("mean_residual", ascending=False).reset_index()
    L.to_csv(f"{a.out_dir}/complement_lineages.csv", index=False)
    out["2_rescue_on_accuracy_line"] = {"slope": e(float(b1), sb), "intercept": float(b0),
                                        "note": "independence would put rescue_plural equal to acc (slope 1 through the origin)"}
    out["2_models"] = M.to_dict(orient="records")
    out["2_lineages"] = L.to_dict(orient="records")

    # native-record sensitivity: residual ranking against the native plurality
    pn_top, pn_cor, pn_ok = plurality(AG, FN, cases, items)
    nat = []
    for m in comp:
        ok = ~np.isnan(AG.cor[m]) & pn_ok
        den = ok & (pn_cor == 0)
        nat.append({"model": m, "acc": float(np.nanmean(AG.cor[m][ok])), "rescue_plural_native": float((AG.cor[m][den] == 1).mean())})
    N = pd.DataFrame(nat)
    nb1, nb0 = np.polyfit(N.acc, N.rescue_plural_native, 1)
    N["complement_residual_native"] = N.rescue_plural_native - (nb1 * N.acc + nb0)
    MM = M.merge(N[["model", "complement_residual_native"]], on="model")
    rho = float(pd.Series(MM.complement_residual).rank().corr(pd.Series(MM.complement_residual_native).rank()))
    out["2_native_sensitivity"] = {"slope": float(nb1), "spearman_residual_rank_or_vs_native": rho}
    json.dump(out, open(f"{a.out_dir}/complement_summary.json", "w"), indent=1, default=float)

    print(f"\n2. Rescue on frontier plurality errors against accuracy: slope {b1:.3f} "
          f"({A.ci95(sb)[0]:.3f} to {A.ci95(sb)[1]:.3f}); independence would give slope 1 through the origin", flush=True)
    print(M[["model", "lineage", "era", "acc", "rescue_plural", "rescue_plural_lo", "rescue_plural_hi", "n_plurality_errors", "rescue_all3",
             "agree_when_right", "independence_ratio", "complement_residual", "complement_residual_lo", "complement_residual_hi",
             "refer_rate", "undetected_error", "accuracy_upper_bound_if_referrals_resolved"]].round(3).to_string(index=False), flush=True)
    print("\nBy lineage:", flush=True)
    print(L.round(3).to_string(index=False), flush=True)
    print(f"\nNative-record sensitivity: slope {nb1:.3f}; rank correlation of residuals {rho:.2f}", flush=True)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [2, 1]})
        lins = sorted(M.lineage.unique())
        cmap = plt.get_cmap("tab10")
        for i, lg in enumerate(lins):
            s = M[M.lineage == lg]
            ax[0].errorbar(s.acc, s.rescue_plural, yerr=[s.rescue_plural - s.rescue_plural_lo, s.rescue_plural_hi - s.rescue_plural],
                           fmt="o", color=cmap(i % 10), ms=6, lw=0.8, capsize=2, label=lg)
            for r in s.itertuples():
                ax[0].annotate(r.model, (r.acc, r.rescue_plural), fontsize=6, xytext=(3, 3), textcoords="offset points")
        xs = np.linspace(M.acc.min(), M.acc.max(), 50)
        ax[0].plot(xs, b1 * xs + b0, "k--", lw=1, label="fitted line")
        ax[0].plot(xs, xs, ":", color="grey", lw=1, label="independent of frontier")
        ax[0].set_xlabel("Overall top-1 accuracy")
        ax[0].set_ylabel("Accuracy where the frontier plurality is wrong")
        ax[0].set_title("Complement candidates: rescue of frontier errors", fontsize=10)
        ax[0].legend(fontsize=7, loc="upper left")
        fs = FL[FL.stage != "all"]
        ax[1].bar(fs.stage, fs.floor, yerr=[fs.floor - fs.floor_lo, fs.floor_hi - fs.floor], color="#888", capsize=3)
        ax[1].set_ylabel("Share of case-steps missed by every model")
        ax[1].set_title("Error floor by disclosure stage", fontsize=10)
        fig.tight_layout()
        fig.savefig(f"{a.out_dir}/fig_complement.png", dpi=150)
    except Exception as ex:  # figure is optional
        print("figure skipped:", ex, flush=True)


if __name__ == "__main__":
    main()
