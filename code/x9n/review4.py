"""Review 4 analyses (version x9n; no model calls). Added 8 November 2026.
Exploratory; nothing here touches the registered analysis. Jev is excluded. Same frozen snapshot as x9l and x9m.

R4.2  B3t with the same estimand as B3c. The triple-calibrated benchmark's member offsets are re-solved on each
      resampled triple mask (case-bootstrap weights), so that in every resample each member's weighted mean benchmark
      probability equals its weighted observed accuracy on that triple's case-steps. Slopes, the frontier gap and the
      four reference residuals are regenerated. Check: the frontier triple answered all 2,070 case-steps, so its B3c
      and B3t must agree in every resample; the script reports the largest per-resample difference. The fixed-offset
      version from x9m is repeated, labelled as a fixed-benchmark sensitivity.
R4.3  Attraction from one unrounded table. Definitions, randomized plurality policy (frontier trio F; case-step t):
        w_t      = sum_k s_tk, the panel's error probability, where s_tk is the probability that the panel's selected
                   answer is the wrong answer a_tk: s = 1 - correct for the plurality answer without a three-way tie;
                   on a three-way tie each member's answer is selected with probability 1/3, so a wrong member's
                   answer carries 1/3 and a correct member's answer carries 0.
        r_mt     = sum_k s_tk [answer of model m at t = a_tk], model m's expected repeat of the selected wrong answer.
        unconditional rate_m = sum_t r_mt e_mt / sum_t w_t e_mt, e_mt = 1 if m answered t and at least one other
                   comparison model answered t; reference sum_t w_t e_mt / K_t over the same denominator.
        conditional rate_m   = sum_t r_mt c_mt / sum_t w_t c_mt, c_mt = 1 if m answered t wrongly and at least one
                   other comparison model answered t wrongly; reference uses 1 / (K_t - 1).
        field_mt (conditional) = mean over other comparison models x wrong at t of r_xt / w_t; field rate_m =
                   sum_t w_t c_mt field_mt / sum_t w_t c_mt. The unconditional field averages over other models that
                   answered t.
      Pooled rates sum the same per-model numerators and denominators, so the pooled totals equal the column sums of
      the per-model table exactly. Case-steps with no eligible peer are counted and reported.

  python review4.py --cases CASES --openrouter G2G_MAIN --gen G2I_MAIN --slate slate.json --x9m-dir X9M_OUT
                    --out-dir OUT [--B 2000]

Outputs: b3t_recalibrated.csv, attraction_table.csv, x9n_summary.json.
"""
import argparse
import itertools
import json
import os
import sys
import time

import numpy as np
import pandas as pd

_h = os.path.dirname(os.path.abspath(__file__))
for _p in (_h, os.path.join(_h, "..", "x9m"), os.path.join(_h, "..", "x9b"), os.path.join(_h, "..", "x9f"), os.path.join(_h, "..", "x9"), os.path.join(_h, "..", "x7")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import analyze2 as A  # noqa: E402
import generations as G  # noqa: E402
import generations2 as G2  # noqa: E402
import revision as RV  # noqa: E402
from review3 import sig, calib_offsets  # noqa: E402

TRIO = list(G.FRONTIER)
KMAX = 12


def main():
    ap = argparse.ArgumentParser()
    for k in ("cases", "openrouter", "gen", "slate", "x9m-dir", "out-dir"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--min-coverage", type=float, default=0.8)
    ap.add_argument("--local-window", type=float, default=0.03)
    ap.add_argument("--newton", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    t0 = time.time()
    cases, order = A.load_cases(a.cases)
    n = len(order)
    meta = dict(G.FRONTIER)
    for e_ in json.load(open(a.slate)):
        meta[e_["label"]] = {"era": str(e_["era"]), "lineage": e_["lineage"], "label": e_["label"]}
    comp_all = [m for m in meta if m not in G.FRONTIER]
    items = [(c, s) for c in order for s in cases[c]["steps"] if s != "0"]
    I = len(items)
    item_ci = np.array([order.index(c) for c, _ in items])
    K = np.array([len(cases[c]["options"]) for c, _ in items])
    keys = [list(cases[c]["options"]) for c, _ in items]
    W = A.boot_weights(n, a.B).astype(np.float64)
    Wit = W[:, item_ci]
    Cmat = np.zeros((I, n))
    Cmat[np.arange(I), item_ci] = 1.0
    out = {"B": a.B, "n_items": I}

    Do, _ = RV.load(a.openrouter, cases, set(TRIO))
    Dg, _ = RV.load(a.gen, cases, set(comp_all))
    AG = RV.Agents(items, cases)
    for m in TRIO:
        AG.add(f"{m}@or", Do[Do.model == m])
    comp = []
    for m in comp_all:
        g = Dg[Dg.model == m]
        if len(g) / I >= a.min_coverage:
            AG.add(m, g)
            comp.append(m)
    F = [f"{m}@or" for m in TRIO]
    PANEL = comp + F
    M = len(PANEL)
    pidx = {m: i for i, m in enumerate(PANEL)}
    lin = lambda x: meta[x.split("@")[0]]["lineage"]  # noqa: E731

    def e(v, bt):
        lo, hi = A.ci95(np.asarray(bt, float))
        return {"estimate": float(v), "ci95": [lo, hi]}

    def ratio(num, den):
        sn, sd = np.bincount(item_ci, weights=num, minlength=n), np.bincount(item_ci, weights=den, minlength=n)
        return float(sn.sum() / max(sd.sum(), 1e-12)), (W @ sn) / np.maximum(W @ sd, 1e-12), float(sn.sum()), float(sd.sum())

    Y = np.stack([AG.cor[m] for m in PANEL])
    ans = ~np.isnan(Y)
    Y0 = np.nan_to_num(Y)
    code = np.full((M, I), -1, dtype=np.int64)
    for i, m in enumerate(PANEL):
        for t in np.where(ans[i])[0]:
            code[i, t] = keys[t].index(AG.top[m][t])

    # ================================================================ R4.2 B3t recalibrated in every resample
    theta, b, aa, P2 = G2.twopl(Y0, ans.astype(float))
    Z = aa[None, :] * (theta[:, None] - b[None, :])
    assert np.allclose(sig(Z), P2)
    trip = [t for t in itertools.combinations(PANEL, 3) if len({lin(x) for x in t}) == 3]
    T = len(trip)
    idx = np.array([[pidx[x] for x in t] for t in trip])
    nfront = np.array([sum(x in F for x in t) for t in trip])
    ftri = int(np.where(nfront == 3)[0][0])
    okT = ans[idx[:, 0]] & ans[idx[:, 1]] & ans[idx[:, 2]]
    okf = okT.astype(np.float64)
    cr = [Y0[idx[:, r]] for r in range(3)]
    cd = [code[idx[:, r]] for r in range(3)]
    wr = [okT & (cr[r] == 0) for r in range(3)]
    cc = np.zeros((I, KMAX))
    for i in range(M):
        wi = ans[i] & (Y0[i] == 0)
        np.add.at(cc, (np.where(wi)[0], code[i, wi]), 1.0)
    S2t, Nt = (cc ** 2).sum(1), cc.sum(1)
    cm = np.where(ans & (Y0 == 0), cc[np.arange(I)[None, :], np.clip(code, 0, None)], 0.0)
    cmr = [cm[idx[:, r]] for r in range(3)]
    same = [wr[0] & wr[1] & (cd[0] == cd[1]), wr[0] & wr[2] & (cd[0] == cd[2]), wr[1] & wr[2] & (cd[1] == cd[2])]
    nW = wr[0].astype(float) + wr[1] + wr[2]
    Np = Nt[None, :] - nW
    S2p = S2t[None, :] - 2 * (wr[0] * cmr[0] + wr[1] * cmr[1] + wr[2] * cmr[2]) + nW + 2 * (same[0].astype(float) + same[1] + same[2])
    s_item = np.where(Np >= 2, S2p / np.maximum(Np, 1) ** 2, np.broadcast_to(1.0 / (K - 1), (T, I)))
    a01, a02, a12 = (cd[0] == cd[1]) & okT, (cd[0] == cd[2]) & okT, (cd[1] == cd[2]) & okT
    obs = np.where(a01 | a02, cr[0], np.where(a12, cr[1], (cr[0] + cr[1] + cr[2]) / 3.0)) * okf

    def plur(p0, p1, p2):
        two = p0 * p1 + p0 * p2 + p1 * p2 - 2 * p0 * p1 * p2
        sole = (p0 * (1 - p1) * (1 - p2) + p1 * (1 - p0) * (1 - p2) + p2 * (1 - p0) * (1 - p1)) * (1 - s_item)
        return (two + sole / 3.0) * okf

    Zr = [Z[idx[:, r]] for r in range(3)]

    def solve_t(wts, d0, iters):
        """Per-triple member offsets with item weights wts (T x I, zero off the triple mask)."""
        ds, Ps, gaps = [], [], []
        for r in range(3):
            d = d0[r].copy()
            for _ in range(iters):
                p = sig(Zr[r] + d[:, None])
                g = ((p - cr[r]) * wts).sum(1)
                hh = (p * (1 - p) * wts).sum(1) + 1e-12
                d -= np.clip(g / hh, -5, 5)
            p = sig(Zr[r] + d[:, None])
            gaps.append(np.abs(((p - cr[r]) * wts).sum(1) / np.maximum(wts.sum(1), 1e-12)).max())
            ds.append(d)
            Ps.append(p)
        return ds, Ps, max(gaps)

    d_full, P_full, gap_full = solve_t(okf, [np.zeros(T)] * 3, 60)
    S = {"n": okf @ Cmat, "c0": (cr[0] * okf) @ Cmat, "c1": (cr[1] * okf) @ Cmat, "c2": (cr[2] * okf) @ Cmat, "obs": obs @ Cmat,
         "b3t_fixed": plur(*P_full) @ Cmat}
    full = {k: v.sum(1) for k, v in S.items()}
    D = {k: W @ v.T for k, v in S.items()}
    full["b3t"] = full["b3t_fixed"].copy()
    D["b3t"] = np.zeros((a.B, T))
    max_gap_boot = 0.0
    # B3c for the frontier triple, recalibrated per resample exactly as in x9m
    d_c = calib_offsets(Z, Y0, ans, Wit)  # M x B
    fi = [pidx[x] for x in F]
    D["b3c_frontier"] = np.zeros(a.B)
    for bb in range(a.B):
        wts = Wit[bb][None, :] * okf
        _, Pb, gp = solve_t(wts, d_full, a.newton)
        max_gap_boot = max(max_gap_boot, gp)
        D["b3t"][bb] = (plur(*Pb) * Wit[bb][None, :]).sum(1)
        pf = [sig(Z[i] + d_c[i, bb]) for i in fi]
        two = pf[0] * pf[1] + pf[0] * pf[2] + pf[1] * pf[2] - 2 * pf[0] * pf[1] * pf[2]
        sole = (pf[0] * (1 - pf[1]) * (1 - pf[2]) + pf[1] * (1 - pf[0]) * (1 - pf[2]) + pf[2] * (1 - pf[0]) * (1 - pf[1])) * (1 - s_item[ftri])
        D["b3c_frontier"][bb] = ((two + sole / 3.0) * okf[ftri] * Wit[bb]).sum()
        if bb % 250 == 0:
            print(f"   B3t resample {bb}/{a.B}; largest member-accuracy gap so far {max_gap_boot:.2e} ({time.time() - t0:.0f}s)", flush=True)

    def gaps(Dd, nn, key):
        c = [Dd[f"c{i}"] / nn for i in range(3)]
        return (c[0] + c[1] + c[2]) / 3, Dd["obs"] / nn - Dd[key] / nn

    nn_f, nn_b = np.maximum(full["n"], 1e-12), np.maximum(D["n"], 1e-12)
    nof = np.where(nfront == 0)[0]
    oth = np.where(np.arange(T) != ftri)[0]

    def slope_b(x, y):
        xm, ym = x - x.mean(1, keepdims=True), y - y.mean(1, keepdims=True)
        return (xm * ym).sum(1) / (xm * xm).sum(1)

    def resid(xf, yf, xb, yb, sel, deg):
        cf = np.polyfit(xf[sel], yf[sel], deg)
        bt = np.array([yb[k, ftri] - np.polyval(np.polyfit(xb[k, sel], yb[k, sel], deg), xb[k, ftri]) for k in range(xb.shape[0])])
        return e(yf[ftri] - np.polyval(cf, xf[ftri]), bt)

    res = {}
    rows = []
    for key, label in (("b3t", "B3t, offsets re-solved in every resample"), ("b3t_fixed", "B3t, full-data offsets held fixed (fixed-benchmark sensitivity)")):
        xf, yf = gaps(full, nn_f, key)
        xb, yb = gaps(D, nn_b, key)
        win = np.where((np.abs(xf - xf[ftri]) <= a.local_window) & (np.arange(T) != ftri))[0]
        r = {"label": label,
             "slope_all": e(np.polyfit(xf, yf, 1)[0], slope_b(xb, yb)),
             "slope_no_frontier": e(np.polyfit(xf[nof], yf[nof], 1)[0], slope_b(xb[:, nof], yb[:, nof])),
             "frontier_gap": e(yf[ftri], yb[:, ftri]),
             "resid_no_frontier_linear_extrapolated": resid(xf, yf, xb, yb, nof, 1),
             "resid_no_frontier_quadratic_extrapolated": resid(xf, yf, xb, yb, nof, 2),
             "resid_all_other_triples_linear_interpolated": resid(xf, yf, xb, yb, oth, 1),
             "frontier_minus_local_window_mean": e(yf[ftri] - yf[win].mean(), yb[:, ftri] - yb[:, win].mean(1))}
        res[key] = r
        flat = {"benchmark": label}
        for k_, v in r.items():
            if isinstance(v, dict):
                flat[k_], (flat[k_ + "_lo"], flat[k_ + "_hi"]) = v["estimate"], v["ci95"]
        rows.append(flat)
    xb, yt = gaps(D, nn_b, "b3t")
    yc = D["obs"][:, ftri] / nn_b[:, ftri] - D["b3c_frontier"] / nn_b[:, ftri]
    dc_full = calib_offsets(Z, Y0, ans, np.ones((1, I)))[:, 0]
    pf = [sig(Z[i] + dc_full[i]) for i in fi]
    two = pf[0] * pf[1] + pf[0] * pf[2] + pf[1] * pf[2] - 2 * pf[0] * pf[1] * pf[2]
    sole = (pf[0] * (1 - pf[1]) * (1 - pf[2]) + pf[1] * (1 - pf[0]) * (1 - pf[2]) + pf[2] * (1 - pf[0]) * (1 - pf[1])) * (1 - s_item[ftri])
    gc_full = full["obs"][ftri] / nn_f[ftri] - ((two + sole / 3.0) * okf[ftri]).sum() / nn_f[ftri]
    _, yt_full = gaps(full, nn_f, "b3t")
    agree = {"largest_per_resample_difference_frontier_gap_B3c_vs_B3t": float(np.abs(yc - yt[:, ftri]).max()),
             "full_data_difference_frontier_gap_B3c_vs_B3t": float(abs(gc_full - yt_full[ftri])),
             "frontier_gap_B3c_recomputed": e(gc_full, yc),
             "largest_member_accuracy_gap_after_newton_full": float(gap_full), "largest_member_accuracy_gap_after_newton_resamples": float(max_gap_boot),
             "newton_iterations_per_resample": a.newton}
    out["R4_2_b3t"] = {"results": res, "frontier_agreement": agree}
    pd.DataFrame(rows).to_csv(f"{a.out_dir}/b3t_recalibrated.csv", index=False)
    print("\nR4.2 B3t:", json.dumps(out["R4_2_b3t"], indent=1, default=float), flush=True)

    # ================================================================ R4.3 attraction from one table
    fi_ = [pidx[x] for x in F]
    fok = ans[fi_[0]] & ans[fi_[1]] & ans[fi_[2]]
    fc = [code[i] for i in fi_]
    fy = [Y0[i] for i in fi_]
    f01, f02, f12 = fc[0] == fc[1], fc[0] == fc[2], fc[1] == fc[2]
    tie3 = fok & ~(f01 | f02 | f12)
    pc = np.where(f01 | f02, fc[0], fc[1])
    pcor = np.where(f01 | f02, fy[0], fy[1])
    sc = np.full((I, 3), -1)
    sp = np.zeros((I, 3))
    nt = fok & ~tie3
    sc[nt, 0] = pc[nt]
    sp[nt, 0] = 1 - pcor[nt]
    for r in range(3):
        sc[tie3, r] = fc[r][tie3]
        sp[tie3, r] = (1 - fy[r][tie3]) / 3.0
    w = sp.sum(1) * fok
    rep = {m: (sp * (sc == code[pidx[m]][:, None])).sum(1) * ans[pidx[m]] for m in comp}
    wrong = {m: ans[pidx[m]] & (Y0[pidx[m]] == 0) & fok for m in comp}
    answered = {m: ans[pidx[m]] & fok for m in comp}
    pooled = {k: np.zeros(I) for k in ("ru", "du", "uu", "fu", "rc", "dc", "uc", "fc")}
    rows = []
    no_peer = {"conditional_pairs": 0, "conditional_w_mass": 0.0, "unconditional_pairs": 0, "unconditional_w_mass": 0.0}
    for m in comp:
        others = [x for x in comp if x != m]
        nu = np.zeros(I)
        du_ = np.zeros(I)
        ncn = np.zeros(I)
        dcn = np.zeros(I)
        for x in others:
            q = np.where(w > 0, rep[x] / np.maximum(w, 1e-12), 0.0)
            nu += np.where(answered[x], q, 0)
            du_ += answered[x]
            ncn += np.where(wrong[x], q, 0)
            dcn += wrong[x]
        fu = np.where(du_ > 0, nu / np.maximum(du_, 1), 0.0)
        fcd = np.where(dcn > 0, ncn / np.maximum(dcn, 1), 0.0)
        eu = answered[m] & (du_ > 0) & (w > 0)
        ec = wrong[m] & (dcn > 0) & (w > 0)
        lost_c = wrong[m] & (dcn == 0) & (w > 0)
        lost_u = answered[m] & (du_ == 0) & (w > 0)
        no_peer["conditional_pairs"] += int(lost_c.sum())
        no_peer["conditional_w_mass"] += float(w[lost_c].sum())
        no_peer["unconditional_pairs"] += int(lost_u.sum())
        no_peer["unconditional_w_mass"] += float(w[lost_u].sum())
        arr = {"ru": rep[m] * eu, "du": w * eu, "uu": w * eu / K, "fu": w * eu * fu,
               "rc": rep[m] * ec, "dc": w * ec, "uc": w * ec / np.maximum(K - 1, 1), "fc": w * ec * fcd}
        for k_ in pooled:
            pooled[k_] += arr[k_]
        vu, bu, nu_, du_s = ratio(arr["ru"], arr["du"])
        ru_, bru, _, _ = ratio(arr["uu"], arr["du"])
        fu_, bfu, _, _ = ratio(arr["fu"], arr["du"])
        vc, bc, nc_, dc_s = ratio(arr["rc"], arr["dc"])
        rc_, brc, _, _ = ratio(arr["uc"], arr["dc"])
        fc_, bfc, _, _ = ratio(arr["fc"], arr["dc"])
        rows.append({"model": m, "accuracy": float(Y0[pidx[m]][ans[pidx[m]]].mean()),
                     "uncond_numerator": nu_, "uncond_denominator": du_s, "uncond_rate": vu, "uncond_reference_1_over_K": ru_,
                     "uncond_minus_field": vu - fu_, "uncond_minus_field_lo": A.ci95(bu - bfu)[0], "uncond_minus_field_hi": A.ci95(bu - bfu)[1],
                     "cond_numerator": nc_, "cond_denominator": dc_s, "cond_rate": vc, "cond_reference_1_over_Km1": rc_, "cond_field": fc_,
                     "cond_minus_reference": vc - rc_, "cond_minus_field": vc - fc_,
                     "cond_minus_field_lo": A.ci95(bc - bfc)[0], "cond_minus_field_hi": A.ci95(bc - bfc)[1],
                     "conditional_pairs_without_eligible_peer": int(lost_c.sum())})
    AT = pd.DataFrame(rows).sort_values("accuracy", ascending=False)
    AT["accuracy_rank"] = np.arange(1, len(AT) + 1)
    AT.to_csv(f"{a.out_dir}/attraction_table.csv", index=False, float_format="%.10g")
    pu = ratio(pooled["ru"], pooled["du"])
    puu = ratio(pooled["uu"], pooled["du"])
    pfu = ratio(pooled["fu"], pooled["du"])
    pcn = ratio(pooled["rc"], pooled["dc"])
    pcu = ratio(pooled["uc"], pooled["dc"])
    pfc = ratio(pooled["fc"], pooled["dc"])
    out["R4_3_attraction"] = {
        "expected_panel_errors": float(w.sum()), "three_way_ties": int(tie3.sum()),
        "pooled_unconditional": {"numerator": pu[2], "denominator": pu[3], "rate": pu[0], "reference_1_over_K": puu[0],
                                 "rate_minus_reference": e(pu[0] - puu[0], pu[1] - puu[1]), "field": pfu[0], "rate_minus_field": e(pu[0] - pfu[0], pu[1] - pfu[1])},
        "pooled_conditional": {"numerator": pcn[2], "denominator": pcn[3], "rate": pcn[0], "reference_1_over_Km1": pcu[0],
                               "rate_minus_reference": e(pcn[0] - pcu[0], pcn[1] - pcu[1]), "field": pfc[0], "rate_minus_field": e(pcn[0] - pfc[0], pcn[1] - pfc[1])},
        "column_sums_check": {"cond_numerator": float(AT.cond_numerator.sum()), "cond_denominator": float(AT.cond_denominator.sum()),
                              "uncond_numerator": float(AT.uncond_numerator.sum()), "uncond_denominator": float(AT.uncond_denominator.sum())},
        "excluded_no_eligible_peer": no_peer,
        "seven_most_accurate": AT.head(7)[["model", "accuracy", "cond_minus_field", "cond_minus_field_lo", "cond_minus_field_hi"]].to_dict(orient="records")}
    print("\nR4.3 Attraction:", json.dumps(out["R4_3_attraction"], indent=1, default=float), flush=True)
    print(AT[["accuracy_rank", "model", "accuracy", "uncond_numerator", "uncond_denominator", "uncond_rate", "cond_numerator", "cond_denominator", "cond_rate",
              "cond_reference_1_over_Km1", "cond_minus_field", "cond_minus_field_lo", "cond_minus_field_hi", "conditional_pairs_without_eligible_peer"]].round(4).to_string(index=False), flush=True)

    json.dump(out, open(f"{a.out_dir}/x9n_summary.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))
    print(f"\nDone in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
