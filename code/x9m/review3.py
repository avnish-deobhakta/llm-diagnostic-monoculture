"""Review 3 analyses (version x9m; no model calls). Added 7 November 2026.
Exploratory; nothing here touches the registered analysis. Jev is excluded. Same frozen snapshot as x9l: frontier trio
from the OpenRouter rerun (g2g), its native run (q2) only for the bridge, comparison slate after the refills (g2i).

R3.1  Difficulty-conditioned benchmark.
      a  Diagnostics of the 2PL used for B3 in x9l (joint ML, 150 iterations, ridge 2.0 on log-discrimination, 1e-3 on
         ability and difficulty, discrimination clamped to [0.25, 4], difficulties centred): final penalised gradients,
         last-iteration parameter change, items at each clamp, items every answering model got right or wrong, items
         whose correctness correlates negatively with model accuracy, and observed against fitted accuracy per model;
         repeated with 2,000 iterations and with the constraints loosened, to separate non-convergence from
         misspecification. The theta score equation of a 2PL sets the discrimination-weighted residual to zero, not the
         raw residual, so the weighted residual is reported beside the raw gap.
      b  Calibrated B3 (B3c): a model-specific intercept offset added to the fitted 2PL logits so that each model's mean
         fitted probability equals its observed accuracy on all the case-steps it answered, keeping the item ordering;
         recalibrated in every case resample.
      c  Triple-calibrated B3 (B3t): the offsets solved on each triple's own common case-steps, so that the benchmark's
         member accuracies equal the observed ones on that triple's mask exactly (offsets held at full-data values
         within resamples).
      d  Stratified B3 (B3s), no item model: each member's accuracy within deciles of item difficulty, difficulty being
         the mean correctness of the other 28 models (leave-member-out); member accuracy is preserved within strata;
         recomputed in every resample.
      e  The plurality formula with pair-specific agreement: for sole-correct member i, the term is
         p_i (1 - p_j)(1 - p_k)(1 - s_jk) / 3. Under B1 and B2 both wrong members draw independently from one per-item
         distribution q (uniform over the K - 1 wrong options, or the item's distractor distribution among missers
         outside the triple), so s_jk = sum_o q_o^2 for every pair and a single s per triple-item is exact. The script
         evaluates the general pair-specific form and checks it equals the single-s form; it counts sparse pools (fewer
         than two other missers, uniform fallback).
      Gaps are regressed on mean member accuracy (all triples; no-frontier triples), and the frontier triple is
      compared with four references: the no-frontier linear line (an extrapolation: those triples reach only their
      maximum mean accuracy), a no-frontier quadratic, the linear line through all other 2,461 triples (an
      interpolation), and the mean gap of triples within 0.03 of its mean accuracy.
R3.2  One plurality policy downstream. Primary: random tie-break at expectation. Each case-step carries the panel's
      probability of error w (0 or 1 without a three-way tie; 1 minus the share of correct members with one), and each
      possible selected wrong answer its probability. Rescue, chance, complement residuals, missingness contrasts,
      attraction, top-2 rescue and the unanimous share of errors are computed with these weights; the expected error
      denominator is reported. The retrospective policy (ties to the most accurate member, 643 errors) is repeated,
      labelled, for continuity. The 406 case-steps all three frontier models missed are policy-free.
R3.3  Attraction with explicit conditioning and counts. Unconditional: P(model's answer = the panel's selected wrong
      answer | panel wrong), reference 1/K. Conditional on the model also being wrong: reference 1/(K - 1). The field
      is the other comparison models on the same case-steps (the evaluated model excluded) with the same conditioning,
      averaged over those models per case-step and weighted as the model's own rate. Pooled rates are given with their
      weights; the pooled field differs from the pooled repeat rate under missing data.
R3.4  Integer rank counts on misses under the scoring tie rule (ties go to the earlier option, as in top-1 scoring), with
      the random-tie expected shares used in draft 5 for reconciliation; the equal-weight probability mixture of the
      three frontier models against the randomized plurality with a paired interval.
R3.5  Bootstrap: in every one of B case resamples the script recomputes member accuracies on each applicable mask, mean
      and best member accuracy, B1 and B2, the B3c and B3s probabilities, observed rates, all slopes, the frontier
      residuals against each reference line, and the complement regression. Item-level distractor distributions, the
      2PL item parameters, the B3t offsets and set memberships are held at full-data values.

  python review3.py --cases CASES --native Q2_MAIN --openrouter G2G_MAIN --gen G2I_MAIN --slate slate.json
                    --x9l-dir X9L_OUT --out-dir OUT [--B 2000]

Outputs: twopl_diagnostics.csv, triples_b3.csv, benchmark_summary.csv, downstream_models.csv, downstream_pooled.csv,
attraction_counts.csv, rank_counts.csv, x9m_summary.json, fig1_gradient.png, fig_b3.png.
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
for _p in (_h, os.path.join(_h, "..", "x9b"), os.path.join(_h, "..", "x9f"), os.path.join(_h, "..", "x9"), os.path.join(_h, "..", "x7")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import analyze2 as A  # noqa: E402
import generations as G  # noqa: E402
import generations2 as G2  # noqa: E402
import revision as RV  # noqa: E402

TRIO = list(G.FRONTIER)
KMAX = 12


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -35, 35)))


def twopl_diag(Y, mask, iters=150, ridge_la=2.0, ridge=1e-3, lr=0.5, amin=0.25, amax=4.0):
    """The x9b 2PL fit (identical updates), with convergence diagnostics."""
    M, I = Y.shape
    theta, b, la = np.zeros(M), np.zeros(I), np.zeros(I)
    last = None
    for it in range(iters):
        prev = (theta.copy(), b.copy(), la.copy())
        a = np.exp(la)
        z = a[None, :] * (theta[:, None] - b[None, :])
        p = sig(z) * mask
        w = p * (1 - p)
        g_t = ((Y - p) * a[None, :] * mask).sum(1) - ridge * theta
        h_t = (w * a[None, :] ** 2).sum(1) + ridge
        theta += g_t / h_t
        z = a[None, :] * (theta[:, None] - b[None, :])
        p = sig(z) * mask
        w = p * (1 - p)
        r = (Y - p) * mask
        g_b = -(r * a[None, :]).sum(0) - ridge * b
        h_b = (w * a[None, :] ** 2).sum(0) + ridge
        b += lr * g_b / h_b
        g_la = (r * z).sum(0) - ridge_la * la
        h_la = (w * z ** 2).sum(0) + ridge_la
        la += lr * g_la / h_la
        la = np.clip(la, np.log(amin), np.log(amax))
        b -= b.mean()
        last = max(np.abs(theta - prev[0]).max(), np.abs(b - prev[1]).max(), np.abs(la - prev[2]).max())
    a = np.exp(la)
    z = a[None, :] * (theta[:, None] - b[None, :])
    p = sig(z)
    pm = p * mask
    r = (Y - pm) * mask
    grad = {"theta": float(np.abs((r * a[None, :]).sum(1) - ridge * theta).max()),
            "b": float(np.abs(-(r * a[None, :]).sum(0) - ridge * b).max()),
            "log_a_free": float(np.abs(((r * z).sum(0) - ridge_la * la)[(la > np.log(amin) + 1e-9) & (la < np.log(amax) - 1e-9)]).max(initial=0.0))}
    return {"theta": theta, "b": b, "a": a, "z": z, "p": p, "last_change": float(last), "grad": grad, "iters": iters,
            "at_lower_clamp": int((a <= amin * (1 + 1e-9)).sum()), "at_upper_clamp": int((a >= amax * (1 - 1e-9)).sum())}


def calib_offsets(Z, Y, ans, Wit, iters=60):
    """Per-model intercept offsets (rows of Z) so that the weighted mean fitted probability over the model's answered
    items equals its weighted observed accuracy; one column per weight vector (rows of Wit)."""
    M = Z.shape[0]
    Bw = Wit.shape[0]
    out = np.zeros((M, Bw))
    for m in range(M):
        ix = np.where(ans[m])[0]
        z, y, w = Z[m, ix], Y[m, ix], Wit[:, ix]
        d = np.zeros(Bw)
        for _ in range(iters):
            p = sig(z[None, :] + d[:, None])
            g = (w * (p - y[None, :])).sum(1)
            h = (w * p * (1 - p)).sum(1) + 1e-12
            step = np.clip(g / h, -5, 5)
            d -= step
            if np.abs(step).max() < 1e-10:
                break
        out[m] = d
    return out


def load_q(path, cases, keep, items, tag=""):
    ok, _ = A.latest_ok(path)
    ix = {t: i for i, t in enumerate(items)}
    Q = {}
    for (m, cid, st), r in ok.items():
        if m in keep and st != "0" and cid in cases and r.get("probs") and (cid, st) in ix:
            q = A.score(r["probs"], cases[cid])["q"]
            Q.setdefault(m + tag, np.full((len(items), KMAX), np.nan))[ix[(cid, st)], :len(q)] = q
    return Q


def main():
    ap = argparse.ArgumentParser()
    for k in ("cases", "native", "openrouter", "gen", "slate", "x9l-dir", "out-dir"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--min-coverage", type=float, default=0.8)
    ap.add_argument("--local-window", type=float, default=0.03)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    t0 = time.time()
    cases, order = A.load_cases(a.cases)
    n = len(order)
    meta = dict(G.FRONTIER)
    for e_ in json.load(open(a.slate)):
        meta[e_["label"]] = {"era": str(e_["era"]), "lineage": e_["lineage"], "base": e_.get("base"), "label": e_["label"]}
    comp_all = [m for m in meta if m not in G.FRONTIER]
    items = [(c, s) for c in order for s in cases[c]["steps"] if s != "0"]
    I = len(items)
    item_ci = np.array([order.index(c) for c, _ in items])
    stage = np.array([RV.STAGE[s] for _, s in items])
    K = np.array([len(cases[c]["options"]) for c, _ in items])
    keys = [list(cases[c]["options"]) for c, _ in items]
    ci_opt = np.array([keys[t].index(cases[items[t][0]]["correct"]) for t in range(I)])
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
    meta_of = lambda x: meta[x.split("@")[0]]  # noqa: E731
    lin = lambda x: meta_of(x)["lineage"]  # noqa: E731

    def e(v, bt):
        lo, hi = A.ci95(np.asarray(bt, float))
        return {"estimate": float(v), "ci95": [lo, hi]}

    def csum(mask, vals):
        return np.bincount(item_ci[mask], weights=vals[mask], minlength=n)

    def ratio(num, den):
        """Estimate and bootstrap draws of sum(num) / sum(den), both per-item arrays."""
        sn, sd = np.bincount(item_ci, weights=num, minlength=n), np.bincount(item_ci, weights=den, minlength=n)
        return float(sn.sum() / max(sd.sum(), 1e-12)), (W @ sn) / np.maximum(W @ sd, 1e-12), float(sn.sum()), float(sd.sum())

    Y = np.stack([AG.cor[m] for m in PANEL])
    ans = ~np.isnan(Y)
    Y0 = np.nan_to_num(Y)
    code = np.full((M, I), -1, dtype=np.int64)
    for i, m in enumerate(PANEL):
        for t in np.where(ans[i])[0]:
            code[i, t] = keys[t].index(AG.top[m][t])

    # ================================================================ R3.1a 2PL diagnostics
    fits = {"x9l_150_iterations": twopl_diag(Y0, ans.astype(float), 150),
            "2000_iterations": twopl_diag(Y0, ans.astype(float), 2000),
            "2000_iterations_loose": twopl_diag(Y0, ans.astype(float), 2000, ridge_la=1e-3, amin=0.05, amax=20.0)}
    _, _, _, P2_ref = G2.twopl(Y0, ans.astype(float))
    reproduces = bool(np.allclose(P2_ref, fits["x9l_150_iterations"]["p"], atol=1e-10))
    acc_obs = np.array([Y0[i][ans[i]].mean() for i in range(M)])
    nans = ans.sum(0)
    nright = (Y0 * ans).sum(0)
    neg_items = 0
    for t in range(I):
        sel = ans[:, t]
        y = Y0[sel, t]
        if y.std() > 0:
            if np.corrcoef(y, acc_obs[sel])[0, 1] < 0:
                neg_items += 1
    drows = []
    for i, m in enumerate(PANEL):
        r = {"model": m, "observed": acc_obs[i], "n_answered": int(ans[i].sum())}
        for name, f in fits.items():
            p = f["p"][i][ans[i]]
            y = Y0[i][ans[i]]
            aa = f["a"][ans[i]]
            r[f"fitted_{name}"] = float(p.mean())
            r[f"gap_{name}"] = float(acc_obs[i] - p.mean())
            r[f"a_weighted_residual_{name}"] = float(((y - p) * aa).sum() / aa.sum())
        aa = fits["x9l_150_iterations"]["a"][ans[i]]
        y = Y0[i][ans[i]]
        r["mean_discrimination_on_errors"] = float(aa[y == 0].mean()) if (y == 0).any() else np.nan
        r["mean_discrimination_on_correct"] = float(aa[y == 1].mean()) if (y == 1).any() else np.nan
        drows.append(r)
    DG = pd.DataFrame(drows)
    DG.to_csv(f"{a.out_dir}/twopl_diagnostics.csv", index=False)
    diag = {"reproduces_x9l_fit": reproduces,
            "items": I, "models": M,
            "items_all_answering_models_right": int(((nright == nans) & (nans > 0)).sum()),
            "items_all_answering_models_wrong": int(((nright == 0) & (nans > 0)).sum()),
            "items_correctness_negatively_correlated_with_model_accuracy": int(neg_items),
            "fits": {name: {"iterations": f["iters"], "last_iteration_max_parameter_change": f["last_change"], "final_max_abs_penalised_gradient": f["grad"],
                            "items_at_lower_discrimination_clamp": f["at_lower_clamp"], "items_at_upper_discrimination_clamp": f["at_upper_clamp"],
                            "max_abs_accuracy_gap": float(DG[f"gap_{name}"].abs().max()),
                            "max_abs_a_weighted_residual": float(DG[f"a_weighted_residual_{name}"].abs().max()),
                            "correlation_gap_with_accuracy": float(np.corrcoef(DG.observed, DG[f"gap_{name}"])[0, 1])} for name, f in fits.items()}}
    out["R3_1a_2pl_diagnostics"] = diag
    print("\nR3.1a 2PL diagnostics:", json.dumps(diag, indent=1, default=float), flush=True)
    print(DG.round(4).to_string(index=False), flush=True)

    Z = fits["x9l_150_iterations"]["z"]
    P_x9l = fits["x9l_150_iterations"]["p"]
    one = np.ones((1, I))
    d_full = calib_offsets(Z, Y0, ans, one)[:, 0]
    P_c = sig(Z + d_full[:, None])
    print(f"   calibration offsets (logit): min {d_full.min():+.3f}, max {d_full.max():+.3f}; max calibrated gap "
          f"{max(abs(P_c[i][ans[i]].mean() - acc_obs[i]) for i in range(M)):.2e}", flush=True)
    d_boot = calib_offsets(Z, Y0, ans, Wit)  # M x B
    print(f"   bootstrap offsets solved ({time.time() - t0:.0f}s)", flush=True)

    # stratified probabilities: member accuracy within deciles of leave-member-out difficulty
    NS = 10
    strata = np.zeros((M, I), dtype=np.int64)
    for i in range(M):
        others = np.delete(np.arange(M), i)
        num = (Y0[others] * ans[others]).sum(0)
        den = ans[others].sum(0)
        d = np.where(den > 0, num / np.maximum(den, 1), 0.5)
        strata[i] = G2.strata_of(-d, NS)  # stratum 0 = easiest

    def strat_P(wvec_rows):
        """Rows of item weights -> array (rows, M, I) of stratified member probabilities."""
        R = wvec_rows.shape[0]
        P = np.zeros((R, M, I))
        for i in range(M):
            oh = np.zeros((I, NS))
            oh[np.arange(I), strata[i]] = 1.0
            yw = oh * (Y0[i] * ans[i])[:, None]
            aw = oh * ans[i][:, None]
            num = wvec_rows @ yw
            den = wvec_rows @ aw
            overall = (wvec_rows @ (Y0[i] * ans[i])) / np.maximum(wvec_rows @ ans[i].astype(float), 1e-12)
            acc_k = np.where(den > 0, num / np.maximum(den, 1e-12), overall[:, None])
            P[:, i, :] = acc_k[:, strata[i]]
        return P

    P_s = strat_P(one)[0]

    # ================================================================ triples
    trip = [t for t in itertools.combinations(PANEL, 3) if len({lin(x) for x in t}) == 3]
    T = len(trip)
    idx = np.array([[pidx[x] for x in t] for t in trip])
    nfront = np.array([sum(x in F for x in t) for t in trip])
    ftri = np.where(nfront == 3)[0][0]
    okT = ans[idx[:, 0]] & ans[idx[:, 1]] & ans[idx[:, 2]]
    okf = okT.astype(np.float64)
    cr = [Y0[idx[:, r]] for r in range(3)]
    cd = [code[idx[:, r]] for r in range(3)]
    wr = [okT & (cr[r] == 0) for r in range(3)]
    # distractor counts over the whole panel
    cc = np.zeros((I, KMAX))
    for i in range(M):
        wi = ans[i] & (Y0[i] == 0)
        np.add.at(cc, (np.where(wi)[0], code[i, wi]), 1.0)
    S2t, Nt = (cc ** 2).sum(1), cc.sum(1)
    cm = np.where(ans & (Y0 == 0), cc[np.arange(I)[None, :], np.clip(code, 0, None)], 0.0)
    cmr = [cm[idx[:, r]] for r in range(3)]
    same = {(0, 1): wr[0] & wr[1] & (cd[0] == cd[1]), (0, 2): wr[0] & wr[2] & (cd[0] == cd[2]), (1, 2): wr[1] & wr[2] & (cd[1] == cd[2])}
    nW = wr[0].astype(float) + wr[1] + wr[2]
    sum_dc = wr[0] * cmr[0] + wr[1] * cmr[1] + wr[2] * cmr[2]
    sum_d2 = nW + 2 * (same[(0, 1)].astype(float) + same[(0, 2)] + same[(1, 2)])
    Np = Nt[None, :] - nW
    S2p = S2t[None, :] - 2 * sum_dc + sum_d2
    s_unif = np.broadcast_to(1.0 / (K - 1), (T, I))
    s_item = np.where(Np >= 2, S2p / np.maximum(Np, 1) ** 2, s_unif)
    sparse = int(((Np < 2) & okT).sum())
    a01, a02, a12 = (cd[0] == cd[1]) & okT, (cd[0] == cd[2]) & okT, (cd[1] == cd[2]) & okT
    obs = np.where(a01 | a02, cr[0], np.where(a12, cr[1], (cr[0] + cr[1] + cr[2]) / 3.0)) * okf
    maj = ((cr[0] + cr[1] + cr[2]) >= 2).astype(float) * okf
    print(f"   {T} triples prepared; sparse distractor pools {sparse} of {int(okT.sum())} triple-case-steps ({time.time() - t0:.0f}s)", flush=True)

    def plur_terms(p0, p1, p2, s):
        """General pair-specific form: P(>=2 correct) + sum_i p_i (1-p_j)(1-p_k)(1-s_jk)/3, with s_jk = s for all pairs."""
        two = p0 * p1 + p0 * p2 + p1 * p2 - 2 * p0 * p1 * p2
        sole = p0 * (1 - p1) * (1 - p2) * (1 - s) + p1 * (1 - p0) * (1 - p2) * (1 - s) + p2 * (1 - p0) * (1 - p1) * (1 - s)
        return two + sole / 3.0

    def b3_items(P):
        return plur_terms(P[idx[:, 0]], P[idx[:, 1]], P[idx[:, 2]], s_item) * okf

    # check: general form equals the single-s form used in x9l
    pt = [P_x9l[idx[:, r]] for r in range(3)]
    p1x = pt[0] * (1 - pt[1]) * (1 - pt[2]) + pt[1] * (1 - pt[0]) * (1 - pt[2]) + pt[2] * (1 - pt[0]) * (1 - pt[1])
    single = (pt[0] * pt[1] + pt[0] * pt[2] + pt[1] * pt[2] - 2 * pt[0] * pt[1] * pt[2] + p1x * (1 - s_item) / 3.0) * okf
    general_equals_single = bool(np.allclose(single, b3_items(P_x9l)))

    # triple-mask calibration (B3t): offsets per triple member on the triple's common items
    P_t = []
    for r in range(3):
        Zr, yr = Z[idx[:, r]], cr[r]
        d = np.zeros(T)
        for _ in range(60):
            p = sig(Zr + d[:, None])
            g = ((p - yr) * okf).sum(1)
            h = (p * (1 - p) * okf).sum(1) + 1e-12
            st = np.clip(g / h, -5, 5)
            d -= st
            if np.abs(st).max() < 1e-10:
                break
        P_t.append(sig(Zr + d[:, None]))
    b3t_items = plur_terms(P_t[0], P_t[1], P_t[2], s_item) * okf

    def casesum(V):
        return V @ Cmat  # T x n

    S = {"n": casesum(okf), "c0": casesum(cr[0] * okf), "c1": casesum(cr[1] * okf), "c2": casesum(cr[2] * okf), "obs": casesum(obs), "maj": casesum(maj),
         "s_unif": casesum(s_unif * okf), "s_item": casesum(s_item * okf), "b3_x9l": casesum(b3_items(P_x9l)), "b3t": casesum(b3t_items)}
    full = {k: v.sum(1) for k, v in S.items()}
    D = {k: W @ v.T for k, v in S.items()}  # B x T
    ncnt = full["n"]
    # full-data B3c and B3s
    full["b3c"] = b3_items(P_c).sum(1)
    full["b3s"] = b3_items(P_s).sum(1)
    # bootstrap B3c and B3s: recompute probabilities in every resample
    D["b3c"] = np.zeros((a.B, T))
    D["b3s"] = np.zeros((a.B, T))
    chunk = 50
    for b0 in range(0, a.B, chunk):
        Ps = strat_P(Wit[b0:b0 + chunk])
        for k_ in range(Ps.shape[0]):
            bb = b0 + k_
            wv = Wit[bb]
            D["b3c"][bb] = b3_items(sig(Z + d_boot[:, bb][:, None])) @ wv
            D["b3s"][bb] = b3_items(Ps[k_]) @ wv
        if b0 % 500 == 0:
            print(f"   B3 bootstrap {b0 + chunk}/{a.B} ({time.time() - t0:.0f}s)", flush=True)

    def marg(Dd, nn):
        c = [Dd[f"c{i}"] / nn for i in range(3)]
        two = c[0] * c[1] + c[0] * c[2] + c[1] * c[2] - 2 * c[0] * c[1] * c[2]
        sole = c[0] * (1 - c[1]) * (1 - c[2]) + c[1] * (1 - c[0]) * (1 - c[2]) + c[2] * (1 - c[0]) * (1 - c[1])
        mean = (c[0] + c[1] + c[2]) / 3
        best = np.maximum(np.maximum(c[0], c[1]), c[2])
        obs_ = Dd["obs"] / nn
        return {"mean": mean, "best": best,
                "gain_vs_mean": obs_ - mean, "gain_vs_best": obs_ - best,
                "obs_minus_B1": obs_ - (two + sole * (1 - Dd["s_unif"] / nn) / 3),
                "obs_minus_B2": obs_ - (two + sole * (1 - Dd["s_item"] / nn) / 3),
                "obs_minus_B3_x9l": obs_ - Dd["b3_x9l"] / nn,
                "obs_minus_B3c": obs_ - Dd["b3c"] / nn,
                "obs_minus_B3t": obs_ - Dd["b3t"] / nn,
                "obs_minus_B3s": obs_ - Dd["b3s"] / nn,
                "majority_minus_B0": Dd["maj"] / nn - two}

    fv = marg(full, np.maximum(ncnt, 1e-12))
    bv = marg(D, np.maximum(D["n"], 1e-12))
    GAPS = [k for k in fv if k not in ("mean", "best")]
    x_full, x_b = fv["mean"], bv["mean"]
    nof = np.where(nfront == 0)[0]
    oth = np.where(np.arange(T) != ftri)[0]
    win = np.where((np.abs(x_full - x_full[ftri]) <= a.local_window) & (np.arange(T) != ftri))[0]

    # integrity check against x9l
    chk = {}
    try:
        L = pd.read_csv(f"{a.x9l_dir}/triples_benchmarks.csv")
        L["key"] = L.triple.map(lambda s: frozenset(s.split("|")))
        mine = pd.DataFrame({"key": [frozenset(t) for t in trip], "obs": full["obs"] / ncnt, "B3_x9l": full["b3_x9l"] / ncnt, "mean": x_full,
                             "B2": fv["obs_minus_B2"]})
        jj = mine.merge(L, on="key")
        chk = {"matched_triples": int(len(jj)), "max_abs_diff_observed": float((jj.obs - jj.obs_plurality_random_tie).abs().max()),
               "max_abs_diff_B3": float((jj.B3_x9l - jj.B3_plurality_difficulty_conditioned).abs().max()),
               "max_abs_diff_mean_acc": float((jj["mean"] - jj.mean_acc).abs().max()),
               "max_abs_diff_obs_minus_B2": float((jj.B2 - jj.obs_minus_B2).abs().max())}
    except Exception as ex:  # noqa: BLE001
        chk = {"error": str(ex)}
    out["R3_1_reproduces_x9l"] = chk
    print("\n   reproduction of x9l triple values:", json.dumps(chk), flush=True)

    # member-accuracy preservation of each B3 on the triple masks
    pres = {}
    for name, P in (("B3_x9l", P_x9l), ("B3c", P_c), ("B3s", P_s)):
        g_ = []
        for r in range(3):
            fitm = (P[idx[:, r]] * okf).sum(1) / ncnt
            obsm = (cr[r] * okf).sum(1) / ncnt
            g_.append(fitm - obsm)
        g_ = np.stack(g_)
        pres[name] = {"max_abs_member_gap_on_triple_masks": float(np.abs(g_).max()), "mean_abs_member_gap": float(np.abs(g_).mean())}
    pres["B3t"] = {"max_abs_member_gap_on_triple_masks": float(max(np.abs(((P_t[r] * okf).sum(1) - (cr[r] * okf).sum(1)) / ncnt).max() for r in range(3))),
                   "mean_abs_member_gap": 0.0}
    out["R3_1_member_accuracy_preservation"] = pres
    out["R3_1e_formula"] = {"general_pair_specific_form_equals_single_s_form": general_equals_single, "sparse_pools_uniform_fallback": sparse,
                            "triple_case_steps": int(okT.sum())}

    def slope_b(x, y):
        xm, ym = x - x.mean(1, keepdims=True), y - y.mean(1, keepdims=True)
        return (xm * ym).sum(1) / (xm * xm).sum(1)

    def line_resid(xf, yf, xb, yb, sel, deg=1):
        cf = np.polyfit(xf[sel], yf[sel], deg)
        est = yf[ftri] - np.polyval(cf, xf[ftri])
        bt = np.empty(xb.shape[0])
        for bb in range(xb.shape[0]):
            c_ = np.polyfit(xb[bb, sel], yb[bb, sel], deg)
            bt[bb] = yb[bb, ftri] - np.polyval(c_, xb[bb, ftri])
        return e(est, bt)

    brows, bres = [], {}
    for g in GAPS:
        r = {"quantity": g}
        for lab, sel in (("all", np.arange(T)), ("no_frontier", nof)):
            r[f"slope_{lab}"] = e(np.polyfit(x_full[sel], fv[g][sel], 1)[0], slope_b(x_b[:, sel], bv[g][:, sel]))
        r["frontier_value"] = e(fv[g][ftri], bv[g][:, ftri])
        r["resid_no_frontier_linear_extrapolated"] = line_resid(x_full, fv[g], x_b, bv[g], nof, 1)
        r["resid_no_frontier_quadratic_extrapolated"] = line_resid(x_full, fv[g], x_b, bv[g], nof, 2)
        r["resid_all_other_triples_linear_interpolated"] = line_resid(x_full, fv[g], x_b, bv[g], oth, 1)
        r["frontier_minus_local_window_mean"] = e(fv[g][ftri] - fv[g][win].mean(), bv[g][:, ftri] - bv[g][:, win].mean(1))
        bres[g] = r
        flat = {"quantity": g}
        for k_, v in r.items():
            if isinstance(v, dict):
                flat[k_] = v["estimate"]
                flat[k_ + "_lo"], flat[k_ + "_hi"] = v["ci95"]
        brows.append(flat)
    for g in ("obs_minus_B3c", "obs_minus_B3t", "obs_minus_B3s"):
        d_sl = slope_b(x_b, bv[g]) - slope_b(x_b, bv["obs_minus_B3_x9l"])
        bres[g]["change_in_slope_from_x9l_B3"] = e(np.polyfit(x_full, fv[g], 1)[0] - np.polyfit(x_full, fv["obs_minus_B3_x9l"], 1)[0], d_sl)
        bres[g]["change_in_frontier_gap_from_x9l_B3"] = e(fv[g][ftri] - fv["obs_minus_B3_x9l"][ftri], bv[g][:, ftri] - bv["obs_minus_B3_x9l"][:, ftri])
    out["R3_1_benchmarks"] = {"n_triples": T, "no_frontier_max_mean_acc": float(x_full[nof].max()), "frontier_mean_acc": float(x_full[ftri]),
                              "local_window": a.local_window, "local_window_n_triples": int(len(win)), "results": bres,
                              "note_B3t": "offsets solved on each triple's mask and held fixed within resamples"}
    BS = pd.DataFrame(brows)
    BS.to_csv(f"{a.out_dir}/benchmark_summary.csv", index=False)
    TB = pd.DataFrame({"triple": ["|".join(t) for t in trip], "n_frontier_members": nfront, "n_items": ncnt.astype(int), "mean_acc": x_full,
                       **{g: fv[g] for g in GAPS}})
    TB.to_csv(f"{a.out_dir}/triples_b3.csv", index=False)
    print(f"\nR3.1 benchmarks (no-frontier triples reach mean accuracy {x_full[nof].max():.3f}; frontier triple {x_full[ftri]:.3f}; "
          f"{len(win)} triples within {a.local_window}):", flush=True)
    show = ["quantity", "slope_all", "slope_all_lo", "slope_all_hi", "slope_no_frontier", "frontier_value", "resid_no_frontier_linear_extrapolated",
            "resid_no_frontier_linear_extrapolated_lo", "resid_no_frontier_linear_extrapolated_hi", "resid_no_frontier_quadratic_extrapolated",
            "resid_all_other_triples_linear_interpolated", "resid_all_other_triples_linear_interpolated_lo", "resid_all_other_triples_linear_interpolated_hi",
            "frontier_minus_local_window_mean"]
    print(BS[show].round(3).to_string(index=False), flush=True)
    for g in ("obs_minus_B3c", "obs_minus_B3t", "obs_minus_B3s"):
        print(f"   {g}: change in slope from x9l B3 {json.dumps(bres[g]['change_in_slope_from_x9l_B3'], default=float)}; "
              f"change in frontier gap {json.dumps(bres[g]['change_in_frontier_gap_from_x9l_B3'], default=float)}", flush=True)

    # ================================================================ R3.2 and R3.3 plurality policy downstream
    fi = [pidx[x] for x in F]
    fok = ans[fi[0]] & ans[fi[1]] & ans[fi[2]]
    fc = [code[i] for i in fi]
    fy = [Y0[i] for i in fi]
    f01, f02, f12 = fc[0] == fc[1], fc[0] == fc[2], fc[1] == fc[2]
    tie3 = fok & ~(f01 | f02 | f12)
    pc = np.where(f01 | f02, fc[0], fc[1])
    pcor = np.where(f01 | f02, fy[0], fy[1])
    accF = {x: float(Y0[pidx[x]][ans[pidx[x]]].mean()) for x in F}
    best = F.index(max(accF, key=accF.get))
    unanim_wrong = fok & f01 & f02 & (fy[0] == 0)
    all3 = fok & (fy[0] == 0) & (fy[1] == 0) & (fy[2] == 0)

    def policy(kind):
        """Selected-wrong-answer codes (I x 3) and probabilities (I x 3)."""
        sc = np.full((I, 3), -1)
        sp = np.zeros((I, 3))
        nt = fok & ~tie3
        sc[nt, 0] = pc[nt]
        sp[nt, 0] = 1 - pcor[nt]
        if kind == "random":
            for r in range(3):
                sc[tie3, r] = fc[r][tie3]
                sp[tie3, r] = (1 - fy[r][tie3]) / 3.0
        else:
            sc[tie3, 0] = fc[best][tie3]
            sp[tie3, 0] = 1 - fy[best][tie3]
        return sc, sp

    qcomp = load_q(a.gen, cases, set(comp), items)
    qF = load_q(a.openrouter, cases, set(TRIO), items, "@or")
    Q = {**qcomp, **qF}

    def masked(q):
        x = q.copy()
        x[np.arange(KMAX)[None, :] >= K[:, None]] = -np.inf
        return x

    def rank_opt(q):
        """Rank of the correct option under the scoring tie rule (equal probabilities ordered by option position)."""
        x = masked(q)
        qc = x[np.arange(I), ci_opt]
        above = (x > qc[:, None]).sum(1)
        before = ((x == qc[:, None]) & (np.arange(KMAX)[None, :] < ci_opt[:, None])).sum(1)
        return 1 + above + before

    def has_q(m):
        return ~np.isnan(Q[m][:, 0]) if m in Q else np.zeros(I, bool)

    pol_out = {}
    model_rows, count_rows = [], []
    for kind in ("random", "retrospective"):
        sc, sp = policy(kind)
        w = sp.sum(1) * fok
        Eerr = float(w.sum())
        rep = {}
        for m in comp:
            i = pidx[m]
            rep[m] = (sp * (sc == code[i][:, None])).sum(1) * ans[i]
        wrong = {m: ans[pidx[m]] & (Y0[pidx[m]] == 0) for m in comp}
        pooled = {k_: np.zeros(I) for k_ in ("w", "cor", "u", "ox", "rep", "wc", "uc", "fld", "fldc", "t2", "t2c", "wq")}
        resc_draws, acc_draws, mrows = [], [], []
        for m in comp:
            i = pidx[m]
            h_ = ans[i] & fok
            wm = w * h_
            others = [x for x in comp if x != m]
            num_f = np.zeros(I)
            den_f = np.zeros(I)
            num_fc = np.zeros(I)
            den_fc = np.zeros(I)
            for x in others:
                hx = ans[pidx[x]] & fok
                num_f += np.where(hx & (w > 0), rep[x] / np.maximum(w, 1e-12), 0)
                den_f += hx
                num_fc += np.where(wrong[x] & fok & (w > 0), rep[x] / np.maximum(w, 1e-12), 0)
                den_fc += wrong[x] & fok
            fld = np.where(den_f > 0, num_f / np.maximum(den_f, 1), np.nan)
            fldc = np.where(den_fc > 0, num_fc / np.maximum(den_fc, 1), np.nan)
            el = h_ & ~np.isnan(fld)
            elc = h_ & wrong[m] & ~np.isnan(fldc)
            res_, res_b, res_n, res_d = ratio(wm * Y0[i], wm)
            ch_, ch_b, _, _ = ratio(wm / K, wm)
            ox_, ox_b, _, _ = ratio(wm / np.maximum(K - 1, 1), wm)
            acc_, acc_b, _, _ = ratio(Y0[i] * ans[i], ans[i].astype(float))
            ru, ru_b, ru_n, ru_d = ratio(rep[m] * el, w * el)
            uu, uu_b, _, _ = ratio(w * el / K, w * el)
            ff, ff_b, _, _ = ratio(np.nan_to_num(w * fld) * el, w * el)
            rc, rc_b, rc_n, rc_d = ratio(rep[m] * elc, w * elc)
            ucr, ucr_b, _, _ = ratio(w * elc / np.maximum(K - 1, 1), w * elc)
            fc_, fc_b, _, _ = ratio(np.nan_to_num(w * fldc) * elc, w * elc)
            hq = h_ & has_q(m)
            if hq.any():
                t2 = (rank_opt(np.nan_to_num(Q[m], nan=0.0)) <= 2).astype(float)
                t2v, t2b, _, _ = ratio(w * hq * t2, w * hq)
                t2c, t2cb, _, _ = ratio(w * hq * np.minimum(2.0 / K, 1.0), w * hq)
            else:
                t2v = t2c = np.nan
                t2b = t2cb = np.full(a.B, np.nan)
            a3, a3b, _, _ = ratio((all3 & ans[i]) * Y0[i], (all3 & ans[i]).astype(float))
            a3u, a3ub, _, _ = ratio((all3 & ans[i]) / K, (all3 & ans[i]).astype(float))
            row = {"policy": kind, "model": m, "acc": acc_, "expected_panel_errors_answered": res_d, "expected_rescues": res_n,
                   "rescue": res_, "uniform_chance": ch_, "rescue_minus_uniform": res_ - ch_, "rescue_minus_uniform_ci": A.ci95(res_b - ch_b),
                   "oracle_informed_exclusion_comparator": ox_, "rescue_minus_exclusion_comparator": res_ - ox_,
                   "rescue_all3": a3, "rescue_all3_minus_uniform": a3 - a3u, "rescue_all3_minus_uniform_ci": A.ci95(a3b - a3ub),
                   "attraction_uncond_numerator": ru_n, "attraction_uncond_denominator": ru_d, "attraction_uncond": ru, "attraction_uncond_reference_1_over_K": uu,
                   "attraction_uncond_minus_reference_ci": A.ci95(ru_b - uu_b), "attraction_uncond_field": ff, "attraction_uncond_minus_field": ru - ff,
                   "attraction_uncond_minus_field_ci": A.ci95(ru_b - ff_b),
                   "attraction_cond_numerator": rc_n, "attraction_cond_denominator": rc_d, "attraction_cond": rc,
                   "attraction_cond_reference_1_over_Km1": ucr, "attraction_cond_minus_reference_ci": A.ci95(rc_b - ucr_b),
                   "attraction_cond_field": fc_, "attraction_cond_minus_field": rc - fc_, "attraction_cond_minus_field_ci": A.ci95(rc_b - fc_b),
                   "top2_rescue": t2v, "top2_chance": t2c, "top2_minus_chance_ci": A.ci95(t2b - t2cb) if hq.any() else [np.nan, np.nan]}
            # missingness and non-answers as wrong
            miss = fok & ~ans[i]
            if miss.any():
                mw, mwb, _, _ = ratio(w * miss, miss.astype(float))
                pw_, pwb, _, _ = ratio(w * h_, h_.astype(float))
                nw, nwb, _, _ = ratio(w * fok * np.nan_to_num(Y[i]), w * fok)
                ncu, ncub, _, _ = ratio(w * fok / K, w * fok)
                row.update({"missing_case_steps": int(miss.sum()), "panel_error_share_missing": mw, "panel_error_share_answered": pw_,
                            "missing_minus_answered_ci": A.ci95(mwb - pwb), "rescue_nonanswers_wrong": nw,
                            "rescue_nonanswers_wrong_minus_uniform": nw - ncu, "rescue_nonanswers_wrong_minus_uniform_ci": A.ci95(nwb - ncub)})
            mrows.append(row)
            resc_draws.append(res_b)
            acc_draws.append(acc_b)
            for k_, v in (("w", wm), ("cor", wm * Y0[i]), ("u", wm / K), ("ox", wm / np.maximum(K - 1, 1)), ("rep", rep[m] * el), ("wc", w * el),
                          ("uc", w * el / K), ("fld", np.nan_to_num(w * fld) * el), ("fldc", np.nan_to_num(w * fldc) * elc)):
                pooled[k_] += v
            pooled["t2"] += np.where(hq, w * (rank_opt(np.nan_to_num(Q[m], nan=0.0)) <= 2), 0) if m in Q else 0
            pooled["t2c"] += np.where(hq, w * np.minimum(2.0 / K, 1.0), 0)
            pooled["wq"] += w * hq
            count_rows.append({"policy": kind, "model": m, "attraction_uncond_numerator": ru_n, "attraction_uncond_denominator": ru_d,
                               "attraction_cond_numerator": rc_n, "attraction_cond_denominator": rc_d})
        Mdf = pd.DataFrame(mrows)
        xa, ya = np.stack(acc_draws, 1), np.stack(resc_draws, 1)
        b1, b0_ = np.polyfit(Mdf.acc, Mdf.rescue, 1)
        sb = slope_b(xa, ya)
        ib = ya.mean(1) - sb * xa.mean(1)
        rb = ya - (sb[:, None] * xa + ib[:, None])
        Mdf["complement_residual"] = Mdf.rescue - (b1 * Mdf.acc + b0_)
        Mdf["complement_residual_ci"] = [A.ci95(rb[:, k]) for k in range(len(Mdf))]
        model_rows.append(Mdf)
        P_ = pooled
        po = {"expected_panel_errors": Eerr, "panel_accuracy": 1 - Eerr / fok.sum(), "three_way_ties": int(tie3.sum()),
              "unanimous_wrong_case_steps": int(unanim_wrong.sum()), "unanimous_share_of_panel_errors": float(unanim_wrong.sum() / Eerr),
              "rescue_slope_on_accuracy": e(b1, sb)}
        r_, rb_, _, _ = ratio(P_["cor"], P_["w"])
        u_, ub_, _, _ = ratio(P_["u"], P_["w"])
        o_, ob_, _, _ = ratio(P_["ox"], P_["w"])
        rp, rpb, rpn, rpd = ratio(P_["rep"], P_["wc"])
        uc, ucb, _, _ = ratio(P_["uc"], P_["wc"])
        fl, flb, _, _ = ratio(P_["fld"], P_["wc"])
        t2_, t2b_, _, _ = ratio(P_["t2"], P_["wq"])
        t2c_, t2cb_, _, _ = ratio(P_["t2c"], P_["wq"])
        po.update({"pooled_rescue": r_, "pooled_uniform": u_, "pooled_rescue_minus_uniform": e(r_ - u_, rb_ - ub_),
                   "pooled_exclusion_comparator": o_, "pooled_rescue_minus_exclusion_comparator": e(r_ - o_, rb_ - ob_),
                   "pooled_attraction_uncond": rp, "pooled_attraction_uncond_numerator": rpn, "pooled_attraction_uncond_denominator": rpd,
                   "pooled_attraction_uncond_reference_1_over_K": uc, "pooled_attraction_uncond_minus_reference": e(rp - uc, rpb - ucb),
                   "pooled_field_same_weights": fl, "pooled_repeat_minus_field_same_weights": e(rp - fl, rpb - flb),
                   "pooled_top2_rescue": t2_, "pooled_top2_chance": t2c_, "pooled_top2_minus_chance": e(t2_ - t2c_, t2b_ - t2cb_)})
        # pooled conditional attraction
        numc = np.zeros(I)
        denc = np.zeros(I)
        refc = np.zeros(I)
        for m in comp:
            i = pidx[m]
            elc = ans[i] & fok & wrong[m]
            numc += rep[m] * elc
            denc += w * elc
            refc += w * elc / np.maximum(K - 1, 1)
        rc_, rcb_, rcn_, rcd_ = ratio(numc, denc)
        ur_, urb_, _, _ = ratio(refc, denc)
        po.update({"pooled_attraction_cond": rc_, "pooled_attraction_cond_numerator": rcn_, "pooled_attraction_cond_denominator": rcd_,
                   "pooled_attraction_cond_reference_1_over_Km1": ur_, "pooled_attraction_cond_minus_reference": e(rc_ - ur_, rcb_ - urb_)})
        # all three missed (policy-free)
        num3, den3, u3 = np.zeros(I), np.zeros(I), np.zeros(I)
        rep3n, rep3d, rep3u = np.zeros(I), np.zeros(I), np.zeros(I)
        for m in comp:
            i = pidx[m]
            h3 = all3 & ans[i]
            num3 += h3 * Y0[i]
            den3 += h3
            u3 += h3 / K
            rep3n += rep[m] * all3
            rep3d += w * all3 * ans[i]
            rep3u += w * all3 * ans[i] / K
        a3_, a3b_, _, _ = ratio(num3, den3)
        a3u_, a3ub_, _, _ = ratio(u3, den3)
        po.update({"all_three_missed_case_steps": int(all3.sum()), "pooled_rescue_all3": a3_, "pooled_rescue_all3_minus_uniform": e(a3_ - a3u_, a3b_ - a3ub_)})
        pol_out[kind] = po
        print(f"\nR3.2 policy {kind}: expected panel errors {Eerr:.1f} of {int(fok.sum())}; three-way ties {int(tie3.sum())}; "
              f"unanimous share {po['unanimous_share_of_panel_errors']:.3f}", flush=True)
        print(json.dumps({k: v for k, v in po.items() if k not in ("expected_panel_errors",)}, indent=1, default=float), flush=True)
    MD = pd.concat(model_rows)
    MD.to_csv(f"{a.out_dir}/downstream_models.csv", index=False)
    pd.DataFrame([{"policy": k, **{kk: (json.dumps(vv) if isinstance(vv, dict) else vv) for kk, vv in v.items()}} for k, v in pol_out.items()]).to_csv(
        f"{a.out_dir}/downstream_pooled.csv", index=False)
    pd.DataFrame(count_rows).to_csv(f"{a.out_dir}/attraction_counts.csv", index=False)
    out["R3_2_policies"] = pol_out
    cols = ["model", "acc", "rescue", "uniform_chance", "rescue_minus_uniform", "rescue_all3_minus_uniform", "attraction_uncond", "attraction_uncond_reference_1_over_K",
            "attraction_uncond_minus_field", "attraction_cond", "attraction_cond_reference_1_over_Km1", "attraction_cond_minus_field", "complement_residual", "top2_rescue", "top2_chance"]
    print("\n   Per model, random policy:", flush=True)
    print(MD[MD.policy == "random"].sort_values("acc", ascending=False)[cols].round(3).to_string(index=False), flush=True)

    # ================================================================ R3.4 rank counts and the probability mixture
    terc = pd.qcut(pd.Series({m: float(Y0[pidx[m]][ans[pidx[m]]].mean()) for m in comp}), 3, labels=["least accurate third", "middle third", "most accurate third"])
    qmix = np.mean(np.stack([np.nan_to_num(Q[f], nan=0.0) for f in F]), 0)
    allq = np.all([has_q(f) for f in F], axis=0)
    mix_top = np.argmax(masked(qmix), 1)
    mix_cor = (mix_top == ci_opt).astype(float)

    def rank_row(label, qlist, misslist):
        cnts = {"rank2": 0, "rank3": 0, "rank4plus": 0}
        nmiss = tied = 0
        exp = {"rank1": 0.0, "rank2": 0.0, "rank3": 0.0, "rank4plus": 0.0}
        chance = 0.0
        for q, miss in zip(qlist, misslist):
            rk = rank_opt(q)[miss]
            nmiss += int(miss.sum())
            cnts["rank2"] += int((rk == 2).sum())
            cnts["rank3"] += int((rk == 3).sum())
            cnts["rank4plus"] += int((rk >= 4).sum())
            x = masked(q)
            qc = x[np.arange(I), ci_opt]
            above = (x > qc[:, None]).sum(1)
            ties = (x == qc[:, None]).sum(1) - 1
            tied += int(((above == 0) & (ties > 0))[miss].sum())
            span = ties + 1
            pm = lambda r: np.clip((r - above) / span, 0, 1)  # noqa: E731
            p1, p2, p3 = pm(1), pm(2), pm(3)
            exp["rank1"] += float(p1[miss].sum())
            exp["rank2"] += float((p2 - p1)[miss].sum())
            exp["rank3"] += float((p3 - p2)[miss].sum())
            exp["rank4plus"] += float((1 - p3)[miss].sum())
            chance += float((1.0 / np.maximum(K - 1, 1))[miss].sum())
        rr = {"group": label, "misses_with_probabilities": nmiss, "correct_tied_for_first": tied, **{f"count_{k}": v for k, v in cnts.items()},
              "count_sum_check": sum(cnts.values()), "share_rank2": cnts["rank2"] / max(nmiss, 1), "share_rank3": cnts["rank3"] / max(nmiss, 1),
              "share_rank4plus": cnts["rank4plus"] / max(nmiss, 1), "chance_rank2": chance / max(nmiss, 1),
              **{f"random_tie_expected_share_{k}": v / max(nmiss, 1) for k, v in exp.items()}}
        return rr

    rrows = []
    for f in F:
        miss = has_q(f) & (Y0[pidx[f]] == 0) & ans[pidx[f]]
        rrows.append(rank_row(f.split("@")[0], [np.nan_to_num(Q[f], nan=0.0)], [miss]))
    rrows.append(rank_row("equal-weight probability mixture", [qmix], [allq & (mix_cor == 0)]))
    for tname in ["least accurate third", "middle third", "most accurate third"]:
        ms = [m for m in comp if terc[m] == tname and m in Q]
        rrows.append(rank_row(f"comparison models, {tname} ({len(ms)})", [np.nan_to_num(Q[m], nan=0.0) for m in ms],
                              [has_q(m) & ans[pidx[m]] & (Y0[pidx[m]] == 0) for m in ms]))
    RK = pd.DataFrame(rrows)
    RK.to_csv(f"{a.out_dir}/rank_counts.csv", index=False)
    print("\nR3.4 Rank of the correct option on misses (scoring tie rule; integer counts) and the random-tie expected shares:", flush=True)
    print(RK.round(4).to_string(index=False), flush=True)
    sc, sp = policy("random")
    w_r = sp.sum(1) * fok
    pr_cor = (1 - w_r) * fok
    sc2, sp2 = policy("retrospective")
    pret_cor = (1 - sp2.sum(1)) * fok
    mx = allq & fok
    mixv, mixb, _, _ = ratio(mix_cor * mx, mx.astype(float))
    prv, prb, _, _ = ratio(pr_cor * mx, mx.astype(float))
    ptv, ptb, _, _ = ratio(pret_cor * mx, mx.astype(float))
    astra = pidx[[f for f in F if f.startswith("astra")][0]]
    asv, asb, _, _ = ratio(Y0[astra] * mx, mx.astype(float))
    out["R3_4_mixture"] = {"case_steps_with_all_three_probability_vectors": int(mx.sum()), "mixture_accuracy": e(mixv, mixb),
                           "randomized_plurality_accuracy": e(prv, prb), "mixture_minus_randomized_plurality": e(mixv - prv, mixb - prb),
                           "mixture_minus_retrospective_plurality": e(mixv - ptv, mixb - ptb), "mixture_minus_astra": e(mixv - asv, mixb - asb),
                           "mixture_misses": int((mx & (mix_cor == 0)).sum())}
    out["R3_4_rank_counts"] = RK.to_dict(orient="records")
    print("   mixture:", json.dumps(out["R3_4_mixture"], default=float), flush=True)

    # ================================================================ Figure 1 from the snapshot gradient (x9l/x9e)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        gpath = os.path.join(a.x9l_dir, "..", "x9e")
        GR = pd.read_csv(f"{gpath}/gradient5.csv")
        GS = json.load(open(f"{gpath}/gradient5_summary.json"))["gradient"]
        fig, ax = plt.subplots(figsize=(7.2, 5.2))
        cols_ = {"2024": "#88CCEE", "2025": "#44AA99", "2026": "#CC6677"}
        for era_, gg in GR.groupby(GR.era.astype(str)):
            ax.errorbar(gg.accuracy, gg.excess, yerr=[gg.excess - gg.lo, gg.hi - gg.excess], fmt="o", ms=5, capsize=2, color=cols_.get(era_, "grey"), label=f"comparison model, {era_}")
        xs = np.linspace(GR.accuracy.min() - 0.02, 0.70, 50)
        ax.plot(xs, GS["linear"]["slope"] * xs + GS["linear"]["intercept"], color="k", lw=1, label=f"linear fit, slope {GS['linear']['slope']:.2f}")
        fv_ = GS["frontier_vs_line"]
        ax.scatter([fv_["frontier_accuracy"]], [fv_["observed_excess"]], marker="*", s=220, color="#DDAA33", edgecolor="k", zorder=5, label="frontier trio, internal")
        for _, r in GR.iterrows():
            if r.accuracy > 0.58 or r.accuracy < 0.32:
                ax.annotate(r.model, (r.accuracy, r.excess), fontsize=6, xytext=(3, 3), textcoords="offset points")
        ax.axhline(0, color="grey", lw=0.6)
        ax.set_xlabel("Comparison model's own top-1 accuracy (2,070 case-steps)")
        ax.set_ylabel("Mean excess same-wrong-option rate against the frontier trio")
        ax.legend(fontsize=7, loc="upper left")
        fig.tight_layout()
        fig.savefig(f"{a.out_dir}/fig1_gradient.png", dpi=200)
        q_ = GR[GR.model.str.startswith("qwen3.8")]
        out["fig1_check"] = {"qwen_accuracy": float(q_.accuracy.iloc[0]) if len(q_) else None, "qwen_excess": float(q_.excess.iloc[0]) if len(q_) else None,
                             "source": f"{gpath}/gradient5.csv"}
    except Exception as ex:  # noqa: BLE001
        print("Figure 1 skipped:", ex, flush=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
        for g, lab in (("obs_minus_B2", "B2"), ("obs_minus_B3_x9l", "B3 (x9l 2PL)"), ("obs_minus_B3c", "B3c (calibrated)"), ("obs_minus_B3s", "B3s (stratified)")):
            ax[0].scatter(x_full, fv[g], s=3, alpha=0.25, label=lab)
        ax[0].axhline(0, color="grey", lw=0.6)
        ax[0].axvline(x_full[nof].max(), color="grey", ls=":", lw=0.8)
        ax[0].set_xlabel("Mean member accuracy")
        ax[0].set_ylabel("Observed plurality minus benchmark")
        ax[0].legend(fontsize=7, markerscale=4)
        ax[1].scatter(DG.observed, DG["gap_x9l_150_iterations"], label="x9l 2PL (150 iterations)")
        ax[1].scatter(DG.observed, DG["gap_2000_iterations"], marker="x", label="2,000 iterations")
        ax[1].scatter(DG.observed, DG["gap_2000_iterations_loose"], marker="+", label="loosened constraints")
        ax[1].axhline(0, color="grey", lw=0.6)
        ax[1].set_xlabel("Observed accuracy")
        ax[1].set_ylabel("Observed minus fitted accuracy")
        ax[1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(f"{a.out_dir}/fig_b3.png", dpi=150)
    except Exception as ex:  # noqa: BLE001
        print("figure skipped:", ex, flush=True)

    json.dump(out, open(f"{a.out_dir}/x9m_summary.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))
    print(f"\nDone in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
