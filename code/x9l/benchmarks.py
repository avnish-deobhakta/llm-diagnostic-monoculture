"""Review 2 analyses (version x9l; no model calls). Added 7 November 2026.
Exploratory; nothing here touches the registered analysis. Jev is excluded. One frozen snapshot: the frontier trio's
OpenRouter rerun (g2g), its native run (q2) where stated, and the comparison slate after the two refill passes (g2i).

R2.1  Ensemble benchmarks matched to the decision rule. For every triple of models from three different lineages
      (listed in triples_list.csv with how many frontier models each contains), on the case-steps all three answered:
        observed plurality accuracy with a random tie-break (when all three disagree, each member is chosen with
        probability 1/3; the expected value is used), and, for continuity only, with the retrospective
        most-accurate-member tie-break used in x9g;
        B0  binary majority under independence, p1p2 + p1p3 + p2p3 - 2p1p2p3 (not the plurality rule; kept and
            labelled as a correctness-only comparison against observed majority correctness);
        B1  plurality under independence with the same random tie-break: members correct independently at their
            marginal accuracies, wrong members choosing uniformly among the K - 1 wrong options;
        B2  as B1, but wrong members choose from the item's distractor distribution: the wrong options chosen on that
            item by the panel's other missers (the triple's own members excluded; uniform where fewer than two);
        B3  as B2, but each member's probability of being correct on each item comes from a 2PL item-response model
            fitted once to all 29 models (difficulty-conditioned independence).
      For a triple with per-item correct probabilities p_k and distractor concentration s = sum of squared wrong-option
      shares, expected plurality accuracy is P(at least two correct) + P(exactly one correct) x (1 - s) / 3, computed
      exactly per item. Each benchmark is compared with the observed rule, regressed on mean member accuracy across
      triples (all triples, and triples with no frontier member), and evaluated for the frontier triple; voting gain
      over the mean and the best member is reported. The case bootstrap recomputes member accuracies, B0 to B2, the
      observed rates and the regressions in every resample; the 2PL parameters and distractor distributions are held at
      their full-data values (conditioning on the fitted item model).
R2.2  Snapshot reconciliation: per model, eligible case-steps, usable calls in the initial run, calls recovered by the
      refills, remaining missing, records with probabilities, top-only fallbacks, final accuracy and pipeline; the
      common mask across all 29 agents with the pairwise frontier contrast and the matched ensemble slope repeated on
      it; the all-model-miss floor split into confirmed (all 29 answered) and unresolved (at least one missing).
R2.3  Attraction measured directly: on frontier plurality errors (and on case-steps all three frontier models missed),
      how often each comparison model chose the frontier's wrong answer, against 1/K and against the share of the other
      comparison models choosing it; pooled response-weighted and model-equal, with evaluable counts.
R2.4  Probability-vector analyses: whole-distribution correlation on double misses against a baseline of other
      double-missing pairs on the same item, matched on whether their wrong top answers agree; eligible-event counts
      and exclusions for second-choice concordance; the share of misses with the correct option tied for first.

  python benchmarks.py --cases CASES --native Q2_MAIN --openrouter G2G_MAIN --gen G2I_MAIN --gen-initial G2_MAIN
                       --slate slate.json --out-dir OUT [--B 2000]

Outputs: bridge.csv, triples_list.csv, triples_benchmarks.csv, benchmark_bins.csv, attraction.csv, distribution_baseline.csv,
x9l_summary.json, fig_benchmarks.png.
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
for _p in (_h, os.path.join(_h, "..", "x9b"), os.path.join(_h, "..", "x9f"), os.path.join(_h, "..", "x9"), os.path.join(_h, "..", "x7")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import analyze2 as A  # noqa: E402
import generations as G  # noqa: E402
import generations2 as G2  # noqa: E402
import revision as RV  # noqa: E402

TRIO = list(G.FRONTIER)


def main():
    ap = argparse.ArgumentParser()
    for k in ("cases", "native", "openrouter", "gen", "gen-initial", "slate", "out-dir"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--min-coverage", type=float, default=0.8)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    cases, order = A.load_cases(a.cases)
    n = len(order)
    meta = dict(G.FRONTIER)
    slate = json.load(open(a.slate))
    for e in slate:
        meta[e["label"]] = {"era": str(e["era"]), "lineage": e["lineage"], "base": e.get("base"), "label": e["label"], "provider": e.get("provider")}
    comp_all = [m for m in meta if m not in G.FRONTIER]
    items = [(c, s) for c in order for s in cases[c]["steps"] if s != "0"]
    I = len(items)
    item_ci = np.array([order.index(c) for c, _ in items])
    stage = np.array([RV.STAGE[s] for _, s in items])
    K = np.array([len(cases[c]["options"]) for c, _ in items])
    W = A.boot_weights(n, a.B).astype(np.float64)
    out = {"B": a.B, "n_items": I, "snapshot": {"frontier": a.openrouter, "frontier_native": a.native, "comparison": a.gen}}

    Dn, _ = RV.load(a.native, cases, set(TRIO))
    Do, _ = RV.load(a.openrouter, cases, set(TRIO))
    Dg, _ = RV.load(a.gen, cases, set(comp_all))
    D0, _ = RV.load(a.gen_initial, cases, set(comp_all))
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
    PANEL = comp + F
    meta_of = lambda x: meta[x.split("@")[0]]  # noqa: E731
    lin = lambda x: meta_of(x)["lineage"]  # noqa: E731

    def csum(mask, vals):
        return np.bincount(item_ci[mask], weights=vals[mask], minlength=n), np.bincount(item_ci[mask], minlength=n).astype(float)

    def rate(mask, vals):
        s, c = csum(mask, vals)
        return float(s.sum() / max(c.sum(), 1)), (W @ s) / np.maximum(W @ c, 1e-9)

    def e(v, bt):
        lo, hi = A.ci95(bt)
        return {"estimate": float(v), "ci95": [lo, hi]}

    # ---------------------------------------------------------------- R2.2 bridge table
    ok_prob = {}
    for path, keep, tag in ((a.openrouter, set(TRIO), "@or"), (a.native, set(TRIO), "@nat"), (a.gen, set(comp), "")):
        okr, _ = A.latest_ok(path)
        for (m, cid, st), r in okr.items():
            if m in keep and st != "0" and cid in cases:
                ok_prob.setdefault(m + tag, Counter())["probs" if r.get("probs") else "fallback"] += 1
    init_have = {m: set(zip(D0[D0.model == m].case_id, D0[D0.model == m].step)) for m in comp}
    bridge = []
    for m in F + [f"{x}@nat" for x in TRIO] + comp:
        have = ~np.isnan(AG.cor[m])
        if m in comp:
            final_set = {items[t] for t in np.where(have)[0]}
            init_n = len(init_have[m] & set(items))
            pipe = "api.openai.com" if meta_of(m).get("provider") == "openai" else "OpenRouter (data collection denied)"
        else:
            init_n = int(have.sum())
            pipe = "OpenRouter rerun (g2g)" if m.endswith("@or") else "native SDK (registered q2)"
        bridge.append({"model": m, "era": meta_of(m)["era"], "lineage": lin(m), "pipeline": pipe, "eligible": I,
                       "usable_initial": init_n, "recovered_by_refill": int(have.sum()) - init_n, "missing_final": I - int(have.sum()),
                       "with_probabilities": ok_prob.get(m, Counter())["probs"], "top_only_fallback": ok_prob.get(m, Counter())["fallback"],
                       "accuracy_final": float(np.nanmean(AG.cor[m]))})
    BR = pd.DataFrame(bridge)
    BR.to_csv(f"{a.out_dir}/bridge.csv", index=False)
    print("\nR2.2 Bridge table (snapshot: frontier g2g, comparison g2i):", flush=True)
    print(BR.round(3).to_string(index=False), flush=True)

    common = np.all([~np.isnan(AG.cor[m]) for m in PANEL], axis=0)
    C = np.stack([AG.cor[m] for m in PANEL])
    answered = (~np.isnan(C)).sum(0)
    nright = np.nansum(C, 0)
    confirmed = (answered == len(PANEL)) & (nright == 0)
    unresolved = (answered < len(PANEL)) & (nright == 0)
    out["R2_2_floor"] = {"confirmed_all_29_answered_all_wrong": int(confirmed.sum()), "unresolved_all_answering_wrong_some_missing": int(unresolved.sum()),
                         "common_mask_case_steps": int(common.sum()),
                         "confirmed_by_stage": {s: int((confirmed & (stage == s)).sum()) for s in ("early", "middle", "final")}}
    print("   floor:", json.dumps(out["R2_2_floor"]), flush=True)

    # pairwise frontier contrast on the full snapshot and on the common mask
    cnt = RV.panel_counts(AG, PANEL)
    era = lambda x: meta_of(x)["era"]  # noqa: E731
    pairs = [(x, y) for x, y in itertools.combinations(PANEL, 2) if lin(x) != lin(y)]
    fr = [p for p in pairs if p[0] in F and p[1] in F]
    o26 = [p for p in pairs if era(p[0]) == "2026" and era(p[1]) == "2026" and not (p[0] in F and p[1] in F)]

    def group_excess(sel, mask=None):
        per, draws, nd = [], [], 0
        for x, y in sel:
            r = RV.pair_items(AG, x, y, PANEL, cnt, mask=mask)
            if len(r["idx"]) == 0:
                continue
            v = r["same"] - r["null"]
            s = np.bincount(item_ci[r["idx"]], weights=v, minlength=n)
            c = np.bincount(item_ci[r["idx"]], minlength=n).astype(float)
            per.append(v.mean())
            draws.append((W @ s) / np.maximum(W @ c, 1e-9))
            nd += len(r["idx"])
        return float(np.mean(per)), np.nanmean(np.stack(draws), 0), nd

    pw = {}
    for label, mask in (("full_snapshot", None), ("common_mask", common)):
        fv, fb, fn = group_excess(fr, mask)
        ov, ob, on = group_excess(o26, mask)
        pw[label] = {"frontier": e(fv, fb), "frontier_evaluable": fn, "other_2026": e(ov, ob), "other_2026_evaluable": on, "difference": e(fv - ov, fb - ob)}
    out["R2_2_pairwise"] = pw
    print("   pairwise frontier excess:", json.dumps(pw, default=float), flush=True)

    # ---------------------------------------------------------------- R2.1 matched benchmarks
    Y = np.stack([AG.cor[m] for m in PANEL])
    mask = ~np.isnan(Y)
    theta, b, aa, P2 = G2.twopl(np.nan_to_num(Y), mask.astype(float))
    pidx = {m: i for i, m in enumerate(PANEL)}
    calib = {m: {"observed": float(np.nanmean(Y[i])), "fitted": float(P2[i][mask[i]].mean())} for m, i in pidx.items()}
    out["R2_1_2pl_calibration"] = {"max_abs_gap": float(max(abs(v["observed"] - v["fitted"]) for v in calib.values())), "per_model": calib}
    print(f"\nR2.1 2PL fitted to {len(PANEL)} models: largest gap between observed and fitted accuracy {out['R2_1_2pl_calibration']['max_abs_gap']:.4f}", flush=True)

    trip = [t for t in itertools.combinations(PANEL, 3) if len({lin(x) for x in t}) == 3]
    nfront = np.array([sum(x in F for x in t) for t in trip])
    TL = pd.DataFrame({"triple": ["|".join(t) for t in trip], "n_frontier_members": nfront})
    TL.to_csv(f"{a.out_dir}/triples_list.csv", index=False)
    out["R2_2_triples"] = {"n_triples": len(trip), "by_number_of_frontier_members": {str(k): int((nfront == k).sum()) for k in range(4)},
                           "panel": PANEL, "rule": "all combinations of three of the 29 agents (26 comparison models and the OpenRouter frontier trio) from three different lineages"}
    print("   triples:", json.dumps(out["R2_2_triples"]["by_number_of_frontier_members"]), "total", len(trip), flush=True)

    keys = ["n", "c0", "c1", "c2", "obs_rand", "obs_best", "maj", "s_unif", "s_item", "b3"]
    S = {k: np.zeros((n, len(trip))) for k in keys}
    rows = []
    for j, t in enumerate(trip):
        ok = np.all([~np.isnan(AG.cor[x]) for x in t], axis=0)
        ids = np.where(ok)[0]
        cor = np.stack([AG.cor[x][ids] for x in t])
        o = np.argsort(-cor.mean(1))
        cor = cor[o]
        tt = [t[i] for i in o]
        tops = np.stack([AG.top[x][ids] for x in tt])
        corr_opt = [cases[items[i][0]]["correct"] for i in ids]
        obs_r, obs_b, s_item = np.zeros(len(ids)), np.zeros(len(ids)), np.zeros(len(ids))
        for k in range(len(ids)):
            cc = Counter(tops[:, k])
            oo, mm = cc.most_common(1)[0]
            if mm >= 2:
                obs_r[k] = obs_b[k] = float(oo == corr_opt[k])
            else:
                obs_r[k] = cor[:, k].sum() / 3.0
                obs_b[k] = cor[0, k]
            ref = Counter(cnt[ids[k]])
            for i_ in range(3):
                if cor[i_, k] == 0:
                    ref[tops[i_, k]] -= 1
            vals = np.array([v for v in ref.values() if v > 0], float)
            s_item[k] = float(((vals / vals.sum()) ** 2).sum()) if vals.sum() >= 2 else 1.0 / (K[ids[k]] - 1)
        s_unif = 1.0 / (K[ids] - 1)
        pt = np.stack([P2[pidx[x]][ids] for x in tt])
        p2plus = pt[0] * pt[1] + pt[0] * pt[2] + pt[1] * pt[2] - 2 * pt[0] * pt[1] * pt[2]
        p1 = pt[0] * (1 - pt[1]) * (1 - pt[2]) + pt[1] * (1 - pt[0]) * (1 - pt[2]) + pt[2] * (1 - pt[0]) * (1 - pt[1])
        b3 = p2plus + p1 * (1 - s_item) / 3.0
        ncor = cor.sum(0)
        vals = {"n": np.ones(len(ids)), "c0": cor[0], "c1": cor[1], "c2": cor[2], "obs_rand": obs_r, "obs_best": obs_b,
                "maj": (ncor >= 2).astype(float), "s_unif": s_unif, "s_item": s_item, "b3": b3}
        for k_ in keys:
            S[k_][:, j] = np.bincount(item_ci[ids], weights=vals[k_], minlength=n)
        pm = cor.mean(1)
        P2p = pm[0] * pm[1] + pm[0] * pm[2] + pm[1] * pm[2] - 2 * pm.prod()
        P1 = pm[0] * (1 - pm[1]) * (1 - pm[2]) + pm[1] * (1 - pm[0]) * (1 - pm[2]) + pm[2] * (1 - pm[0]) * (1 - pm[1])
        rows.append({"triple": "|".join(tt), "n_frontier_members": int(sum(x in F for x in tt)), "frontier_triple": set(tt) == set(F),
                     "n_items": int(len(ids)), "mean_acc": pm.mean(), "best_acc": pm[0],
                     "obs_plurality_random_tie": obs_r.mean(), "obs_plurality_best_tie_retrospective": obs_b.mean(), "obs_majority_correct": (ncor >= 2).mean(),
                     "B0_binary_majority": P2p, "B1_plurality_uniform_wrong": P2p + P1 * (1 - s_unif.mean()) / 3,
                     "B2_plurality_item_distractors": P2p + P1 * (1 - s_item.mean()) / 3, "B3_plurality_difficulty_conditioned": b3.mean()})
    T = pd.DataFrame(rows)
    for bname in ("B1_plurality_uniform_wrong", "B2_plurality_item_distractors", "B3_plurality_difficulty_conditioned"):
        T[f"obs_minus_{bname[:2]}"] = T.obs_plurality_random_tie - T[bname]
    T["majority_obs_minus_B0"] = T.obs_majority_correct - T.B0_binary_majority
    T["gain_vs_mean"] = T.obs_plurality_random_tie - T.mean_acc
    T["gain_vs_best"] = T.obs_plurality_random_tie - T.best_acc
    T.to_csv(f"{a.out_dir}/triples_benchmarks.csv", index=False)

    D = {k: W @ S[k] for k in keys}
    nn_ = np.maximum(D["n"], 1e-9)
    c = [D[f"c{i}"] / nn_ for i in range(3)]
    meanb = (c[0] + c[1] + c[2]) / 3
    bestb = np.maximum(np.maximum(c[0], c[1]), c[2])
    P2b = c[0] * c[1] + c[0] * c[2] + c[1] * c[2] - 2 * c[0] * c[1] * c[2]
    P1b = c[0] * (1 - c[1]) * (1 - c[2]) + c[1] * (1 - c[0]) * (1 - c[2]) + c[2] * (1 - c[0]) * (1 - c[1])
    obsb = D["obs_rand"] / nn_
    db = {"gain_vs_mean": obsb - meanb, "gain_vs_best": obsb - bestb,
          "obs_minus_B1": obsb - (P2b + P1b * (1 - D["s_unif"] / nn_) / 3),
          "obs_minus_B2": obsb - (P2b + P1b * (1 - D["s_item"] / nn_) / 3),
          "obs_minus_B3": obsb - D["b3"] / nn_,
          "majority_obs_minus_B0": D["maj"] / nn_ - P2b,
          "gain_vs_mean_best_tie_retrospective": D["obs_best"] / nn_ - meanb}
    T["gain_vs_mean_best_tie_retrospective"] = T.obs_plurality_best_tie_retrospective - T.mean_acc

    def slope_b(x, y):
        xm, ym = x - x.mean(1, keepdims=True), y - y.mean(1, keepdims=True)
        return (xm * ym).sum(1) / (xm * xm).sum(1)

    res = {}
    for label, sel in (("all_triples", np.ones(len(T), bool)), ("no_frontier_member", T.n_frontier_members.values == 0),
                       ("excluding_frontier_triple", ~T.frontier_triple.values)):
        j = np.where(sel)[0]
        r = {"n_triples": int(len(j)), "mean_acc_min": float(T.mean_acc.values[j].min()), "mean_acc_max": float(T.mean_acc.values[j].max())}
        for y in db:
            bhat = float(np.polyfit(T.mean_acc.values[j], T[y].values[j], 1)[0])
            r[f"slope_{y}"] = e(bhat, slope_b(meanb[:, j], db[y][:, j]))
        res[label] = r
    out["R2_1_slopes"] = res
    # quintiles with their true ranges (all triples)
    q = pd.qcut(T.mean_acc, 5, labels=False)
    brow = []
    for k in range(5):
        j = np.where(q.values == k)[0]
        rr = {"quintile": k + 1, "n_triples": int(len(j)), "mean_acc_min": float(T.mean_acc.values[j].min()), "mean_acc_max": float(T.mean_acc.values[j].max()),
              "mean_acc_mean": float(T.mean_acc.values[j].mean()), "n_with_frontier_members": int((T.n_frontier_members.values[j] > 0).sum())}
        for y in db:
            rr[y] = float(T[y].values[j].mean())
            rr[f"{y}_ci"] = A.ci95(np.mean(db[y][:, j], 1))
        brow.append(rr)
    BB = pd.DataFrame(brow)
    BB.to_csv(f"{a.out_dir}/benchmark_bins.csv", index=False)
    fi = np.where(T.frontier_triple.values)[0][0]
    ft = {y: e(T[y].values[fi], db[y][:, fi]) for y in db}
    ft.update({k: float(T[k].values[fi]) for k in ("mean_acc", "best_acc", "obs_plurality_random_tie", "obs_plurality_best_tie_retrospective", "obs_majority_correct",
                                                   "B0_binary_majority", "B1_plurality_uniform_wrong", "B2_plurality_item_distractors", "B3_plurality_difficulty_conditioned")})
    for y in ("obs_minus_B2", "obs_minus_B3"):
        jj = np.where(T.n_frontier_members.values == 0)[0]
        b1_, b0_ = np.polyfit(T.mean_acc.values[jj], T[y].values[jj], 1)
        bt = []
        for bb in range(a.B):
            s = np.polyfit(meanb[bb, jj], db[y][bb, jj], 1)
            bt.append(db[y][bb, fi] - (s[0] * meanb[bb, fi] + s[1]))
        ft[f"{y}_residual_from_no_frontier_line"] = e(T[y].values[fi] - (b1_ * T.mean_acc.values[fi] + b0_), np.array(bt))
    out["R2_1_frontier_triple"] = ft
    out["R2_1_bins"] = brow
    print("\nR2.1 Slopes on mean member accuracy (random tie-break; 95% case-bootstrap):", flush=True)
    for label, r in res.items():
        print(f"  {label} (n={r['n_triples']}, mean accuracy {r['mean_acc_min']:.3f} to {r['mean_acc_max']:.3f})", flush=True)
        for y in db:
            s = r[f"slope_{y}"]
            print(f"     {y:38s} {s['estimate']:+.3f} ({s['ci95'][0]:+.3f} to {s['ci95'][1]:+.3f})", flush=True)
    print("\n   By quintile of mean member accuracy (all triples):", flush=True)
    print(BB[["quintile", "n_triples", "mean_acc_min", "mean_acc_max", "n_with_frontier_members", "gain_vs_mean", "gain_vs_best", "obs_minus_B1", "obs_minus_B2",
              "obs_minus_B3", "majority_obs_minus_B0"]].round(3).to_string(index=False), flush=True)
    print("\n   Frontier triple:", json.dumps(ft, indent=1, default=float), flush=True)

    # matched slope on the common mask (B2 and B3) for R2.2
    cm = {}
    keys2 = ["n", "c0", "c1", "c2", "obs", "s_item", "b3"]
    S2 = {k: np.zeros((n, len(trip))) for k in keys2}
    for j, t in enumerate(trip):
        ids = np.where(common)[0]
        cor = np.stack([AG.cor[x][ids] for x in t])
        tops = np.stack([AG.top[x][ids] for x in t])
        obs = np.zeros(len(ids))
        sit = np.zeros(len(ids))
        for k in range(len(ids)):
            oo, mm = Counter(tops[:, k]).most_common(1)[0]
            obs[k] = float(oo == cases[items[ids[k]][0]]["correct"]) if mm >= 2 else cor[:, k].sum() / 3.0
            ref = Counter(cnt[ids[k]])
            for i_ in range(3):
                if cor[i_, k] == 0:
                    ref[tops[i_, k]] -= 1
            v = np.array([x for x in ref.values() if x > 0], float)
            sit[k] = float(((v / v.sum()) ** 2).sum()) if v.sum() >= 2 else 1.0 / (K[ids[k]] - 1)
        pt = np.stack([P2[pidx[x]][ids] for x in t])
        b3 = (pt[0] * pt[1] + pt[0] * pt[2] + pt[1] * pt[2] - 2 * pt.prod(0)
              + (pt[0] * (1 - pt[1]) * (1 - pt[2]) + pt[1] * (1 - pt[0]) * (1 - pt[2]) + pt[2] * (1 - pt[0]) * (1 - pt[1])) * (1 - sit) / 3.0)
        vv = {"n": np.ones(len(ids)), "c0": cor[0], "c1": cor[1], "c2": cor[2], "obs": obs, "s_item": sit, "b3": b3}
        for k_ in keys2:
            S2[k_][:, j] = np.bincount(item_ci[ids], weights=vv[k_], minlength=n)
    D2 = {k: W @ S2[k] for k in keys2}
    full2 = {k: S2[k].sum(0) for k in keys2}
    nn2 = np.maximum(D2["n"], 1e-9)
    cc2 = [D2[f"c{i}"] / nn2 for i in range(3)]
    m2b = (cc2[0] + cc2[1] + cc2[2]) / 3
    P2b2 = cc2[0] * cc2[1] + cc2[0] * cc2[2] + cc2[1] * cc2[2] - 2 * cc2[0] * cc2[1] * cc2[2]
    P1b2 = cc2[0] * (1 - cc2[1]) * (1 - cc2[2]) + cc2[1] * (1 - cc2[0]) * (1 - cc2[2]) + cc2[2] * (1 - cc2[0]) * (1 - cc2[1])
    f_c = [full2[f"c{i}"] / full2["n"] for i in range(3)]
    f_m = sum(f_c) / 3
    f_P2 = f_c[0] * f_c[1] + f_c[0] * f_c[2] + f_c[1] * f_c[2] - 2 * f_c[0] * f_c[1] * f_c[2]
    f_P1 = f_c[0] * (1 - f_c[1]) * (1 - f_c[2]) + f_c[1] * (1 - f_c[0]) * (1 - f_c[2]) + f_c[2] * (1 - f_c[0]) * (1 - f_c[1])
    for name, yb, yf in (("obs_minus_B2", D2["obs"] / nn2 - (P2b2 + P1b2 * (1 - D2["s_item"] / nn2) / 3), full2["obs"] / full2["n"] - (f_P2 + f_P1 * (1 - full2["s_item"] / full2["n"]) / 3)),
                         ("obs_minus_B3", D2["obs"] / nn2 - D2["b3"] / nn2, full2["obs"] / full2["n"] - full2["b3"] / full2["n"])):
        cm[name] = e(float(np.polyfit(f_m, yf, 1)[0]), slope_b(m2b, yb))
    out["R2_2_common_mask_slopes"] = {"n_case_steps": int(common.sum()), **cm}
    print("\n   Common mask slopes:", json.dumps(out["R2_2_common_mask_slopes"], default=float), flush=True)

    # ---------------------------------------------------------------- R2.3 attraction
    pl_top = np.full(I, None, dtype=object)
    pl_cor = np.full(I, np.nan)
    accF = {x: float(np.nanmean(AG.cor[x])) for x in F}
    bestF = max(accF, key=accF.get)
    fok = np.all([~np.isnan(AG.cor[x]) for x in F], axis=0)
    for t in np.where(fok)[0]:
        oo, mm = Counter(AG.top[x][t] for x in F).most_common(1)[0]
        pl_top[t] = oo if mm >= 2 else AG.top[bestF][t]
        pl_cor[t] = float(pl_top[t] == cases[items[t][0]]["correct"])
    plw = fok & (pl_cor == 0)
    all3 = fok & np.all([AG.cor[x] == 0 for x in F], axis=0)
    arows = []
    pooled = {"plurality_errors": [np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)], "all_three_missed": [np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)]}
    modeleq = {"plurality_errors": [], "all_three_missed": []}
    for m in comp:
        have = ~np.isnan(AG.cor[m])
        rep = np.array([AG.top[m][t] == pl_top[t] for t in range(I)], float)
        field = np.zeros(I)
        for t in np.where(plw)[0]:
            others = [x for x in comp if x != m and not np.isnan(AG.cor[x][t])]
            field[t] = np.mean([AG.top[x][t] == pl_top[t] for x in others]) if others else np.nan
        row = {"model": m, "acc": float(np.nanmean(AG.cor[m]))}
        for name, base in (("plurality_errors", plw), ("all_three_missed", all3)):
            mk = base & have & ~np.isnan(field)
            v, bv = rate(mk, rep)
            u, bu = rate(mk, 1.0 / K)
            f_, bf = rate(mk, field)
            row.update({f"{name}_n": int(mk.sum()), f"{name}_repeat": v, f"{name}_uniform": u, f"{name}_field": f_,
                        f"{name}_repeat_minus_uniform_ci": A.ci95(bv - bu), f"{name}_repeat_minus_field": v - f_, f"{name}_repeat_minus_field_ci": A.ci95(bv - bf)})
            for i_, vals in enumerate((rep, 1.0 / K, field)):
                s, cc_ = csum(mk, vals)
                pooled[name][i_] += s
                if i_ == 0:
                    pooled[name][3] += cc_
            modeleq[name].append((v, u, f_))
        arows.append(row)
    AT = pd.DataFrame(arows)
    AT.to_csv(f"{a.out_dir}/attraction.csv", index=False)
    att = {}
    for name in pooled:
        s_r, s_u, s_f, c_ = pooled[name]
        den = np.maximum(W @ c_, 1e-9)
        br, bu, bf = (W @ s_r) / den, (W @ s_u) / den, (W @ s_f) / den
        me = np.array(modeleq[name])
        att[name] = {"response_weighted_repeat": float(s_r.sum() / c_.sum()), "uniform": float(s_u.sum() / c_.sum()), "field": float(s_f.sum() / c_.sum()),
                     "repeat_minus_uniform": e(float((s_r.sum() - s_u.sum()) / c_.sum()), br - bu),
                     "note": "pooled over all comparison models the field rate equals the repeat rate by construction; compare each model with the field in attraction.csv",
                     "model_equal_repeat": float(me[:, 0].mean()), "model_equal_uniform": float(me[:, 1].mean()), "model_equal_field": float(me[:, 2].mean()),
                     "model_item_pairs": int(c_.sum()), "case_steps": int((plw if name == "plurality_errors" else all3).sum())}
    out["R2_3_attraction"] = att
    print("\nR2.3 How often comparison models repeat the frontier's wrong answer:", json.dumps(att, indent=1, default=float), flush=True)
    print(AT[["model", "acc", "plurality_errors_n", "plurality_errors_repeat", "plurality_errors_uniform", "plurality_errors_field", "plurality_errors_repeat_minus_field",
              "all_three_missed_repeat", "all_three_missed_field"]].round(3).to_string(index=False), flush=True)

    # ---------------------------------------------------------------- R2.4 distribution baseline matched on double misses
    KMAX = 12
    Q = {}
    for path, keep, tag in ((a.openrouter, set(TRIO), "@or"), (a.gen, set(comp), "")):
        okr, _ = A.latest_ok(path)
        ix = {t: i for i, t in enumerate(items)}
        for (m, cid, st), r in okr.items():
            if m in keep and st != "0" and cid in cases and r.get("probs") and (cid, st) in ix:
                qv = A.score(r["probs"], cases[cid])["q"]
                Q.setdefault(m + tag, np.full((I, KMAX), np.nan))[ix[(cid, st)], :len(qv)] = qv

    def vec(m, t):
        if m not in Q or np.isnan(Q[m][t, 0]):
            return None
        v = Q[m][t, :K[t]]
        return v if v.std() > 0 else None

    # per item: models that missed it with a usable probability vector, their correlation matrix and wrong top answers
    item_models, item_corr, item_top = [], [], []
    for t in range(I):
        ms_, vs_ = [], []
        for m in PANEL:
            if AG.cor[m][t] == 0:
                v = vec(m, t)
                if v is not None:
                    ms_.append(m)
                    vs_.append(v)
        item_models.append({m: i for i, m in enumerate(ms_)})
        item_corr.append(np.corrcoef(np.stack(vs_)) if len(vs_) >= 2 else None)
        item_top.append(np.array([AG.top[m][t] for m in ms_], dtype=object))

    def dist_group(sel):
        per, draws, n_ev, n_excl = [], [], 0, 0
        for x, y in sel:
            ts, vals = [], []
            for t in np.where((AG.cor[x] == 0) & (AG.cor[y] == 0))[0]:
                im = item_models[t]
                if x not in im or y not in im:
                    n_excl += 1
                    continue
                ix_, iy_ = im[x], im[y]
                Cm = item_corr[t]
                tp = item_top[t]
                agree = tp[ix_] == tp[iy_]
                keep = np.array([i for i in range(len(tp)) if i not in (ix_, iy_)])
                if len(keep) < 2:
                    n_excl += 1
                    continue
                sub = Cm[np.ix_(keep, keep)]
                same = tp[keep][:, None] == tp[keep][None, :]
                iu = np.triu_indices(len(keep), 1)
                sel_ = same[iu] == agree
                if not sel_.any():
                    n_excl += 1
                    continue
                ts.append(t)
                vals.append(Cm[ix_, iy_] - sub[iu][sel_].mean())
            if ts:
                ts, vals = np.array(ts), np.array(vals)
                s = np.bincount(item_ci[ts], weights=vals, minlength=n)
                cc_ = np.bincount(item_ci[ts], minlength=n).astype(float)
                per.append(vals.mean())
                draws.append((W @ s) / np.maximum(W @ cc_, 1e-9))
                n_ev += len(ts)
        return float(np.mean(per)), np.nanmean(np.stack(draws), 0), n_ev, n_excl

    dg = {}
    fv, fb, fe, fx = dist_group(fr)
    ov, ob, oe, ox = dist_group(o26)
    dg = {"statistic": "Pearson correlation of the two models' normalised probability vectors over the case's K options on double misses; vectors with zero variance excluded; pair mean over items, then equal weight across pairs",
          "baseline": "mean correlation among other pairs of models that both missed the same item and whose wrong top answers agree or disagree as the target pair's do",
          "frontier_pairs": e(fv, fb), "frontier_evaluable": fe, "frontier_excluded": fx,
          "other_2026_pairs": e(ov, ob), "other_2026_evaluable": oe, "other_2026_excluded": ox, "difference": e(fv - ov, fb - ob)}
    out["R2_4_distribution_matched_baseline"] = dg
    pd.DataFrame([{k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in dg.items()}]).to_csv(f"{a.out_dir}/distribution_baseline.csv", index=False)
    print("\nR2.4 Whole-distribution correlation against double-miss-matched baseline:", json.dumps(dg, indent=1, default=float), flush=True)

    # tied-for-first share on misses (the Table S2 remainder)
    tie_first = {}
    for m in F:
        if m not in Q:
            continue
        miss = (AG.cor[m] == 0) & ~np.isnan(Q[m][:, 0])
        cnt_tie = 0
        for t in np.where(miss)[0]:
            v = Q[m][t, :K[t]]
            ci = list(cases[items[t][0]]["options"]).index(cases[items[t][0]]["correct"])
            if v[ci] == v.max():
                cnt_tie += 1
        tie_first[m] = {"misses_with_probabilities": int(miss.sum()), "correct_tied_for_first": cnt_tie}
    out["R2_4_tied_for_first"] = tie_first
    print("   correct option tied for first on top-1 misses:", json.dumps(tie_first), flush=True)

    json.dump(out, open(f"{a.out_dir}/x9l_summary.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
        x = BB.mean_acc_mean
        for y, lab in (("gain_vs_mean", "observed gain over mean member"), ("obs_minus_B1", "observed minus B1 (independent, uniform wrong)"),
                       ("obs_minus_B2", "observed minus B2 (independent, item distractors)"), ("obs_minus_B3", "observed minus B3 (difficulty-conditioned)")):
            lo = [r[0] for r in BB[f"{y}_ci"]]
            hi = [r[1] for r in BB[f"{y}_ci"]]
            ax[0].errorbar(x, BB[y], yerr=[BB[y] - lo, np.array(hi) - BB[y]], fmt="o-", capsize=2, label=lab)
        ax[0].axhline(0, color="grey", lw=0.6)
        ax[0].set_xlabel("Mean member accuracy (quintile means, all triples)")
        ax[0].set_ylabel("Plurality accuracy difference (random tie-break)")
        ax[0].legend(fontsize=7)
        ax[0].set_title("Matched benchmarks across 3-lineage triples", fontsize=10)
        ax[1].scatter(T.mean_acc, T.obs_minus_B3, s=5, alpha=0.4, c=T.n_frontier_members, cmap="viridis")
        ax[1].scatter(T.mean_acc[T.frontier_triple], T.obs_minus_B3[T.frontier_triple], marker="*", s=220, c="#d62728", edgecolor="k", label="frontier triple")
        ax[1].axhline(0, color="grey", lw=0.6)
        ax[1].set_xlabel("Mean member accuracy")
        ax[1].set_ylabel("Observed minus difficulty-conditioned benchmark (B3)")
        ax[1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(f"{a.out_dir}/fig_benchmarks.png", dpi=150)
    except Exception as ex:
        print("figure skipped:", ex, flush=True)


if __name__ == "__main__":
    main()
