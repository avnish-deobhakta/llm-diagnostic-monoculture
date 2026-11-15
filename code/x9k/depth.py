"""Monoculture below the top answer (version x9k; no model calls). Added 7 November 2026.
Exploratory; nothing here touches the registered analysis. Jev is excluded.

Every model returned a probability for every option, so the analyses of the top answer can be repeated deeper in each
model's ranking. Records that are top-only fallbacks (no probabilities) are excluded from every probability-based
quantity here, and items are compared on the same set throughout. Ties in a model's probabilities are broken at random
for ranks (expected shares), and a second choice counts only when it is unique and has positive probability.

1  Depth of misses. When a model's top answer is wrong, the rank of the correct option in its probabilities and the
   probability it gave the correct option; share at rank 2 against the chance rate 1/(K - 1). Each frontier model, the
   frontier average (mean of the three probability vectors), and comparison models pooled by accuracy tercile; by stage.
2  Sharing below the top. (a) Second-choice concordance: among double misses on which both models chose the same wrong
   option, the share on which their second choices are also the same, against an item-specific null built from the
   second choices of the other models that chose that same wrong option (leave-pair-out hypergeometric, at least two
   other such models). (b) Whole-distribution similarity: on double misses, the correlation of the two models' full
   probability vectors, minus the mean correlation among all other pairs of models on the same item. Groups: the
   three frontier pairs, other cross-lineage 2026 pairs, all cross-lineage pairs, and each frontier model with its own
   rerun (native against OpenRouter) as a test-retest comparator.
3  Averaging against voting. For the frontier trio: accuracy of the plurality vote and of the averaged probability
   vector (soft vote), against the best member and the independent-members benchmark. For every triple of models from
   three lineages: soft-vote gain over the mean member and relative to independence, regressed on mean member accuracy
   (as x9g, refitted in every case-bootstrap resample).
4  Top-2 rescue. For each comparison model, on case-steps where the frontier plurality is wrong, the share with the
   correct option in its top two, against 2/K; pooled, by stage, and its slope on top-1 accuracy.

  python depth.py --cases CASES --native Q2_MAIN --openrouter G2G_MAIN --gen GEN_MAIN --slate slate.json --out-dir OUT [--B 2000]

Outputs: depth_misses.csv, depth_pairs.csv, depth_groups.csv, depth_softvote.json, depth_triples.csv, depth_top2.csv,
depth_summary.json, fig_depth.png.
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
for _p in (_h, os.path.join(_h, "..", "x9h"), os.path.join(_h, "..", "x9f"), os.path.join(_h, "..", "x9"), os.path.join(_h, "..", "x7")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import analyze2 as A  # noqa: E402
import generations as G  # noqa: E402
import revision as RV  # noqa: E402
import complement as CP  # noqa: E402

TRIO = list(G.FRONTIER)
KMAX = 12


def load_q(path, cases, keep, items, tag=""):
    """Probability matrix per model: I x KMAX (option order of the case), NaN where no probabilities."""
    ix = {t: i for i, t in enumerate(items)}
    ok, _ = A.latest_ok(path)
    Q = {}
    for (m, cid, st), r in ok.items():
        if m not in keep or st == "0" or cid not in cases or not r.get("probs") or (cid, st) not in ix:
            continue
        q = A.score(r["probs"], cases[cid])["q"]
        name = m + tag
        if name not in Q:
            Q[name] = np.full((len(items), KMAX), np.nan)
        Q[name][ix[(cid, st)], :len(q)] = q
    return Q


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
    items = [(c, s) for c in order for s in cases[c]["steps"] if s != "0"]
    I = len(items)
    Dn, _ = RV.load(a.native, cases, set(TRIO))
    Do, _ = RV.load(a.openrouter, cases, set(TRIO))
    Dg, _ = RV.load(a.gen, cases, set(comp_all))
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
    Q = {}
    Q.update(load_q(a.openrouter, cases, set(TRIO), items, "@or"))
    Q.update(load_q(a.native, cases, set(TRIO), items, "@nat"))
    Q.update(load_q(a.gen, cases, set(comp), items))
    F = [f"{m}@or" for m in TRIO]
    FN = [f"{m}@nat" for m in TRIO]
    PANEL = comp + F
    meta_of = lambda x: meta[x.split("@")[0]]  # noqa: E731
    K = np.array([len(cases[c]["options"]) for c, _ in items])
    ci_opt = np.array([list(cases[c]["options"]).index(cases[c]["correct"]) for c, _ in items])
    keys = [list(cases[c]["options"]) for c, _ in items]
    item_ci = np.array([order.index(c) for c, _ in items])
    stage = np.array([RV.STAGE[s] for _, s in items])
    W = A.boot_weights(n, a.B).astype(np.float64)
    ar = np.arange(I)
    print(f"{I} items; {len(comp)} comparison models; B = {a.B}", flush=True)

    def has(m):
        return ~np.isnan(Q[m][:, 0]) if m in Q else np.zeros(I, bool)

    def masked(q):
        """Options beyond K set to -inf so argmax and ranks ignore them."""
        x = q.copy()
        x[np.arange(KMAX)[None, :] >= K[:, None]] = -np.inf
        return x

    def pos_probs(q):
        """Probability that the correct option sits at rank 1, 2, 3, or 4 and below, breaking ties at random."""
        x = masked(q)
        qc = x[ar, ci_opt]
        above = (x > qc[:, None]).sum(1)
        ties = (x == qc[:, None]).sum(1) - 1
        span = np.maximum(ties + 1, 1)
        def p_at_most(r):
            return np.clip((r - above) / span, 0, 1)
        p1, p2, p3 = p_at_most(1), p_at_most(2), p_at_most(3)
        return p1, p2 - p1, p3 - p2, 1 - p3

    def rank_correct(q):
        x = masked(q)
        qc = x[ar, ci_opt]
        above = (x > qc[:, None]).sum(1)
        ties = (x == qc[:, None]).sum(1) - 1
        return 1 + above + 0.5 * ties

    def second(q):
        """Top and second choices; valid only when the second choice is unique and has positive probability."""
        x = masked(q)
        o = np.argsort(-x, axis=1, kind="stable")
        xs = np.take_along_axis(x, o, 1)
        valid = (xs[:, 1] > 0) & ((K <= 2) | (xs[:, 1] > xs[:, 2])) & (xs[:, 0] > xs[:, 1])
        return o[:, 0], o[:, 1], valid

    def csum(mask, vals):
        return np.bincount(item_ci[mask], weights=vals[mask], minlength=n), np.bincount(item_ci[mask], minlength=n).astype(float)

    def rate(mask, vals):
        s, c = csum(mask, vals)
        bt = (W @ s) / np.maximum(W @ c, 1e-9)
        return float(s.sum() / max(c.sum(), 1)), bt

    def e(v, bt):
        lo, hi = A.ci95(bt)
        return {"estimate": v, "ci95": [lo, hi]}

    out = {"B": a.B, "n_items": I, "comparison_models": comp,
           "records_with_probabilities": {m: int(has(m).sum()) for m in sorted(Q)}}

    # ---- 1 depth of misses
    rows = []
    acc = {m: float(np.nanmean(AG.cor[m])) for m in comp}
    terc = pd.qcut(pd.Series(acc), 3, labels=["low", "mid", "high"])

    def depth_row(label, q, miss):
        rk = rank_correct(q)
        _, pr2, pr3, pr4 = pos_probs(q)
        pc = masked(q)[ar, ci_opt]
        r = {"who": label}
        for sname in ("all", "early", "middle", "final"):
            m = miss if sname == "all" else miss & (stage == sname)
            if m.sum() == 0:
                continue
            v2, b2 = rate(m, pr2)
            c2, cb = rate(m, 1 / np.maximum(K - 1, 1))
            if sname == "all":
                r.update({"n_misses": int(m.sum()), "share_rank2": v2, "share_rank2_ci": A.ci95(b2), "chance_rank2": c2,
                          "rank2_minus_chance_ci": A.ci95(b2 - cb), "share_rank3": float(pr3[m].mean()),
                          "share_rank4plus": float(pr4[m].mean()), "mean_rank": float(rk[m].mean()), "mean_K": float(K[m].mean()),
                          "mean_p_correct": float(pc[m].mean())})
            else:
                r[f"share_rank2_{sname}"] = v2
        return r

    for f in F:
        miss = has(f) & (AG.cor[f] == 0)
        rows.append(depth_row(f, Q[f], miss))
    fall = np.all([has(f) for f in F], axis=0)
    qavg = np.where(fall[:, None], np.mean(np.stack([np.nan_to_num(Q[f], nan=0.0) for f in F]), axis=0), np.nan)
    avg_top = np.argmax(masked(qavg), axis=1)
    avg_miss = fall & (avg_top != ci_opt)
    rows.append(depth_row("frontier average", qavg, avg_miss))
    for t in ("low", "mid", "high"):
        ms = [m for m in comp if terc[m] == t]
        # pooled over models: stack as separate model-item rows via repeated rate sums
        s2 = np.zeros(n); sc = np.zeros(n); cnt = np.zeros(n); r3 = r4 = nn = 0; pcs = 0.0; ks = 0.0
        for m in ms:
            if m not in Q:
                continue
            miss = has(m) & (AG.cor[m] == 0)
            _, pr2, pr3, pr4 = pos_probs(Q[m])
            a2, c2_ = csum(miss, pr2)
            ac, _ = csum(miss, 1 / np.maximum(K - 1, 1))
            s2 += a2; sc += ac; cnt += c2_
            r3 += pr3[miss].sum(); r4 += pr4[miss].sum(); nn += miss.sum()
            pcs += masked(Q[m])[ar, ci_opt][miss].sum(); ks += K[miss].sum()
        b2 = (W @ s2) / np.maximum(W @ cnt, 1e-9)
        bc = (W @ sc) / np.maximum(W @ cnt, 1e-9)
        rows.append({"who": f"comparison models, {t} accuracy tercile ({len(ms)})", "n_misses": int(nn), "share_rank2": float(s2.sum() / cnt.sum()),
                     "share_rank2_ci": A.ci95(b2), "chance_rank2": float(sc.sum() / cnt.sum()), "rank2_minus_chance_ci": A.ci95(b2 - bc),
                     "share_rank3": float(r3 / nn), "share_rank4plus": float(r4 / nn), "mean_K": float(ks / nn), "mean_p_correct": float(pcs / nn)})
    DM = pd.DataFrame(rows)
    DM.to_csv(f"{a.out_dir}/depth_misses.csv", index=False)
    out["1_depth_of_misses"] = rows
    print("\n1. When the top answer is wrong, where is the correct option?", flush=True)
    print(DM[["who", "n_misses", "share_rank2", "chance_rank2", "share_rank3", "share_rank4plus", "mean_p_correct", "mean_K"]].round(3).to_string(index=False), flush=True)
    print("   intervals:", json.dumps({r["who"]: {"rank2": r["share_rank2_ci"], "rank2_minus_chance": r["rank2_minus_chance_ci"]} for r in rows}, default=float), flush=True)

    # ---- 2 sharing below the top
    agents = PANEL + FN
    top1, sec, sval = {}, {}, {}
    for m in agents:
        if m in Q:
            top1[m], sec[m], sval[m] = second(Q[m])
    # per item: second-choice counts among panel models, keyed by their (wrong) top choice
    sc_counts = [dict() for _ in range(I)]
    for m in PANEL:
        if m not in Q:
            continue
        hm = has(m) & (AG.cor[m] == 0) & sval[m]
        for t in np.where(hm)[0]:
            sc_counts[t].setdefault(int(top1[m][t]), Counter())[int(sec[m][t])] += 1
    # per item: correlation matrix of full probability vectors among panel models
    pidx = {m: i for i, m in enumerate(PANEL)}
    CORR = np.full((I, len(PANEL), len(PANEL)), np.nan)
    for t in range(I):
        vs, ids = [], []
        for m in PANEL:
            if m in Q and has(m)[t]:
                v = Q[m][t, :K[t]]
                if v.std() > 0:
                    vs.append(v)
                    ids.append(pidx[m])
        if len(vs) >= 2:
            C = np.corrcoef(np.stack(vs))
            CORR[t][np.ix_(ids, ids)] = C

    def vcorr(x, y):
        if x.std() == 0 or y.std() == 0:
            return np.nan
        return float(np.corrcoef(x, y)[0, 1])

    def pair_stats(pa, pb):
        both = has(pa) & has(pb) & (AG.cor[pa] == 0) & (AG.cor[pb] == 0)
        idx = np.where(both)[0]
        sec_rows, cor_rows = [], []
        for t in idx:
            ta, tb = int(top1[pa][t]), int(top1[pb][t])
            if ta == tb and sval[pa][t] and sval[pb][t]:
                cnt = Counter(sc_counts[t].get(ta, Counter()))
                for m, s_ in ((pa, sec[pa][t]), (pb, sec[pb][t])):
                    if m in pidx and has(m)[t] and AG.cor[m][t] == 0 and int(top1[m][t]) == ta and sval[m][t]:
                        cnt[int(s_)] -= 1
                nr = sum(v for v in cnt.values() if v > 0)
                if nr >= 2:
                    null = sum(v * (v - 1) for v in cnt.values() if v > 0) / (nr * (nr - 1))
                    sec_rows.append((t, float(sec[pa][t] == sec[pb][t]), null, float(sec[pa][t] == ci_opt[t])))
            r = vcorr(Q[pa][t, :K[t]], Q[pb][t, :K[t]])
            if not np.isnan(r):
                ex = [pidx[m] for m in (pa, pb) if m in pidx]
                keep = [j for j in range(len(PANEL)) if j not in ex]
                C = CORR[t][np.ix_(keep, keep)]
                iu = np.triu_indices(len(keep), 1)
                base = np.nanmean(C[iu]) if np.isfinite(C[iu]).any() else np.nan
                if not np.isnan(base):
                    cor_rows.append((t, r, base))
        return sec_rows, cor_rows

    lin = lambda x: meta_of(x)["lineage"]  # noqa: E731
    era = lambda x: meta_of(x)["era"]  # noqa: E731
    pairs = [(x, y) for x, y in itertools.combinations(PANEL, 2) if lin(x) != lin(y)]
    prow, PS = [], {}
    for pa, pb in pairs + [(f"{m}@nat", f"{m}@or") for m in TRIO]:
        s_rows, c_rows = pair_stats(pa, pb)
        PS[(pa, pb)] = (s_rows, c_rows)
        prow.append({"model_a": pa, "model_b": pb, "frontier_pair": pa in F and pb in F, "self_pair": pa.split("@")[0] == pb.split("@")[0],
                     "era_a": era(pa), "era_b": era(pb), "n_same_top_evaluable": len(s_rows),
                     "second_same": np.mean([r[1] for r in s_rows]) if s_rows else np.nan,
                     "second_null": np.mean([r[2] for r in s_rows]) if s_rows else np.nan,
                     "second_excess": np.mean([r[1] - r[2] for r in s_rows]) if s_rows else np.nan,
                     "second_is_correct_a": np.mean([r[3] for r in s_rows]) if s_rows else np.nan,
                     "n_double_misses_corr": len(c_rows), "prob_corr": np.mean([r[1] for r in c_rows]) if c_rows else np.nan,
                     "prob_corr_excess": np.mean([r[1] - r[2] for r in c_rows]) if c_rows else np.nan})
    PP = pd.DataFrame(prow)
    PP.to_csv(f"{a.out_dir}/depth_pairs.csv", index=False)

    def group(sel, label):
        """Pair-equal group means with case-bootstrap draws."""
        g = {"group": label, "n_pairs": len(sel)}
        for kind, j in (("second_excess", 0), ("prob_corr_excess", 1)):
            per, draws = [], []
            for p in sel:
                rr = PS[p][j]
                if not rr:
                    continue
                t = np.array([r[0] for r in rr])
                v = np.array([r[1] - r[2] for r in rr])
                s = np.bincount(item_ci[t], weights=v, minlength=n)
                c = np.bincount(item_ci[t], minlength=n).astype(float)
                per.append(v.mean())
                draws.append((W @ s) / np.maximum(W @ c, 1e-9))
            if per:
                g[kind] = float(np.mean(per))
                g[f"{kind}_ci"] = A.ci95(np.nanmean(np.stack(draws), 0))
                g[f"{kind}_draws"] = np.nanmean(np.stack(draws), 0)
        if sel:
            g["second_same"] = float(np.nanmean([PP.set_index(["model_a", "model_b"]).loc[p, "second_same"] for p in sel]))
            g["second_null"] = float(np.nanmean([PP.set_index(["model_a", "model_b"]).loc[p, "second_null"] for p in sel]))
            g["second_is_correct"] = float(np.nanmean([PP.set_index(["model_a", "model_b"]).loc[p, "second_is_correct_a"] for p in sel]))
            g["prob_corr"] = float(np.nanmean([PP.set_index(["model_a", "model_b"]).loc[p, "prob_corr"] for p in sel]))
        return g

    fr_pairs = [p for p in pairs if p[0] in F and p[1] in F]
    o26 = [p for p in pairs if era(p[0]) == "2026" and era(p[1]) == "2026" and not (p[0] in F and p[1] in F)]
    groups = [group(fr_pairs, "frontier pairs (OpenRouter)"), group(o26, "other cross-lineage 2026 pairs"),
              group(pairs, "all cross-lineage pairs"), group([(f"{m}@nat", f"{m}@or") for m in TRIO], "each frontier model with its own rerun")]
    for kind in ("second_excess", "prob_corr_excess"):
        if f"{kind}_draws" in groups[0] and f"{kind}_draws" in groups[1]:
            d = groups[0][f"{kind}_draws"] - groups[1][f"{kind}_draws"]
            groups[0][f"{kind}_minus_other2026"] = groups[0][kind] - groups[1][kind]
            groups[0][f"{kind}_minus_other2026_ci"] = A.ci95(d)
    GG = pd.DataFrame([{k: v for k, v in g.items() if not k.endswith("_draws")} for g in groups])
    GG.to_csv(f"{a.out_dir}/depth_groups.csv", index=False)
    out["2_sharing_below_top"] = GG.to_dict(orient="records")
    print("\n2. Sharing below the top answer (pair-equal means):", flush=True)
    print(GG.round(3).to_string(index=False), flush=True)

    # ---- 3 averaging against voting
    pl_top, pl_cor, pl_ok = CP.plurality(AG, F, cases, items)
    m3 = fall & pl_ok
    soft_cor = (avg_top == ci_opt).astype(float)
    accs = {f: rate(m3, np.nan_to_num(AG.cor[f]))[0] for f in F}
    best = max(accs, key=accs.get)
    v_soft, b_soft = rate(m3, soft_cor)
    v_pl, b_pl = rate(m3, np.nan_to_num(pl_cor))
    v_best, b_best = rate(m3, np.nan_to_num(AG.cor[best]))
    cs_ = [rate(m3, np.nan_to_num(AG.cor[f]))[1] for f in F]
    p = [accs[f] for f in F]
    indep = p[0] * p[1] + p[0] * p[2] + p[1] * p[2] - 2 * p[0] * p[1] * p[2]
    indep_b = cs_[0] * cs_[1] + cs_[0] * cs_[2] + cs_[1] * cs_[2] - 2 * cs_[0] * cs_[1] * cs_[2]
    sv = {"n_items": int(m3.sum()), "best_member": best, "best_member_acc": e(v_best, b_best), "plurality_acc": e(v_pl, b_pl), "soft_vote_acc": e(v_soft, b_soft),
          "soft_minus_plurality": e(v_soft - v_pl, b_soft - b_pl), "soft_minus_best": e(v_soft - v_best, b_soft - b_best),
          "independent_majority": indep, "soft_minus_independent": e(v_soft - indep, b_soft - indep_b),
          "soft_rescues_plurality_errors": int(((pl_cor == 0) & (soft_cor == 1) & m3).sum()),
          "soft_loses_plurality_hits": int(((pl_cor == 1) & (soft_cor == 0) & m3).sum()),
          "frontier_average_misses_correct_at_rank2": float(pos_probs(qavg)[1][avg_miss].mean())}
    json.dump(sv, open(f"{a.out_dir}/depth_softvote.json", "w"), indent=1, default=float)
    out["3_frontier_soft_vote"] = sv
    print("\n3. Frontier trio, averaging against voting:", json.dumps(sv, indent=1, default=float), flush=True)

    # triples: soft vote across all three-lineage triples
    trip = [t for t in itertools.combinations(PANEL, 3) if len({lin(x) for x in t}) == 3 and all(x in Q for x in t)]
    keys_ = ["n", "c0", "c1", "c2", "soft", "plur"]
    S = {k: np.zeros((n, len(trip))) for k in keys_}
    trows = []
    for j, t in enumerate(trip):
        ok = np.all([has(x) & ~np.isnan(AG.cor[x]) for x in t], axis=0)
        ids = np.where(ok)[0]
        cor = np.stack([AG.cor[x][ids] for x in t])
        o = np.argsort(-cor.mean(1))
        cor = cor[o]
        tt = [t[i] for i in o]
        qa = masked(np.mean(np.stack([Q[x] for x in tt]), 0))[ids]
        soft = (np.argmax(qa, 1) == ci_opt[ids]).astype(float)
        tops = np.stack([AG.top[x][ids] for x in tt])
        plur = np.zeros(len(ids))
        for k in range(len(ids)):
            oo, mm = Counter(tops[:, k]).most_common(1)[0]
            plur[k] = float(oo == cases[items[ids[k]][0]]["correct"]) if mm >= 2 else cor[0, k]
        vals = {"n": np.ones(len(ids)), "c0": cor[0], "c1": cor[1], "c2": cor[2], "soft": soft, "plur": plur}
        for k in keys_:
            S[k][:, j] = np.bincount(item_ci[ids], weights=vals[k], minlength=n)
        pp = cor.mean(1)
        ind = pp[0] * pp[1] + pp[0] * pp[2] + pp[1] * pp[2] - 2 * pp.prod()
        trows.append({"models": "|".join(tt), "frontier_triple": set(tt) == set(F), "n_items": int(len(ids)), "mean_acc": pp.mean(),
                      "plurality_acc": plur.mean(), "soft_acc": soft.mean(), "indep": ind,
                      "soft_gain_vs_mean": soft.mean() - pp.mean(), "soft_minus_indep": soft.mean() - ind, "plur_minus_indep": plur.mean() - ind,
                      "soft_minus_plur": soft.mean() - plur.mean()})
    T = pd.DataFrame(trows)
    T.to_csv(f"{a.out_dir}/depth_triples.csv", index=False)
    D = {k: W @ S[k] for k in keys_}
    nn_ = np.maximum(D["n"], 1e-9)
    c = [D[f"c{i}"] / nn_ for i in range(3)]
    mean_b = (c[0] + c[1] + c[2]) / 3
    ind_b = c[0] * c[1] + c[0] * c[2] + c[1] * c[2] - 2 * c[0] * c[1] * c[2]
    soft_b, plur_b = D["soft"] / nn_, D["plur"] / nn_

    def slope_b(x, y):
        xm, ym = x - x.mean(1, keepdims=True), y - y.mean(1, keepdims=True)
        return (xm * ym).sum(1) / (xm * xm).sum(1)

    comp_t = ~T.frontier_triple.values
    tri = {"n_triples": int(len(T))}
    for name, yv, yb in (("soft_minus_indep", T.soft_minus_indep, soft_b - ind_b), ("plur_minus_indep", T.plur_minus_indep, plur_b - ind_b),
                         ("soft_minus_plur", T.soft_minus_plur, soft_b - plur_b), ("soft_gain_vs_mean", T.soft_gain_vs_mean, soft_b - mean_b)):
        b = float(np.polyfit(T.mean_acc, yv, 1)[0])
        tri[f"slope_{name}"] = e(b, slope_b(mean_b, yb))
    q5 = pd.qcut(T.mean_acc[comp_t], 5, labels=False)
    binrows = []
    for k in range(5):
        jj = np.where(comp_t)[0][q5.values == k]
        binrows.append({"quintile": k + 1, "n": int(len(jj)), "mean_acc": float(T.mean_acc.values[jj].mean()),
                        "plur_minus_indep": float(T.plur_minus_indep.values[jj].mean()), "soft_minus_indep": float(T.soft_minus_indep.values[jj].mean()),
                        "soft_minus_indep_ci": A.ci95(np.mean((soft_b - ind_b)[:, jj], 1)), "soft_minus_plur": float(T.soft_minus_plur.values[jj].mean())})
    tri["by_quintile"] = binrows
    fr = T[T.frontier_triple]
    tri["frontier_triple"] = fr.iloc[0].to_dict() if len(fr) else None
    out["3_triples_soft_vote"] = tri
    print("\n   Triples, soft vote:", json.dumps({k: v for k, v in tri.items() if k != "frontier_triple"}, indent=1, default=float), flush=True)

    # ---- 4 top-2 rescue
    pw = pl_ok & (pl_cor == 0)
    t2rows, xs, ys = [], [], []
    pooled = {s: [np.zeros(n), np.zeros(n), np.zeros(n)] for s in ("all", "early", "middle", "final")}
    for m in comp:
        if m not in Q:
            continue
        mk = pw & has(m)
        p1_, p2_, _, _ = pos_probs(Q[m])
        in2 = p1_ + p2_
        v, b = rate(mk, in2)
        ch, chb = rate(mk, np.minimum(2 / K, 1.0))
        t1, t1b = rate(has(m) & ~np.isnan(AG.cor[m]), np.nan_to_num(AG.cor[m]))
        t2rows.append({"model": m, "acc_top1": t1, "n": int(mk.sum()), "top2_rescue": v, "chance_2_over_K": ch, "minus_chance": v - ch,
                       "minus_chance_ci": A.ci95(b - chb)})
        xs.append(t1b)
        ys.append(b)
        for sname in pooled:
            mm = mk if sname == "all" else mk & (stage == sname)
            s1, c1 = csum(mm, in2)
            s2, _ = csum(mm, np.minimum(2 / K, 1.0))
            pooled[sname][0] += s1
            pooled[sname][1] += s2
            pooled[sname][2] += c1
    T2 = pd.DataFrame(t2rows).sort_values("minus_chance", ascending=False)
    T2.to_csv(f"{a.out_dir}/depth_top2.csv", index=False)
    sl = float(np.polyfit(T2.acc_top1, T2.top2_rescue, 1)[0])
    slb = slope_b(np.stack(xs, 1), np.stack(ys, 1))
    pooled_rows = []
    for sname, (s1, s2, c1) in pooled.items():
        den = np.maximum(W @ c1, 1e-9)
        pooled_rows.append({"stage": sname, "model_item_pairs": int(c1.sum()), "top2_rescue": float(s1.sum() / c1.sum()), "chance": float(s2.sum() / c1.sum()),
                            "minus_chance": float((s1.sum() - s2.sum()) / c1.sum()), "ci": A.ci95((W @ s1 - W @ s2) / den)})
    out["4_top2_rescue"] = {"slope_on_top1_accuracy": e(sl, slb), "pooled": pooled_rows, "models": T2.to_dict(orient="records")}
    print("\n4. Top-2 rescue of frontier plurality errors:", flush=True)
    print(T2.round(3).to_string(index=False), flush=True)
    print("   pooled:", json.dumps(pooled_rows, default=float), flush=True)
    print(f"   slope on top-1 accuracy {sl:.3f} {A.ci95(slb)}", flush=True)

    json.dump(out, open(f"{a.out_dir}/depth_summary.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
        lab = [r["who"].replace("@or", "").replace("comparison models, ", "") for r in rows]
        x = np.arange(len(rows))
        r2 = [r["share_rank2"] for r in rows]
        r3 = [r["share_rank3"] for r in rows]
        r4 = [r["share_rank4plus"] for r in rows]
        ax[0].bar(x, r2, label="correct option ranked 2nd", color="#4c72b0")
        ax[0].bar(x, r3, bottom=r2, label="3rd", color="#8da0cb")
        ax[0].bar(x, r4, bottom=np.array(r2) + np.array(r3), label="4th or lower", color="#d0d7ea")
        ax[0].scatter(x, [r["chance_rank2"] for r in rows], marker="_", s=400, color="k", label="chance of 2nd, 1/(K-1)", zorder=5)
        ax[0].set_xticks(x)
        ax[0].set_xticklabels(lab, rotation=30, ha="right", fontsize=7)
        ax[0].set_ylabel("Share of top-1 misses")
        ax[0].set_title("Where the correct option sits when the top answer is wrong", fontsize=10)
        ax[0].legend(fontsize=7)
        B5 = pd.DataFrame(binrows)
        ax[1].plot(B5.mean_acc, B5.plur_minus_indep, "o-", label="plurality vote")
        ax[1].plot(B5.mean_acc, B5.soft_minus_indep, "s-", label="probability average")
        if len(fr):
            ax[1].scatter(fr.mean_acc, fr.plur_minus_indep, marker="*", s=200, color="#1f77b4", edgecolor="k", zorder=5, label="frontier, vote")
            ax[1].scatter(fr.mean_acc, fr.soft_minus_indep, marker="*", s=200, color="#ff7f0e", edgecolor="k", zorder=5, label="frontier, average")
        ax[1].axhline(0, color="grey", lw=0.6)
        ax[1].set_xlabel("Mean member top-1 accuracy (quintiles of triples)")
        ax[1].set_ylabel("Panel accuracy minus independent majority")
        ax[1].set_title("Averaging against voting across triples", fontsize=10)
        ax[1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(f"{a.out_dir}/fig_depth.png", dpi=150)
    except Exception as ex:
        print("figure skipped:", ex, flush=True)


if __name__ == "__main__":
    main()
