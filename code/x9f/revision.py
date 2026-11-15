"""Analyses requested by Review 1 of the monoculture manuscript (version x9f; no model calls). Added 6 November 2026.
Exploratory; nothing here touches the registered analysis. Jev is excluded.

Sections follow the review's comment numbers.
  0  Step reconciliation (300 cases x 7 nominal steps vs 2,070 analysed), missing calls, ties, top-only fallbacks.
  1  Directional rescue for the six ordered frontier pairs; joint and agreement-conditioned error; oracle versus a
     refer-on-disagreement rule; the best single model against plurality and unanimity panels; every comparison model
     as a second reader to each frontier model.
  2  Shared "not listed" versus shared named distractors; a named-only sensitivity with its null recomputed on the same
     eligible events; early, middle and final disclosure separately.
  3  The reference population: per-pair counts of cases, double misses, evaluable double misses and reference-pool
     sizes; pair-equal and item-weighted means; the null under four reference panels (all other models; the 26
     comparison models only, which is the same panel for native and OpenRouter frontier rows; one representative per
     lineage; capability-matched models); native and OpenRouter rows under one null with paired case-bootstrap
     differences.
  4  Gradient robustness: cross-lab frontier pairs only; a common item mask; the comparison-panel null; standardised
     over disclosure stage and item difficulty; era and lineage fixed effects; within-era slopes; leave-one-lineage-out.
  5  Self-pairs with intervals; self versus cross on a common set where all four runs missed; rank stability of the
     frontier triple under case resampling.

Null for a pair (a, b) on an item both missed: among the reference panel's missers of that item, excluding a and b
if they belong to the panel, the probability that two random missers share an option, sum_o c_o (c_o - 1) /
(n (n - 1)); items with n < 2 are not evaluable. Ties in a model's probabilities resolve to the first option in the
case's option order (as analyze2.score). In every bootstrap resample the 300 cases are reweighted (A.boot_weights);
item-level nulls and memberships are held at their full-data values, and no model is refitted.

  python revision.py --cases CASES --native Q2_MAIN --openrouter G2G_MAIN --gen G2_MAIN --slate slate.json --out-dir OUT [--B 2000]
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
for _p in (_h, os.path.join(_h, "..", "x9"), os.path.join(_h, "..", "x7")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import analyze2 as A  # noqa: E402
import generations as G  # noqa: E402

TRIO = list(G.FRONTIER)
STAGE = {"1": "early", "2": "early", "3": "early", "4": "middle", "6": "middle", "8": "middle", "final": "final"}


def load(path, cases, keep):
    ok, final = A.latest_ok(path)
    rows = []
    for (m, cid, st), r in ok.items():
        if cid not in cases or m not in keep or m in G.EXCLUDE or st == "0":
            continue
        case = cases[cid]
        if r.get("probs"):
            s = A.score(r["probs"], case)
            q = s["q"]
            rows.append({"model": m, "case_id": cid, "step": st, "top": s["top"], "tie": int((q == q.max()).sum() > 1), "fallback": 0})
        elif r.get("top_key") is not None:
            rows.append({"model": m, "case_id": cid, "step": st, "top": r["top_key"], "tie": 0, "fallback": 1})
    nfinal = Counter(m for (m, cid, st) in final if cid in cases and st != "0" and m in keep)
    return pd.DataFrame(rows), nfinal


class Agents:
    """Rows of (top option, correct flag) over the common item list, one per agent (a model in one run)."""

    def __init__(self, items, cases):
        self.items, self.cases = items, cases
        self.ix = {t: i for i, t in enumerate(items)}
        self.top, self.cor = {}, {}

    def add(self, name, df):
        I = len(self.items)
        top = np.full(I, None, dtype=object)
        cor = np.full(I, np.nan)
        for r in df.itertuples():
            j = self.ix.get((r.case_id, r.step))
            if j is not None:
                top[j] = r.top
                cor[j] = float(r.top == self.cases[r.case_id]["correct"])
        self.top[name], self.cor[name] = top, cor

    def wrong(self, name, named_only=False):
        w = self.cor[name] == 0
        if named_only:
            w = w & np.array([t is not None and self.cases[c]["options"].get(t) != A.NOT_LISTED for t, (c, _) in zip(self.top[name], self.items)])
        return w


def panel_counts(AG, members, named_only=False):
    """Per item: Counter of wrong options among panel missers."""
    I = len(AG.items)
    cnt = [Counter() for _ in range(I)]
    for m in members:
        w = AG.wrong(m, named_only)
        tp = AG.top[m]
        for t in np.where(w)[0]:
            cnt[t][tp[t]] += 1
    return cnt


def pair_items(AG, a, b, panel, cnt, named_only=False, mask=None):
    """Items both missed; per evaluable item: same (0/1), null; plus counts."""
    wa, wb = AG.wrong(a, named_only), AG.wrong(b, named_only)
    both = wa & wb
    if mask is not None:
        both = both & mask
    idx = np.where(both)[0]
    keep, same, null, pool = [], [], [], []
    ta, tb = AG.top[a], AG.top[b]
    for t in idx:
        c = cnt[t]
        n = sum(c.values())
        S = sum(v * (v - 1) for v in c.values())
        oa, ob = ta[t], tb[t]
        if a in panel:
            S -= 2 * (c[oa] - 1)
            n -= 1
        if b in panel:
            cb = c[ob] - (1 if (a in panel and oa == ob) else 0)
            S -= 2 * (cb - 1)
            n -= 1
        if n >= 2:
            keep.append(t)
            same.append(float(oa == ob))
            null.append(S / (n * (n - 1)))
            pool.append(n)
    return {"idx": np.array(keep, dtype=int), "same": np.array(same), "null": np.array(null), "pool": np.array(pool),
            "n_double": int(len(idx))}


class Boot:
    def __init__(self, W, item_ci):
        self.W, self.ci = W, item_ci

    def wmean(self, idx, vals):
        if len(idx) == 0:
            return np.full(self.W.shape[0], np.nan)
        w = self.W[:, self.ci[idx]]
        return (w * vals[None, :]).sum(1) / np.maximum(w.sum(1), 1e-12)

    def wsum(self, idx, vals):
        w = self.W[:, self.ci[idx]]
        return (w * vals[None, :]).sum(1), w.sum(1)


def est(v, bt):
    lo, hi = A.ci95(bt)
    return {"estimate": float(v), "ci95": [lo, hi]}


def group(BT, pairs_res):
    """Pair-equal and item-weighted excess for a list of pair results, with bootstrap draws."""
    pe = [r for r in pairs_res if len(r["idx"])]
    if not pe:
        return None, None, None
    pmeans = [float((r["same"] - r["null"]).mean()) for r in pe]
    pdraws = np.nanmean(np.stack([BT.wmean(r["idx"], r["same"] - r["null"]) for r in pe]), axis=0)
    num = sum(float((r["same"] - r["null"]).sum()) for r in pe)
    den = sum(len(r["idx"]) for r in pe)
    s_tot, w_tot = 0, 0
    for r in pe:
        s, w = BT.wsum(r["idx"], r["same"] - r["null"])
        s_tot, w_tot = s_tot + s, w_tot + w
    idraws = s_tot / w_tot
    out = {"n_pairs": len(pe), "pair_equal": est(np.mean(pmeans), pdraws), "item_weighted": est(num / den, idraws),
           "observed_same_rate": float(np.mean([r["same"].mean() for r in pe])), "null_rate": float(np.mean([r["null"].mean() for r in pe])),
           "evaluable_double_misses": int(den)}
    return out, pdraws, idraws


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--native", required=True)
    ap.add_argument("--openrouter", required=True)
    ap.add_argument("--gen", required=True)
    ap.add_argument("--slate", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--min-coverage", type=float, default=0.8)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    out = {}

    cases, order = A.load_cases(a.cases)
    n = len(order)
    meta = dict(G.FRONTIER)
    for e in json.load(open(a.slate)):
        meta[e["label"]] = {"era": str(e["era"]), "lineage": e["lineage"], "base": e.get("base"), "label": e["label"]}
    comp_all = [m for m in meta if m not in G.FRONTIER]
    Dn, fn_ = load(a.native, cases, set(TRIO))
    Do, fo_ = load(a.openrouter, cases, set(TRIO))
    Dg, fg_ = load(a.gen, cases, set(comp_all))

    # ---- 0 reconciliation
    items = [(c, s) for c in order for s in cases[c]["steps"] if s != "0"]
    steps_per_case = Counter(len(cases[c]["steps"]) - 1 for c in order)
    I = len(items)
    rec = {"cases": n, "nominal_case_steps": n * 7, "presented_case_steps": I,
           "cases_by_number_of_steps": {str(k): v for k, v in sorted(steps_per_case.items())},
           "explanation": "a case with fewer sentences than a step's count is not presented at that step (the final step is the full presentation), so 300 x 7 nominal steps less the steps a short case does not reach"}
    cov = {}
    for tag, D, fn in (("native", Dn, fn_), ("openrouter", Do, fo_), ("comparison", Dg, fg_)):
        for m, g in D.groupby("model"):
            cov[f"{m} ({tag})"] = {"records": int(len(g)), "missing": int(I - len(g)), "final_failures": int(fn.get(m, 0)),
                                   "ties_resolved_by_option_order": int(g.tie.sum()), "top_only_fallback": int(g.fallback.sum())}
    rec["per_model"] = cov
    out["0_reconciliation"] = rec
    print(json.dumps({k: v for k, v in rec.items() if k != "per_model"}, indent=1), flush=True)

    AG = Agents(items, cases)
    for m in TRIO:
        AG.add(f"{m}@nat", Dn[Dn.model == m])
        AG.add(f"{m}@or", Do[Do.model == m])
    comp = []
    for m in comp_all:
        g = Dg[Dg.model == m]
        if len(g) / I >= a.min_coverage:
            AG.add(m, g)
            comp.append(m)
    F = [f"{m}@or" for m in TRIO]
    FN = [f"{m}@nat" for m in TRIO]
    base_of = lambda x: x.split("@")[0]  # noqa: E731
    lin = lambda x: meta[base_of(x)]["lineage"]  # noqa: E731
    era = lambda x: meta[base_of(x)]["era"]  # noqa: E731
    acc = {x: float(np.nanmean(AG.cor[x])) for x in AG.top}
    item_ci = np.array([order.index(c) for c, _ in items])
    W = A.boot_weights(n, a.B)
    BT = Boot(W, item_ci)
    accb = {}
    for x in AG.top:
        ok = ~np.isnan(AG.cor[x])
        accb[x] = BT.wmean(np.where(ok)[0], AG.cor[x][ok])
    stage = np.array([STAGE[s] for _, s in items])
    print(f"{I} items; comparison models with coverage: {len(comp)}", flush=True)

    # ---- 1 directional rescue
    rows = []
    common3 = np.all([~np.isnan(AG.cor[x]) for x in F], axis=0)
    for x, y in itertools.permutations(F, 2):
        ok = ~np.isnan(AG.cor[x]) & ~np.isnan(AG.cor[y])
        miss = np.where(ok & (AG.cor[x] == 0))[0]
        rescue = (AG.cor[y][miss] == 1).astype(float)
        repeat = np.array([float(AG.top[y][t] == AG.top[x][t]) for t in miss])
        other = 1 - rescue - repeat
        allok = np.where(ok)[0]
        joint = ((AG.cor[x][allok] == 0) & (AG.cor[y][allok] == 0)).astype(float)
        joint_same = np.array([float(AG.cor[x][t] == 0 and AG.cor[y][t] == 0 and AG.top[x][t] == AG.top[y][t]) for t in allok])
        agree = np.array([AG.top[x][t] == AG.top[y][t] for t in allok])
        err_if_agree = (AG.cor[x][allok][agree] == 0).astype(float)
        refer = (~agree).astype(float)
        row = {"first": base_of(x), "second": base_of(y), "n_items": int(len(allok)), "first_misses": int(len(miss)),
               "second_correct_n": int(rescue.sum()), "second_repeats_wrong_n": int(repeat.sum()), "second_other_wrong_n": int(other.sum())}
        for k, v, ids in (("second_correct", rescue, miss), ("second_repeats_wrong", repeat, miss), ("second_other_wrong", other, miss),
                          ("joint_error", joint, allok), ("joint_same_wrong", joint_same, allok),
                          ("error_when_agree", err_if_agree, allok[agree]), ("referral_if_disagree", refer, allok)):
            e = est(v.mean(), BT.wmean(ids, v))
            row[k], row[f"{k}_lo"], row[f"{k}_hi"] = e["estimate"], e["ci95"][0], e["ci95"][1]
        row["undetected_error_refer_rule"] = float((agree & (AG.cor[x][allok] == 0)).mean())
        rows.append(row)
    R1 = pd.DataFrame(rows)
    R1.to_csv(f"{a.out_dir}/c1_directional_rescue.csv", index=False)
    # panels on the common trio mask
    ids = np.where(common3)[0]
    accs = {x: float(AG.cor[x][ids].mean()) for x in F}
    best = max(accs, key=accs.get)
    tops = np.stack([AG.top[x][ids] for x in F])
    corr = np.stack([AG.cor[x][ids] for x in F])
    plural_cor, unan, cases_ok = [], [], []
    for k in range(len(ids)):
        c = Counter(tops[:, k])
        o, cnt = c.most_common(1)[0]
        choice = o if cnt >= 2 else AG.top[best][ids[k]]
        plural_cor.append(float(choice == cases[items[ids[k]][0]]["correct"]))
        unan.append(cnt == 3)
    plural_cor, unan = np.array(plural_cor), np.array(unan)
    bc = AG.cor[best][ids]
    panel = {"common_items": int(len(ids)), "best_single_model": base_of(best),
             "best_single_accuracy": est(bc.mean(), BT.wmean(ids, bc)),
             "plurality_accuracy": est(plural_cor.mean(), BT.wmean(ids, plural_cor)),
             "plurality_minus_best": est(plural_cor.mean() - bc.mean(), BT.wmean(ids, plural_cor - bc)),
             "unanimity_refer_rule": {
                 "referral_rate": est((~unan).mean(), BT.wmean(ids, (~unan).astype(float))),
                 "undetected_error_rate": est((unan & (bc == 0)).mean(), BT.wmean(ids, (unan & (bc == 0)).astype(float))),
                 "error_among_accepted": est(float((bc[unan] == 0).mean()), BT.wmean(ids[unan], (bc[unan] == 0).astype(float))),
                 "share_of_best_model_errors_referred": est(float((~unan[bc == 0]).mean()), BT.wmean(ids[bc == 0], (~unan[bc == 0]).astype(float))),
                 "oracle_rescue_of_best_errors": est(float((corr[:, bc == 0].max(0) == 1).mean()), BT.wmean(ids[bc == 0], (corr[:, bc == 0].max(0) == 1).astype(float)))}}
    out["1_panel_rules"] = panel
    # every comparison model as second reader to each frontier model
    rows = []
    for x in F:
        for y in comp:
            ok = ~np.isnan(AG.cor[x]) & ~np.isnan(AG.cor[y])
            allok = np.where(ok)[0]
            miss = np.where(ok & (AG.cor[x] == 0))[0]
            agree = np.array([AG.top[x][t] == AG.top[y][t] for t in allok])
            rows.append({"first": base_of(x), "second": y, "second_era": era(y), "second_accuracy": acc[y], "same_lineage": lin(x) == lin(y),
                         "first_misses": int(len(miss)),
                         "rescue_rate": float((AG.cor[y][miss] == 1).mean()),
                         "flag_rate_on_first_errors": float(np.mean([AG.top[y][t] != AG.top[x][t] for t in miss])),
                         "referral_rate": float((~agree).mean()),
                         "undetected_error_rate": float((agree & (AG.cor[x][allok] == 0)).mean())})
    for x, y in itertools.permutations(F, 2):
        ok = ~np.isnan(AG.cor[x]) & ~np.isnan(AG.cor[y])
        allok = np.where(ok)[0]
        miss = np.where(ok & (AG.cor[x] == 0))[0]
        agree = np.array([AG.top[x][t] == AG.top[y][t] for t in allok])
        rows.append({"first": base_of(x), "second": base_of(y), "second_era": "2026 frontier", "second_accuracy": acc[y], "same_lineage": False,
                     "first_misses": int(len(miss)), "rescue_rate": float((AG.cor[y][miss] == 1).mean()),
                     "flag_rate_on_first_errors": float(np.mean([AG.top[y][t] != AG.top[x][t] for t in miss])),
                     "referral_rate": float((~agree).mean()), "undetected_error_rate": float((agree & (AG.cor[x][allok] == 0)).mean())})
    SR = pd.DataFrame(rows)
    SR.to_csv(f"{a.out_dir}/c1_second_readers.csv", index=False)
    out["1_second_reader_summary"] = SR.groupby("second_era")[["rescue_rate", "flag_rate_on_first_errors", "referral_rate", "undetected_error_rate"]].mean().round(4).to_dict(orient="index")
    print("\n1. Directional rescue (OpenRouter records):", flush=True)
    print(R1[["first", "second", "first_misses", "second_correct", "second_repeats_wrong", "second_other_wrong", "joint_error", "error_when_agree", "referral_if_disagree", "undetected_error_refer_rule"]].round(3).to_string(index=False), flush=True)
    print(json.dumps(panel, indent=1, default=float), flush=True)
    print(pd.DataFrame(out["1_second_reader_summary"]).T.to_string(), flush=True)

    # ---- panels and pair machinery
    panels = {"all_other_models": comp + F, "comparison_26": comp}
    rep = {}
    for m in comp:
        if lin(m) not in rep or acc[m] > acc[rep[lin(m)]]:
            rep[lin(m)] = m
    panels["one_per_lineage"] = list(rep.values())
    cut = float(np.percentile([acc[m] for m in comp], 67))
    panels["capability_matched"] = [m for m in comp if acc[m] >= cut]  # top third of comparison models by accuracy
    counts = {k: panel_counts(AG, v) for k, v in panels.items()}
    counts_named = {k: panel_counts(AG, v, named_only=True) for k, v in panels.items() if k in ("all_other_models", "comparison_26")}
    out["3_panels"] = {k: v for k, v in panels.items()}

    def pairs_for(lst):
        return list(itertools.combinations(lst, 2))

    other26 = [(x, y) for x, y in itertools.combinations([m for m in comp if era(m) == "2026"] + F, 2)
               if lin(x) != lin(y) and not (x in F and y in F)]
    trio_or, trio_nat = pairs_for(F), pairs_for(FN)

    # ---- 3 reference population, panels, native vs OpenRouter
    rows, pdraw = [], {}
    for pname, members in panels.items():
        cnt = counts[pname]
        res_or = [pair_items(AG, x, y, members, cnt) for x, y in trio_or]
        res_nat = [pair_items(AG, x, y, members, cnt) for x, y in trio_nat]
        res_o26 = [pair_items(AG, x, y, members, cnt) for x, y in other26]
        g_or, pd_or, id_or = group(BT, res_or)
        g_nat, pd_nat, id_nat = group(BT, res_nat)
        g_o26, pd_o26, id_o26 = group(BT, res_o26)
        pdraw[pname] = (pd_or, pd_nat, pd_o26)
        if g_or is None or g_nat is None or g_o26 is None:
            rows.append({"panel": pname, "group": "not evaluable (too few reference missers)"})
            continue
        for lab, g in (("frontier, OpenRouter", g_or), ("frontier, native", g_nat), ("other 2026 cross-lab", g_o26)):
            rows.append({"panel": pname, "group": lab, "n_pairs": g["n_pairs"], "evaluable": g["evaluable_double_misses"],
                         "observed": g["observed_same_rate"], "null": g["null_rate"],
                         "pair_equal": g["pair_equal"]["estimate"], "pe_lo": g["pair_equal"]["ci95"][0], "pe_hi": g["pair_equal"]["ci95"][1],
                         "item_weighted": g["item_weighted"]["estimate"], "iw_lo": g["item_weighted"]["ci95"][0], "iw_hi": g["item_weighted"]["ci95"][1]})
        for lab, d1, d2, v1, v2 in (("OpenRouter frontier minus other 2026", pd_or, pd_o26, g_or, g_o26),
                                     ("native frontier minus other 2026", pd_nat, pd_o26, g_nat, g_o26),
                                     ("native minus OpenRouter frontier", pd_nat, pd_or, g_nat, g_or)):
            e = est(v1["pair_equal"]["estimate"] - v2["pair_equal"]["estimate"], d1 - d2)
            rows.append({"panel": pname, "group": lab, "pair_equal": e["estimate"], "pe_lo": e["ci95"][0], "pe_hi": e["ci95"][1]})
        if pname == "all_other_models":
            per = []
            for (x, y), r in zip(trio_or + trio_nat, res_or + res_nat):
                per.append({"pair": f"{x} | {y}", "distinct_cases": int(len(set(item_ci[r["idx"]]))), "double_misses": r["n_double"],
                            "evaluable": int(len(r["idx"])), "pool_mean": float(r["pool"].mean()), "pool_median": float(np.median(r["pool"])),
                            "pool_min": int(r["pool"].min()), "excess": float((r["same"] - r["null"]).mean())})
            pd.DataFrame(per).to_csv(f"{a.out_dir}/c3_pair_counts.csv", index=False)
            out["3_pair_counts"] = per
    P3 = pd.DataFrame(rows)
    P3.to_csv(f"{a.out_dir}/c3_panels.csv", index=False)
    print("\n3. Reference panels (pair-equal and item-weighted excess):", flush=True)
    print(P3.round(3).to_string(index=False), flush=True)

    # ---- 2 not listed versus named, and by disclosure stage
    rows = []
    for x, y in trio_or + other26:
        ok = (AG.cor[x] == 0) & (AG.cor[y] == 0)
        idx = np.where(ok)[0]
        nl_both = sum(1 for t in idx if AG.top[x][t] == AG.top[y][t] and cases[items[t][0]]["options"].get(AG.top[x][t]) == A.NOT_LISTED)
        named_same = sum(1 for t in idx if AG.top[x][t] == AG.top[y][t] and cases[items[t][0]]["options"].get(AG.top[x][t]) != A.NOT_LISTED)
        rows.append({"pair": f"{x} | {y}", "frontier": x in F and y in F, "double_misses": int(len(idx)),
                     "shared_not_listed": nl_both, "shared_named": named_same, "different": int(len(idx) - nl_both - named_same)})
    pd.DataFrame(rows).to_csv(f"{a.out_dir}/c2_event_types.csv", index=False)
    ev = pd.DataFrame(rows).groupby("frontier")[["double_misses", "shared_not_listed", "shared_named", "different"]].sum()
    out["2_event_types"] = ev.to_dict(orient="index")
    rows = []
    for variant, named in (("all wrong options", False), ("named diagnoses only", True)):
        for pname in ("all_other_models", "comparison_26"):
            cnt = counts_named[pname] if named else counts[pname]
            for sg in ("all", "early", "middle", "final"):
                mask = None if sg == "all" else (stage == sg)
                g_f, d_f, _ = group(BT, [pair_items(AG, x, y, panels[pname], cnt, named, mask) for x, y in trio_or])
                g_o, d_o, _ = group(BT, [pair_items(AG, x, y, panels[pname], cnt, named, mask) for x, y in other26])
                e = est(g_f["pair_equal"]["estimate"] - g_o["pair_equal"]["estimate"], d_f - d_o)
                rows.append({"variant": variant, "panel": pname, "stage": sg,
                             "frontier_evaluable": g_f["evaluable_double_misses"], "frontier_observed": g_f["observed_same_rate"], "frontier_null": g_f["null_rate"],
                             "frontier_excess": g_f["pair_equal"]["estimate"], "f_lo": g_f["pair_equal"]["ci95"][0], "f_hi": g_f["pair_equal"]["ci95"][1],
                             "other2026_excess": g_o["pair_equal"]["estimate"], "o_lo": g_o["pair_equal"]["ci95"][0], "o_hi": g_o["pair_equal"]["ci95"][1],
                             "difference": e["estimate"], "d_lo": e["ci95"][0], "d_hi": e["ci95"][1]})
    P2 = pd.DataFrame(rows)
    P2.to_csv(f"{a.out_dir}/c2_named_and_stage.csv", index=False)
    print("\n2. Event types:", json.dumps(out["2_event_types"], indent=1), flush=True)
    print(P2.round(3).to_string(index=False), flush=True)

    # ---- 4 gradient robustness
    allm = comp + F
    itemacc = np.nanmean(np.stack([AG.cor[x] for x in allm]), axis=0)
    dterc = pd.qcut(itemacc, 3, labels=False, duplicates="drop")
    common_all = np.all([~np.isnan(AG.cor[x]) for x in allm], axis=0)
    strata = np.array([f"{s}|{d}" for s, d in zip(stage, dterc)])

    def model_pairs(m, cross_only):
        return [f for f in F if not (cross_only and lin(f) == lin(m))]

    def gradient_data(pname="all_other_models", cross_only=False, mask=None, standardise=False):
        cnt = counts[pname]
        xs, ys, xb, yb, names = [], [], [], [], []
        pooled = Counter()
        per = {}
        for m in comp:
            res = [pair_items(AG, m, f, panels[pname], cnt, mask=mask) for f in model_pairs(m, cross_only)]
            res = [r for r in res if len(r["idx"])]
            if not res:
                continue
            per[m] = res
            for r in res:
                pooled.update(strata[r["idx"]])
        tot = sum(pooled.values())
        wts = {k: v / tot for k, v in pooled.items()}
        for m, res in per.items():
            okm = ~np.isnan(AG.cor[m]) if mask is None else (~np.isnan(AG.cor[m]) & mask)
            xi = np.where(okm)[0]
            x_est, x_bt = float(AG.cor[m][xi].mean()), BT.wmean(xi, AG.cor[m][xi])
            if not standardise:
                y_est = float(np.mean([(r["same"] - r["null"]).mean() for r in res]))
                y_bt = np.nanmean(np.stack([BT.wmean(r["idx"], r["same"] - r["null"]) for r in res]), axis=0)
            else:
                idx = np.concatenate([r["idx"] for r in res])
                ex = np.concatenate([r["same"] - r["null"] for r in res])
                st = strata[idx]
                y_est, y_bt, wsum = 0.0, 0.0, 0.0
                for k, wk in wts.items():
                    sel = st == k
                    if sel.any():
                        y_est += wk * ex[sel].mean()
                        y_bt = y_bt + wk * BT.wmean(idx[sel], ex[sel])
                        wsum += wk
                y_est, y_bt = y_est / wsum, y_bt / wsum
            xs.append(x_est); ys.append(y_est); xb.append(x_bt); yb.append(y_bt); names.append(m)
        return np.array(xs), np.array(ys), np.stack(xb), np.stack(yb), names

    def slope_ci(x, y, xb, yb, X_extra=None):
        def fitp(xv, yv):
            if X_extra is None:
                return np.polyfit(xv, yv, 1)[0]
            Xm = np.column_stack([xv, X_extra])
            beta = np.linalg.lstsq(Xm, yv, rcond=None)[0]
            return beta[0]
        b0 = fitp(x, y)
        bs = np.array([fitp(xb[:, k], yb[:, k]) for k in range(xb.shape[1])])
        return {"slope": float(b0), "ci95": A.ci95(bs), "n_models": int(len(x))}

    grad = {}
    x, y, xb, yb, names = gradient_data()
    grad["baseline_all_frontier_pairs"] = slope_ci(x, y, xb, yb)
    q = np.polyfit(x, y, 2)
    qb = np.array([np.polyfit(xb[:, k], yb[:, k], 2)[0] for k in range(xb.shape[1])])
    lin1 = np.polyfit(x, y, 1)
    grad["quadratic"] = {"coef": [float(v) for v in q], "quad_ci95": A.ci95(qb),
                         "r2_linear": float(1 - ((y - np.polyval(lin1, x)) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
                         "r2_quadratic": float(1 - ((y - np.polyval(q, x)) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
                         "zero_crossing_descriptive": float(-lin1[1] / lin1[0])}
    GT = pd.DataFrame({"model": names, "era": [era(m) for m in names], "lineage": [lin(m) for m in names], "accuracy": x, "excess": y})
    x2, y2, xb2, yb2, n2 = gradient_data(cross_only=True)
    grad["cross_lab_frontier_pairs_only"] = slope_ci(x2, y2, xb2, yb2)
    x3, y3, xb3, yb3, n3 = gradient_data(mask=common_all)
    grad["common_item_mask"] = {**slope_ci(x3, y3, xb3, yb3), "common_items": int(common_all.sum())}
    GT["accuracy_common_mask"] = pd.Series(dict(zip(n3, x3))).reindex(names).values
    GT["excess_common_mask"] = pd.Series(dict(zip(n3, y3))).reindex(names).values
    x4, y4, xb4, yb4, n4 = gradient_data(pname="comparison_26")
    grad["comparison_panel_null"] = slope_ci(x4, y4, xb4, yb4)
    x5, y5, xb5, yb5, n5 = gradient_data(standardise=True)
    grad["standardised_stage_x_difficulty"] = slope_ci(x5, y5, xb5, yb5)
    GT["excess_standardised"] = pd.Series(dict(zip(n5, y5))).reindex(names).values
    E = pd.get_dummies(GT.era, drop_first=True).astype(float).values
    grad["era_fixed_effects"] = slope_ci(x, y, xb, yb, np.column_stack([np.ones(len(x)), E]))
    L = pd.get_dummies(GT.lineage, drop_first=True).astype(float).values
    grad["lineage_fixed_effects"] = slope_ci(x, y, xb, yb, np.column_stack([np.ones(len(x)), L]))
    within = {}
    for e_ in sorted(GT.era.unique()):
        sel = (GT.era == e_).values
        if sel.sum() >= 3:
            within[e_] = slope_ci(x[sel], y[sel], xb[sel], yb[sel])
    grad["within_era"] = within
    lolo = {}
    for l_ in sorted(GT.lineage.unique()):
        sel = (GT.lineage != l_).values
        lolo[l_] = {"slope": float(np.polyfit(x[sel], y[sel], 1)[0]), "n_models": int(sel.sum())}
    grad["leave_one_lineage_out"] = lolo
    GT.to_csv(f"{a.out_dir}/c4_gradient_models.csv", index=False)
    out["4_gradient"] = grad
    print("\n4. Gradient:", json.dumps(grad, indent=1, default=float), flush=True)
    print(GT.round(3).to_string(index=False), flush=True)

    # ---- 5 self-pairs, common set, rank stability
    selfp = {}
    for m in TRIO:
        x_, y_ = f"{m}@nat", f"{m}@or"
        idx = np.where((AG.cor[x_] == 0) & (AG.cor[y_] == 0))[0]
        same = np.array([float(AG.top[x_][t] == AG.top[y_][t]) for t in idx])
        selfp[m] = {"double_misses": int(len(idx)), **est(same.mean(), BT.wmean(idx, same))}
    common = {}
    for p, q_ in itertools.combinations(TRIO, 2):
        runs = [f"{p}@nat", f"{p}@or", f"{q_}@nat", f"{q_}@or"]
        idx = np.where(np.all([AG.cor[r] == 0 for r in runs], axis=0))[0]
        def rate(u, v):
            s = np.array([float(AG.top[u][t] == AG.top[v][t]) for t in idx])
            return s
        sp, sq = rate(f"{p}@nat", f"{p}@or"), rate(f"{q_}@nat", f"{q_}@or")
        co, cn = rate(f"{p}@or", f"{q_}@or"), rate(f"{p}@nat", f"{q_}@nat")
        cx = (rate(f"{p}@nat", f"{q_}@or") + rate(f"{p}@or", f"{q_}@nat")) / 2
        selfmean, crossmean = (sp + sq) / 2, (co + cn) / 2
        common[f"{p} | {q_}"] = {"items_all_four_missed": int(len(idx)),
                                 f"self_{p}": est(sp.mean(), BT.wmean(idx, sp)), f"self_{q_}": est(sq.mean(), BT.wmean(idx, sq)),
                                 "cross_openrouter": est(co.mean(), BT.wmean(idx, co)), "cross_native": est(cn.mean(), BT.wmean(idx, cn)),
                                 "cross_between_runs": est(cx.mean(), BT.wmean(idx, cx)),
                                 "self_minus_cross": est(selfmean.mean() - crossmean.mean(), BT.wmean(idx, selfmean - crossmean))}
    # rank stability among cross-lab 2026 triples (all-other-models panel, OpenRouter frontier records)
    m26 = [m for m in comp if era(m) == "2026"] + F
    pd_cache = {}
    for x_, y_ in itertools.combinations(m26, 2):
        r = pair_items(AG, x_, y_, panels["all_other_models"], counts["all_other_models"])
        pd_cache[(x_, y_)] = ((r["same"] - r["null"]).mean() if len(r["idx"]) else np.nan, BT.wmean(r["idx"], r["same"] - r["null"]))
    def pv(u, v):
        return pd_cache.get((u, v)) or pd_cache.get((v, u))
    triples = [t for t in itertools.combinations(m26, 3) if len({lin(z) for z in t}) == 3]
    tv = np.array([np.mean([pv(u, v)[0] for u, v in itertools.combinations(t, 2)]) for t in triples])
    tb = np.stack([np.mean([pv(u, v)[1] for u, v in itertools.combinations(t, 2)], axis=0) for t in triples])
    fi = [k for k, t in enumerate(triples) if set(t) == set(F)][0]
    ranks = (tb > tb[fi][None, :]).sum(0) + 1
    rank = {"triples": len(triples), "observed_rank": int((tv > tv[fi]).sum() + 1),
            "share_of_resamples_rank_1": float((ranks == 1).mean()), "rank_95_interval": [int(np.percentile(ranks, 2.5)), int(np.percentile(ranks, 97.5))]}
    out["5_self_pairs"] = selfp
    out["5_common_set"] = common
    out["5_rank_stability"] = rank
    print("\n5. Self-pairs:", json.dumps(selfp, indent=1), flush=True)
    print("Common set:", json.dumps(common, indent=1, default=float), flush=True)
    print("Rank stability:", json.dumps(rank, indent=1), flush=True)

    json.dump(out, open(f"{a.out_dir}/revision_summary.json", "w"), indent=1, default=float)
    print("\nWrote revision_summary.json and c1 to c4 CSVs.", flush=True)


if __name__ == "__main__":
    main()
