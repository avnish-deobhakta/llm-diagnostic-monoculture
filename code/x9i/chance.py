"""Chance baseline for rescue of frontier errors, and the missingness of incomplete models (version x9i; no model calls).
Added 7 November 2026. Exploratory; nothing here touches the registered analysis. Jev is excluded.

x9h found that comparison models get about 16 to 28 per cent of frontier-plurality errors right whatever their overall
accuracy. With 3 to 8 options per case, a uniform guess is right 1/K of the time, so that level may be near chance.

1  Chance on the same items: over case-steps where the frontier plurality is wrong (and where all three frontier models
   missed), the mean of 1/K (a uniform guess over all K options) and of 1/(K - 1) (a guess that avoids the frontier's
   answer). Mean K on those items against all items, since hard items may have more options. By disclosure stage.
2  Each comparison model's rescue rate against both chance rates on its own eligible items, with paired case-bootstrap
   intervals for rescue minus chance; pooled across models by stage.
3  Missingness of models with incomplete runs (fewer case-steps than the trio): the share of their missing case-steps
   on which the frontier plurality is wrong, against the share among case-steps they answered; missing calls by stage;
   and the error classes of their final failed attempts in the raw records.

  python chance.py --cases CASES --native Q2_MAIN --openrouter G2G_MAIN --gen G2_MAIN --slate slate.json --out-dir OUT [--B 2000]

Outputs: chance_items.csv, chance_models.csv, chance_stage.csv, missingness.csv, chance_summary.json.
"""
import argparse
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
    Do, _ = RV.load(a.openrouter, cases, set(TRIO))
    Dg, _ = RV.load(a.gen, cases, set(comp_all))
    items = [(c, s) for c in order for s in cases[c]["steps"] if s != "0"]
    I = len(items)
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
    item_ci = np.array([order.index(c) for c, _ in items])
    stage = np.array([RV.STAGE[s] for _, s in items])
    K = np.array([len(cases[c]["options"]) for c, _ in items], dtype=float)
    W = A.boot_weights(n, a.B).astype(np.float64)
    print(f"{I} items; {len(comp)} comparison models; B = {a.B}", flush=True)

    def sums(mask, vals):
        return np.bincount(item_ci[mask], weights=vals[mask], minlength=n), np.bincount(item_ci[mask], minlength=n).astype(float)

    def mean_ci(mask, vals):
        s, c = sums(mask, vals)
        bt = (W @ s) / np.maximum(W @ c, 1e-9)
        lo, hi = A.ci95(bt)
        return float(s.sum() / max(c.sum(), 1)), lo, hi, bt

    pl_top, pl_cor, pl_ok = CP.plurality(AG, F, cases, items)
    plw = pl_ok & (pl_cor == 0)
    Fc = np.stack([AG.cor[x] for x in F])
    all3 = ~np.isnan(Fc).any(0) & (np.nansum(Fc, 0) == 0)
    inv, inv1 = 1 / K, 1 / np.maximum(K - 1, 1)

    # ---- 1 chance on the same items
    rows = []
    for name, mask in (("all case-steps", pl_ok), ("frontier plurality wrong", plw), ("all three frontier missed", all3)):
        for sname in ("all", "early", "middle", "final"):
            m = mask if sname == "all" else mask & (stage == sname)
            if not m.any():
                continue
            k = mean_ci(m, K)
            u = mean_ci(m, inv)
            x = mean_ci(m, inv1)
            rows.append({"items": name, "stage": sname, "n": int(m.sum()), "mean_K": k[0], "chance_uniform": u[0], "chance_uniform_lo": u[1],
                         "chance_uniform_hi": u[2], "chance_avoiding_frontier_answer": x[0], "chance_avoiding_lo": x[1], "chance_avoiding_hi": x[2]})
    CI_ = pd.DataFrame(rows)
    CI_.to_csv(f"{a.out_dir}/chance_items.csv", index=False)
    print("\n1. Chance on the same items:", flush=True)
    print(CI_.round(3).to_string(index=False), flush=True)

    # ---- 2 each model's rescue against chance, paired
    mrows = []
    pooled = {s: [np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)] for s in ("all", "early", "middle", "final")}
    for mname in comp:
        ok = ~np.isnan(AG.cor[mname]) & plw
        right = (AG.cor[mname] == 1).astype(float)
        r = mean_ci(ok, right)
        u = mean_ci(ok, inv)
        x = mean_ci(ok, inv1)
        du, dx = r[3] - u[3], r[3] - x[3]
        ok3 = ~np.isnan(AG.cor[mname]) & all3
        r3 = mean_ci(ok3, right)
        u3 = mean_ci(ok3, inv)
        mrows.append({"model": mname, "lineage": meta[mname]["lineage"], "era": meta[mname]["era"], "acc": float(np.nanmean(AG.cor[mname])),
                      "n_plurality_errors": int(ok.sum()), "rescue": r[0], "rescue_lo": r[1], "rescue_hi": r[2],
                      "chance_uniform": u[0], "rescue_minus_uniform": r[0] - u[0], "rescue_minus_uniform_lo": A.ci95(du)[0], "rescue_minus_uniform_hi": A.ci95(du)[1],
                      "chance_avoiding": x[0], "rescue_minus_avoiding": r[0] - x[0], "rescue_minus_avoiding_lo": A.ci95(dx)[0], "rescue_minus_avoiding_hi": A.ci95(dx)[1],
                      "rescue_all3": r3[0], "chance_uniform_all3": u3[0], "rescue_all3_minus_uniform": r3[0] - u3[0],
                      "rescue_all3_minus_uniform_lo": A.ci95(r3[3] - u3[3])[0], "rescue_all3_minus_uniform_hi": A.ci95(r3[3] - u3[3])[1]})
        for sname in pooled:
            m = ok if sname == "all" else ok & (stage == sname)
            s1, c1 = sums(m, right)
            s2, _ = sums(m, inv)
            s3, _ = sums(m, inv1)
            P = pooled[sname]
            P[0] += s1
            P[1] += s2
            P[2] += s3
            P[3] += c1
    M = pd.DataFrame(mrows).sort_values("rescue_minus_uniform", ascending=False)
    M.to_csv(f"{a.out_dir}/chance_models.csv", index=False)
    srows = []
    for sname, (s1, s2, s3, c1) in pooled.items():
        den = np.maximum(W @ c1, 1e-9)
        br, bu, bx = (W @ s1) / den, (W @ s2) / den, (W @ s3) / den
        srows.append({"stage": sname, "model_item_pairs": int(c1.sum()), "pooled_rescue": float(s1.sum() / c1.sum()),
                      "chance_uniform": float(s2.sum() / c1.sum()), "chance_avoiding": float(s3.sum() / c1.sum()),
                      "rescue_minus_uniform": float((s1.sum() - s2.sum()) / c1.sum()), "lo": A.ci95(br - bu)[0], "hi": A.ci95(br - bu)[1],
                      "rescue_minus_avoiding": float((s1.sum() - s3.sum()) / c1.sum()), "lo_avoiding": A.ci95(br - bx)[0], "hi_avoiding": A.ci95(br - bx)[1]})
    S = pd.DataFrame(srows)
    S.to_csv(f"{a.out_dir}/chance_stage.csv", index=False)
    print("\n2. Rescue against chance, each comparison model (frontier plurality errors):", flush=True)
    print(M[["model", "acc", "n_plurality_errors", "rescue", "chance_uniform", "rescue_minus_uniform", "rescue_minus_uniform_lo", "rescue_minus_uniform_hi",
             "chance_avoiding", "rescue_minus_avoiding", "rescue_minus_avoiding_lo", "rescue_minus_avoiding_hi", "rescue_all3_minus_uniform",
             "rescue_all3_minus_uniform_lo", "rescue_all3_minus_uniform_hi"]].round(3).to_string(index=False), flush=True)
    print("\n   Pooled across comparison models, by stage:", flush=True)
    print(S.round(3).to_string(index=False), flush=True)

    # ---- 3 missingness of incomplete models
    raw = Counter()
    for line in open(a.gen):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not r.get("ok") and r.get("final") and r.get("step") != "0":
            raw[(r["model"], (r.get("error") or "none").split(":")[0][:60])] += 1
    nrows = []
    ntrio = int(pl_ok.sum())
    for mname in comp_all:
        if mname not in AG.top:
            continue
        miss = pl_ok & np.isnan(AG.cor[mname])
        if miss.sum() == 0:
            continue
        pres = pl_ok & ~np.isnan(AG.cor[mname])
        wm = mean_ci(miss, (pl_cor == 0).astype(float))
        wp = mean_ci(pres, (pl_cor == 0).astype(float))
        diff = wm[3] - wp[3]
        classes = {k[1]: v for k, v in raw.items() if k[0] == mname}
        nrows.append({"model": mname, "missing_case_steps": int(miss.sum()), "of": ntrio,
                      "missing_early": int((miss & (stage == "early")).sum()), "missing_middle": int((miss & (stage == "middle")).sum()),
                      "missing_final": int((miss & (stage == "final")).sum()), "distinct_cases_missing": int(len(set(item_ci[miss]))),
                      "frontier_wrong_share_missing": wm[0], "frontier_wrong_share_present": wp[0], "difference": wm[0] - wp[0],
                      "difference_lo": A.ci95(diff)[0], "difference_hi": A.ci95(diff)[1], "final_failure_classes": json.dumps(classes)})
    N = pd.DataFrame(nrows)
    N.to_csv(f"{a.out_dir}/missingness.csv", index=False)
    print("\n3. Missingness of incomplete models:", flush=True)
    print(N.round(3).to_string(index=False) if len(N) else "   none", flush=True)

    json.dump({"B": a.B, "chance_items": rows, "models": M.to_dict(orient="records"), "pooled_by_stage": srows,
               "missingness": N.to_dict(orient="records")}, open(f"{a.out_dir}/chance_summary.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
