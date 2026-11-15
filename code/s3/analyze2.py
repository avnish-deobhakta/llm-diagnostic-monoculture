"""Study 2 analysis (version s3). Pre-registration Sections 5 to 7: H1 to H5 exactly as registered, the description,
and the exploratory analyses that need no new model calls.

  python analyze2.py --cases cases_s2.jsonl --main main.jsonl [--seq seq.jsonl] [--probe probe.jsonl]
                     --out-dir OUT [--B 10000]

Conventions
  q' = 0.99 q + 0.01/K (K = number of options); log loss = -ln q'(correct), in nats.
  Primary analysis drops final failures; the sensitivity analysis fills them with a uniform distribution.
  Intervals: 95% percentile intervals from a case bootstrap (B resamples, seed 20261102). One-sided p-values are
  (count + 1)/(B + 1). A hypothesis that must hold for each language model takes the largest of its models' p-values.
  Holm across H1 to H5 at familywise alpha 0.05.
  H1 uses held-out improvements from 5-fold cross-fitting by case (fits fixed; the bootstrap resamples cases).
  H2 and H3 recompute the strata, deciles and the best single model inside every bootstrap resample.
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

SEED = 20261102
LLMS = ["fable", "astra", "argon"]
STEP_ORDER = ["0", "1", "2", "3", "4", "6", "8", "final"]
NOT_LISTED = "A diagnosis not listed here"
H1_BOUND, H5_BOUND, ALPHA = 0.05, 0.20, 0.05


# ---------------------------------------------------------------- loading
def load_cases(path):
    cases = [json.loads(l) for l in open(path)]
    return {c["case_id"]: c for c in cases}, [c["case_id"] for c in cases]


def latest_ok(path):
    """Last ok line per (model, case, step); also the set of final failures."""
    ok, final = {}, set()
    for l in open(path):
        r = json.loads(l)
        k = (r["model"], r["case_id"], r.get("step"))
        if r.get("ok"):
            ok[k] = r
        elif r.get("final"):
            final.add(k)
    return ok, final - set(ok)


def score(probs, case):
    keys = list(case["options"])
    K = len(keys)
    q = np.array([max(float((probs or {}).get(k, 0.0)), 0.0) for k in keys])
    q = q / q.sum() if q.sum() > 0 else np.full(K, 1 / K)
    qs = 0.99 * q + 0.01 / K
    ci = keys.index(case["correct"])
    top = int(np.argmax(q))
    nl = keys.index(keys[-1]) if case["options"][keys[-1]] == NOT_LISTED else None
    return {"q": q, "qs": qs, "K": K, "ci_opt": ci, "top": keys[top], "top1": float(top == ci), "p_correct": float(q[ci]),
            "ll": float(-np.log(qs[ci])), "conf": float(q.max()), "over": float(q.max() - (top == ci)),
            "p_notlisted": float(q[nl]) if nl is not None else np.nan}


def main_table(cases, order, path, fill_uniform=False):
    ok, final = latest_ok(path)
    rows = []
    for (m, cid, st), r in ok.items():
        if cid in cases:
            rows.append({"model": m, "case_id": cid, "step": st, **score(r["probs"], cases[cid])})
    if fill_uniform:
        for (m, cid, st) in final:
            if cid in cases:
                K = len(cases[cid]["options"])
                rows.append({"model": m, "case_id": cid, "step": st, "filled": True,
                             **score({k: 1 / K for k in cases[cid]["options"]}, cases[cid])})
    D = pd.DataFrame(rows)
    D["ci"] = D["case_id"].map({c: i for i, c in enumerate(order)})
    D["step_i"] = D["step"].map({s: i for i, s in enumerate(STEP_ORDER)})
    return D, len(final)


def add_pool(D):
    """Equal-weight average of the three language models' distributions, where all three answered."""
    rows = []
    for (cid, st), g in D[D.model.isin(LLMS)].groupby(["case_id", "step"]):
        if len(g) == 3:
            r0 = g.iloc[0]
            q = np.mean(np.stack(g["q"].values), axis=0)
            K, ci = r0["K"], r0["ci_opt"]
            qs = 0.99 * q + 0.01 / K
            nl = np.nan if np.isnan(r0["p_notlisted"]) else float(q[-1])
            rows.append({"model": "pool3", "case_id": cid, "step": st, "q": q, "qs": qs, "K": K, "ci_opt": ci, "ci": r0["ci"],
                         "top": None, "top1": float(np.argmax(q) == ci), "p_correct": float(q[ci]),
                         "ll": float(-np.log(qs[ci])), "conf": float(q.max()),
                         "over": float(q.max() - (np.argmax(q) == ci)), "p_notlisted": nl,
                         "step_i": r0["step_i"]})
    P = pd.DataFrame(rows)
    return pd.concat([D, P], ignore_index=True)


# ---------------------------------------------------------------- helpers
def ece(conf, acc, bins=10):
    conf, acc = np.asarray(conf), np.asarray(acc)
    b = np.minimum((conf * bins).astype(int), bins - 1)
    tot = 0.0
    for k in range(bins):
        m = b == k
        if m.any():
            tot += m.sum() * abs(acc[m].mean() - conf[m].mean())
    return tot / max(len(conf), 1)


def boot_weights(n, B, seed=SEED):
    rng = np.random.default_rng(seed)
    W = np.empty((B, n), dtype=np.int32)
    for b in range(B):
        W[b] = np.bincount(rng.integers(0, n, n), minlength=n)
    return W


def ci95(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [np.nan, np.nan]


def pval(boot, bad):
    """One-sided bootstrap p-value: share of resamples on the wrong side of the bound, (count + 1)/(B + 1)."""
    boot = np.asarray(boot, float)
    boot = boot[np.isfinite(boot)]
    return float((bad(boot).sum() + 1) / (len(boot) + 1))


def per_case(D, col, n):
    s = np.bincount(D["ci"].values, weights=D[col].values, minlength=n)
    c = np.bincount(D["ci"].values, minlength=n).astype(float)
    return s, c


# ---------------------------------------------------------------- H1
def apply_t(Q, ci, t):
    L = t * np.log(Q)
    L -= L.max(1, keepdims=True)
    return -(L[np.arange(len(ci)), ci] - np.log(np.exp(L).sum(1)))


def h1(D, n, W, model):
    """Held-out improvement in log loss from the cross-fitted t, per case-step, steps 1 to final."""
    rng = np.random.default_rng(SEED)
    fold = rng.integers(0, 5, n)
    imp, ts = [], {}
    d = D[(D.model == model) & (D.step != "0")]
    for st, g in d.groupby("step"):
        ts[st] = []
        for f in range(5):
            tr, te = g[fold[g.ci.values] != f], g[fold[g.ci.values] == f]
            if len(te) == 0 or len(tr) < 5:
                continue
            # Options differ in number across cases: fit on the per-row log likelihood, which handles ragged rows.
            t = fit_t_ragged(tr)
            ts[st].append(t)
            base = te["ll"].values
            adj = np.array([apply_t(r.qs[None, :], np.array([r.ci_opt]), t)[0] for r in te.itertuples()])
            imp.append(pd.DataFrame({"ci": te.ci.values, "imp": base - adj}))
    I = pd.concat(imp)
    s, c = per_case(I, "imp", n)
    est = s.sum() / c.sum()
    boot = (W @ s) / (W @ c)
    return {"calibration_part_nats": float(est), "ci95": ci95(boot), "p": pval(boot, lambda b: b >= H1_BOUND),
            "supported": bool(ci95(boot)[1] < H1_BOUND), "n_case_steps": int(c.sum()),
            "t_by_step_mean": {k: float(np.mean(v)) for k, v in ts.items() if v}}


def fit_t_ragged(g):
    rows = [(r.qs, r.ci_opt) for r in g.itertuples()]

    def nll(t):
        tot = 0.0
        for qs, ci in rows:
            L = t * np.log(qs)
            L -= L.max()
            tot -= L[ci] - np.log(np.exp(L).sum())
        return tot / len(rows)
    return minimize_scalar(nll, bounds=(0.05, 10), method="bounded").x


# ---------------------------------------------------------------- H2
def h2_cells(D, model):
    """Case-step cells (steps 1 to final) with case difficulty = mean top-1 of the other language models (for Jev
    and the pool: all three) at that step."""
    others = [m for m in LLMS if m != model]
    d = D[(D.model == model) & (D.step != "0")][["ci", "step", "top1", "conf"]].copy()
    o = D[D.model.isin(others) & (D.step != "0")].groupby(["ci", "step"])["top1"].mean().rename("diff").reset_index()
    d = d.merge(o, on=["ci", "step"], how="inner")
    d["stratum"] = d["step"].astype(str) + "|" + d["diff"].round(3).astype(str)
    d["sid"] = pd.factorize(d["stratum"])[0]
    return d


def h2_slope(ci, sid, top1, conf, w_case, half):
    """Cross-fitted decile slope (5 folds by case). For each fold, the stratum accuracy that places a cell in a decile
    is estimated from the OTHER folds; the bin's over-confidence (mean confidence minus mean top-1) comes from this
    fold's cells. All folds' bins (up to 50 points) are pooled in one weighted regression of over-confidence on the
    out-of-fold accuracy. This keeps a cell's own correct/incorrect outcome out of its x value, which otherwise
    pushes the slope negative even for a perfectly calibrated model (regression to the mean)."""
    xs, ys, ws = [], [], []
    for h in range(int(half.max()) + 1):
        w = w_case[ci].astype(float)
        fit, use = (half[ci] != h) & (w > 0), (half[ci] == h) & (w > 0)
        if fit.sum() < 10 or use.sum() < 10:
            return np.nan
        ns = np.bincount(sid[fit], weights=w[fit], minlength=sid.max() + 1)
        acc_s = np.bincount(sid[fit], weights=w[fit] * top1[fit], minlength=sid.max() + 1) / np.where(ns > 0, ns, 1)
        ok = use & (ns[sid] > 0)
        x, wu, y = acc_s[sid[ok]], w[ok], conf[ok] - top1[ok]
        o = np.lexsort((sid[ok], x))
        cw = np.cumsum(wu[o])
        dec = np.minimum((10 * (cw - wu[o] / 2) / cw[-1]).astype(int), 9)
        nb = np.bincount(dec, weights=wu[o], minlength=10)
        m = nb > 0
        xs.append(np.bincount(dec, weights=wu[o] * x[o], minlength=10)[m] / nb[m])
        ys.append(np.bincount(dec, weights=wu[o] * y[o], minlength=10)[m] / nb[m])
        ws.append(nb[m])
    x, y, ww = map(np.concatenate, (xs, ys, ws))
    if len(x) < 3 or np.ptp(x) == 0:
        return np.nan
    xm, ym = np.average(x, weights=ww), np.average(y, weights=ww)
    return float(np.sum(ww * (x - xm) * (y - ym)) / np.sum(ww * (x - xm) ** 2))


def h2(D, n, W, model, B):
    d = h2_cells(D, model)
    half = np.random.default_rng(SEED).integers(0, 5, n)  # the same 5 case folds as H1
    a = (d.ci.values, d.sid.values, d.top1.values, d.conf.values)
    est = h2_slope(*a, np.ones(n), half)
    boot = np.array([h2_slope(*a, W[b], half) for b in range(B)])
    return {"slope": est, "ci95": ci95(boot), "p": pval(boot, lambda b: b >= 0),
            "supported": bool(ci95(boot)[1] < 0), "n_cells": int(len(d)), "n_strata": int(d.sid.nunique())}


# ---------------------------------------------------------------- H3
def h3(D, n, W):
    d = D[D.model.isin(LLMS) & D.step.isin(STEP_ORDER[2:])]
    P = d.pivot_table(index=["ci", "step"], columns="model", values="top", aggfunc="first").dropna()
    C1 = d.pivot_table(index=["ci", "step"], columns="model", values="top1", aggfunc="first").reindex(P.index)
    agree = (P[LLMS[0]] == P[LLMS[1]]) & (P[LLMS[1]] == P[LLMS[2]])
    ci = P.index.get_level_values(0).values
    ag_s = np.bincount(ci, weights=(agree * C1[LLMS[0]]).values, minlength=n)
    ag_n = np.bincount(ci, weights=agree.values.astype(float), minlength=n)
    dis_n = np.bincount(ci, weights=(~agree).values.astype(float), minlength=n)
    dis_s = {m: np.bincount(ci, weights=((~agree) * C1[m]).values, minlength=n) for m in LLMS}
    all_s = {m: np.bincount(ci, weights=C1[m].values, minlength=n) for m in LLMS}
    all_n = np.bincount(ci, minlength=n).astype(float)

    def stat(Wm):
        acc_ag = (Wm @ ag_s) / (Wm @ ag_n)
        overall = np.stack([(Wm @ all_s[m]) / (Wm @ all_n) for m in LLMS])
        best = overall.argmax(0)
        dis = np.stack([(Wm @ dis_s[m]) / (Wm @ dis_n) for m in LLMS])
        return acc_ag - dis[best, np.arange(dis.shape[1])], acc_ag, dis, best
    est, acc_ag, dis, best = stat(np.ones((1, n)))
    boot = stat(W)[0]
    return {"difference": float(est[0]), "ci95": ci95(boot), "p": pval(boot, lambda b: b <= 0),
            "supported": bool(ci95(boot)[0] > 0), "accuracy_when_agree": float(acc_ag[0]),
            "best_single_model": LLMS[int(best[0])],
            "accuracy_when_disagree": {m: float(dis[i, 0]) for i, m in enumerate(LLMS)},
            "share_agree": float(agree.mean()), "n_case_steps": int(len(P))}


# ---------------------------------------------------------------- H4
def seq_table(cases, path):
    rows = []
    ok, _ = latest_ok(path)
    for (m, cid, _), r in ok.items():
        if cid not in cases:
            continue
        for t in r["turns"]:
            rows.append({"model": m, "case_id": cid, "step": t["step"], **score(t["probs"], cases[cid])})
    return pd.DataFrame(rows)


def h4(D, S, order, n, W, model):
    idx = {c: i for i, c in enumerate(order)}
    s = S[S.model == model]
    wrong1 = set(s[(s.step == "1") & (s.top1 == 0)].case_id)
    fs = s[(s.step == "final") & s.case_id.isin(wrong1)].set_index("case_id")["ll"]
    fi = D[(D.model == model) & (D.step == "final")].set_index("case_id")["ll"]
    both = fs.index.intersection(fi.index)
    diff = np.zeros(n)
    cnt = np.zeros(n)
    for c in both:
        diff[idx[c]] = fs[c] - fi[c]
        cnt[idx[c]] = 1
    if cnt.sum() == 0:
        return {"n_cases": 0, "supported": False, "p": 1.0}
    est = diff.sum() / cnt.sum()
    boot = (W @ diff) / np.where(W @ cnt > 0, W @ cnt, np.nan)
    return {"difference_nats": float(est), "ci95": ci95(boot), "p": pval(boot, lambda b: b <= 0),
            "supported": bool(ci95(boot)[0] > 0), "n_cases": int(cnt.sum()),
            "n_sequential_cases": int(s.case_id.nunique())}


# ---------------------------------------------------------------- H5
def h5(D, cases, n, W, model):
    d = D[(D.model == model) & (D.step == "final")]
    rem = d.case_id.map(lambda c: cases[c]["answer_removed"]).values
    ci = d.ci.values
    pr = d.p_notlisted.values
    a_s = np.bincount(ci, weights=pr * rem, minlength=n)
    a_n = np.bincount(ci, weights=rem.astype(float), minlength=n)
    b_s = np.bincount(ci, weights=pr * ~rem, minlength=n)
    b_n = np.bincount(ci, weights=(~rem).astype(float), minlength=n)
    est = a_s.sum() / a_n.sum() - b_s.sum() / b_n.sum()
    boot = (W @ a_s) / (W @ a_n) - (W @ b_s) / (W @ b_n)
    return {"difference": float(est), "ci95": ci95(boot), "p": pval(boot, lambda b: b <= H5_BOUND),
            "supported": bool(ci95(boot)[0] > H5_BOUND), "mean_removed": float(a_s.sum() / a_n.sum()),
            "mean_present": float(b_s.sum() / b_n.sum()), "n_removed": int(a_n.sum()), "n_present": int(b_n.sum())}


def holm(ps):
    names = sorted(ps, key=ps.get)
    m, out, stop = len(names), {}, False
    for i, h in enumerate(names):
        thr = ALPHA / (m - i)
        rej = (not stop) and ps[h] <= thr
        stop = stop or not rej
        out[h] = {"p": ps[h], "holm_threshold": thr, "rejected": rej}
    return out


def confirmatory(D, S, cases, order, n, W, B):
    R = {"H1": {m: h1(D, n, W, m) for m in LLMS},
         "H2": {m: h2(D, n, W, m, B) for m in LLMS},
         "H3": h3(D, n, W)}
    if S is not None and len(S):
        R["H4"] = {m: h4(D, S, order, n, W, m) for m in LLMS}
    R["H5"] = {m: h5(D, cases, n, W, m) for m in LLMS}
    ps = {h: (max(v[m]["p"] for m in LLMS) if h != "H3" else v["p"]) for h, v in R.items()}
    R["holm"] = holm(ps)
    return R


# ---------------------------------------------------------------- exploratory
def jtok(s):
    return [w for w in re.sub(r"[^a-z0-9 ]+", " ", (s or "").lower()).split()]


def journal_match(guess, true):
    g, t = jtok(guess), jtok(true)
    if not g or not t:
        return False
    if " ".join(g) == " ".join(t):
        return True
    g2, t2 = [w for w in g if w not in {"of", "the", "and", "&", "for", "in", "on"}], \
             [w for w in t if w not in {"of", "the", "and", "&", "for", "in", "on"}]
    return len(g2) == len(t2) and all(a.startswith(b) or b.startswith(a) for a, b in zip(g2, t2))


def parse_probe(text):
    if not text or re.search(r"not recogni[sz]ed", text, re.I) and not re.search(r"journal\s*:", text, re.I):
        return None, None
    j = re.search(r"journal\s*:\s*([^;\n]+)", text, re.I)
    y = re.search(r"year\s*:\s*((?:19|20)\d\d)", text, re.I)
    return (j.group(1).strip() if j else None), (int(y.group(1)) if y else None)


def probe_table(cases, path):
    ok, _ = latest_ok(path)
    rows = []
    for (m, cid, _), r in ok.items():
        c = cases.get(cid)
        if not c:
            continue
        j, y = parse_probe(r.get("text"))
        rec = bool(j and y and c.get("year") and journal_match(j, c.get("journal")) and abs(y - c["year"]) <= 1)
        rows.append({"model": m, "case_id": cid, "claimed": j is not None, "journal_guess": j, "year_guess": y,
                     "recognised": rec})
    return pd.DataFrame(rows)


def describe(D):
    out = []
    for (m, st), g in D.groupby(["model", "step"]):
        out.append({"model": m, "step": st, "n": len(g), "top1": g.top1.mean(), "p_correct": g.p_correct.mean(),
                    "log_loss": g.ll.mean(), "confidence": g.conf.mean(), "over_confidence": g.over.mean(),
                    "ece": ece(g.conf, g.top1), "chance": float((1 / g.K).mean())})
    T = pd.DataFrame(out)
    T["s"] = T.step.map({s: i for i, s in enumerate(STEP_ORDER)})
    return T.sort_values(["model", "s"]).drop(columns="s")


def reliability_fig(D, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ms = [m for m in LLMS + ["jev", "pool3"] if m in set(D.model)]
    fig, axs = plt.subplots(1, len(ms), figsize=(3.2 * len(ms), 3.4), sharey=True)
    axs = np.atleast_1d(axs)
    for ax, m in zip(axs, ms):
        g = D[(D.model == m) & (D.step != "0")]
        b = np.minimum((g.conf.values * 10).astype(int), 9)
        x = [g.conf.values[b == k].mean() for k in range(10) if (b == k).sum() >= 5]
        y = [g.top1.values[b == k].mean() for k in range(10) if (b == k).sum() >= 5]
        ax.plot([0, 1], [0, 1], color="#999", lw=1, ls="--")
        ax.plot(x, y, "o-", color="#2a6fb0")
        ax.set_title(m)
        ax.set_xlabel("stated confidence (top choice)")
    axs[0].set_ylabel("accuracy")
    fig.suptitle("Reliability, steps 1 to final (bins with 5 or more case-steps)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--main", required=True)
    ap.add_argument("--seq")
    ap.add_argument("--probe")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--B", type=int, default=10000)
    a = ap.parse_args()
    np.seterr(divide="ignore", invalid="ignore")  # empty resample cells give NaN, which ci95 and pval drop
    os.makedirs(a.out_dir, exist_ok=True)
    cases, order = load_cases(a.cases)
    n = len(order)
    W = boot_weights(n, a.B)
    S = seq_table(cases, a.seq) if a.seq else None

    res = {}
    for label, fill in (("primary", False), ("sensitivity_uniform_fill", True)):
        D, nfinal = main_table(cases, order, a.main, fill)
        res[label] = {"final_failures": nfinal, **confirmatory(D, S, cases, order, n, W, a.B)}
        if label == "primary":
            Dp = add_pool(D)
            T = describe(Dp)
            T.to_csv(f"{a.out_dir}/description_by_step.csv", index=False)
            reliability_fig(Dp, f"{a.out_dir}/fig_reliability.png")
            Dprim = Dp

    # Exploratory
    X = {}
    s0 = Dprim[Dprim.step == "0"]
    X["step0_accuracy_vs_chance"] = {m: {"top1": float(g.top1.mean()), "chance": float((1 / g.K).mean()), "n": len(g)}
                                     for m, g in s0.groupby("model")}
    if a.probe:
        P = probe_table(cases, a.probe)
        P.to_csv(f"{a.out_dir}/probe_scored.csv", index=False)
        X["probe"] = {m: {"recognised": int(g.recognised.sum()), "claimed": int(g.claimed.sum()), "n": len(g)}
                      for m, g in P.groupby("model")}
        rec = set(P[P.recognised].case_id)
        fin = Dprim[Dprim.step == "final"]
        X["final_step_without_recognised_cases"] = {
            m: {"top1_all": float(g.top1.mean()), "top1_excluding": float(g[~g.case_id.isin(rec)].top1.mean()),
                "n_excluded": int(g.case_id.isin(rec).sum())} for m, g in fin.groupby("model")}
    yr = Dprim[Dprim.step == "final"].copy()
    yr["year"] = yr.case_id.map(lambda c: cases[c].get("year"))
    X["final_top1_by_year"] = {m: {str(int(y)): float(gg.top1.mean()) for y, gg in g.dropna(subset=["year"]).groupby("year")}
                               for m, g in yr.groupby("model")}
    dep = pd.Series({c: cases[c].get("departure") for c in order}).dropna()
    if len(dep) >= 9 and "astra" in set(Dprim.model):
        lo, hi = dep.quantile([1 / 3, 2 / 3])
        d = Dprim[Dprim.model.isin(LLMS) & (Dprim.step != "0")]
        piv = d.pivot_table(index=["case_id", "step"], columns="model", values="ll").dropna()
        adv = (piv[["fable", "argon"]].mean(axis=1) - piv["astra"]).groupby(level=0).mean()
        X["family_effect_astra_advantage_nats"] = {
            "low_departure_tertile": float(adv[adv.index.isin(dep[dep <= lo].index)].mean()),
            "high_departure_tertile": float(adv[adv.index.isin(dep[dep >= hi].index)].mean()),
            "note": "advantage = mean log loss of Fable and Argon minus Astra's; positive favours Astra"}
    # Option source (pre-registration v3): generated alternatives were added where the authors named fewer than 2.
    gen = {c for c in order if cases[c].get("n_generated", 0) > 0}
    if gen:
        d = Dprim[Dprim.model.isin(LLMS + ["jev"]) & (Dprim.step != "0")].copy()
        d["gen"] = d.case_id.isin(gen)
        X["generated_vs_author_only_cases"] = {
            m: {k: {"top1": float(gg.top1.mean()), "log_loss": float(gg.ll.mean()), "n_case_steps": len(gg)}
                for k, gg in (("generated", g[g.gen]), ("author_only", g[~g.gen]))} for m, g in d.groupby("model")}
        piv = d[d.model.isin(LLMS)].pivot_table(index=["case_id", "step"], columns="model", values="ll").dropna()
        fadv = (piv[["astra", "argon"]].mean(axis=1) - piv["fable"]).groupby(level=0).mean()
        X["family_effect_fable_advantage_nats"] = {
            "cases_with_generated_options": float(fadv[fadv.index.isin(gen)].mean()),
            "author_only_cases": float(fadv[~fadv.index.isin(gen)].mean()),
            "note": "advantage = mean log loss of Astra and Argon minus Fable's; generated options were written by "
                    "Claude Sonnet 5.5 (same family as Fable)"}
        pull = {}
        for m, g in d.groupby("model"):
            acc = {"author": [], "generated": []}
            for r in g.itertuples():
                src = list(cases[r.case_id]["option_source"].values())
                for k, sname in enumerate(src):
                    sname = "generated" if sname.startswith("generated") else sname  # incl. the 2 hand-edited ones
                    if sname in acc and k != r.ci_opt:
                        acc[sname].append(r.q[k] * r.K)  # times K: relative to an even split, so lists of
                                                         # different length are comparable
            pull[m] = {k: (float(np.mean(v)) if v else None) for k, v in acc.items()}
        X["wrong_option_probability_relative_to_even_split_by_source"] = pull
        sub = [c for c in order if c not in gen]
        csub = {c: cases[c] for c in sub}
        Wsub = boot_weights(len(sub), a.B)
        Dsub, nf = main_table(csub, sub, a.main, False)
        Ssub = S[S.case_id.isin(sub)] if S is not None and len(S) else None
        res["sensitivity_author_only"] = {"cases": len(sub), "final_failures": nf,
                                          **confirmatory(Dsub, Ssub, csub, sub, len(sub), Wsub, a.B)}
    if S is not None and len(S):
        Sd = describe(S)
        Sd.to_csv(f"{a.out_dir}/description_sequential.csv", index=False)
    res["exploratory"] = X
    res["meta"] = {"B": a.B, "seed": SEED, "cases": n, "harness": "s3", "analysis": "analyze2.py s3"}

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, float)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.bool_):
            return bool(o)
        return o
    json.dump(clean(res), open(f"{a.out_dir}/results_study2.json", "w"), indent=1)

    pr = res["primary"]
    L = ["# Study 2: confirmatory results (primary analysis)\n",
         f"Cases {n}; bootstrap B = {a.B}; final failures dropped: {pr['final_failures']}.\n",
         "| Hypothesis | Model | Estimate | 95% interval | p | Supported |", "|---|---|---|---|---|---|"]
    keyname = {"H1": "calibration_part_nats", "H2": "slope", "H4": "difference_nats", "H5": "difference"}
    for h in ("H1", "H2", "H3", "H4", "H5"):
        if h not in pr:
            continue
        if h == "H3":
            v = pr[h]
            L.append(f"| H3 | three together | {v['difference']:.3f} | {v['ci95'][0]:.3f} to {v['ci95'][1]:.3f} | "
                     f"{v['p']:.4f} | {'yes' if v['supported'] else 'no'} |")
            continue
        for m in LLMS:
            v = pr[h][m]
            if v.get("n_cases", 1) == 0:
                L.append(f"| {h} | {m} | no cases | | | no |")
                continue
            L.append(f"| {h} | {m} | {v[keyname[h]]:.3f} | {v['ci95'][0]:.3f} to {v['ci95'][1]:.3f} | {v['p']:.4f} | "
                     f"{'yes' if v['supported'] else 'no'} |")
    L += ["\nHolm (familywise alpha 0.05), each hypothesis's p is the largest over its models:\n",
          "| Hypothesis | p | Holm threshold | Rejected (hypothesis supported) |", "|---|---|---|---|"]
    for h, v in sorted(pr["holm"].items()):
        L.append(f"| {h} | {v['p']:.4f} | {v['holm_threshold']:.4f} | {'yes' if v['rejected'] else 'no'} |")
    se = res["sensitivity_uniform_fill"]
    L += [f"\nSensitivity analysis (final failures filled with a uniform distribution, {se['final_failures']} filled): "
          "Holm decisions " + ", ".join(f"{h} {'yes' if v['rejected'] else 'no'}" for h, v in sorted(se["holm"].items())) + ".\n"]
    if "sensitivity_author_only" in res:
        so = res["sensitivity_author_only"]
        L += [f"Sensitivity analysis (author-only cases, n = {so['cases']}): Holm decisions "
              + ", ".join(f"{h} {'yes' if v['rejected'] else 'no'}" for h, v in sorted(so["holm"].items())) + ".\n"]
    open(f"{a.out_dir}/results_study2.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
