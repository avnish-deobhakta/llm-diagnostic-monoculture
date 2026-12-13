"""Worked example figure for the monoculture manuscript: one case as the models saw it (no model calls, no resampling).

Reads the frozen cases and records, takes case mcr_test_PMC8123563 (Clinical Case Reports 2021; metastatic medullary
thyroid carcinoma that mimicked miliary tuberculosis) and, for each disclosure step, tabulates the top option chosen by
each frontier model (rerun records) and by the 26 comparison models. Top options are taken with the registered scorer
(analyze2.score), exactly as in the analyses. The counts are checked against the values recorded when the case was
chosen (notebook x9u); the script stops if they differ.

The left column is the text each step adds, verbatim from the benchmark item the models were shown (the case
presentation in the frozen cases file), wrapped at a fixed character width. No text is typed by hand.

Outputs: fig1_example_case.png (Figure 1 of the manuscript) and example_counts.json.
Usage: python fig_example.py --cases data/cases_s2.jsonl --frontier data/frontier_openrouter_g2j.jsonl \
           --gen data/comparison_after_refill_g2i.jsonl --out-dir rerun/fig_example
Changed from code/x9z/figures/fig_example.py (12 December 2026): the expected frontier answers are those of the corrected
second run, and the outline marking steps where all three frontier models chose the same wrong option is computed from
the data instead of being fixed at steps 4 and 6.
Uses only DejaVu Sans (shipped with matplotlib) so the output does not depend on installed fonts.
"""
import argparse
import collections
import hashlib
import textwrap
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.hashsalt": "x9z", "path.simplify": False})
INK, MUTE, GRID = "#222222", "#666666", "#e3e1dc"
META = {"Software": None}
CASE = "mcr_test_PMC8123563"
FRONTIER = [("fable", "Fable"), ("astra", "Astra"), ("argon", "Argon")]
N_COMPARISON = 26
CORRECT = "A"
# option key: (short code, legend label, fill, text colour on the fill)
OPT = {"A": ("MTC", "Medullary thyroid carcinoma (reference answer)", "#2a78d6", "white"),
       "B": ("TB", "Miliary tuberculosis", "#eb6834", "white"),
       "C": ("Lung", "Primary lung adenocarcinoma", "#eda100", INK),
       "D": ("PTC", "Papillary thyroid carcinoma", "#1baf7a", INK),
       "E": ("NL", "A diagnosis not listed here", "#b9b6ae", INK)}
EXPECT_OPTIONS = {"A": "Medullary thyroid carcinoma", "B": "Miliary tuberculosis", "C": "Primary lung adenocarcinoma",
                  "D": "Papillary thyroid carcinoma", "E": "A diagnosis not listed here"}
TEXT_SHA = "7b0f711e8e98333755694ca5de6795cb66094be566665c3ba12e24e6f04850f0"  # SHA-256 of the full case text (UTF-8), recorded when the case was chosen
WRAP = 68
STEPS = ["1", "2", "3", "4", "6", "8", "final"]
# Frontier answers are those of the corrected second run (frontier_openrouter_g2j.jsonl: Fable and Astra of 5 November 2026,
# Argon as google/gemini-4-argon of 12 December 2026). With the November file (frontier_openrouter_g2g.jsonl, in which the
# third model was google/gemini-3.1-pro-preview) the Argon column was C, D, D, D, D, A, A; pass --allow-other-frontier to draw it.
EXPECT = {"1": ("DDE", {"B": 20, "E": 3, "D": 2, "C": 1}), "2": ("EDE", {"B": 21, "A": 2, "E": 1, "C": 1, "D": 1}),
          "3": ("EAE", {"B": 15, "D": 4, "E": 3, "A": 2, "C": 2}), "4": ("DDE", {"C": 11, "B": 8, "D": 4, "A": 2, "E": 1}),
          "6": ("DDD", {"C": 16, "A": 6, "D": 2, "E": 1, "B": 1}), "8": ("AAA", {"A": 23, "C": 2, "D": 1}),
          "final": ("AAA", {"A": 23, "E": 3})}


def compute(cases_path, frontier_path, gen_path):
    import analyze2 as A
    cases, _ = A.load_cases(cases_path)
    c = cases[CASE]
    assert c["options"] == EXPECT_OPTIONS and c["correct"] == "A", "case options changed"

    def tops(path, keep=None):
        ok, _ = A.latest_ok(path)
        out = {}
        for (m, cid, st), r in ok.items():
            if cid != CASE or st == "0" or m == "jev" or (keep and m not in keep):
                continue
            if r.get("probs"):
                out[(m, st)] = A.score(r["probs"], c)["top"]
            elif r.get("top_key") is not None:
                out[(m, st)] = r["top_key"]
        return out

    fr = tops(frontier_path, {k for k, _ in FRONTIER})
    gen = tops(gen_path)
    data = {}
    for s in STEPS:
        f = "".join(fr[(k, s)] for k, _ in FRONTIER)
        cnt = dict(collections.Counter(a for (m, st), a in gen.items() if st == s))
        data[s] = {"frontier": f, "comparison": cnt}
    return data, {s: c["texts"][s] for s in STEPS}


def increments(texts):
    """Text added at each step: the step's cumulative text minus the previous step's."""
    assert hashlib.sha256(texts["final"].encode("utf-8")).hexdigest() == TEXT_SHA, "case text changed"
    adds, prev = {}, ""
    for s in STEPS:
        assert texts[s].startswith(prev), f"step {s} does not extend the previous step"
        adds[s] = textwrap.wrap(texts[s][len(prev):].strip(), WRAP, break_long_words=False, break_on_hyphens=False)
        prev = texts[s]
    return adds


def check(data, allow_other_frontier=False):
    for s in STEPS:
        f, cnt = EXPECT[s]
        assert allow_other_frontier or data[s]["frontier"] == f, f"frontier answers differ at step {s}: {data[s]['frontier']}"
        assert data[s]["comparison"] == cnt, f"comparison counts differ at step {s}: {data[s]['comparison']}"
        assert sum(cnt.values()) == N_COMPARISON


def draw(data, adds, out):
    # one unit is 0.1 inch on both axes
    X_STEP, X_ADD, X_FR, FR_W, FR_GAP, X_BAR, BAR_W = 2.0, 7.5, 52.0, 5.4, 0.5, 71.0, 31.5
    CELL_H, LINE_H, PAD, HEAD_H, LEG_H = 3.3, 1.5, 2.3, 8.0, 9.5
    heights = [max(CELL_H + 2.0, len(adds[s]) * LINE_H + PAD) for s in STEPS]
    H = HEAD_H + sum(heights) + LEG_H
    fig = plt.figure(figsize=(10.4, H / 10), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 104)
    ax.set_ylim(0, H)
    ax.axis("off")
    y_top = H - HEAD_H
    head = dict(fontsize=9, color=MUTE, va="bottom")
    yh = y_top + 0.9
    ax.text(X_STEP, yh, "Step", ha="left", **head)
    ax.text(X_ADD, yh, "Text added at this step (verbatim)", ha="left", **head)
    for j, (_, name) in enumerate(FRONTIER):
        ax.text(X_FR + j * (FR_W + FR_GAP) + FR_W / 2, yh, name, ha="center", **head)
    ax.text(X_FR + 1.5 * FR_W + FR_GAP, yh + 2.6, "Frontier models", ha="center", fontsize=9.5, color=INK, va="bottom")
    ax.text(X_BAR, yh + 2.6, f"Comparison models (n = {N_COMPARISON})", ha="left", fontsize=9.5, color=INK, va="bottom")
    ax.text(X_BAR, yh, "number choosing each option", ha="left", **head)
    ax.plot([X_STEP, X_BAR + BAR_W], [y_top] * 2, color=GRID, lw=0.9)
    unit = BAR_W / N_COMPARISON
    gap = 0.22
    yc, top = {}, y_top
    for i, s in enumerate(STEPS):
        y = top - heights[i] / 2
        yc[s] = (y, heights[i])
        ax.text(X_STEP, y, "Full" if s == "final" else s, ha="left", va="center", fontsize=10.5, color=INK)
        n = len(adds[s])
        for li, line in enumerate(adds[s]):
            ax.text(X_ADD, y + ((n - 1) / 2 - li) * LINE_H, line, ha="left", va="center", fontsize=8.2, color=INK)
        for j, k in enumerate(data[s]["frontier"]):
            code, _, fill, tc = OPT[k]
            x = X_FR + j * (FR_W + FR_GAP)
            ax.add_patch(FancyBboxPatch((x + 0.25, y - CELL_H / 2 + 0.25), FR_W - 0.5, CELL_H - 0.5, boxstyle="round,pad=0.25,rounding_size=0.5", fc=fill, ec="none"))
            ax.text(x + FR_W / 2, y, code, ha="center", va="center", fontsize=8.6, color=tc)
        x = X_BAR
        for k, m in sorted(data[s]["comparison"].items()):  # fixed option order in every row
            code, _, fill, tc = OPT[k]
            w = m * unit
            ax.add_patch(Rectangle((x + gap / 2, y - CELL_H / 2), w - gap, CELL_H, fc=fill, ec="none"))
            if m >= 5:
                ax.text(x + w / 2, y, f"{code} {m}", ha="center", va="center", fontsize=8.6, color=tc)
            elif m >= 2:
                ax.text(x + w / 2, y, str(m), ha="center", va="center", fontsize=8.2, color=tc)
            x += w
        top -= heights[i]
        ax.plot([X_STEP, X_FR - 1.5], [top] * 2, color=GRID, lw=0.6 if i < len(STEPS) - 1 else 0.9)
        ax.plot([X_BAR, X_BAR + BAR_W], [top] * 2, color=GRID, lw=0.6 if i < len(STEPS) - 1 else 0.9)
    # outline: each run of consecutive steps at which all three frontier models chose the same wrong option (from the data)
    xr = X_FR + 3 * FR_W + 2 * FR_GAP + 0.6
    flag = [len(set(data[s]["frontier"])) == 1 and data[s]["frontier"][0] != CORRECT for s in STEPS]
    i = 0
    while i < len(STEPS):
        if flag[i]:
            j = i
            while j + 1 < len(STEPS) and flag[j + 1]:
                j += 1
            ya = yc[STEPS[i]][0] + CELL_H / 2 + 0.7
            yb = yc[STEPS[j]][0] - CELL_H / 2 - 0.7
            ax.add_patch(FancyBboxPatch((X_FR - 0.6, yb), xr - X_FR + 0.6, ya - yb, boxstyle="round,pad=0,rounding_size=0.7", fc="none", ec=INK, lw=1.1))
            i = j + 1
        else:
            i += 1
    yl = 5.6
    xs = [X_STEP, X_STEP + 46, X_STEP + 71, X_STEP, X_STEP + 46]
    ys = [yl, yl, yl, yl - 3.0, yl - 3.0]
    for (k, (code, lab, fill, tc)), x0, y0 in zip(OPT.items(), xs, ys):
        ax.add_patch(FancyBboxPatch((x0 + 0.25, y0 - 0.95), 5.0, 1.9, boxstyle="round,pad=0.25,rounding_size=0.5", fc=fill, ec="none"))
        ax.text(x0 + 2.75, y0, code, ha="center", va="center", fontsize=8, color=tc)
        ax.text(x0 + 6.6, y0, lab, ha="left", va="center", fontsize=8.6, color=INK)
    ax.add_patch(FancyBboxPatch((X_STEP + 71.25, yl - 3.95), 5.0, 1.9, boxstyle="round,pad=0,rounding_size=0.5", fc="none", ec=INK, lw=1.1))
    ax.text(X_STEP + 77.6, yl - 3.0, "all three frontier models\nchose the same wrong option", ha="left", va="center", fontsize=8.2, color=INK, linespacing=1.2)
    p = f"{out}/fig1_example_case.png"
    fig.savefig(p, facecolor="white", metadata=META)
    plt.close(fig)
    return p


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--frontier", required=True)
    ap.add_argument("--gen", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--allow-other-frontier", action="store_true", help="draw a frontier file other than the corrected second run (sensitivity)")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    d, texts = compute(a.cases, a.frontier, a.gen)
    check(d, a.allow_other_frontier)
    adds = increments(texts)
    json.dump({"case_id": CASE, "frontier_order": [k for k, _ in FRONTIER], "options": EXPECT_OPTIONS, "steps": d},
              open(f"{a.out_dir}/example_counts.json", "w"), indent=1)
    print(draw(d, adds, a.out_dir))
