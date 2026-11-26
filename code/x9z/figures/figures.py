"""Figures 2, 3 and 4 of the monoculture manuscript (draft 11 numbering), drawn from saved x9e and x9m outputs (no model
calls, no resampling). Figure 1, the worked example case, is drawn by fig_example.py in this folder.

This is code/x9r/figures/figures.py with the wording inside the images brought into line with the manuscript text
(panel for triple, five equal groups for quintiles, frontier models for frontier trio, vote for plurality) and the
output files renamed to the new figure numbers. No data, geometry, colour or marker is changed.

Figure 2: outputs/x9l_snapshot/x9e/gradient5.csv, columns model, era, accuracy, excess, lo, hi (one row per comparison
          model; excess is the mean leave-pair-out excess over its three frontier pairs, lo/hi its 95% case-bootstrap
          interval); gradient5_summary.json, gradient.linear (slope, intercept, slope_ci95, r2) and
          gradient.frontier_vs_line (frontier_accuracy, observed_excess).

Figure 3: outputs/x9m/triples_b3.csv, columns mean_acc, n_frontier_members, obs_minus_B2, obs_minus_B3c.
          The five equal groups are pandas.qcut(mean_acc, 5) over all 2,462 panels (as in Table 3); the frontier panel is
          the row with n_frontier_members == 3; the dotted line is max(mean_acc) over rows with n_frontier_members == 0.
Figure 4: outputs/x9m/downstream_models.csv, rows with policy == "random", columns acc,
          rescue_minus_uniform, rescue_minus_uniform_ci, attraction_cond_minus_field, attraction_cond_minus_field_ci.

Usage: python figures.py --x9m-dir outputs/x9m --x9e-dir outputs/x9l_snapshot/x9e --out-dir rerun/figures
Uses only DejaVu Sans (shipped with matplotlib) so the output does not depend on installed fonts.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import matplotlib.transforms as mtrans  # noqa: E402
import pandas as pd  # noqa: E402

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "svg.hashsalt": "x9z", "path.simplify": False})
BLUE, ORANGE, INK, MUTE, GRID, BAR = "#2a78d6", "#eb6834", "#222222", "#666666", "#e3e1dc", "#d6d3cc"
META = {"Software": None}
LAB = {"gemma-2-27b": "Gemma 2 27B", "gemini-2.5-pro": "Gemini 2.5 Pro", "qwen3.8-max-0902": "Qwen 3.8 Max", "gpt-5-2025-08-07": "GPT-5", "gpt-4.1-2025-04-14": "GPT-4.1",
       "deepseek-v4-pro-0813": "DeepSeek V4 Pro", "llama-3.1-8b": "Llama 3.1 8B", "aion-rp-llama-3.1-8b": "Aion 8B"}


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTE)
    ax.tick_params(colors=MUTE)
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax.axhline(0, color=MUTE, lw=0.9, zorder=0)


def fig1(x9e, out):
    G = pd.read_csv(f"{x9e}/gradient5.csv")
    S = json.load(open(f"{x9e}/gradient5_summary.json"))["gradient"]
    lin, fv = S["linear"], S["frontier_vs_line"]
    fig, ax = plt.subplots(figsize=(7.4, 5.0), dpi=300)
    style(ax)
    years = {"2024": (BLUE, "o"), "2025": ("#1baf7a", "s"), "2026": ("#eda100", "^")}
    xs = [G["accuracy"].min() - 0.02, max(G["accuracy"].max(), fv["frontier_accuracy"]) + 0.01]
    ax.plot(xs, [lin["slope"] * x + lin["intercept"] for x in xs], color=INK, lw=1.4, zorder=2)
    for yr, (col, mk) in years.items():
        g = G[G["era"].astype(str) == yr]
        for _, r in g.iterrows():
            ax.plot([r["accuracy"]] * 2, [r["lo"], r["hi"]], color=BAR, lw=1.6, zorder=1, solid_capstyle="round")
        ax.scatter(g["accuracy"], g["excess"], s=34, marker=mk, color=col, edgecolor="white", linewidth=0.8, zorder=3, label=f"Comparison model, {yr}")
    ax.scatter([fv["frontier_accuracy"]], [fv["observed_excess"]], marker="*", s=170, color=ORANGE, zorder=4, label="Frontier models, with each other")
    offs = {"aion-rp-llama-3.1-8b": (7, -3, "left"), "llama-3.1-8b": (7, -3, "left"), "gemma-2-27b": (7, -3, "left"),
            "gpt-5-2025-08-07": (7, 5, "left"), "deepseek-v4-pro-0813": (-7, 9, "right"),
            "qwen3.8-max-0902": (0, -46, "center")}
    # labels placed in open space with a thin leader line, where the top cluster leaves no room beside the point
    leaders = {"gemini-2.5-pro": (0.565, 0.150, "right")}
    for _, r in G.iterrows():
        name = LAB.get(r["model"], r["model"])
        if r["model"] in offs:
            dx, dy, ha = offs[r["model"]]
            ax.annotate(name, (r["accuracy"], r["excess"]), xytext=(dx, dy), textcoords="offset points", fontsize=8, color=INK, ha=ha, va="center")
        elif r["model"] in leaders:
            tx, ty, ha = leaders[r["model"]]
            ax.annotate(name, (r["accuracy"], r["excess"]), xytext=(tx, ty), textcoords="data", fontsize=8, color=INK, ha=ha, va="center",
                        arrowprops=dict(arrowstyle="-", color=MUTE, lw=0.6, shrinkA=2, shrinkB=4))
    lo, hi = lin["slope_ci95"]
    ax.text(0.98, 0.07, f"Slope {lin['slope']:.2f} (95% CI {lo:.2f} to {hi:.2f}); R\u00b2 {lin['r2']:.2f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5, color=INK)
    ax.set_xlabel("Comparison model's accuracy", color=INK)
    ax.set_ylabel("Excess agreement with the frontier models\non wrong answers", color=INK)
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    fig.tight_layout()
    p = f"{out}/fig2_agreement_by_accuracy.png"
    fig.savefig(p, facecolor="white", metadata=META)
    plt.close(fig)
    return p


def fig2(x9m, out):
    T = pd.read_csv(f"{x9m}/triples_b3.csv")
    T["q"] = pd.qcut(T["mean_acc"], 5, labels=False)
    fr = T[T["n_frontier_members"] == 3].iloc[0]
    rest = T[T["n_frontier_members"] < 3]
    xmax0 = T.loc[T["n_frontier_members"] == 0, "mean_acc"].max()
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), dpi=300, sharey=True)
    for ax, col, title in ((axs[0], "obs_minus_B2", "B2: simple benchmark"),
                           (axs[1], "obs_minus_B3c", "B3c: difficulty-adjusted benchmark")):
        style(ax)
        ax.scatter(rest["mean_acc"], rest[col], s=3, color=BLUE, alpha=0.25, lw=0, label=f"Panels other than the frontier panel ({len(rest):,})")
        g = T.groupby("q").agg(x=("mean_acc", "mean"), y=(col, "mean"))
        ax.plot(g["x"], g["y"], color=INK, lw=2, marker="o", ms=5, label="Average of each of five equal groups")
        ax.scatter([fr["mean_acc"]], [fr[col]], marker="*", s=140, color=ORANGE, zorder=4, label="Frontier panel")
        ax.axvline(xmax0, color=MUTE, ls=":", lw=1)
        ax.text(xmax0 + 0.003, 0.99, "highest mean accuracy\nwithout a frontier model", fontsize=8, color=MUTE, va="top", transform=mtrans.blended_transform_factory(ax.transData, ax.transAxes))
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xlabel("Mean member accuracy of the panel", color=INK)
    axs[0].set_ylabel("Observed vote accuracy minus benchmark", color=INK)
    axs[0].legend(loc="lower left", fontsize=8, frameon=False)
    fig.tight_layout(w_pad=2.5)
    p = f"{out}/fig3_panels.png"
    fig.savefig(p, facecolor="white", metadata=META)
    plt.close(fig)
    return p


def fig3(x9m, out):
    D = pd.read_csv(f"{x9m}/downstream_models.csv")
    D = D[D["policy"] == "random"]
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=300)
    specs = [(axs[0], "rescue_minus_uniform", "A. Rescue of frontier errors, minus guessing",
              "Right on frontier panel errors,\nminus even guessing",
              {"aion-rp-llama-3.1-8b": (6, 5, "left"), "llama-3.1-8b": (6, 5, "left"), "qwen3.8-max-0902": (-6, 6, "right"), "gpt-5-2025-08-07": (6, -12, "left")}),
             (axs[1], "attraction_cond_minus_field", "B. Attraction to the frontier's wrong answer",
              "Picks the frontier's wrong answer when wrong,\nminus the other comparison models",
              {"aion-rp-llama-3.1-8b": (6, 5, "left"), "llama-3.1-8b": (6, 5, "left"), "qwen3.8-max-0902": (-7, -30, "right"),
               "gpt-4.1-2025-04-14": (6, -12, "left"), "gpt-5-2025-08-07": (6, 6, "left"), "deepseek-v4-pro-0813": (-8, 4, "right")})]
    for ax, col, title, ylab, offs in specs:
        style(ax)
        for _, r in D.iterrows():
            lo, hi = json.loads(r[col + "_ci"])
            ax.plot([r["acc"]] * 2, [lo, hi], color=BAR, lw=1.6, zorder=1, solid_capstyle="round")
            ax.scatter([r["acc"]], [r[col]], s=30, color=BLUE, zorder=3, edgecolor="white", linewidth=0.8)
            if r["model"] in offs:
                dx, dy, ha = offs[r["model"]]
                ax.annotate(LAB[r["model"]], (r["acc"], r[col]), xytext=(dx, dy), textcoords="offset points", fontsize=8, color=INK, ha=ha)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xlabel("Comparison model's accuracy", color=INK)
        ax.set_ylabel(ylab, color=INK)
    fig.tight_layout(w_pad=3)
    p = f"{out}/fig4_rescue_attraction.png"
    fig.savefig(p, facecolor="white", metadata=META)
    plt.close(fig)
    return p


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--x9m-dir", required=True)
    ap.add_argument("--x9e-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    for p in (fig1(a.x9e_dir, a.out_dir), fig2(a.x9m_dir, a.out_dir), fig3(a.x9m_dir, a.out_dir)):
        print(p)
