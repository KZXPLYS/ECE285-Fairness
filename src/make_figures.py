"""Figures for the final report (PDF) and slides (PNG).

Run after the experiment scripts. Usage:

  python make_figures.py            report figures  -> results/figures/
  python make_figures.py --slides   slide versions  -> results/figures/slides/
                                    (larger text, no footnotes)

  fig0_pipeline            experimental pipeline (Methods section)
  fig1_age_bands           subscription rate by age band
  fig2_tradeoff            TPR gap vs recall, all methods, both schemes
  fig3_group_tpr           per-group TPR at 50% recall with 95% CIs
  fig4_gap_ci              TPR gap CIs at both operating points
  fig5_eg_bound            EG difference-bound sweep
  fig6_cutoff_sensitivity  TPR gap under 13 age partitions
  fig7_tpr_by_age          TPR by age band, three-group interventions
  fig8_opportunity_burden  per-group TPR (opportunity) and FPR (burden)
  fig9_price_of_fairness   profit lost and gap vs value/cost ratio
  fig10_proxy              how well the FTU inputs predict age
"""

import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from common import AGE_BANDS, FIG_DIR, GROUP_SCHEMES, RESULTS_DIR
from preprocessing import load_data


SLIDES = "--slides" in sys.argv
FS = 1.3 if SLIDES else 1.0   # font scale
OUT_DIR = FIG_DIR / "slides" if SLIDES else FIG_DIR

# Validated categorical palette (light mode), assigned in fixed order
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#8a8985"
GRID = "#e4e3df"
BOX = "#f3f2ee"
BOX_EDGE = "#c9c8c2"

METHOD_STYLE = {
    "Baseline": dict(color=SERIES[0], ls="-"),
    "FTU": dict(color=SERIES[1], ls="--"),
    "EO post-processing": dict(color=SERIES[2], ls="-"),
    "EG (bound 0.01)": dict(color=SERIES[3], ls="-"),
}

SCHEME_TITLE = {
    "binary": "Two groups (under 40 / 40+)",
    "three": "Three groups (<30 / 30-59 / 60+)",
}


def fs(size):
    return size * FS


plt.rcParams.update({
    "font.size": fs(9),
    "axes.titlesize": fs(9.5),
    "axes.labelsize": fs(9),
    "xtick.labelsize": fs(8.5),
    "ytick.labelsize": fs(8.5),
    "legend.fontsize": fs(8),
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK_2,
    "axes.titlecolor": INK,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "legend.frameon": False,
    "savefig.bbox": "tight",
    "savefig.dpi": 220,
})


def save(fig, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    exts = ["png"] if SLIDES else ["pdf", "png"]
    for ext in exts:
        fig.savefig(OUT_DIR / f"{name}.{ext}")
    plt.close(fig)
    where = "results/figures/slides" if SLIDES else "results/figures"
    print(f"Saved {where}/{name}")


def note(fig, text, y=-0.04):
    """Footnote for the report version only (the speaker explains on slides)."""
    if not SLIDES:
        fig.text(0.01, y, text, color=MUTED, fontsize=fs(7.5))


def pp(x):
    return 100 * np.asarray(x, dtype=float)


# ----------------------------------------------------------------------
# Pipeline diagram
# ----------------------------------------------------------------------

def box(ax, x, y, w, h, text, fill=BOX, edge=BOX_EDGE, size=7.5,
        weight="normal", color=INK):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
        fc=fill, ec=edge, lw=0.8,
    ))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs(size), color=color, weight=weight, linespacing=1.25)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=INK_2, lw=0.9,
                                shrinkA=0, shrinkB=0, mutation_scale=8))


def fig_pipeline():

    # Dense diagram: scale the canvas with the text so boxes still fit
    fig, ax = plt.subplots(figsize=(7.2 * FS, 3.5 * FS))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 54)
    ax.axis("off")

    ax.text(0, 52, "UCI Bank Marketing: 45,211 calls, 15 features "
            "(call duration removed)  →  60/20/20 split stratified by "
            "age group × outcome", fontsize=fs(8), color=INK_2,
            va="center")

    cols = {"train": (26, 23), "val": (52, 23), "test": (78, 22)}
    headers = {
        "train": "Train (60%, 27,126)\nfit models",
        "val": "Validation (20%, 9,042)\ntune decision rules",
        "test": "Test (20%, 9,043)\nevaluate once",
    }
    for key, (x, w) in cols.items():
        box(ax, x, 42, w, 7.5, headers[key], fill="#e3e2dc", size=7.5,
            weight="bold")

    rows = [
        ("Baseline", "no mitigation",
         "Logistic regression,\nall features",
         "One threshold for\ntarget recall"),
        ("FTU", "pre-processing",
         "Logistic regression,\nage removed",
         "One threshold for\ntarget recall"),
        ("EO post-processing", "post-proc. · Hardt et al.",
         "Reuse baseline\nscores",
         "One threshold per\ngroup → equal TPR"),
        ("EG (bound 0.01)", "in-proc. · Agarwal et al.",
         "Ensemble trained s.t.\nTPR parity, cost τ",
         "Choose τ for\ntarget recall"),
    ]

    h, gap, top = 7.6, 2.0, 40
    for i, (name, kind, train_txt, val_txt) in enumerate(rows):
        y = top - (i + 1) * h - i * gap
        color = METHOD_STYLE[name]["color"]
        ax.add_patch(FancyBboxPatch((0, y + 1.0), 1.1, h - 2.0,
                                    boxstyle="round,pad=0,rounding_size=0.5",
                                    fc=color, ec="none"))
        short = {"EO post-processing": "EO post-proc.",
                 "EG (bound 0.01)": "EG"}.get(name, name)
        ax.text(2.2, y + h * 0.62, short,
                fontsize=fs(8), color=INK, weight="bold", va="center")
        ax.text(2.2, y + h * 0.27, kind, fontsize=fs(6.8), color=INK_2,
                va="center")
        box(ax, cols["train"][0], y, cols["train"][1], h, train_txt)
        box(ax, cols["val"][0], y, cols["val"][1], h, val_txt)
        arrow(ax, cols["train"][0] + cols["train"][1], y + h / 2,
              cols["val"][0], y + h / 2)
        arrow(ax, cols["val"][0] + cols["val"][1], y + h / 2,
              cols["test"][0], y + h / 2)

    bottom = top - 4 * h - 3 * gap
    box(ax, cols["test"][0], bottom, cols["test"][1], top - bottom,
        "Metrics\nTPR gap (Equal Opp.)\nper-group TPR, FPR\nrecall, bal. acc.,\n"
        "precision, profit\n\nUncertainty\n95% paired bootstrap\n"
        "5 random splits", size=7.2)

    save(fig, "fig0_pipeline")


# ----------------------------------------------------------------------
# Data and main results
# ----------------------------------------------------------------------

def fig_age_bands():

    df = load_data()
    rows = []

    for label, lo, hi in AGE_BANDS:
        m = (df["age"] >= lo) & (df["age"] < hi)
        rows.append({
            "age_band": label,
            "records": int(m.sum()),
            "subscribers": int(df.loc[m, "y"].sum()),
            "subscription_rate": df.loc[m, "y"].mean(),
        })

    bands = pd.DataFrame(rows)
    bands.to_csv(RESULTS_DIR / "age_band_rates.csv", index=False)

    overall = df["y"].mean()

    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    x = np.arange(len(bands))
    ax.bar(x, pp(bands["subscription_rate"]), width=0.62,
           color=SERIES[0], zorder=2)

    for xi, rate in enumerate(bands["subscription_rate"]):
        ax.text(xi, 100 * rate + 0.8, f"{100 * rate:.1f}%",
                ha="center", va="bottom", color=INK, fontsize=fs(8.5))

    ax.axhline(100 * overall, color=INK_2, lw=1, ls=":", zorder=1)
    ax.text(3.5, 100 * overall + 6.5, f"overall {100 * overall:.1f}%",
            ha="center", va="bottom", color=INK_2, fontsize=fs(8))
    ax.annotate("", xy=(3.5, 100 * overall + 0.3),
                xytext=(3.5, 100 * overall + 6.2),
                arrowprops=dict(arrowstyle="-", color=INK_2, lw=0.8))

    ax.axvline(2.5, color=MUTED, lw=1, ls="--", zorder=1)
    ax.text(2.45, 36, "binary cutoff (40)", ha="right", va="top",
            color=INK_2, fontsize=fs(8))

    ticks = (list(bands["age_band"]) if SLIDES else
             [f"{b}\nn={n:,}"
              for b, n in zip(bands["age_band"], bands["records"])])
    ax.set_xticks(x, ticks, fontsize=fs(8))
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 38)
    ax.set_ylabel("Subscription rate (%)")
    ax.set_xlabel("Age band")
    ax.set_title("Subscription rate is U-shaped in age", loc="left")

    save(fig, "fig1_age_bands")


def tradeoff_curves(test):
    """Curves of (recall, gap) for each method on the test split."""

    curves = {}

    for method in ["Baseline", "FTU", "EO post-processing"]:
        sub = test[(test["method"] == method)
                   & np.isclose((test["target_recall"] * 10) % 1, 0)]
        curves[method] = sub.sort_values("recall")

    eg = test[(test["method"] == "EG") & (test["bound"] == 0.01)]
    curves["EG (bound 0.01)"] = eg.sort_values("recall")

    return curves


def fig_tradeoff():

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))

    for ax, scheme in zip(axes, GROUP_SCHEMES):

        df = pd.read_csv(RESULTS_DIR / f"tradeoff_{scheme}.csv")
        test = df[df["split"] == "test"]
        curves = tradeoff_curves(test)

        base = curves["Baseline"]
        ax.fill_between(pp(base["recall"]), pp(base["TPR_gap_lo"]),
                        pp(base["TPR_gap_hi"]), color=SERIES[0],
                        alpha=0.10, lw=0, zorder=1)

        for method, sub in curves.items():
            style = METHOD_STYLE[method]
            ax.plot(pp(sub["recall"]), pp(sub["TPR_gap"]), lw=1.6,
                    marker="o", ms=3.2, mec="white", mew=0.6,
                    label=method, zorder=3, **style)

        opt = test[test["method"] == "ThresholdOptimizer"]
        ax.plot(pp(opt["recall"]), pp(opt["TPR_gap"]), marker="D", ms=5.5,
                color=SERIES[2], mec="white", mew=0.8, ls="none", zorder=4,
                label="ThresholdOptimizer (max bal. acc.)")

        ax.set_title(SCHEME_TITLE[scheme], loc="left")
        ax.set_xlabel("Test recall (%)")
        ax.set_xlim(5, 95)
        ax.set_ylim(bottom=0)
        ax.set_ylabel("Test TPR gap (pp)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center",
               ncol=3 if SLIDES else 5, bbox_to_anchor=(0.5, -0.06),
               handlelength=2.2)
    fig.tight_layout()
    if SLIDES:
        fig.subplots_adjust(bottom=0.36)
    note(fig, "Shaded band: 95% bootstrap CI for the baseline. All decision "
         "rules tuned on validation; points are test-set results.", y=-0.13)

    save(fig, "fig2_tradeoff")


def grouped_bars(ax, df, groups, methods, metric, labels):
    width = 0.8 / len(groups)
    x = np.arange(len(methods))

    for i, g in enumerate(groups):
        sub = df.set_index("method").loc[methods]
        vals = sub[f"{metric}[{g}]"]
        err = [pp(vals - sub[f"{metric}[{g}]_lo"]),
               pp(sub[f"{metric}[{g}]_hi"] - vals)]
        pos = x - 0.4 + width * (i + 0.5)
        ax.bar(pos, pp(vals), width=width - 0.03, color=SERIES[i],
               label=g, zorder=2)
        ax.errorbar(pos, pp(vals), yerr=err, fmt="none", ecolor=INK_2,
                    elinewidth=0.9, capsize=1.8, zorder=3)

    ax.set_xticks(x, labels, fontsize=fs(7.5))
    ax.tick_params(axis="x", length=0)


def fig_group_tpr():

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7),
                             gridspec_kw={"width_ratios": [1, 1.3]})
    methods = list(METHOD_STYLE)
    labels = (["Baseline", "FTU", "EO", "EG"] if SLIDES else
              ["Baseline", "FTU", "EO post-\nprocessing", "EG\n(0.01)"])

    for ax, scheme in zip(axes, GROUP_SCHEMES):
        df = pd.read_csv(RESULTS_DIR / f"final_test_{scheme}.csv")
        df = df[df["point"] == "recall50"]
        groups = GROUP_SCHEMES[scheme]
        grouped_bars(ax, df, groups, methods, "TPR", labels)
        ax.set_ylim(0, 100)
        ax.set_title(SCHEME_TITLE[scheme], loc="left")
        ax.legend(loc="upper left", ncol=len(groups), handlelength=1.0,
                  columnspacing=0.8)

    axes[0].set_ylabel("Test TPR (%)")
    fig.tight_layout()
    note(fig, "Operating point: every method tuned on validation to 50% "
         "recall. Error bars: 95% bootstrap CIs.")

    save(fig, "fig3_group_tpr")


def fig_gap_ci():

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    methods = list(METHOD_STYLE)

    for ax, scheme in zip(axes, GROUP_SCHEMES):

        df = pd.read_csv(RESULTS_DIR / f"final_test_{scheme}.csv")

        for j, (point, label) in enumerate(
            [("default", "threshold 0.5 / default"),
             ("recall50", "50% recall")]
        ):
            sub = df[df["point"] == point].set_index("method").loc[methods]
            y = np.arange(len(methods)) + (0.17 if j == 0 else -0.17)
            ax.errorbar(
                pp(sub["TPR_gap"]), y,
                xerr=[pp(sub["TPR_gap"] - sub["TPR_gap_lo"]),
                      pp(sub["TPR_gap_hi"] - sub["TPR_gap"])],
                fmt="o" if j == 0 else "s", ms=4.5, color=SERIES[j],
                ecolor=SERIES[j], elinewidth=1.4, capsize=0,
                mec="white", mew=0.6, label=label,
            )

        ax.axvline(0, color=INK_2, lw=0.9, zorder=1)
        ax.set_yticks(np.arange(len(methods)), methods)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_xlabel("Test TPR gap (pp), 95% CI")
        ax.set_title(SCHEME_TITLE[scheme], loc="left")

    axes[0].invert_yaxis()  # shared y-axis: invert once
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2,
               bbox_to_anchor=(0.99, 1.08))
    fig.tight_layout()
    note(fig, "CI of the signed TPR difference between the two groups that "
         "are farthest apart; an interval crossing 0 means the gap is not "
         "distinguishable from zero.")

    save(fig, "fig4_gap_ci")


def fig_eg_bound():

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))

    for j, scheme in enumerate(GROUP_SCHEMES):

        df = pd.read_csv(RESULTS_DIR / f"tradeoff_{scheme}.csv")
        eg = df[(df["split"] == "test") & (df["method"] == "EG")
                & (df["tau"] == 0.2)].sort_values("bound")
        base = df[(df["split"] == "test") & (df["method"] == "Baseline")
                  & (df["tau"] == 0.2)]

        for ax, metric, label in [
            (axes[0], "TPR_gap", "Test TPR gap (pp)"),
            (axes[1], "recall", "Test recall (%)"),
        ]:
            ax.plot(eg["bound"], pp(eg[metric]), marker="o", ms=4,
                    lw=1.6, color=SERIES[j], mec="white", mew=0.6,
                    label=SCHEME_TITLE[scheme])
            ax.axhline(pp(base[metric]).item(), color=SERIES[j], lw=1,
                       ls=":", alpha=0.9)
            ax.set_xscale("log")
            ax.set_xlabel("EG difference bound (log scale)")
            ax.set_ylabel(label)

    axes[0].set_ylim(bottom=0)
    axes[0].set_title("Fairness: TPR gap", loc="left")
    axes[1].set_title("Utility: recall", loc="left")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.4 if SLIDES else 0.26)
    fig.legend(handles, labels, loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, 0.0))
    note(fig, "EG with operating point tau = 0.2. Dotted lines: "
         "unconstrained baseline at threshold 0.2.", y=-0.06)

    save(fig, "fig5_eg_bound")


# ----------------------------------------------------------------------
# Robustness, ethics and economics
# ----------------------------------------------------------------------

THREE_METHODS = ["Baseline", "EO post-processing", "EG (bound 0.01)"]


def fig_cutoff_sensitivity():

    df = pd.read_csv(RESULTS_DIR / "cutoff_sensitivity.csv",
                     dtype={"cutoffs": str})
    order = list(dict.fromkeys(df["cutoffs"]))

    def label(c):
        groups = df.loc[df["cutoffs"] == c, "groups"].iloc[0]
        tag = {"40": "  (proposal)", "30/60": "  (main)"}.get(c, "")
        return groups.replace(" | ", " / ") + tag

    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    offsets = dict(zip(THREE_METHODS, [-0.24, 0.0, 0.24]))

    for method in THREE_METHODS:
        sub = df[df["method"] == method].set_index("cutoffs").loc[order]
        y = np.arange(len(order)) + offsets[method]
        ax.errorbar(
            pp(sub["TPR_gap"]), y,
            xerr=[pp(sub["TPR_gap"] - sub["TPR_gap_lo"]),
                  pp(sub["TPR_gap_hi"] - sub["TPR_gap"])],
            fmt="o", ms=4, color=METHOD_STYLE[method]["color"],
            elinewidth=1.2, capsize=0, mec="white", mew=0.5,
            label=method.replace(" (bound 0.01)", ""),
        )

    n_single = int((df.drop_duplicates("cutoffs")["n_groups"] == 2).sum())
    ax.axhline(n_single - 0.5, color=MUTED, lw=0.8, ls="--")
    ax.axvline(0, color=INK_2, lw=0.9, zorder=1)
    ax.set_yticks(np.arange(len(order)), [label(c) for c in order],
                  fontsize=fs(7.8))
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_xlabel("Test TPR gap at 50% recall (pp), 95% CI")
    ax.set_title("Every partition that isolates a tail shows a large "
                 "baseline gap", loc="left")
    handles, labels = ax.get_legend_handles_labels()
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.2)
    fig.legend(handles, labels, loc="lower center", ncol=3,
               bbox_to_anchor=(0.6, 0.0))
    note(fig, "Each method re-tuned on validation for each partition. "
         "Top block: one cutoff; bottom block: two cutoffs.", y=-0.03)

    save(fig, "fig6_cutoff_sensitivity")


def fig_tpr_by_age():

    df = pd.read_csv(RESULTS_DIR / "tpr_by_age_band.csv")
    bands = [b for b, _, _ in AGE_BANDS]
    positives = (df[df["method"] == "Baseline"].set_index("age_band")
                 .loc[bands, "positives"])

    fig, ax = plt.subplots(figsize=(5.6, 2.8))
    x = np.arange(len(bands))

    for k, method in enumerate(THREE_METHODS):
        sub = df[df["method"] == method].set_index("age_band").loc[bands]
        xs = x + (k - 1) * 0.08
        ax.errorbar(xs, pp(sub["TPR"]),
                    yerr=[pp(sub["TPR"] - sub["TPR_lo"]),
                          pp(sub["TPR_hi"] - sub["TPR"])],
                    color=METHOD_STYLE[method]["color"], lw=1.6, marker="o",
                    ms=4, mec="white", mew=0.5, elinewidth=0.8, capsize=0,
                    label=method.replace(" (bound 0.01)", ""))

    for b in (1.5, 4.5):
        ax.axvline(b, color=MUTED, lw=0.8, ls="--", zorder=1)

    ax.set_xticks(x, [f"{b}\n{n} subs." for b, n in zip(bands, positives)],
                  fontsize=fs(7.8))
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Test TPR (%)")
    ax.set_title("TPR by age band at 50% recall", loc="left")
    ax.legend(loc="upper center", ncol=3)
    fig.tight_layout()
    note(fig, "Dashed lines: group boundaries (30, 60) used by EO and EG. "
         "Error bars: 95% bootstrap CIs; 'subs.' = test subscribers.")

    save(fig, "fig7_tpr_by_age")


def fig_opportunity_burden():

    df = pd.read_csv(RESULTS_DIR / "final_test_three.csv")
    df = df[df["point"] == "recall50"]
    groups = GROUP_SCHEMES["three"]
    labels = ["Baseline", "EO post-\nprocessing", "EG\n(0.01)"]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))

    titles = (
        ["Opportunity (TPR)", "Burden (FPR)"] if SLIDES else
        ["Opportunity: subscribers who are called (TPR)",
         "Burden: non-subscribers who are called (FPR)"]
    )

    for ax, metric, title in [
        (axes[0], "TPR", titles[0]),
        (axes[1], "FPR", titles[1]),
    ]:
        grouped_bars(ax, df, groups, THREE_METHODS, metric, labels)
        ax.set_ylim(0, 100)
        ax.set_title(title, loc="left", fontsize=fs(9))
        ax.set_ylabel(f"Test {metric} (%)")

    axes[0].legend(loc="upper right", ncol=3, handlelength=1.0,
                   columnspacing=0.8)
    fig.tight_layout()
    note(fig, "Three groups, every method tuned to 50% validation recall. "
         "Error bars: 95% bootstrap CIs.")

    save(fig, "fig8_opportunity_burden")


def fig_price_of_fairness():

    df = pd.read_csv(RESULTS_DIR / "price_of_fairness.csv")
    df = df[df["scheme"] == "three"]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))

    for method in ["EO post-processing", "EG (bound 0.01)"]:
        sub = df[df["method"] == method].sort_values("value_cost_ratio")
        axes[0].errorbar(
            sub["value_cost_ratio"], sub["profit_loss_vs_baseline"],
            yerr=[sub["profit_loss_vs_baseline"] - sub["profit_loss_lo"],
                  sub["profit_loss_hi"] - sub["profit_loss_vs_baseline"]],
            color=METHOD_STYLE[method]["color"], lw=1.6, marker="o", ms=4,
            mec="white", mew=0.5, elinewidth=0.8, capsize=0,
            label=method.replace(" (bound 0.01)", ""),
        )

    for method in THREE_METHODS:
        sub = df[df["method"] == method].sort_values("value_cost_ratio")
        axes[1].plot(sub["value_cost_ratio"], pp(sub["TPR_gap"]),
                     color=METHOD_STYLE[method]["color"], lw=1.6,
                     marker="o", ms=4, mec="white", mew=0.5,
                     label=method.replace(" (bound 0.01)", ""))

    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks([2, 3, 5, 10, 20], ["2", "3", "5", "10", "20"])
        ax.minorticks_off()
        ax.set_xlabel("Value of a subscriber / cost of a call")

    axes[0].axhline(0, color=INK_2, lw=0.9, zorder=1)
    axes[0].set_ylabel("Profit lost vs baseline\n(calls per 1,000 customers)")
    axes[0].set_title("Price of fairness", loc="left")
    axes[1].set_ylim(bottom=0)
    axes[1].set_ylabel("Test TPR gap (pp)")
    axes[1].set_title("What the price buys", loc="left")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.33 if SLIDES else 0.3)
    fig.legend(handles, labels, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, 0.0))
    note(fig, "Three groups. Each method picks its profit-maximizing "
         "operating point on validation; test results with 95% paired "
         "bootstrap CIs. Profit in units of one call's cost.", y=-0.06)

    save(fig, "fig9_price_of_fairness")


def fig_proxy():

    df = pd.read_csv(RESULTS_DIR / "proxy_auc.csv")
    df = df[df["target"].str.startswith("Age")].iloc[::-1]

    fig, ax = plt.subplots(figsize=(5.0, 1.9))
    y = np.arange(len(df))
    ax.barh(y, df["value"] - 0.5, left=0.5, height=0.55, color=SERIES[0],
            zorder=2)
    for yi, v in zip(y, df["value"]):
        ax.text(v + 0.01, yi, f"{v:.2f}", va="center", color=INK,
                fontsize=fs(8.5))

    ax.set_yticks(y, ["Predict " + t[4:].replace("Age ", "")
                      for t in df["target"]])
    ax.set_xlim(0.5, 1.0)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_xlabel("Test ROC-AUC from the FTU inputs (0.5 = no information)")
    ax.set_title("Age is recoverable without the age column", loc="left")
    fig.tight_layout()
    note(fig, "Strongest proxies: job = retired, job = student, "
         "marital = single.", y=-0.12)

    save(fig, "fig10_proxy")


if __name__ == "__main__":

    fig_pipeline()
    fig_age_bands()
    fig_tradeoff()
    fig_group_tpr()
    fig_gap_ci()
    fig_eg_bound()
    fig_cutoff_sensitivity()
    fig_tpr_by_age()
    fig_opportunity_burden()
    fig_price_of_fairness()
    fig_proxy()
