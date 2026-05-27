# -*- coding: utf-8 -*-
"""
Ranking bar chart (paper style) — shot=1
Accuracy Rank (left) | AUROC Rank (right)
"""

import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import scikit_posthocs as sp
from scipy.stats import friedmanchisquare

# ──────────────────────────────────────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────────────────────────────────────

CATEGORY_MAP = {
    # Supervised
    "xgboost":        "Supervised",
    "lightgbm":       "Supervised",
    "mlp":            "Supervised",
    "lr":             "Supervised",
    "knn":            "Supervised",
    "catboost":       "Supervised",
    # Semi-supervised
    "meanteacher":    "Semi-supervised",
    "ict":            "Semi-supervised",
    "pl+noise":       "Semi-supervised",
    "pl+cutmix":      "Semi-supervised",
    "pl+shuffling":   "Semi-supervised",
    "pl+masking":     "Semi-supervised",
    "pl+sampling":    "Semi-supervised",
    "pl+rq":          "Semi-supervised",
    "vime_semi":      "Semi-supervised",
    # Unsupervised
    "stunt":          "Unsupervised",
    "scarf":          "Unsupervised",
    "auto_encoder":   "Unsupervised",
    "reconstruction": "Unsupervised",
    "binning":        "Unsupervised",
    "subtab":         "Unsupervised",
    "vime_self":      "Unsupervised",
    "saint":          "Unsupervised",
    # Foundation
    "hyperfast":      "Foundation",
    # Self-supervised
    "sslmasking":      "Self-supervised",
    "sslbinshuffling": "Self-supervised",
    "sslbinsampling":  "Self-supervised",
    "cl+noise":       "Self-supervised",
    "ours_sampling":  "Self-supervised",
    "ours_shuffling": "Self-supervised",
}

COLOR_MAP = {
    "Supervised":      "#4472C4",
    "Semi-supervised": "#ED7D31",
    "Unsupervised":    "#70AD47",
    "Foundation":      "#FF0000",
    "Self-supervised": "#7030A0",
}

DISPLAY_NAME = {
    "xgboost":        "XGBoost",
    "lightgbm":       "LightGBM",
    "mlp":            "MLP",
    "lr":             "LR",
    "knn":            "kNN",
    "catboost":       "CatBoost",
    "stunt":          "STUNT",
    "scarf":          "SCARF",
    "auto_encoder":   "AutoEncoder",
    "reconstruction": "Reconstruction",
    "binning":        "Binning",
    "subtab":         "SubTab",
    "vime_self":      "VIME-self",
    "vime_semi":      "VIME-semi",
    "saint":          "SAINT",
    "meanteacher":    "MeanTeacher",
    "ict":            "ICT",
    "pl+noise":       "PL+Noise",
    "pl+cutmix":      "PL+CutMix",
    "pl+shuffling":   "PL+Shuffling",
    "pl+masking":     "PL+Masking",
    "pl+sampling":    "PL+Sampling",
    "pl+rq":          "PL+RQ",
    "hyperfast":      "HyperFast",
    "sslmasking":      "CL+Masking",
    "sslbinshuffling": "CL+Bin Shuffling",
    "sslbinsampling":  "CL+Bin Sampling",
    "cl+noise":       "CL+Noise",
    "ours_sampling":  "Ours(Sampling)",
    "ours_shuffling": "Ours(Shuffling)",
}

# ──────────────────────────────────────────────────────────────────────────────
# LOAD & COMPUTE RANKS
# ──────────────────────────────────────────────────────────────────────────────

df = pd.read_csv("aggregate_results.csv")
shot1 = df[df["shot"] == 1].copy()

# rank within each dataset: rank 1 = best (highest metric value)
shot1["rank_acc"]   = shot1.groupby("dataset_name")["acc_mean"].rank(
    ascending=False, method="average"
)
shot1["rank_auroc"] = shot1.groupby("dataset_name")["auroc_mean"].rank(
    ascending=False, method="average"
)

avg_ranks = (
    shot1.groupby("model")[["rank_acc", "rank_auroc"]]
    .mean()
    .rename(columns={"rank_acc": "avg_rank_acc", "rank_auroc": "avg_rank_auroc"})
    .reset_index()
)

# attach category / display name (fallback for unknown models)
avg_ranks["category"] = avg_ranks["model"].map(
    lambda m: CATEGORY_MAP.get(m, "Supervised")
)
avg_ranks["display"]  = avg_ranks["model"].map(
    lambda m: DISPLAY_NAME.get(m, m.upper())
)
avg_ranks["color"]    = avg_ranks["category"].map(COLOR_MAP)

# categories actually present in data
present_cats = list(dict.fromkeys(          # preserve insertion order
    cat for cat in COLOR_MAP                # keep COLOR_MAP ordering
    if cat in avg_ranks["category"].values
))

print("Models in data:", sorted(avg_ranks["model"].tolist()))
print("Categories present:", present_cats)
print(avg_ranks[["display", "category", "avg_rank_acc", "avg_rank_auroc"]]
      .sort_values("avg_rank_acc").to_string(index=False))

# ──────────────────────────────────────────────────────────────────────────────
# NEMENYI SIGNIFICANCE (shot=1, auroc_mean — only significant Friedman setting)
# Used to add border markers on AUROC subplot bars
# ──────────────────────────────────────────────────────────────────────────────
_pivot_auroc = df[df["shot"] == 1].pivot_table(
    index="dataset_name", columns="model", values="auroc_mean", aggfunc="mean"
).dropna(axis=1)

_nemenyi = sp.posthoc_nemenyi_friedman(_pivot_auroc.values)
_nemenyi.index   = _pivot_auroc.columns
_nemenyi.columns = _pivot_auroc.columns

# Rank series aligned to model names (lower = better)
_auroc_ranks = _pivot_auroc.rank(axis=1, ascending=False, method="average").mean()

def nemenyi_tier(model: str) -> str:
    """Return significance tier of `model` vs the worst-ranked model."""
    worst = _auroc_ranks.idxmax()
    if model == worst:
        return "none"
    p = _nemenyi.loc[model, worst]
    if p < 0.05:
        return "strict"      # ***
    if p < 0.10:
        return "borderline"  # ~
    return "none"

print("\nNemenyi tiers (auroc, shot=1, vs worst model):")
for m in sorted(avg_ranks["model"]):
    print(f"  {m:<16} {nemenyi_tier(m)}")

# ──────────────────────────────────────────────────────────────────────────────
# FIGURE SETUP
# ──────────────────────────────────────────────────────────────────────────────

n_models = len(avg_ranks)
plt.rcParams.update({
    "font.family":    "DejaVu Sans",
    "font.size":      10,
    "axes.linewidth": 0.8,
})

fig_h = max(5, n_models * 0.45)
fig, (ax_acc, ax_auroc) = plt.subplots(1, 2, figsize=(12, fig_h))

BAR_HEIGHT = 0.65

# ──────────────────────────────────────────────────────────────────────────────
# HELPER: draw one subplot
# ──────────────────────────────────────────────────────────────────────────────

def draw_ranking_subplot(ax, rank_col: str, xlabel: str,
                          show_significance: bool = False) -> None:
    """Draw one horizontal bar subplot.

    show_significance: if True, overlay border markers for Nemenyi tiers
        *** p<0.05  → solid black border, linewidth 2
        ~   p<0.10  → dashed gray  border, linewidth 1.5
    """
    data = avg_ranks.sort_values(rank_col, ascending=False).reset_index(drop=True)
    max_rank = data[rank_col].max()

    tick_max  = int(np.ceil(max_rank)) + 2
    tick_step = max(1, tick_max // 6)
    xticks    = list(range(0, tick_max + 1, tick_step))

    positions = np.arange(n_models)

    for i, row in data.iterrows():
        rank  = row[rank_col]
        color = row["color"]
        model = row["model"]

        ax.barh(i, rank, height=BAR_HEIGHT, color=color,
                linewidth=0, align="center")

        # significance border overlay
        if show_significance:
            tier = nemenyi_tier(model)
            if tier == "strict":
                ax.barh(i, rank, height=BAR_HEIGHT,
                        fill=False, edgecolor="#111111",
                        linewidth=2.0, align="center")
            elif tier == "borderline":
                ax.barh(i, rank, height=BAR_HEIGHT,
                        fill=False, edgecolor="#666666",
                        linewidth=1.5, linestyle="--", align="center")

        # rank value label
        label = f"{rank:.2f}"
        if show_significance:
            tier = nemenyi_tier(model)
            if tier == "strict":
                label += " ***"
            elif tier == "borderline":
                label += " ~"
        ax.text(rank + 0.05, i, label,
                va="center", fontsize=8, color="#333333")

    ax.set_xlim(0, max_rank + 1.5)
    ax.set_xticks(xticks)
    ax.set_ylim(-0.5, n_models - 0.5)
    ax.set_yticks(positions)
    ax.set_yticklabels(data["display"], fontsize=10)
    ax.set_xlabel(xlabel, fontsize=10, labelpad=6)

    ax.xaxis.grid(True, linestyle="--", alpha=0.5, linewidth=0.6, color="#CCCCCC")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

# ──────────────────────────────────────────────────────────────────────────────
# DRAW BOTH SUBPLOTS
# ──────────────────────────────────────────────────────────────────────────────

draw_ranking_subplot(ax_acc,   "avg_rank_acc",   "Accuracy Rank (1-shot)",  show_significance=False)
draw_ranking_subplot(ax_auroc, "avg_rank_auroc", "AUROC Rank (1-shot)",     show_significance=True)

# ──────────────────────────────────────────────────────────────────────────────
# LEGEND (left subplot only, lower right)
# ──────────────────────────────────────────────────────────────────────────────

# Category color patches
legend_patches = [
    mpatches.Patch(facecolor=COLOR_MAP[cat], label=cat, linewidth=0)
    for cat in present_cats
]
ax_acc.legend(
    handles=legend_patches,
    loc="lower right",
    framealpha=0.9,
    edgecolor="#CCCCCC",
    fontsize=9,
    handlelength=1.2,
    handleheight=1.2,
    handletextpad=0.6,
)

# Significance legend on AUROC subplot (upper left)
sig_handles = [
    mpatches.Patch(facecolor="white", edgecolor="#111111",
                   linewidth=2.0, label="p < 0.05  (sig. better than worst)"),
    mpatches.Patch(facecolor="white", edgecolor="#666666",
                   linewidth=1.5, linestyle="--",
                   label="p < 0.10  (borderline)"),
]
ax_auroc.legend(
    handles=sig_handles,
    loc="lower right",
    framealpha=0.9,
    edgecolor="#CCCCCC",
    fontsize=8,
    handlelength=1.8,
    handleheight=1.2,
    handletextpad=0.6,
    title="Nemenyi test (AUROC)",
    title_fontsize=8,
)

# ──────────────────────────────────────────────────────────────────────────────
# SAVE
# ──────────────────────────────────────────────────────────────────────────────

plt.tight_layout(pad=2.0)
plt.savefig(
    "ranking_chart_shot1.png",
    dpi=200,
    bbox_inches="tight",
    facecolor="white",
    edgecolor="none",
)
plt.show()
print("Saved: ranking_chart_shot1.png")
