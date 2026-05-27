# -*- coding: utf-8 -*-
"""
Statistical analysis: Friedman + Nemenyi post-hoc test + CD diagram
for model comparison across datasets (1-shot and 5-shot settings).
"""

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.stats import friedmanchisquare, rankdata
import scikit_posthocs as sp
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 0. Load data
# ─────────────────────────────────────────────
df = pd.read_csv("aggregate_results.csv")

print("=" * 70)
print("DATASET OVERVIEW")
print("=" * 70)
print(f"  Models   : {sorted(df['model'].unique())}")
print(f"  Shots    : {sorted(df['shot'].unique())}")
print(f"  Datasets : {df['dataset_id'].nunique()} "
      f"({list(df['dataset_name'].unique())})")
print(f"  Total rows: {len(df)}")


# ─────────────────────────────────────────────
# Helper: build a (datasets × models) pivot table
# ─────────────────────────────────────────────
def make_pivot(data: pd.DataFrame, metric: str) -> pd.DataFrame:
    pivot = data.pivot_table(
        index="dataset_name", columns="model", values=metric, aggfunc="mean"
    )
    # drop any model column that has NaN on any dataset
    pivot = pivot.dropna(axis=1)
    return pivot


# ─────────────────────────────────────────────
# Helper: Friedman test
# ─────────────────────────────────────────────
def run_friedman(pivot: pd.DataFrame, label: str) -> None:
    groups = [pivot[col].values for col in pivot.columns]
    stat, pval = friedmanchisquare(*groups)
    sig = "*** SIGNIFICANT" if pval < 0.05 else "not significant"
    print(f"\n  Friedman ({label}):")
    print(f"    chi2 = {stat:.4f},  p = {pval:.6f}  ->  {sig} (a = 0.05)")
    return stat, pval


# ─────────────────────────────────────────────
# Helper: average rank (lower rank = better)
# ─────────────────────────────────────────────
def average_ranks(pivot: pd.DataFrame) -> pd.Series:
    # rank each row (dataset) independently; ascending=False so best score=rank 1
    ranked = pivot.rank(axis=1, ascending=False, method="average")
    return ranked.mean().sort_values()


# ─────────────────────────────────────────────
# Helper: Nemenyi post-hoc
# ─────────────────────────────────────────────
def run_nemenyi(pivot: pd.DataFrame, label: str, avg_ranks: pd.Series) -> pd.DataFrame:
    ph = sp.posthoc_nemenyi_friedman(pivot.values)
    ph.index = pivot.columns
    ph.columns = pivot.columns

    print(f"\n  Average ranks — {label} (lower = better):")
    for m, r in avg_ranks.items():
        print(f"    {m:<20s}  {r:.4f}")

    print(f"\n  Nemenyi p-value matrix — {label}:")
    pd.set_option("display.float_format", lambda x: f"{x:.4f}")
    print(ph.to_string())

    # two-tier significance: *** p<0.05, ~ borderline p<0.10
    winners_strict     = set()  # p < 0.05
    winners_borderline = set()  # 0.05 <= p < 0.10
    for col in ph.columns:
        for row in ph.index:
            if col != row and avg_ranks[col] < avg_ranks[row]:
                p = ph.loc[row, col]
                if p < 0.05:
                    winners_strict.add(col)
                elif p < 0.10:
                    winners_borderline.add(col)
    # remove borderline if already strict
    winners_borderline -= winners_strict

    if winners_strict or winners_borderline:
        print(f"\n  Models better than >=1 other (Nemenyi, two-tailed):")
        for w in sorted(winners_strict, key=lambda m: avg_ranks[m]):
            print(f"    [***]  {w}  (avg rank = {avg_ranks[w]:.4f})  p < 0.05")
        for w in sorted(winners_borderline, key=lambda m: avg_ranks[m]):
            print(f"    [~]    {w}  (avg rank = {avg_ranks[w]:.4f})  borderline p < 0.10")
    else:
        print("\n  No model is statistically significantly better than all others.")

    return ph


# ─────────────────────────────────────────────
# Helper: CD diagram  (Demsar 2006 style)
# ─────────────────────────────────────────────
def cd_value(n_models: int, n_datasets: int, alpha: float = 0.05) -> float:
    """Critical Difference via Nemenyi (two-tailed, table values)."""
    # q_alpha for k groups at alpha=0.05 (from Demsar 2006, Table 5)
    q_alpha_table = {
        2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850,
        7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164,
    }
    q = q_alpha_table.get(n_models, 3.164)
    cd = q * np.sqrt(n_models * (n_models + 1) / (6 * n_datasets))
    return cd


def plot_cd_diagram(
    avg_ranks: pd.Series,
    n_datasets: int,
    title: str,
    filename: str,
    pval_matrix: pd.DataFrame,
) -> None:
    n_models = len(avg_ranks)
    cd = cd_value(n_models, n_datasets)

    # sort by rank (best = smallest rank on the left)
    ranks = avg_ranks.sort_values()
    model_names = ranks.index.tolist()
    rank_vals = ranks.values.tolist()

    fig_w = max(10, n_models * 1.5)
    fig, ax = plt.subplots(figsize=(fig_w, 4))
    ax.set_xlim(0.5, n_models + 0.5)
    ax.set_ylim(0, 3)
    ax.axis("off")

    y_axis = 2.0   # main rank axis
    y_model = 1.2  # label positions below axis
    y_clique = 2.5 # clique bars above axis

    # ── axis line ──────────────────────────────────────────────────────────
    ax.plot([1, n_models], [y_axis, y_axis], "k-", lw=1.5)
    for i, r in enumerate(rank_vals, 1):
        ax.plot(i, y_axis, "k|", ms=8, mew=1.5)
        ax.text(i, y_axis - 0.15, f"{r:.2f}", ha="center", va="top", fontsize=8)

    # ── model labels ───────────────────────────────────────────────────────
    for i, name in enumerate(model_names, 1):
        ax.text(i, y_model, name, ha="center", va="top", fontsize=9,
                rotation=30, rotation_mode="anchor")

    # ── CD bar ─────────────────────────────────────────────────────────────
    cd_x_start = 1.0
    cd_x_end   = 1.0 + cd * (n_models - 1) / (n_models - 1)  # scale to axis
    ax.annotate(
        "", xy=(cd_x_end, 2.85), xytext=(cd_x_start, 2.85),
        arrowprops=dict(arrowstyle="<->", color="black", lw=1.5),
    )
    ax.text(
        (cd_x_start + cd_x_end) / 2, 2.92,
        f"CD = {cd:.3f}", ha="center", va="bottom", fontsize=9,
    )

    # ── clique lines (pairs NOT significantly different at p≥0.05) ─────────
    pairs_ns = []
    for i, m1 in enumerate(model_names):
        for j, m2 in enumerate(model_names):
            if j <= i:
                continue
            if pval_matrix.loc[m1, m2] >= 0.05:
                pairs_ns.append((i + 1, j + 1))

    # merge overlapping pairs into contiguous clique bars
    cliques = []
    for (a, b) in pairs_ns:
        merged = False
        for c in cliques:
            if a <= max(c) and b >= min(c):
                c.update(range(a, b + 1))
                merged = True
                break
        if not merged:
            cliques.append(set(range(a, b + 1)))

    clique_colors = plt.cm.Set2(np.linspace(0, 1, max(len(cliques), 1)))
    bar_offsets = np.linspace(0.05, 0.25, max(len(cliques), 1))
    for k, clique in enumerate(cliques):
        x1, x2 = min(clique), max(clique)
        y_bar = y_axis + bar_offsets[k]
        ax.plot([x1, x2], [y_bar, y_bar], "-",
                color=clique_colors[k], lw=4, alpha=0.7, solid_capstyle="round")

    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  CD diagram saved → {filename}")


# ═══════════════════════════════════════════════════════════════════════════
# ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════

for shot in sorted(df["shot"].unique()):
    subset = df[df["shot"] == shot]
    label_shot = f"shot={shot}"

    print("\n")
    print("=" * 70)
    print(f"  SETTING: {label_shot.upper()}")
    print("=" * 70)

    for metric in ["acc_mean", "auroc_mean"]:
        pivot = make_pivot(subset, metric)
        label = f"{label_shot}, metric={metric}"

        print("\n" + "-" * 70)
        print(f"  METRIC: {metric}  |  {label_shot}")
        print("-" * 70)

        if pivot.shape[0] < 3 or pivot.shape[1] < 3:
            print("  Not enough data for Friedman test (need ≥3 datasets & models).")
            continue

        # 1. Friedman test
        stat, pval = run_friedman(pivot, label)

        # 2. Average ranks
        avg_ranks = average_ranks(pivot)

        # 3. Nemenyi post-hoc
        pval_matrix = run_nemenyi(pivot, label, avg_ranks)

        # 4. CD diagram
        fname = f"cd_diagram_{metric}_{label_shot.replace('=', '')}.png"
        plot_cd_diagram(
            avg_ranks,
            n_datasets=pivot.shape[0],
            title=f"Critical Difference Diagram\n({label_shot}, {metric})",
            filename=fname,
            pval_matrix=pval_matrix,
        )


# ═══════════════════════════════════════════════════════════════════════════
# DETAILED SUMMARY REPORT
# ═══════════════════════════════════════════════════════════════════════════

DISPLAY_NAME = {
    "xgboost":        "XGBoost",
    "lightgbm":       "LightGBM",
    "mlp":            "MLP",
    "stunt":          "STUNT",
    "sslmasking":     "CL+Masking",
    "sslbinshuffling":"CL+Bin Shuffling",
    "sslbinsampling": "CL+Bin Sampling",
}

def disp(m):
    return DISPLAY_NAME.get(m, m)

SEP  = "=" * 90
SEP2 = "-" * 90
SEP3 = "~" * 90

report_lines = []

def rprint(*args, **kwargs):
    line = " ".join(str(a) for a in args)
    report_lines.append(line)
    print(line, **kwargs)


# ──────────────────────────────────────────────────────────────────────
# SECTION 1: Raw performance per dataset (all shots)
# ──────────────────────────────────────────────────────────────────────
rprint("\n" + SEP)
rprint("SECTION 1: RAW PERFORMANCE PER DATASET")
rprint(SEP)

for shot in sorted(df["shot"].unique()):
    sub = df[df["shot"] == shot].copy()
    rprint(f"\n  [shot={shot}]")
    rprint(f"  {'Dataset':<22} {'Model':<16} {'Acc Mean':>9} {'Acc Std':>8} "
           f"{'AUROC Mean':>11} {'AUROC Std':>10}")
    rprint("  " + "-" * 82)
    for ds in sorted(sub["dataset_name"].unique()):
        ds_df = sub[sub["dataset_name"] == ds].sort_values("acc_mean", ascending=False)
        for _, row in ds_df.iterrows():
            rprint(f"  {ds:<22} {disp(row['model']):<16} "
                   f"{row['acc_mean']:>9.4f} {row['acc_std']:>8.4f} "
                   f"{row['auroc_mean']:>11.4f} {row['auroc_std']:>10.4f}")
        rprint()


# ──────────────────────────────────────────────────────────────────────
# SECTION 2: Per-dataset winner (best model per dataset per metric)
# ──────────────────────────────────────────────────────────────────────
rprint(SEP)
rprint("SECTION 2: BEST MODEL PER DATASET × SHOT × METRIC")
rprint(SEP)

for shot in sorted(df["shot"].unique()):
    sub = df[df["shot"] == shot]
    rprint(f"\n  [shot={shot}]")
    rprint(f"  {'Dataset':<22} {'Best (Accuracy)':<18} {'Acc':>7}  "
           f"{'Best (AUROC)':<18} {'AUROC':>7}")
    rprint("  " + "-" * 78)
    for ds in sorted(sub["dataset_name"].unique()):
        ds_df = sub[sub["dataset_name"] == ds]
        best_acc   = ds_df.loc[ds_df["acc_mean"].idxmax()]
        best_auroc = ds_df.loc[ds_df["auroc_mean"].idxmax()]
        rprint(f"  {ds:<22} {disp(best_acc['model']):<18} {best_acc['acc_mean']:>7.4f}  "
               f"{disp(best_auroc['model']):<18} {best_auroc['auroc_mean']:>7.4f}")


# ──────────────────────────────────────────────────────────────────────
# SECTION 3: Full Friedman summary table
# ──────────────────────────────────────────────────────────────────────
rprint("\n\n" + SEP)
rprint("SECTION 3: FRIEDMAN TEST SUMMARY (ALL SETTINGS)")
rprint(SEP)
rprint(f"\n  {'Setting':<12} {'Metric':<14} {'chi2':>8} {'p-value':>10} "
       f"{'Significant':>13}  {'Conclusion'}")
rprint("  " + "-" * 72)

friedman_results = {}
for shot in sorted(df["shot"].unique()):
    sub = df[df["shot"] == shot]
    for metric in ["acc_mean", "auroc_mean"]:
        pivot = make_pivot(sub, metric)
        if pivot.shape[0] < 3 or pivot.shape[1] < 3:
            continue
        groups = [pivot[col].values for col in pivot.columns]
        stat, pval = friedmanchisquare(*groups)
        sig = "YES ***" if pval < 0.05 else "no"
        conclusion = (
            "Significant differences exist between models"
            if pval < 0.05
            else "No significant difference"
        )
        rprint(f"  shot={shot:<7} {metric:<14} {stat:>8.4f} {pval:>10.6f} "
               f"{sig:>13}  {conclusion}")
        friedman_results[(shot, metric)] = (stat, pval, pivot)


# ──────────────────────────────────────────────────────────────────────
# SECTION 4: Average rank tables (all settings)
# ──────────────────────────────────────────────────────────────────────
rprint("\n\n" + SEP)
rprint("SECTION 4: AVERAGE RANK TABLES (lower rank = better model)")
rprint(SEP)

all_ranks = {}   # (shot, metric) -> pd.Series

for (shot, metric), (stat, pval, pivot) in friedman_results.items():
    ranked = pivot.rank(axis=1, ascending=False, method="average")
    avg_r  = ranked.mean().sort_values()
    all_ranks[(shot, metric)] = avg_r

    rprint(f"\n  [shot={shot}  |  {metric}]"
           f"  Friedman p={pval:.4f}"
           f"  {'(SIGNIFICANT)' if pval < 0.05 else ''}")
    rprint(f"  {'Rank':>4}  {'Model':<18}  {'Avg Rank':>9}  "
           f"  Per-dataset ranks")
    rprint("  " + "-" * 72)

    ds_cols = sorted(pivot.index)
    # per-dataset rank for display
    rank_per_ds = pivot.rank(axis=1, ascending=False, method="average")

    for rank_pos, (model, avg_val) in enumerate(avg_r.items(), 1):
        ds_ranks_str = "  ".join(
            f"{rank_per_ds.loc[ds, model]:.0f}" for ds in ds_cols
        )
        rprint(f"  #{rank_pos:<3}  {disp(model):<18}  {avg_val:>9.4f}    "
               f"[{ds_ranks_str}]")
    rprint(f"        {'':18}  {'':9}    "
           f" Datasets: {' | '.join(ds_cols)}")


# ──────────────────────────────────────────────────────────────────────
# SECTION 5: Side-by-side rank comparison (shot=1 vs shot=5)
# ──────────────────────────────────────────────────────────────────────
rprint("\n\n" + SEP)
rprint("SECTION 5: RANK COMPARISON — shot=1 vs shot=5")
rprint(SEP)

for metric in ["acc_mean", "auroc_mean"]:
    rprint(f"\n  Metric: {metric}")
    rprint(f"  {'Model':<18}  {'shot=1 rank':>11}  {'shot=5 rank':>11}  "
           f"{'Delta':>8}  {'Trend'}")
    rprint("  " + "-" * 60)

    r1 = all_ranks.get((1, metric), pd.Series(dtype=float))
    r5 = all_ranks.get((5, metric), pd.Series(dtype=float))
    all_models_m = sorted(set(r1.index) | set(r5.index))

    for m in sorted(all_models_m, key=lambda x: r1.get(x, 99)):
        v1 = r1.get(m, float("nan"))
        v5 = r5.get(m, float("nan"))
        if not (pd.isna(v1) or pd.isna(v5)):
            delta = v5 - v1
            trend = "improved" if delta < -0.3 else ("worse" if delta > 0.3 else "stable")
        else:
            delta = float("nan")
            trend = "N/A"
        rprint(f"  {disp(m):<18}  {v1:>11.4f}  {v5:>11.4f}  "
               f"{delta:>+8.4f}  {trend}")


# ──────────────────────────────────────────────────────────────────────
# SECTION 6: Nemenyi pairwise p-values (all settings, formatted)
# ──────────────────────────────────────────────────────────────────────
rprint("\n\n" + SEP)
rprint("SECTION 6: NEMENYI PAIRWISE COMPARISONS (ALL SETTINGS)")
rprint(SEP)
rprint("  Cells show p-value. Bold (*) = significant at p<0.05.")

for (shot, metric), (stat, pval, pivot) in friedman_results.items():
    avg_r = all_ranks[(shot, metric)]
    ph    = sp.posthoc_nemenyi_friedman(pivot.values)
    ph.index   = pivot.columns
    ph.columns = pivot.columns

    rprint(f"\n  [shot={shot}  |  {metric}]  "
           f"Friedman chi2={stat:.3f}  p={pval:.4f}"
           f"  {'<<< SIGNIFICANT' if pval < 0.05 else ''}")

    models_sorted = avg_r.index.tolist()   # sorted by rank (best first)
    col_w = 14

    # header row
    header = f"  {'':18}" + "".join(f"{disp(m):>{col_w}}" for m in models_sorted)
    rprint(header)
    rprint("  " + "-" * (18 + col_w * len(models_sorted)))

    for m_row in models_sorted:
        row_str = f"  {disp(m_row):<18}"
        for m_col in models_sorted:
            if m_row == m_col:
                cell = "---"
            else:
                p = ph.loc[m_row, m_col]
                marker = "*" if p < 0.05 else " "
                cell = f"{p:.4f}{marker}"
            row_str += f"{cell:>{col_w}}"
        rprint(row_str)

    # significant pairs summary
    sig_pairs = []
    for i, m1 in enumerate(models_sorted):
        for m2 in models_sorted[i+1:]:
            p = ph.loc[m1, m2]
            if p < 0.05:
                better  = m1 if avg_r[m1] < avg_r[m2] else m2
                worse   = m2 if better == m1 else m1
                sig_pairs.append((better, worse, p))

    if sig_pairs:
        rprint(f"\n  Significant pairs (p<0.05):")
        for better, worse, p in sig_pairs:
            rprint(f"    {disp(better):<18} >> {disp(worse):<18}  (p={p:.4f})")
    else:
        rprint(f"\n  No significant pairwise differences found.")


# ──────────────────────────────────────────────────────────────────────
# SECTION 7: Win/Loss matrix across all settings
# ──────────────────────────────────────────────────────────────────────
rprint("\n\n" + SEP)
rprint("SECTION 7: WIN COUNT — How many times each model ranks #1")
rprint("           (across datasets x shots x metrics)")
rprint(SEP)

win_counts = {}   # model -> {acc_shot1, acc_shot5, auroc_shot1, auroc_shot5}

settings = [(s, m) for s in sorted(df["shot"].unique())
            for m in ["acc_mean", "auroc_mean"]]

col_labels = [f"acc_s{s}" if m == "acc_mean" else f"auroc_s{s}"
              for s, m in settings]

all_models_all = sorted(df["model"].unique())
win_table = pd.DataFrame(0, index=all_models_all, columns=col_labels)

for (shot, metric), (stat, pval, pivot) in friedman_results.items():
    col = f"acc_s{shot}" if metric == "acc_mean" else f"auroc_s{shot}"
    # rank 1 per dataset
    best_per_ds = pivot.idxmax(axis=1)
    for model in best_per_ds:
        if model in win_table.index:
            win_table.loc[model, col] += 1

win_table["TOTAL"] = win_table.sum(axis=1)
win_table = win_table.sort_values("TOTAL", ascending=False)

rprint(f"\n  {'Model':<18}  " +
       "  ".join(f"{c:>10}" for c in col_labels) +
       f"  {'TOTAL':>7}")
rprint("  " + "-" * (18 + 12 * len(col_labels) + 9))

for model, row in win_table.iterrows():
    rprint(f"  {disp(model):<18}  " +
           "  ".join(f"{int(row[c]):>10}" for c in col_labels) +
           f"  {int(row['TOTAL']):>7}")

rprint(f"\n  (Counts = number of datasets where model ranked #1)")


# ──────────────────────────────────────────────────────────────────────
# SECTION 8: Executive summary
# ──────────────────────────────────────────────────────────────────────
rprint("\n\n" + SEP)
rprint("SECTION 8: EXECUTIVE SUMMARY")
rprint(SEP)

for (shot, metric), (stat, pval, pivot) in sorted(friedman_results.items()):
    avg_r    = all_ranks[(shot, metric)]
    best_m   = avg_r.index[0]
    worst_m  = avg_r.index[-1]
    sig_txt  = "SIGNIFICANT" if pval < 0.05 else "not significant"
    rprint(f"\n  shot={shot}  |  {metric}:")
    rprint(f"    Friedman: chi2={stat:.3f}, p={pval:.4f}  [{sig_txt}]")
    rprint(f"    Best model  : {disp(best_m):<18} (avg rank {avg_r[best_m]:.2f})")
    rprint(f"    Worst model : {disp(worst_m):<18} (avg rank {avg_r[worst_m]:.2f})")
    rprint(f"    Rank spread : {avg_r[worst_m] - avg_r[best_m]:.2f} rank units")

    if pval < 0.05:
        ph = sp.posthoc_nemenyi_friedman(pivot.values)
        ph.index   = pivot.columns
        ph.columns = pivot.columns
        n_sig = sum(
            1 for i, m1 in enumerate(avg_r.index)
            for m2 in avg_r.index[i+1:]
            if ph.loc[m1, m2] < 0.05
        )
        rprint(f"    Sig. pairs  : {n_sig} pair(s) at p<0.05 (Nemenyi)")


rprint("\n\n" + SEP)
rprint("DONE — All sections printed above.")
rprint(SEP + "\n")

# Save full report to text file
with open("statistical_report.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))
print("Full report saved: statistical_report.txt")

