"""
Three charts for the A/B + Random Forest project:
  1. ab_lift.png             — conversion lift with 95% CI
  2. ml_performance.png      — ROC + confusion matrix
  3. feature_importance.png  — top 12 features (gini + permutation)

Author: Ashwin Kumar
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc, confusion_matrix, roc_curve

WORKSPACE = Path("/home/user/workspace")

# --- Style ---------------------------------------------------------------
TEAL = "#01696F"
TEAL_LIGHT = "#7FB3B7"
WARM_GREY = "#7A7974"
GREY_LIGHT = "#D4D1CA"
TEXT = "#28251D"
SUBTITLE = "#5A5957"
BG = "#FFFFFF"

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": GREY_LIGHT,
    "axes.linewidth": 0.8,
    "axes.labelcolor": TEXT,
    "xtick.color": SUBTITLE,
    "ytick.color": SUBTITLE,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

FIGSIZE = (12, 7)  # 1200x700 at dpi=100
DPI = 100


def add_titles(fig, title, subtitle):
    fig.text(0.07, 0.945, title, fontsize=16, fontweight="bold", color=TEXT)
    fig.text(0.07, 0.905, subtitle, fontsize=11, color=SUBTITLE)


def add_footer(fig):
    fig.text(0.985, 0.018, "Ashwin Kumar", fontsize=9, color=WARM_GREY,
             ha="right", va="bottom")


# =========================================================================
# CHART 1 — ab_lift.png
# =========================================================================

def chart_ab_lift():
    ab = pd.read_csv(WORKSPACE / "ab_test_results.csv")
    val = lambda m: float(ab.loc[ab["metric"] == m, "value"].iloc[0])
    p_ad = val("p_ad") * 100         # 2.555
    p_psa = val("p_psa") * 100       # 1.785
    abs_lift_pp = val("abs_lift_pp") # 0.7692 (already in pp)
    rel_lift = val("rel_lift_pct")   # 43.085
    z = val("z_stat")
    ci_low_pp = val("ci_low") * 100   # 0.5951
    ci_high_pp = val("ci_high") * 100 # 0.9434

    fig = plt.figure(figsize=FIGSIZE, dpi=DPI, facecolor=BG)
    add_titles(
        fig,
        "Ad vs PSA: Conversion Lift with 95% Confidence Interval",
        f"Treatment (Ads) outperforms Control (PSA) by +{abs_lift_pp:.2f} pp  |  "
        f"+{rel_lift:.1f}% relative  |  p < 0.001",
    )

    ax = fig.add_axes([0.10, 0.22, 0.55, 0.58])
    ax.set_facecolor(BG)

    labels = ["PSA (control)", "Ad (treatment)"]
    values = [p_psa, p_ad]
    colors = [WARM_GREY, TEAL]
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, values, color=colors, height=0.55, edgecolor="none")

    for bar, v in zip(bars, values):
        ax.text(v + 0.03, bar.get_y() + bar.get_height() / 2,
                f"{v:.2f}%", va="center", ha="left",
                fontsize=12, fontweight="bold", color=TEXT)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=11, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlabel("Conversion rate (%)", fontsize=11, color=TEXT)
    ax.set_xlim(0, max(values) * 1.55)
    ax.xaxis.grid(True, linestyle="--", alpha=0.4, color=GREY_LIGHT)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", labelsize=10)

    # Annotation panel to the right of the ad bar
    annotation = (
        f"Δ +{abs_lift_pp:.2f} pp  |  +{rel_lift:.1f}% relative\n"
        f"95% CI: [+{ci_low_pp:.2f} pp, +{ci_high_pp:.2f} pp]\n"
        f"z = {z:.2f}  |  p = 1.7e-13"
    )
    fig.text(0.70, 0.50, annotation, fontsize=11, color=TEXT,
             va="center", ha="left", linespacing=1.6,
             bbox=dict(boxstyle="round,pad=0.7", facecolor="#F7F6F2",
                       edgecolor=GREY_LIGHT, linewidth=0.8))

    add_footer(fig)
    out = WORKSPACE / "ab_lift.png"
    fig.savefig(out, dpi=DPI, facecolor=BG)
    plt.close(fig)
    return out


# =========================================================================
# CHART 2 — ml_performance.png
# =========================================================================

def chart_ml_performance():
    pred = pd.read_csv(WORKSPACE / "ml_predictions-2.csv")
    y_true = pred["true_label"].values
    y_pred = pred["predicted_label"].values
    y_proba = pred["predicted_proba"].values

    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)
    cm = confusion_matrix(y_true, y_pred)

    fig = plt.figure(figsize=FIGSIZE, dpi=DPI, facecolor=BG)
    add_titles(
        fig,
        "Random Forest — Predictive Performance on Conversion",
        f"n_test = {len(pred):,}  |  class_weight = balanced  |  random_state = 42",
    )

    # Left: ROC curve
    ax1 = fig.add_axes([0.075, 0.16, 0.40, 0.66])
    ax1.set_facecolor(BG)
    ax1.plot([0, 1], [0, 1], linestyle="--", color=WARM_GREY, linewidth=1.2,
             label="Chance (AUC = 0.50)")
    ax1.plot(fpr, tpr, color=TEAL, linewidth=2.4,
             label=f"Random Forest (AUC = {roc_auc:.3f})")
    ax1.fill_between(fpr, tpr, alpha=0.10, color=TEAL)
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1.005)
    ax1.set_xlabel("False positive rate", fontsize=11, color=TEXT)
    ax1.set_ylabel("True positive rate", fontsize=11, color=TEXT)
    ax1.set_title("ROC curve", fontsize=12, color=TEXT, pad=10, loc="left")
    ax1.grid(True, linestyle="--", alpha=0.4, color=GREY_LIGHT)
    ax1.set_axisbelow(True)
    ax1.legend(loc="lower right", frameon=False, fontsize=10)

    # Right: Confusion matrix heatmap (push right to leave room for left-side y-label)
    ax2 = fig.add_axes([0.66, 0.16, 0.28, 0.66])
    ax2.set_facecolor(BG)
    # Color by class: row 0 (actual not-converted) warm grey, row 1 (actual converted) teal
    color_grid = np.array([
        [WARM_GREY, WARM_GREY],
        [TEAL, TEAL],
    ])
    # Use intensity proportional to count within row
    row_max = cm.max(axis=1, keepdims=True)
    intensity = cm / np.where(row_max == 0, 1, row_max)

    for i in range(2):
        for j in range(2):
            base = TEAL if i == 1 else WARM_GREY
            # Blend toward white for low-intensity cells
            alpha = 0.25 + 0.75 * intensity[i, j]
            ax2.add_patch(plt.Rectangle((j, 1 - i), 1, 1, facecolor=base,
                                         alpha=alpha, edgecolor="white", linewidth=2))
            count = cm[i, j]
            txt_color = "white" if intensity[i, j] > 0.55 else TEXT
            ax2.text(j + 0.5, 1 - i + 0.5, f"{count:,}",
                     ha="center", va="center",
                     fontsize=18, fontweight="bold", color=txt_color)

    ax2.set_xlim(0, 2)
    ax2.set_ylim(0, 2)
    ax2.set_xticks([0.5, 1.5])
    ax2.set_yticks([1.5, 0.5])
    ax2.set_xticklabels(["Not Converted (0)", "Converted (1)"], fontsize=10, color=TEXT)
    ax2.set_yticklabels(["Not Converted (0)", "Converted (1)"], fontsize=10, color=TEXT)
    ax2.set_xlabel("Predicted", fontsize=11, color=TEXT)
    ax2.set_ylabel("Actual", fontsize=11, color=TEXT, labelpad=10)
    ax2.set_title("Confusion matrix", fontsize=12, color=TEXT, pad=10, loc="left")
    ax2.tick_params(length=0)
    for spine in ax2.spines.values():
        spine.set_visible(False)
    ax2.set_aspect("equal")

    add_footer(fig)
    out = WORKSPACE / "ml_performance.png"
    fig.savefig(out, dpi=DPI, facecolor=BG)
    plt.close(fig)
    return out


# =========================================================================
# CHART 3 — feature_importance.png
# =========================================================================

def chart_feature_importance():
    fi = pd.read_csv(WORKSPACE / "feature_importance-3.csv")
    fi = fi.sort_values("permutation_importance", ascending=False).head(12).reset_index(drop=True)
    # Cleaner display labels
    fi["display"] = fi["feature"].str.replace("_", " ")

    fig = plt.figure(figsize=FIGSIZE, dpi=DPI, facecolor=BG)
    add_titles(
        fig,
        "What Drives Conversion — Random Forest Feature Importance",
        "Ranked by permutation importance (unbiased); Gini shown for comparison",
    )

    ax = fig.add_axes([0.20, 0.16, 0.72, 0.66])
    ax.set_facecolor(BG)

    y = np.arange(len(fi))
    bar_h = 0.38
    # Top-ranked at top of chart
    ax.barh(y - bar_h / 2, fi["gini_importance"], height=bar_h,
            color=TEAL_LIGHT, label="Gini importance", edgecolor="none")
    bars_perm = ax.barh(y + bar_h / 2, fi["permutation_importance"], height=bar_h,
                         color=TEAL, label="Permutation importance", edgecolor="none")

    xmax = max(fi["gini_importance"].max(), fi["permutation_importance"].max())
    for bar, v in zip(bars_perm, fi["permutation_importance"]):
        ax.text(v + xmax * 0.012, bar.get_y() + bar.get_height() / 2,
                f"{v:.3f}", va="center", ha="left",
                fontsize=9, color=TEXT)

    ax.set_yticks(y)
    ax.set_yticklabels(fi["display"], fontsize=10, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlabel("Importance score", fontsize=11, color=TEXT)
    ax.set_xlim(0, xmax * 1.18)
    ax.xaxis.grid(True, linestyle="--", alpha=0.4, color=GREY_LIGHT)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", labelsize=10)

    ax.legend(loc="lower right", bbox_to_anchor=(1.0, -0.16),
              ncol=2, frameon=False, fontsize=10)

    add_footer(fig)
    out = WORKSPACE / "feature_importance.png"
    fig.savefig(out, dpi=DPI, facecolor=BG)
    plt.close(fig)
    return out


if __name__ == "__main__":
    p1 = chart_ab_lift()
    p2 = chart_ml_performance()
    p3 = chart_feature_importance()
    for p in (p1, p2, p3):
        print(f"saved {p}")
