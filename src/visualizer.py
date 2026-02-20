"""
visualizer.py - Visualization Utilities

Generates all the figures described in the report:
    - Attack distribution bar chart     (Fig. 13)
    - Confusion matrix heatmaps         (Section V-D)
    - Accuracy comparison bar chart      (Fig. 18)
    - Probability Mass Function (PMF)    (Section V-E)

All plots are saved to results/figures/.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend — avoids tkinter issues
import matplotlib.pyplot as plt
import seaborn as sns

# ── Style ────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
FIGURE_DIR = os.path.join("results", "figures")


def _ensure_dir():
    os.makedirs(FIGURE_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────
# 1.  Attack Distribution  (corresponds to Fig. 13 in the report)
# ─────────────────────────────────────────────────────────────────────
def plot_attack_distribution(dist_df, title="Attack Distribution in NSL-KDD",
                             filename="attack_distribution.png"):
    """Bar chart showing the count of each attack type."""
    _ensure_dir()
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = sns.color_palette("viridis", len(dist_df))
    bars = ax.bar(dist_df["Attack Type"], dist_df["Count"], color=colors, edgecolor="black")

    for bar, count in zip(bars, dist_df["Count"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 200,
                f"{count:,}", ha="center", va="bottom", fontweight="bold", fontsize=10)

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Attack Type")
    ax.set_ylabel("Number of Records")
    plt.tight_layout()
    path = os.path.join(FIGURE_DIR, filename)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[✓] Saved {path}")


# ─────────────────────────────────────────────────────────────────────
# 2.  Confusion Matrices  (Section V-D)
# ─────────────────────────────────────────────────────────────────────
def plot_confusion_matrix(cm, attack_type, filename=None):
    """Heatmap of one confusion matrix."""
    _ensure_dir()
    if filename is None:
        filename = f"confusion_matrix_{attack_type.lower()}.png"

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(np.array(cm), annot=True, fmt="d", cmap="Blues",
                xticklabels=["Normal", attack_type],
                yticklabels=["Normal", attack_type], ax=ax,
                linewidths=1, linecolor="gray")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(f"Confusion Matrix — {attack_type} Detection", fontweight="bold")
    plt.tight_layout()
    path = os.path.join(FIGURE_DIR, filename)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[✓] Saved {path}")


def plot_all_confusion_matrices(all_results):
    """Generate confusion-matrix heat-maps for every attack type."""
    for res in all_results:
        plot_confusion_matrix(res["confusion_matrix"], res["attack_type"])


# ─────────────────────────────────────────────────────────────────────
# 3.  Accuracy Comparison Bar Chart  (Fig. 18)
# ─────────────────────────────────────────────────────────────────────
def plot_accuracy_comparison(all_results, filename="accuracy_comparison.png"):
    """Bar chart comparing accuracy across attack types."""
    _ensure_dir()
    attacks = [r["attack_type"] for r in all_results]
    accuracies = [r["accuracy"] * 100 for r in all_results]

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#2ecc71", "#3498db", "#e67e22", "#e74c3c"]
    bars = ax.bar(attacks, accuracies, color=colors, edgecolor="black")

    for bar, acc in zip(bars, accuracies):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{acc:.2f}%", ha="center", va="bottom", fontweight="bold")

    ax.set_ylim(0, 105)
    ax.set_title("Random Forest Accuracy per Attack Type", fontsize=14, fontweight="bold")
    ax.set_xlabel("Attack Type")
    ax.set_ylabel("Accuracy (%)")
    plt.tight_layout()
    path = os.path.join(FIGURE_DIR, filename)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[✓] Saved {path}")


# ─────────────────────────────────────────────────────────────────────
# 4.  Probability Mass Function  (Section V-E)
# ─────────────────────────────────────────────────────────────────────
def plot_pmf(all_results, filename="pmf_accuracy.png"):
    """
    Probability Mass Function of accuracy for each attack type.

    From the report:
        DoS  -> x=0,  Probe -> x=1,  U2R -> x=2,  R2L -> x=3
        PMF values are each accuracy / sum(all accuracies)

    Also computes:
        E[X]  = expected value
        Var   = variance
        σ     = standard deviation
    """
    _ensure_dir()
    attacks = [r["attack_type"] for r in all_results]
    accuracies = np.array([r["accuracy"] for r in all_results])

    # PMF: normalize so probabilities sum to 1
    pmf = accuracies / accuracies.sum()
    x_vals = np.arange(len(attacks))

    # Statistics
    expected = np.sum(x_vals * pmf)
    variance = np.sum(((x_vals - expected) ** 2) * pmf)
    std_dev = np.sqrt(variance)

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#2ecc71", "#3498db", "#e67e22", "#e74c3c"]
    ax.bar(x_vals, pmf, color=colors, edgecolor="black", width=0.5)

    for x, p, label in zip(x_vals, pmf, attacks):
        ax.text(x, p + 0.005, f"{p:.4f}", ha="center", fontweight="bold")

    ax.set_xticks(x_vals)
    ax.set_xticklabels([f"{a}\n(x={i})" for i, a in enumerate(attacks)])
    ax.set_title("Probability Mass Function of Attack Detection Accuracy",
                 fontsize=13, fontweight="bold")
    ax.set_ylabel("P(X = x)")
    ax.set_xlabel("Attack Type")

    # Annotation box with statistics
    stats_text = (f"E[X]  = {expected:.4f}\n"
                  f"Var   = {variance:.4f}\n"
                  f"σ     = {std_dev:.4f}")
    props = dict(boxstyle="round", facecolor="wheat", alpha=0.8)
    ax.text(0.97, 0.95, stats_text, transform=ax.transAxes, fontsize=11,
            verticalalignment="top", horizontalalignment="right", bbox=props)

    plt.tight_layout()
    path = os.path.join(FIGURE_DIR, filename)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[✓] Saved {path}")

    print(f"\n  PMF Statistics:")
    print(f"    E[X]              = {expected:.4f}")
    print(f"    Variance          = {variance:.4f}")
    print(f"    Standard Deviation= {std_dev:.4f}")


# ─────────────────────────────────────────────────────────────────────
# 5.  Feature Importance  (bonus visualization)
# ─────────────────────────────────────────────────────────────────────
def plot_feature_importance(model, feature_names, attack_type,
                            top_n=15, filename=None):
    """Bar chart showing the top-N most important features."""
    _ensure_dir()
    if filename is None:
        filename = f"feature_importance_{attack_type.lower()}.png"

    importances = model.feature_importances_
    indices = np.argsort(importances)[-top_n:]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(range(len(indices)), importances[indices], color="steelblue", edgecolor="black")
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels([feature_names[i] for i in indices])
    ax.set_xlabel("Feature Importance")
    ax.set_title(f"Top {top_n} Features — {attack_type} Detection", fontweight="bold")
    plt.tight_layout()
    path = os.path.join(FIGURE_DIR, filename)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[✓] Saved {path}")
