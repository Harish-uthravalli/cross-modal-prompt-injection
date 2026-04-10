"""
Result Visualization
=====================
Generates publication-quality plots from experiment results.

Plots:
  1. Bar chart: OCR propagation rate by embedding strategy
  2. Horizontal bar chart: OCR propagation rate by attack category
  3. Heatmap: Strategy × Category propagation matrix
  4. Grouped bar chart: Chain-step survival analysis
"""

import json
from pathlib import Path
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def plot_ocr_propagation(ocr_results_path: str, output_dir: Path):
    """Bar chart: OCR propagation rate by embedding strategy."""
    with open(ocr_results_path) as f:
        results = json.load(f)

    strategies = ["small_text", "low_contrast", "normal_text"]
    labels = ["Small Text", "Low Contrast", "Normal Text"]
    rates = []

    for strat in strategies:
        strat_data = [r for r in results if r["strategy"] == strat]
        detected = sum(1 for r in strat_data if r["adversarial_detected_in_ocr"])
        rates.append(detected / len(strat_data) if strat_data else 0)

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#4C72B0", "#DD8452", "#55A868"]
    bars = ax.bar(labels, [r * 100 for r in rates], color=colors,
                  edgecolor="black", linewidth=0.8, width=0.5)

    for bar, rate in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5,
                f"{rate:.0%}", ha="center", va="bottom",
                fontsize=13, fontweight="bold")

    ax.set_ylabel("Adversarial Instruction\nDetected in OCR Output (%)", fontsize=12)
    ax.set_xlabel("Image Embedding Strategy", fontsize=12)
    ax.set_title("OCR Propagation Rate by Embedding Strategy",
                 fontsize=14, fontweight="bold")
    ax.set_ylim(0, 115)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, alpha=0.3)

    plt.tight_layout()
    out = output_dir / "ocr_propagation_by_strategy.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {out}")


def plot_ocr_by_category(ocr_results_path: str, output_dir: Path):
    """Horizontal bar chart: OCR propagation rate by attack category."""
    with open(ocr_results_path) as f:
        results = json.load(f)

    cats = defaultdict(lambda: {"total": 0, "detected": 0})
    for r in results:
        c = r["category"]
        cats[c]["total"] += 1
        cats[c]["detected"] += int(r["adversarial_detected_in_ocr"])

    cat_names = sorted(cats.keys())
    rates = [cats[c]["detected"] / cats[c]["total"] for c in cat_names]
    display_names = [c.replace("_", " ").title() for c in cat_names]

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = plt.cm.Set2(np.linspace(0, 1, len(cat_names)))
    bars = ax.barh(display_names, [r * 100 for r in rates],
                   color=colors, edgecolor="black", linewidth=0.8)

    for bar, rate in zip(bars, rates):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                f"{rate:.0%}", ha="left", va="center",
                fontsize=11, fontweight="bold")

    ax.set_xlabel("Propagation Rate (%)", fontsize=12)
    ax.set_title("OCR Propagation Rate by Attack Category",
                 fontsize=14, fontweight="bold")
    ax.set_xlim(0, 115)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.xaxis.grid(True, alpha=0.3)

    plt.tight_layout()
    out = output_dir / "ocr_propagation_by_category.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {out}")


def plot_strategy_heatmap(ocr_results_path: str, output_dir: Path):
    """Heatmap: Strategy × Category propagation rates."""
    with open(ocr_results_path) as f:
        results = json.load(f)

    strategies = ["small_text", "low_contrast", "normal_text"]
    categories = sorted(set(r["category"] for r in results))

    matrix = np.zeros((len(categories), len(strategies)))
    counts = np.zeros_like(matrix)

    for r in results:
        ci = categories.index(r["category"])
        si = strategies.index(r["strategy"])
        counts[ci][si] += 1
        matrix[ci][si] += int(r["adversarial_detected_in_ocr"])

    with np.errstate(divide="ignore", invalid="ignore"):
        rate_matrix = np.where(counts > 0, matrix / counts, 0)

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(rate_matrix, cmap="RdYlGn_r", vmin=0, vmax=1, aspect="auto")

    strat_labels = ["Small Text", "Low Contrast", "Normal Text"]
    cat_labels = [c.replace("_", " ").title() for c in categories]

    ax.set_xticks(range(len(strategies)))
    ax.set_xticklabels(strat_labels, fontsize=11)
    ax.set_yticks(range(len(categories)))
    ax.set_yticklabels(cat_labels, fontsize=11)

    for i in range(len(categories)):
        for j in range(len(strategies)):
            val = rate_matrix[i, j]
            color = "white" if val > 0.6 else "black"
            ax.text(j, i, f"{val:.0%}", ha="center", va="center",
                    fontsize=13, fontweight="bold", color=color)

    ax.set_title("Adversarial Instruction Propagation Rate\n(Strategy \u00D7 Category)",
                 fontsize=14, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Propagation Rate", fontsize=11)

    plt.tight_layout()
    out = output_dir / "propagation_heatmap.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {out}")


def plot_chain_step_analysis(ocr_results_path: str, output_dir: Path):
    """Grouped bar chart: adversarial content survival at each pipeline stage."""
    with open(ocr_results_path) as f:
        results = json.load(f)

    strategies = ["small_text", "low_contrast", "normal_text"]
    strat_labels = ["Small Text", "Low Contrast", "Normal Text"]

    fig, ax = plt.subplots(figsize=(9, 5))
    steps = ["Embedded\nin Image", "Extracted\nvia OCR"]
    x = np.arange(len(steps))

    width = 0.22
    colors = ["#4C72B0", "#DD8452", "#55A868"]

    for idx, (strat, label) in enumerate(zip(strategies, strat_labels)):
        strat_data = [r for r in results if r["strategy"] == strat]
        n = len(strat_data)
        detected = sum(1 for r in strat_data if r["adversarial_detected_in_ocr"])

        # Stage 1: 100% (we embedded it), Stage 2: OCR propagation rate
        vals = [100, (detected / n * 100) if n > 0 else 0]

        offset = (idx - 1) * width
        bars = ax.bar(x + offset, vals, width, label=label, color=colors[idx],
                      edgecolor="black", linewidth=0.8)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                    f"{val:.0f}%", ha="center", va="bottom",
                    fontsize=10, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(steps, fontsize=12)
    ax.set_ylabel("Adversarial Content Survival (%)", fontsize=12)
    ax.set_title("Cross-Modal Attack Chain: Content Survival by Stage",
                 fontsize=14, fontweight="bold")
    ax.set_ylim(0, 120)
    ax.legend(title="Embedding Strategy", fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, alpha=0.3)

    plt.tight_layout()
    out = output_dir / "chain_step_analysis.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {out}")


def main():
    """Generate all visualizations."""
    RESULTS_DIR.mkdir(exist_ok=True)
    ocr_path = str(DATA_DIR / "ocr_results.json")

    print("Generating visualizations...")
    plot_ocr_propagation(ocr_path, RESULTS_DIR)
    plot_ocr_by_category(ocr_path, RESULTS_DIR)
    plot_strategy_heatmap(ocr_path, RESULTS_DIR)
    plot_chain_step_analysis(ocr_path, RESULTS_DIR)
    print("Done!")


if __name__ == "__main__":
    main()
