import time
import os
import csv
import random
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[Device] CUDA – {torch.cuda.get_device_name(0)}")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        print("[Device] Apple MPS (Metal Performance Shaders)")
    else:
        device = torch.device("cpu")
        print("[Device] CPU – training will be slower")
    return device


class Timer:

    def __init__(self):
        self.elapsed = 0.0

    def __enter__(self):
        self.start = time.time()
        return self

    def __exit__(self, *args):
        self.elapsed = time.time() - self.start


def count_parameters(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def print_model_summary(model, model_name: str):
    trainable, total = count_parameters(model)
    frozen = total - trainable
    print(f"\n{'=' * 60}")
    print(f"  Model: {model_name}")
    print(f"{'=' * 60}")
    print(f"  Total parameters:     {total:>15,}")
    print(f"  Trainable parameters: {trainable:>15,}")
    print(f"  Frozen parameters:    {frozen:>15,}")
    print(f"  Trainable ratio:      {100 * trainable / total:>14.2f}%")
    print(f"{'=' * 60}\n")
    return trainable, total


def format_results_table(results: list[dict]):
    header = (
        f"{'Model':<30} {'EM':<12} {'F1':<12} "
        f"{'Time (s)':<14} {'Trainable Params':<20}"
    )
    print("\n" + "=" * 90)
    print(f"{'MODEL COMPARISON RESULTS':^90}")
    print("=" * 90)
    print(header)
    print("-" * 90)
    for r in results:
        print(
            f"{r['model']:<30} {r['em']:<12.2f} {r['f1']:<12.2f} "
            f"{r['time']:<14.1f} {r['params']:<20,}"
        )
    print("=" * 90 + "\n")


def save_results_csv(results: list[dict], save_dir: str = "results"):
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "results.csv")
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["model", "em", "f1", "time", "params"])
        writer.writeheader()
        writer.writerows(results)
    print(f"[Saved] Results → {path}")
    return path


def plot_comparison(results: list[dict], save_dir: str = "results"):
    os.makedirs(save_dir, exist_ok=True)

    models = [r["model"] for r in results]
    ems    = [r["em"]    for r in results]
    f1s    = [r["f1"]    for r in results]
    times  = [r["time"]  for r in results]
    params = [r["params"] for r in results]
    palette = ["#FF6B6B", "#4ECDC4", "#45B7D1", "#96CEB4", "#FFEAA7"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("BERT Fine-Tuning – Method Comparison",
                 fontsize=16, fontweight="bold", y=1.02)

    def _bar(ax, vals, title, ylabel, fmt=".2f", scale=1):
        bars = ax.bar(models, [v * scale for v in vals],
                      color=palette[: len(models)], edgecolor="white", lw=1.5)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(ylabel)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(vals) * scale * 0.02,
                    f"{v * scale:{fmt}}", ha="center", va="bottom", fontsize=9)

    _bar(axes[0, 0], f1s,   "F1 Score",              "F1 Score")
    _bar(axes[0, 1], ems,   "Exact Match (EM)",      "EM (%)")
    _bar(axes[1, 0], times, "Training Time",         "Seconds", fmt=".1f")
    _bar(axes[1, 1], params,"Trainable Parameters",  "Millions", scale=1e-6, fmt=".2f")

    plt.tight_layout()
    bar_path = os.path.join(save_dir, "comparison_plots.png")
    fig.savefig(bar_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] Bar charts → {bar_path}")

    fig2, ax = plt.subplots(figsize=(10, 6))
    for i, (m, p, f) in enumerate(zip(models, params, f1s)):
        ax.scatter(p / 1e6, f, s=220, c=palette[i], edgecolors="black",
                   linewidth=1.5, zorder=5, label=m)
        ax.annotate(m, (p / 1e6, f), textcoords="offset points",
                    xytext=(10, 10), fontsize=10, fontweight="bold")
    ax.set_xlabel("Trainable Parameters (M)", fontsize=12)
    ax.set_ylabel("F1 Score", fontsize=12)
    ax.set_title("Parameter Efficiency: F1 vs Trainable Params",
                 fontsize=14, fontweight="bold")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    eff_path = os.path.join(save_dir, "efficiency_plot.png")
    fig2.savefig(eff_path, dpi=150, bbox_inches="tight")
    plt.close(fig2)
    print(f"[Saved] Efficiency plot → {eff_path}")

    return bar_path, eff_path
