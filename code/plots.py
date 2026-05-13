"""Generate Table 2, Figure 2, Figure 4 PDFs from results/eval.parquet.

Usage:
    python code/plots.py --eval results/eval.parquet --out-dir results/figures
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--eval", default="results/eval.parquet")
    p.add_argument("--out-dir", default="results/figures")
    return p.parse_args()


def plot_table2(df: pd.DataFrame, out: Path) -> None:
    """Detection rate (1 - FNR) heatmap across (delta, gamma). Multinomial only."""
    df = df[df["sampling"] == "multinomial"]
    pivot = df.pivot_table(index="delta", columns="gamma", values="tpr_at_thr")
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(pivot.values, cmap="Greens", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_xlabel("gamma")
    ax.set_ylabel("delta")
    ax.set_title("Detection rate (TPR at z>4)")
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(j, i, f"{pivot.values[i,j]:.2f}", ha="center", va="center")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out)


def plot_pareto(df: pd.DataFrame, out: Path) -> None:
    """Figure 2 analogue: PPL vs detection rate, colored by sampling."""
    fig, ax = plt.subplots(figsize=(6, 4))
    for sampling, sub in df.groupby("sampling"):
        ax.scatter(sub["ppl_wm_mean"], sub["tpr_at_thr"], label=sampling, s=60, alpha=0.8)
    ax.set_xlabel("Watermarked perplexity (oracle)")
    ax.set_ylabel("Detection rate (TPR @ z>4)")
    ax.set_title("Quality ↔ Detectability Pareto")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out)


def plot_auroc(df: pd.DataFrame, out: Path) -> None:
    """Multinomial only — beam configs would mix incompatible curves."""
    df = df[df["sampling"] == "multinomial"]
    fig, ax = plt.subplots(figsize=(6, 4))
    for gamma, sub in df.groupby("gamma"):
        sub = sub.sort_values("delta")
        ax.plot(sub["delta"], sub["auroc"], "o-", label=f"γ={gamma}")
    ax.set_xlabel("delta")
    ax.set_ylabel("AUROC")
    ax.set_ylim(0.5, 1.01)
    ax.set_title("AUROC vs delta")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out)


def main():
    args = parse_args()
    df = pd.read_parquet(args.eval)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_table2(df, out_dir / "table2.pdf")
    plot_pareto(df, out_dir / "fig2_pareto.pdf")
    plot_auroc(df, out_dir / "fig4_auroc.pdf")
    print(f"[done] wrote figures to {out_dir}")


if __name__ == "__main__":
    main()
