"""Charts for Modules 2-3. Saves PNGs to outputs/."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config

OUT = config.ROOT / "outputs"
OUT.mkdir(exist_ok=True)


def plot_cumloss_by_scenario(coll_by_scen: Dict[str, pd.DataFrame],
                             path: Path = OUT / "credit_cumloss.png") -> Path:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, cf in coll_by_scen.items():
        cum = cf["loss"].cumsum() / cf["begin_balance"].iloc[0] * 100
        ax.plot(cf["month"] / 12, cum, lw=2, label=name)
    ax.set_xlabel("Years")
    ax.set_ylabel("Cumulative collateral loss (%)")
    ax.set_title("Collateral loss by scenario")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_tranche_loss(detail: pd.DataFrame,
                      path: Path = OUT / "tranche_loss.png") -> Path:
    piv = detail.pivot(index="tranche", columns="scenario", values="loss_pct") * 100
    fig, ax = plt.subplots(figsize=(7, 4.5))
    piv.plot(kind="bar", ax=ax)
    ax.set_ylabel("Tranche loss (% of original)")
    ax.set_title("Tranche expected loss by scenario")
    ax.set_xlabel("")
    plt.xticks(rotation=0)
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_stress_heatmap(matrix: pd.DataFrame, tranche_name: str,
                        path: Path = OUT / "stress_matrix.png") -> Path:
    fig, ax = plt.subplots(figsize=(7, 4.8))
    im = ax.imshow(matrix.values, cmap="Reds", aspect="auto",
                   vmin=0, vmax=max(1.0, matrix.values.max()))
    ax.set_xticks(range(len(matrix.columns)))
    ax.set_xticklabels([f"{c:+.0f}%" for c in matrix.columns])
    ax.set_yticks(range(len(matrix.index)))
    ax.set_yticklabels([f"{r:.0f}%" for r in matrix.index])
    ax.set_xlabel("Home-price change (YoY)")
    ax.set_ylabel("Unemployment")
    ax.set_title(f"Stress matrix: {tranche_name} loss (% of original)")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            v = matrix.values[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center",
                    color="white" if v > matrix.values.max() * 0.5 else "black",
                    fontsize=9)
    fig.colorbar(im, ax=ax, label="loss %")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_rv(summary: pd.DataFrame, path: Path = OUT / "rv_spread.png") -> Path:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = ["#2ca02c" if v > 0 else "#d62728"
              for v in summary["risk_adj_spread_bps"]]
    ax.bar(summary["tranche"], summary["risk_adj_spread_bps"], color=colors)
    ax.axhline(0, color="k", lw=0.7)
    ax.set_ylabel("Risk-adjusted spread (bps)")
    ax.set_title("Relative value: risk-adjusted spread by tranche")
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
