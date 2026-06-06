"""Charts for Module 1. Saves PNGs to outputs/.

The headline figure is the convexity smile: effective convexity vs coupon,
showing the MBS signature (most negative near the cusp).
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import matplotlib
matplotlib.use("Agg")  # headless: write files, no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.data.schema import Pool
from src.prepay import cpr as P

OUT = config.ROOT / "outputs"
OUT.mkdir(exist_ok=True)


def plot_scurve_fit(model: P.SCurveModel, realized: Optional[pd.DataFrame] = None,
                    truth: Optional[P.SCurveModel] = None,
                    path: Path = OUT / "scurve_fit.png") -> Path:
    """Fitted prepayment S-curve vs realized points (and optional ground truth)."""
    x = np.linspace(-2.5, 2.5, 200)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(x, model.predict(x, age=360) * 100, lw=2.2, label="fitted model", color="#1f77b4")
    if truth is not None:
        ax.plot(x, truth.predict(x, age=360) * 100, lw=1.6, ls="--",
                color="#888", label="ground truth")
    if realized is not None:
        ax.scatter(realized["incentive"], realized["cpr"] * 100, s=realized["w"],
                   alpha=0.5, color="#ff7f0e", label="realized (binned)", zorder=5)
    ax.axvline(0, color="k", lw=0.6, alpha=0.4)
    ax.set_xlabel("Refi incentive  (note rate − market rate, %)")
    ax.set_ylabel("CPR  (%)")
    ax.set_title("Prepayment S-curve: CPR vs refi incentive")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_convexity_smile(risk_table: pd.DataFrame,
                         path: Path = OUT / "convexity_smile.png") -> Path:
    """The headline chart: effective duration and convexity across coupons."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    ax1.plot(risk_table["coupon"], risk_table["eff_duration"], "-o", color="#1f77b4")
    ax1.set_xlabel("Coupon (%)")
    ax1.set_ylabel("Effective duration (yrs)")
    ax1.set_title("Effective duration shortens as coupon rises")
    ax1.grid(alpha=0.25)

    ax2.axhline(0, color="k", lw=0.7, alpha=0.5)
    ax2.plot(risk_table["coupon"], risk_table["eff_convexity"], "-o", color="#d62728")
    ax2.fill_between(risk_table["coupon"], risk_table["eff_convexity"], 0,
                     where=risk_table["eff_convexity"] < 0, alpha=0.15, color="#d62728")
    ax2.set_xlabel("Coupon (%)")
    ax2.set_ylabel("Effective convexity")
    ax2.set_title("Convexity smile: negative near the cusp (MBS signature)")
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_price_rate_curve(pool: Pool, model: P.SCurveModel, market_rate: float,
                          path: Path = OUT / "price_rate_curve.png") -> Path:
    """Price vs rate for one pool, with the tangent (duration) line. The gap
    between the curve and its tangent visualises convexity; for a cuspy MBS the
    curve bends *below* the tangent on the downside -> negative convexity."""
    rates = np.linspace(market_rate - 2.0, market_rate + 2.0, 41)
    prices = np.array([P.price(P.project_with_model(pool, model, r), r) for r in rates])

    risk = P.effective_risk(pool, model, market_rate)
    p0 = risk["price_base"]
    dur = risk["eff_duration"]
    tangent = p0 * (1 - dur * (rates - market_rate) / 100.0)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(rates, prices, lw=2.2, color="#1f77b4", label=f"{pool.label} price")
    ax.plot(rates, tangent, ls="--", color="#888", label="duration tangent")
    ax.axvline(market_rate, color="k", lw=0.6, alpha=0.4)
    ax.scatter([market_rate], [p0], color="#d62728", zorder=5)
    ax.set_xlabel("Market mortgage rate (%)")
    ax.set_ylabel("Price")
    ax.set_title(f"Price–rate profile ({pool.label}): curve below tangent = negative convexity")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
