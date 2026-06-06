"""Relative value (Module 3).

Turns the credit engine + waterfall into a buy-side comparison: for each tranche,
under a probability-weighted set of scenarios, compute yield, expected loss, and a
risk-adjusted spread, then rank -> "what would I buy".

Risk-adjusted spread =
    base-case yield  -  benchmark rate  -  annualized expected credit loss

A tranche can look cheap on headline yield but screen poorly once its scenario
loss distribution is charged against it -- which is the whole point.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.credit import waterfall as W
from src.credit.engine import project_collateral
from src.credit.scenarios import Scenario
from src.data.schema import Pool
from src.prepay import cpr as P


def price_to_yield(months: np.ndarray, cashflow: np.ndarray, price: float) -> float:
    """Annual yield (monthly-compounded) that discounts `cashflow` to `price`."""
    months = np.asarray(months, dtype=float)
    cashflow = np.asarray(cashflow, dtype=float)

    def pv(y_annual: float) -> float:
        r = y_annual / 100.0 / 12.0
        return float(np.sum(cashflow / (1.0 + r) ** months))

    lo, hi = -50.0, 200.0
    if pv(hi) > price:           # yield higher than search range
        return hi
    if pv(lo) < price:           # yield lower than search range
        return lo
    for _ in range(200):         # bisection
        mid = 0.5 * (lo + hi)
        if pv(mid) > price:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _tranche_wal(cf: pd.DataFrame) -> float:
    p = cf["principal"].values
    return float(np.sum(cf["month"].values * p) / p.sum() / 12.0) if p.sum() else float("nan")


def evaluate_structure(pool: Pool, model: P.SCurveModel, market_rate: float,
                       tranches: List[W.Tranche],
                       scenarios: Dict[str, Scenario],
                       probabilities: Dict[str, float],
                       benchmark: float = 4.0,
                       base_scenario: str = "base") -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate every tranche across scenarios.

    Returns (detail, summary):
      detail  : one row per (tranche, scenario) with yield/loss/WAL
      summary : one row per tranche with base yield, expected loss, risk-adj spread
    """
    detail_rows = []
    tranche_cf_by_scen: Dict[str, Dict[str, pd.DataFrame]] = {}

    for scen_name, scen in scenarios.items():
        coll = project_collateral(pool, model, scen, market_rate)
        wf = W.run_waterfall(coll, tranches)
        tranche_cf_by_scen[scen_name] = wf["tranches"]
        for t in tranches:
            cf = wf["tranches"][t.name]
            stream = cf["interest"].values + cf["principal"].values
            y = price_to_yield(cf["month"].values, stream, price=t.orig_balance)
            loss_pct = cf["writedown"].sum() / t.orig_balance if t.orig_balance else 0.0
            detail_rows.append({
                "tranche": t.name, "scenario": scen_name,
                "yield": y, "loss_pct": loss_pct, "wal": _tranche_wal(cf),
            })
    detail = pd.DataFrame(detail_rows)

    # Summary per tranche.
    total_p = sum(probabilities.values())
    probs = {k: v / total_p for k, v in probabilities.items()}
    summary_rows = []
    for t in tranches:
        d = detail[detail["tranche"] == t.name].set_index("scenario")
        base_y = d.loc[base_scenario, "yield"]
        wal = d.loc[base_scenario, "wal"]
        exp_loss = sum(probs[s] * d.loc[s, "loss_pct"] for s in probs)
        worst_loss = d["loss_pct"].max()
        # Annualize the lifetime expected loss over the tranche's WAL.
        ann_loss = exp_loss / wal if wal and wal > 0 else exp_loss
        ras = base_y - benchmark - ann_loss * 100.0  # in % terms
        summary_rows.append({
            "tranche": t.name, "coupon": t.coupon,
            "base_yield": base_y, "wal": wal,
            "exp_loss_pct": exp_loss * 100.0,
            "worst_loss_pct": worst_loss * 100.0,
            "risk_adj_spread_bps": ras * 100.0,
        })
    summary = pd.DataFrame(summary_rows).sort_values(
        "risk_adj_spread_bps", ascending=False).reset_index(drop=True)
    return detail, summary


def recommend(summary: pd.DataFrame, max_worst_loss_pct: float = 100.0) -> dict:
    """Pick the best risk-adjusted tranche subject to a tail-loss tolerance."""
    eligible = summary[summary["worst_loss_pct"] <= max_worst_loss_pct]
    if eligible.empty:
        eligible = summary
    top = eligible.iloc[0]
    return {
        "buy": top["tranche"],
        "risk_adj_spread_bps": top["risk_adj_spread_bps"],
        "base_yield": top["base_yield"],
        "exp_loss_pct": top["exp_loss_pct"],
        "rationale": (
            f"{top['tranche']} offers the widest risk-adjusted spread "
            f"({top['risk_adj_spread_bps']:.0f} bps) after charging "
            f"{top['exp_loss_pct']:.2f}% expected credit loss; "
            f"worst-case loss {top['worst_loss_pct']:.1f}% within tolerance."
        ),
    }
