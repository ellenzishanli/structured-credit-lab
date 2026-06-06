"""Tests for the relative-value layer, coverage tests, and stress matrix."""
from __future__ import annotations

import numpy as np

from src.credit import scenarios, waterfall as W
from src.credit.engine import project_collateral
from src.data.schema import Pool
from src.prepay import cpr as P
from src.rv import relative_value as RV
from src.rv import stress as ST


def _model_pool():
    model = P.SCurveModel(turnover=0.07, L=0.40, k=1.6, x0=0.5, burnout=0.35)
    pool = Pool(balance=100.0, wac=5.0, wam=336, age=24)
    structure = W.make_structure(pool.balance, [
        ("A (senior)", 0.80, 4.0), ("B (mezz)", 0.12, 6.5), ("Equity", 0.08, 0.0)])
    return model, pool, structure


def test_yield_solver_recovers_coupon():
    # A par bond paying a 5% monthly coupon and returning principal at month 12
    # should yield ~5% when priced at par.
    months = np.arange(1, 13)
    cf = np.full(12, 100 * 0.05 / 12)
    cf[-1] += 100
    y = RV.price_to_yield(months, cf, price=100.0)
    assert abs(y - 5.0) < 1e-3, y


def test_yield_monotonic_in_price():
    months = np.arange(1, 13)
    cf = np.full(12, 100 * 0.05 / 12); cf[-1] += 100
    assert RV.price_to_yield(months, cf, 95.0) > RV.price_to_yield(months, cf, 105.0)


def test_recommend_picks_max_risk_adj_spread():
    model, pool, structure = _model_pool()
    scen = {"base": scenarios.BASE, "recession": scenarios.RECESSION,
            "rate_spike": scenarios.RATE_SPIKE}
    probs = {"base": 0.6, "recession": 0.2, "rate_spike": 0.2}
    _, summary = RV.evaluate_structure(pool, model, 4.5, structure, scen, probs)
    rec = RV.recommend(summary)
    assert rec["buy"] == summary.iloc[0]["tranche"]
    assert summary["risk_adj_spread_bps"].is_monotonic_decreasing


def test_coverage_oc_starts_above_one():
    model, pool, structure = _model_pool()
    coll = project_collateral(pool, model, scenarios.BASE, 4.5)
    wf = W.run_waterfall(coll, structure)
    cov = W.coverage_tests(coll, wf, senior_names=["A (senior)"])
    # Month 1: collateral 100 / senior 80 = 1.25.
    assert abs(cov["oc_ratio"].iloc[0] - 1.25) < 1e-6
    assert cov["oc_pass"].iloc[0]


def test_stress_matrix_monotonic_for_equity():
    model, pool, structure = _model_pool()
    m = ST.stress_matrix(pool, model, 4.5, structure, "Equity",
                         unemployment=(4, 10), hpi_change=(5, -30))
    benign = m.loc[4, 5]      # low unemployment, rising prices
    severe = m.loc[10, -30]   # high unemployment, crashing prices
    assert severe >= benign


if __name__ == "__main__":
    for fn in [test_yield_solver_recovers_coupon, test_yield_monotonic_in_price,
               test_recommend_picks_max_risk_adj_spread,
               test_coverage_oc_starts_above_one,
               test_stress_matrix_monotonic_for_equity]:
        fn()
    print("OK: RV, coverage, and stress-matrix tests passed.")
