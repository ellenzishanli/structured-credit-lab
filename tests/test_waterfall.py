"""Conservation and sanity tests for the credit engine + waterfall.

These are the invariants that catch the subtle bugs: dollars in must equal dollars
out, losses must hit junior tranches before senior, and subordination must
actually protect the senior bond.
"""
from __future__ import annotations

import numpy as np

from src.credit import scenarios, waterfall as W
from src.credit.engine import collateral_summary, project_collateral
from src.data.schema import Pool
from src.prepay import cpr as P


def _setup(scen):
    model = P.SCurveModel(turnover=0.07, L=0.40, k=1.6, x0=0.5, burnout=0.35)
    pool = Pool(balance=100.0, wac=5.0, wam=336, age=24)
    coll = project_collateral(pool, model, scen, market_rate=4.5)
    structure = W.make_structure(pool.balance, [
        ("A", 0.80, 4.0), ("B", 0.12, 6.5), ("Equity", 0.08, 0.0)])
    return pool, coll, structure


def test_collateral_conservation():
    for scen in scenarios.PRESETS.values():
        pool, coll, _ = _setup(scen)
        s = collateral_summary(coll, pool.balance)
        # principal returned + losses == original balance.
        assert abs(s["conservation_err"]) < 1e-9, (scen.name, s["conservation_err"])


def test_waterfall_conservation():
    for scen in scenarios.PRESETS.values():
        pool, coll, structure = _setup(scen)
        wf = W.run_waterfall(coll, structure)
        res = wf["results"]
        # Collateral principal is fully distributed across tranches.
        assert np.isclose(res["principal"].sum(), coll["principal"].sum(), rtol=1e-6)
        # Collateral losses are fully allocated as tranche writedowns.
        assert np.isclose(res["writedown"].sum(), coll["loss"].sum(), rtol=1e-6)
        # Collateral interest is fully distributed (residual -> equity).
        assert np.isclose(res["interest"].sum(), coll["interest"].sum(), rtol=1e-6)


def test_subordination_protects_senior():
    # Even in recession, losses should not reach the senior tranche given 20% sub.
    pool, coll, structure = _setup(scenarios.RECESSION)
    wf = W.run_waterfall(coll, structure)
    res = wf["results"].set_index("tranche")
    assert res.loc["A", "writedown"] < 1e-9          # senior untouched
    assert res.loc["Equity", "writedown"] > 0         # equity absorbs first


def test_losses_hit_junior_first():
    # A scenario severe enough to blow through equity should hit mezz before senior.
    severe = scenarios.Scenario("severe", cdr=0.12, severity=0.6,
                                prepay_mult=0.5, recovery_lag=12)
    pool, coll, structure = _setup(severe)
    wf = W.run_waterfall(coll, structure)
    res = wf["results"].set_index("tranche")
    assert res.loc["Equity", "loss_pct"] >= res.loc["B", "loss_pct"]
    assert res.loc["B", "loss_pct"] >= res.loc["A", "loss_pct"]


if __name__ == "__main__":
    test_collateral_conservation()
    test_waterfall_conservation()
    test_subordination_protects_senior()
    test_losses_hit_junior_first()
    print("OK: collateral + waterfall conservation, subordination, loss ordering.")
