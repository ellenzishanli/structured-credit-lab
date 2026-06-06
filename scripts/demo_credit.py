"""Modules 2-3 vertical slice: credit stress -> waterfall -> relative value.

  1. take a collateral pool + the Module-1 prepayment model
  2. run it through 3 macro scenarios (base / recession / rate spike)
  3. push collateral cash flows through a sequential-pay tranche waterfall
  4. compute tranche expected loss, subordination, and a risk-adjusted-spread
     ranking -> a buy recommendation
  5. write charts to outputs/

Run:  python -m scripts.demo_credit
"""
from __future__ import annotations

import pandas as pd

from src.credit import plots, waterfall
from src.credit.engine import collateral_summary, project_collateral
from src.data import macro
from src.data.schema import Pool
from src.prepay import cpr as P
from src.rv import relative_value as RV

pd.set_option("display.width", 130)


def main() -> None:
    # --- inputs -------------------------------------------------------------
    # Representative prepayment model (Module 1 produces this from loan data).
    model = P.SCurveModel(turnover=0.07, L=0.40, k=1.6, x0=0.5, burnout=0.35)
    pool = Pool(balance=100.0, wac=5.0, wam=336, age=24, label="ABS collateral")

    # Live rate + macro context from FRED (falls back gracefully if offline).
    ctx = macro.get_market_context()
    market_rate = ctx.market_rate
    src = (f"FRED live as of {ctx.asof}" if ctx.live else "fallback (offline)")
    print(f"[macro] {src}: rate {ctx.market_rate:.2f}%, "
          f"unemployment {ctx.unemployment:.1f}%, HPI YoY {ctx.hpi_yoy:+.1f}%")

    # Capital structure (senior -> junior): thickness, coupon.
    structure = waterfall.make_structure(pool.balance, [
        ("A (senior)", 0.80, 4.0),
        ("B (mezz)",   0.12, 6.5),
        ("Equity",     0.08, 0.0),
    ])
    scen = macro.scenarios_from_context(ctx)   # current / recession / severe

    print(f"[structure] collateral {pool.balance:.0f}, WAC {pool.wac:.1f}%, "
          f"WAM {pool.wam}m")
    print(waterfall.subordination(structure).to_string(
        index=False, float_format=lambda v: f"{v:,.3f}"))
    print()

    # --- per-scenario collateral + waterfall --------------------------------
    coll_by_scen = {}
    for name, s in scen.items():
        coll = project_collateral(pool, model, s, market_rate)
        coll_by_scen[name] = coll
        summ = collateral_summary(coll, pool.balance)
        wf = waterfall.run_waterfall(coll, structure)
        print(f"[{name}] CDR {s.cdr*100:.1f}%  sev {s.severity*100:.0f}%  "
              f"prepay x{s.prepay_mult:.2f}   "
              f"collateral cum-loss {summ['cum_loss_pct']*100:5.2f}%  "
              f"WAL {summ['wal_years']:.1f}y  "
              f"(consv err {summ['conservation_err']:+.1e})")
        res = wf["results"][["tranche", "coupon", "interest", "principal",
                             "writedown", "loss_pct", "impaired"]]
        print(res.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
        print()

    # --- relative value -----------------------------------------------------
    probs = {"current": 0.60, "recession": 0.30, "severe": 0.10}
    detail, summary = RV.evaluate_structure(
        pool, model, market_rate, structure, scen, probs, benchmark=4.0,
        base_scenario="current")
    print(f"[relative value]  scenario probs: {probs}")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))

    rec = RV.recommend(summary, max_worst_loss_pct=100.0)
    print(f"\n[recommendation] BUY -> {rec['buy']}")
    print(f"  {rec['rationale']}")

    # --- charts -------------------------------------------------------------
    p1 = plots.plot_cumloss_by_scenario(coll_by_scen)
    p2 = plots.plot_tranche_loss(detail)
    p3 = plots.plot_rv(summary)
    print(f"\n[charts] wrote:\n  {p1}\n  {p2}\n  {p3}")


if __name__ == "__main__":
    main()
