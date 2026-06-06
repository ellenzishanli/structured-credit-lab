"""Module 1 vertical slice, end to end.

  1. load loans (synthetic by default, or a real Fannie Mae file with --real)
  2. measure realized CPR and fit the S-curve prepayment model
  3. (synthetic) compare the fit to the ground truth -- validates the model
  4. build pools at several coupons and show effective duration & convexity
     -> the negative-convexity signature, plus charts in outputs/

Run:  python -m scripts.demo_prepay
      python -m scripts.demo_prepay --real /path/to/2021Q1.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.data import dataset, synthetic
from src.data.schema import Pool
from src.prepay import cpr as P
from src.prepay import plots

pd.set_option("display.width", 120)
pd.set_option("display.float_format", lambda v: f"{v:,.4f}")


def main(real_path: str = None) -> None:
    # --- 1. data ------------------------------------------------------------
    if real_path:
        static, dynamic, market = dataset.real_dataset(real_path)
        source = f"real Fannie Mae file ({real_path})"
    else:
        static, dynamic, market = dataset.synthetic_dataset(n_loans=6000, n_months=60)
        source = "synthetic pool"
    print(f"[data] {source}: {len(static):,} loans, {len(dynamic):,} loan-months\n")

    # Attach each loan-month's note rate and the prevailing market rate (by period).
    note_rate, market_rate = dataset.incentive_for_panel(dynamic, static, market)

    # --- 2. fit -------------------------------------------------------------
    points = P.binned_incentive_cpr(dynamic, note_rate, market_rate, min_age=24)
    model = P.fit_from_panel(dynamic, note_rate, market_rate, min_age=24)
    # Burnout is a structural refinement (not identifiable from this short panel),
    # so we set it from domain knowledge rather than fitting it here.
    model.burnout = 0.35
    print("[fit] fitted S-curve parameters")
    print(f"      turnover={model.turnover:.3f}  L={model.L:.3f}  "
          f"k={model.k:.3f}  x0={model.x0:.3f}")
    if not real_path:
        t = synthetic.TRUE_PARAMS
        print(f"[truth] ground-truth          "
              f"turnover={t['turnover']:.3f}  L={t['L']:.3f}  "
              f"k={t['k']:.3f}  x0={t['x0']:.3f}")
    print()

    # --- 3. CPR curve sanity: predicted vs realized by incentive bin --------
    print("[curve] fitted CPR vs refi incentive (fully seasoned):")
    for inc in [-1.5, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]:
        c = model.predict(inc, age=360)
        print(f"        incentive {inc:+.2f}%  ->  CPR {c*100:5.1f}%")
    print()

    # --- 4. rate risk across coupons ---------------------------------------
    from src.data import macro
    ctx = macro.get_market_context()
    market_level = ctx.market_rate  # live prevailing rate (FRED), fallback if offline
    coupons = [3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0]
    print(f"[risk] effective duration & convexity at market rate {market_level:.2f}% "
          f"(+/-25bp shock):\n")
    print(f"  {'coupon':>7} {'price':>10} {'eff.dur':>9} {'eff.cvx':>9}  note")
    rows = []
    pools = {}
    for coupon in coupons:
        pool = Pool(balance=100.0, wac=coupon, wam=336, age=24,
                    label=f"FNMA {coupon}")
        pools[coupon] = pool
        r = P.effective_risk(pool, model, market_rate=market_level,
                             discount_spread=0.0, shock_bps=25)
        note = "deep discount" if coupon < market_level - 0.75 else \
               ("premium / cuspy" if coupon > market_level + 0.25 else "near par")
        rows.append({"coupon": coupon, **r})
        print(f"  {coupon:>7.1f} {r['price_base']:>10.3f} "
              f"{r['eff_duration']:>9.2f} {r['eff_convexity']:>9.1f}  {note}")
    risk_table = pd.DataFrame(rows)

    print("\n  Negative eff.convexity on premium coupons is the MBS signature:")
    print("  as rates fall, modeled prepayments rise and cap price upside.\n")

    # --- 5. charts ----------------------------------------------------------
    realized = points.rename(columns={"available": "w"})
    realized["w"] = 10 + 90 * realized["w"] / realized["w"].max()  # marker size
    # Ground-truth overlay only exists for the synthetic pool.
    truth = None if real_path else P.SCurveModel(**dict(synthetic.TRUE_PARAMS))
    p1 = plots.plot_scurve_fit(model, realized=realized, truth=truth)
    p2 = plots.plot_convexity_smile(risk_table)
    p3 = plots.plot_price_rate_curve(pools[4.5], model, market_level)
    print(f"[charts] wrote:\n  {p1}\n  {p2}\n  {p3}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Module 1 prepayment/convexity demo")
    ap.add_argument("--real", metavar="PATH", default=None,
                    help="path to a real Fannie Mae loan-performance file "
                         "(needs FRED cached or internet for the rate series)")
    args = ap.parse_args()
    main(real_path=args.real)
