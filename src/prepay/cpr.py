"""Module 1 -- prepayment modeling and the rate-risk it implies.

Three things live here:

1. Realized prepayment measurement   : SMM / CPR from a loan-month panel.
2. The prepayment model              : an S-curve in refi incentive, with
                                       seasoning and (optionally) burnout.
3. The cash-flow engine + rate risk  : project pool cash flows under a CPR path,
                                       price them, and shock rates to get
                                       effective duration and convexity.

The negative convexity of an MBS is an *output* of step 3: when rates fall,
the model (step 2) raises CPR, which caps price appreciation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from src.data.schema import Pool


# ---------------------------------------------------------------------------
# 1. Realized prepayment measurement
# ---------------------------------------------------------------------------
def smm_to_cpr(smm: np.ndarray | float) -> np.ndarray | float:
    """Single Monthly Mortality -> annualized Conditional Prepayment Rate."""
    return 1.0 - (1.0 - smm) ** 12


def cpr_to_smm(cpr: np.ndarray | float) -> np.ndarray | float:
    """Annualized CPR -> Single Monthly Mortality."""
    return 1.0 - (1.0 - cpr) ** (1.0 / 12.0)


def realized_smm(panel: pd.DataFrame) -> pd.DataFrame:
    """Per-loan-month realized SMM.

    SMM = unscheduled principal / (UPB available to prepay after scheduled pay).
    """
    out = panel.copy()
    available = out["begin_upb"] - out["sched_principal"]
    out["smm"] = np.where(available > 0, out["unsched_principal"] / available, 0.0)
    out["cpr"] = smm_to_cpr(out["smm"].clip(0, 1))
    return out


def pool_cpr_by(panel: pd.DataFrame, by: pd.Series) -> pd.DataFrame:
    """Aggregate (balance-weighted) realized CPR grouped by `by`.

    Aggregating SMM at the pool level means summing dollars, not averaging rates:
    pool SMM = total unscheduled / total available-to-prepay.
    """
    df = panel.copy()
    df["_available"] = df["begin_upb"] - df["sched_principal"]
    g = df.groupby(by, observed=False).agg(
        unsched=("unsched_principal", "sum"),
        available=("_available", "sum"),
    )
    g["smm"] = np.where(g["available"] > 0, g["unsched"] / g["available"], 0.0)
    g["cpr"] = smm_to_cpr(g["smm"])
    return g


# ---------------------------------------------------------------------------
# 2. The prepayment model: S-curve in refi incentive + seasoning
# ---------------------------------------------------------------------------
def _scurve(x, turnover, L, k, x0):
    """Annual CPR S-curve as a function of refi incentive x (%)."""
    return turnover + L / (1.0 + np.exp(-k * (x - x0)))


def seasoning(age: np.ndarray | float, ramp: float = 24.0) -> np.ndarray | float:
    """PSA-style seasoning ramp: linear from 0 to 1 over `ramp` months."""
    return np.minimum(1.0, np.asarray(age, dtype=float) / ramp)


@dataclass
class SCurveModel:
    """Fitted prepayment model.

    CPR(incentive, age, factor) =
        seasoning(age, ramp) * [ turnover + burnout(factor) * scurve_refi(incentive) ]

    `burnout` dampens the *refi-driven* component as the pool pays down. A pool
    that has already burned through its rate-sensitive borrowers (low pool factor)
    responds less to a given incentive -- the classic burnout effect. The baseline
    turnover (housing-driven) component is not burned out.
    """
    turnover: float = 0.06
    L: float = 0.40
    k: float = 1.5
    x0: float = 0.5
    ramp: float = 24.0
    burnout: float = 0.0   # 0 = off; up to ~1 fully dampens refi at factor->0

    def _burnout_mult(self, factor) -> np.ndarray | float:
        # factor=1 (fresh pool) -> 1.0 ; factor->0 (paid down) -> 1-burnout
        return 1.0 - self.burnout * (1.0 - np.asarray(factor, dtype=float))

    def predict(self, incentive, age, factor=1.0) -> np.ndarray:
        incentive = np.asarray(incentive, dtype=float)
        refi = self.L / (1.0 + np.exp(-self.k * (incentive - self.x0)))
        base = self.turnover + self._burnout_mult(factor) * refi
        return seasoning(age, self.ramp) * base

    @classmethod
    def fit(cls, incentive, cpr, weights=None, ramp: float = 24.0) -> "SCurveModel":
        """Fit the S-curve to (fully-seasoned) realized CPR vs incentive points.

        Pass CPR that has had the seasoning effect removed (or use seasoned loans
        only) so the curve captures the incentive response cleanly.
        """
        incentive = np.asarray(incentive, dtype=float)
        cpr = np.asarray(cpr, dtype=float)
        sigma = None if weights is None else 1.0 / np.sqrt(np.asarray(weights))
        p0 = [0.06, 0.40, 1.5, 0.5]
        bounds = ([0.0, 0.0, 0.1, -2.0], [0.30, 0.90, 6.0, 3.0])
        popt, _ = curve_fit(_scurve, incentive, cpr, p0=p0, sigma=sigma,
                            bounds=bounds, maxfev=10000)
        return cls(turnover=popt[0], L=popt[1], k=popt[2], x0=popt[3], ramp=ramp)


def binned_incentive_cpr(panel: pd.DataFrame, note_rate: pd.Series,
                         market_rate: pd.Series, min_age: int = 24) -> pd.DataFrame:
    """Balance-weighted realized CPR by refi-incentive bin, for seasoned loans.

    Returns columns: incentive (bin center), cpr, available (dollar weight).
    Binning + dollar-weighting gives stable points for the S-curve fit and chart.
    """
    df = realized_smm(panel).copy()
    df["incentive"] = note_rate.values - market_rate.values
    df = df[df["loan_age"] >= min_age]

    bins = np.arange(-3.0, 3.01, 0.25)
    df["bin"] = pd.cut(df["incentive"], bins)
    agg = pool_cpr_by(df, df["bin"])
    agg = agg[agg["available"] > 0].dropna()
    centers = np.array([iv.mid for iv in agg.index.categories[agg.index.codes]])
    return pd.DataFrame({
        "incentive": centers,
        "cpr": agg["cpr"].values,
        "available": agg["available"].values,
    })


def fit_from_panel(panel: pd.DataFrame, note_rate: pd.Series,
                   market_rate: pd.Series, min_age: int = 24) -> "SCurveModel":
    """Convenience: fit the model directly from a realized loan-month panel.

    `note_rate` and `market_rate` are aligned to the panel rows (the prevailing
    mortgage rate in each loan-month). Uses seasoned loans (age >= min_age) so the
    seasoning ramp does not distort the incentive response.
    """
    pts = binned_incentive_cpr(panel, note_rate, market_rate, min_age)
    return SCurveModel.fit(pts["incentive"].values, pts["cpr"].values,
                           weights=pts["available"].values)


# ---------------------------------------------------------------------------
# 3. Cash-flow engine + rate risk
# ---------------------------------------------------------------------------
def project_cashflows(pool: Pool, cpr_path: np.ndarray) -> pd.DataFrame:
    """Project monthly cash flows for a pool under a given CPR path.

    Returns a frame with begin balance, interest, scheduled principal,
    prepayment, and total cash flow per month.
    """
    n = pool.wam
    cpr_path = np.asarray(cpr_path, dtype=float)
    if cpr_path.shape[0] < n:
        cpr_path = np.concatenate([cpr_path, np.full(n - cpr_path.shape[0], cpr_path[-1])])

    mrate = pool.wac / 100.0 / 12.0
    bal = pool.balance
    # Level mortgage payment for the aggregate pool.
    pay = bal * mrate / (1.0 - (1.0 + mrate) ** (-n)) if mrate > 0 else bal / n

    recs = []
    for t in range(n):
        if bal <= 1e-6:
            break
        smm = cpr_to_smm(cpr_path[t])
        interest = bal * mrate
        sched_prin = min(pay - interest, bal)
        prepay = (bal - sched_prin) * smm
        cf = interest + sched_prin + prepay
        recs.append((t + 1, bal, interest, sched_prin, prepay, cf))
        bal = bal - sched_prin - prepay
    return pd.DataFrame(recs, columns=[
        "month", "begin_upb", "interest", "sched_principal", "prepay", "cashflow"])


def project_with_model(pool: Pool, model: SCurveModel, market_rate: float
                       ) -> pd.DataFrame:
    """Project cash flows with CPR computed each month from the *current* pool
    state. Unlike `project_cashflows`, the prepayment rate here responds to the
    evolving pool factor, so burnout takes effect as the pool pays down.
    """
    n = pool.wam
    mrate = pool.wac / 100.0 / 12.0
    bal = pool.balance
    orig_bal = pool.balance
    incentive = pool.wac - market_rate
    pay = bal * mrate / (1.0 - (1.0 + mrate) ** (-n)) if mrate > 0 else bal / n

    recs = []
    for t in range(n):
        if bal <= 1e-6:
            break
        factor = bal / orig_bal
        age = pool.age + t + 1
        cpr = float(model.predict(incentive, age=age, factor=factor))
        smm = cpr_to_smm(cpr)
        interest = bal * mrate
        sched_prin = min(pay - interest, bal)
        prepay = (bal - sched_prin) * smm
        cf = interest + sched_prin + prepay
        recs.append((t + 1, bal, interest, sched_prin, prepay, cf, cpr, factor))
        bal = bal - sched_prin - prepay
    return pd.DataFrame(recs, columns=[
        "month", "begin_upb", "interest", "sched_principal", "prepay",
        "cashflow", "cpr", "factor"])


def price(cashflows: pd.DataFrame, annual_discount_rate: float) -> float:
    """Present value of a cash-flow stream at a flat monthly-compounded yield."""
    r = annual_discount_rate / 100.0 / 12.0
    t = cashflows["month"].values
    cf = cashflows["cashflow"].values
    return float(np.sum(cf / (1.0 + r) ** t))


def effective_risk(pool: Pool, model: SCurveModel, market_rate: float,
                   discount_spread: float = 0.0, shock_bps: float = 25.0
                   ) -> dict:
    """Effective duration and convexity via rate shocks.

    market_rate    : current prevailing mortgage rate (%), drives both the refi
                     incentive (-> prepay) and the discount yield.
    discount_spread: spread (%) added to market_rate to get the discount yield.
    shock_bps      : size of the up/down rate shock.

    Returns prices at -shock / base / +shock and the resulting duration/convexity.
    Negative convexity shows up as a negative convexity number.
    """
    dy = shock_bps / 100.0 / 100.0  # bps -> decimal
    dy_pct = shock_bps / 100.0      # bps -> percent (rates here are in %)

    def price_at(rate_pct: float) -> float:
        cf = project_with_model(pool, model, rate_pct)
        return price(cf, rate_pct + discount_spread)

    p0 = price_at(market_rate)
    p_up = price_at(market_rate + dy_pct)    # rates up
    p_dn = price_at(market_rate - dy_pct)    # rates down -> faster prepay

    eff_dur = (p_dn - p_up) / (2.0 * p0 * dy)
    eff_cvx = (p_up + p_dn - 2.0 * p0) / (p0 * dy * dy)
    return {
        "price_base": p0,
        "price_up": p_up,
        "price_down": p_dn,
        "eff_duration": eff_dur,
        "eff_convexity": eff_cvx,
        "shock_bps": shock_bps,
        "market_rate": market_rate,
    }
