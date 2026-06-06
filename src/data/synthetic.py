"""Synthetic loan-pool generator.

Produces data in the exact Fannie Mae schema (see schema.py) so the rest of the
pipeline can be built and demoed before real data is wired in. Loans are
simulated month-by-month under a *known* "ground-truth" S-curve prepayment model,
which means the Module 1 fit can be validated: a good fit should recover the
ground-truth curve.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config


# Ground-truth prepayment parameters the simulator uses. The fit in prepay/cpr.py
# tries to recover these from the realized data.
TRUE_PARAMS = {
    "turnover": 0.06,   # baseline annual CPR from housing turnover (no refi incentive)
    "L": 0.42,          # max additional CPR from refi incentive (the S-curve height)
    "k": 1.6,           # steepness of the S-curve in 1/percent
    "x0": 0.55,         # incentive (%) at the S-curve midpoint
    "ramp": 24.0,       # seasoning ramp length in months
}


def _true_cpr(incentive: np.ndarray, age: np.ndarray) -> np.ndarray:
    """Ground-truth annual CPR as a function of refi incentive (%) and loan age."""
    p = TRUE_PARAMS
    seasoning = np.minimum(1.0, age / p["ramp"])
    refi = p["L"] / (1.0 + np.exp(-p["k"] * (incentive - p["x0"])))
    return seasoning * (p["turnover"] + refi)


def _market_rate_path(n_months: int, start: float, rng: np.random.Generator) -> np.ndarray:
    """A wandering prevailing mortgage rate (%), so refi incentive varies over time."""
    # Mean-reverting random walk around the starting level.
    rate = np.empty(n_months)
    rate[0] = start
    for t in range(1, n_months):
        drift = 0.03 * (start - rate[t - 1])          # mild mean reversion
        rate[t] = rate[t - 1] + drift + rng.normal(0, 0.12)
    return np.clip(rate, 1.5, 9.0)


def generate(
    n_loans: int = 4000,
    n_months: int = 60,
    base_note_rate: float = 4.5,
    seed: int = config.SEED,
):
    """Simulate a book of loans and return (static_df, dynamic_df, market_path).

    static_df  : one row per loan (origination characteristics)
    dynamic_df : one row per loan-month (performance panel)
    market_path: prevailing mortgage rate (%) by month index 0..n_months-1.
                 Real data joins this from FRED; the simulator returns it so the
                 refi incentive can be reconstructed without replaying the RNG.
    """
    rng = np.random.default_rng(seed)

    # --- Origination characteristics ----------------------------------------
    note_rate = base_note_rate + rng.normal(0, 0.5, n_loans)      # spread of coupons
    note_rate = np.clip(note_rate, 2.5, 8.0)
    orig_upb = rng.lognormal(mean=np.log(280_000), sigma=0.45, size=n_loans)
    orig_upb = np.clip(orig_upb, 50_000, 1_500_000)
    fico = np.clip(rng.normal(745, 45, n_loans), 580, 830).astype(int)
    oltv = np.clip(rng.normal(74, 12, n_loans), 30, 97).astype(int)
    odti = np.clip(rng.normal(36, 9, n_loans), 10, 50).astype(int)
    orig_term = np.full(n_loans, 360)
    purpose = rng.choice(["P", "R", "C"], size=n_loans, p=[0.55, 0.30, 0.15])
    state = rng.choice(["CA", "TX", "FL", "NY", "IL", "WA", "OH"], size=n_loans)

    static = pd.DataFrame({
        "loan_id": np.arange(1, n_loans + 1),
        "orig_date": "2021-01",
        "orig_rate": note_rate.round(3),
        "orig_upb": orig_upb.round(2),
        "orig_term": orig_term,
        "oltv": oltv,
        "odti": odti,
        "fico": fico,
        "purpose": purpose,
        "state": state,
    })

    # --- Monthly market rate path -------------------------------------------
    market = _market_rate_path(n_months, start=base_note_rate, rng=rng)

    # --- Amortization state --------------------------------------------------
    mrate = note_rate / 100.0 / 12.0                              # monthly note rate
    n = orig_term.astype(float)
    # Fixed monthly payment (standard amortizing mortgage).
    payment = orig_upb * mrate / (1.0 - (1.0 + mrate) ** (-n))
    balance = orig_upb.copy()
    active = np.ones(n_loans, dtype=bool)

    rows = []
    for t in range(1, n_months + 1):
        idx = np.where(active)[0]
        if idx.size == 0:
            break

        bal = balance[idx]
        interest = bal * mrate[idx]
        sched_prin = np.minimum(payment[idx] - interest, bal)     # scheduled principal
        post_sched = bal - sched_prin                             # balance available to prepay

        incentive = note_rate[idx] - market[t - 1]                # refi incentive, %
        age = np.full(idx.size, t)
        cpr = _true_cpr(incentive, age)
        smm = 1.0 - (1.0 - cpr) ** (1.0 / 12.0)                   # monthly prepay prob

        prepays = rng.random(idx.size) < smm                      # full voluntary payoff
        unsched = np.where(prepays, post_sched, 0.0)
        end_upb = post_sched - unsched

        zb = np.where(prepays, "01", "")                          # 01 = prepaid

        rows.append(pd.DataFrame({
            "loan_id": static.loc[idx, "loan_id"].values,
            "period": _month_str(2021, 1, t),
            "loan_age": age,
            "rem_term": (orig_term[idx] - t).astype(int),
            "begin_upb": bal.round(2),
            "sched_principal": sched_prin.round(2),
            "unsched_principal": unsched.round(2),
            "end_upb": end_upb.round(2),
            "dlq_status": 0,
            "zb_code": zb,
        }))

        balance[idx] = end_upb
        active[idx[prepays]] = False                              # prepaid loans exit

    dynamic = pd.concat(rows, ignore_index=True)
    return static, dynamic, market


def _month_str(year: int, month: int, offset: int) -> str:
    """Return YYYY-MM for `offset` months after (year, month)."""
    m0 = (year * 12 + (month - 1)) + (offset - 1)
    return f"{m0 // 12:04d}-{m0 % 12 + 1:02d}"


if __name__ == "__main__":
    s, d, m = generate()
    print("static :", s.shape)
    print(s.head())
    print("dynamic:", d.shape)
    print(d.head())
    print("market :", m.round(2))
