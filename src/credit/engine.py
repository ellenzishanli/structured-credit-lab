"""Collateral cash-flow engine with credit (Module 2).

Extends the Module-1 projection: each month a pool now experiences scheduled
amortization, voluntary prepayment (from the prepayment model, scaled by the
scenario), AND involuntary prepayment from defaults. Defaults generate a loss
(severity) and a lagged recovery.

Cash-flow conservation (a good test):
    original balance == sum(scheduled + voluntary prepay + recovery) + sum(loss)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.credit.scenarios import Scenario
from src.data.schema import Pool
from src.prepay import cpr as P


def project_collateral(pool: Pool, model: P.SCurveModel, scenario: Scenario,
                       market_rate: float) -> pd.DataFrame:
    """Project monthly collateral cash flows under a credit scenario.

    Columns: month, begin_balance, interest, scheduled, prepay, default, loss,
             recovery, principal (= scheduled + prepay + recovery), cpr, cdr.
    """
    n = pool.wam
    mrate = pool.wac / 100.0 / 12.0
    bal = pool.balance
    orig = pool.balance
    incentive = pool.wac - market_rate
    pay = bal * mrate / (1.0 - (1.0 + mrate) ** (-n)) if mrate > 0 else bal / n

    mdr = 1.0 - (1.0 - scenario.cdr) ** (1.0 / 12.0)  # monthly default rate
    pending_recovery: list[tuple[int, float]] = []     # (month_due, amount)

    recs = []
    for t in range(n):
        if bal <= 1e-6:
            break
        factor = bal / orig
        age = pool.age + t + 1
        cpr = float(model.predict(incentive, age=age, factor=factor)) * scenario.prepay_mult
        cpr = min(max(cpr, 0.0), 0.99)
        smm = P.cpr_to_smm(cpr)

        interest = bal * mrate
        sched = min(pay - interest, bal)
        after_sched = bal - sched

        default_bal = after_sched * mdr
        prepay = (after_sched - default_bal) * smm
        loss = default_bal * scenario.severity
        recovery_amt = default_bal - loss  # = default_bal * (1 - severity)

        # Recovery arrives after a lag.
        if recovery_amt > 0:
            pending_recovery.append((t + scenario.recovery_lag, recovery_amt))
        recovery_now = sum(a for (m, a) in pending_recovery if m == t)
        pending_recovery = [(m, a) for (m, a) in pending_recovery if m != t]

        principal = sched + prepay + recovery_now
        recs.append((t + 1, bal, interest, sched, prepay, default_bal, loss,
                     recovery_now, principal, cpr, scenario.cdr))

        bal = bal - sched - prepay - default_bal

    # Flush any recoveries still pending after amortization ends.
    leftover = sum(a for (_, a) in pending_recovery)
    df = pd.DataFrame(recs, columns=[
        "month", "begin_balance", "interest", "scheduled", "prepay", "default",
        "loss", "recovery", "principal", "cpr", "cdr"])
    if leftover > 0 and len(df):
        df.loc[df.index[-1], "recovery"] += leftover
        df.loc[df.index[-1], "principal"] += leftover
    return df


def collateral_summary(cf: pd.DataFrame, orig_balance: float) -> dict:
    """Headline collateral metrics and a conservation check."""
    total_principal = cf["principal"].sum()
    total_loss = cf["loss"].sum()
    return {
        "total_interest": cf["interest"].sum(),
        "total_principal": total_principal,
        "total_loss": total_loss,
        "cum_loss_pct": total_loss / orig_balance,
        "wal_years": _wal(cf),
        "conservation_err": (total_principal + total_loss) / orig_balance - 1.0,
    }


def _wal(cf: pd.DataFrame) -> float:
    """Weighted-average life of principal cash flows, in years."""
    p = cf["principal"].values
    if p.sum() <= 0:
        return float("nan")
    return float(np.sum(cf["month"].values * p) / p.sum() / 12.0)
