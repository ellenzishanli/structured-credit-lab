"""Tranche cash-flow waterfall (Module 2).

A simple but faithful sequential-pay structure:

  Interest   : paid top-down (senior first) from collateral interest. A senior
               tranche must be paid in full before any junior tranche.
  Principal  : paid top-down (senior first) from collateral principal -- senior
               amortizes first (sequential pay).
  Losses     : allocated bottom-up (junior first) -- the equity/most-subordinate
               tranche absorbs writedowns before any loss reaches the seniors.

This is the engine behind tranche expected loss and subordination sufficiency.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np
import pandas as pd


@dataclass
class Tranche:
    name: str
    balance: float       # current (and, at construction, original) balance
    coupon: float        # annual coupon rate, % (0 for equity/residual)
    orig_balance: float = field(default=0.0)

    def __post_init__(self):
        if self.orig_balance == 0.0:
            self.orig_balance = self.balance


def make_structure(collateral_balance: float, attachments: List[tuple]) -> List[Tranche]:
    """Build tranches from (name, thickness_fraction, coupon%) tuples, senior first.

    Thickness fractions should sum to 1.0. Example:
        [("A", 0.80, 4.0), ("B", 0.12, 6.5), ("Equity", 0.08, 0.0)]
    """
    tranches = []
    for name, thick, coupon in attachments:
        tranches.append(Tranche(name=name, balance=collateral_balance * thick,
                                coupon=coupon))
    return tranches


def run_waterfall(collateral_cf: pd.DataFrame, tranches: List[Tranche]
                  ) -> dict:
    """Distribute collateral cash flows through the tranches.

    Returns {"tranches": {name: DataFrame(month, interest, principal, writedown,
    end_balance)}, "results": DataFrame of per-tranche summary metrics}.

    `tranches` is treated as senior -> junior order. Balances are copied, so the
    input objects are not mutated.
    """
    trs = [Tranche(t.name, t.balance, t.coupon, t.orig_balance) for t in tranches]
    logs = {t.name: [] for t in trs}

    for _, row in collateral_cf.iterrows():
        avail_int = row["interest"]
        avail_prin = row["principal"]
        loss = row["loss"]

        # 1. Interest, senior -> junior.
        int_paid = {}
        for t in trs:
            due = t.coupon / 100.0 / 12.0 * t.balance
            pay = min(due, avail_int)
            avail_int -= pay
            int_paid[t.name] = pay
        residual_interest = avail_int  # excess spread -> equity/residual

        # 2. Principal, senior -> junior (sequential).
        prin_paid = {}
        for t in trs:
            pay = min(avail_prin, t.balance)
            t.balance -= pay
            avail_prin -= pay
            prin_paid[t.name] = pay

        # 3. Losses, junior -> senior (subordination absorbs first).
        writedown = {t.name: 0.0 for t in trs}
        for t in reversed(trs):
            absorb = min(loss, t.balance)
            t.balance -= absorb
            loss -= absorb
            writedown[t.name] = absorb
            if loss <= 1e-9:
                break

        # Residual interest accrues to the most junior tranche (equity).
        int_paid[trs[-1].name] += residual_interest

        for t in trs:
            logs[t.name].append((int(row["month"]), int_paid[t.name],
                                 prin_paid[t.name], writedown[t.name], t.balance))

    tr_frames = {name: pd.DataFrame(
        rows, columns=["month", "interest", "principal", "writedown", "end_balance"])
        for name, rows in logs.items()}

    results = pd.DataFrame([_tranche_metrics(t, tr_frames[t.name]) for t in trs])
    return {"tranches": tr_frames, "results": results}


def _tranche_metrics(tr: Tranche, cf: pd.DataFrame) -> dict:
    total_loss = cf["writedown"].sum()
    return {
        "tranche": tr.name,
        "orig_balance": tr.orig_balance,
        "coupon": tr.coupon,
        "interest": cf["interest"].sum(),
        "principal": cf["principal"].sum(),
        "writedown": total_loss,
        "loss_pct": total_loss / tr.orig_balance if tr.orig_balance else 0.0,
        "end_balance": cf["end_balance"].iloc[-1] if len(cf) else tr.balance,
        "impaired": total_loss > 1e-6,
    }


def coverage_tests(collateral_cf: pd.DataFrame, wf: dict,
                   senior_names: List[str],
                   oc_trigger: float = 1.15, ic_trigger: float = 1.20
                   ) -> pd.DataFrame:
    """Monthly over-collateralization (OC) and interest-coverage (IC) tests.

    These are the structural triggers a CLO/ABS manager watches:

      OC ratio = collateral balance / (balance of the covered/senior tranches)
      IC ratio = collateral interest / (interest due on the covered tranches)

    A breach (ratio below its trigger) is what would normally divert cash to pay
    down senior debt. Here we *monitor and flag* breaches -- the cleanest way to
    show the mechanic without the cash-diversion complexity.

    Returns a per-month frame with both ratios and pass/fail flags.
    """
    missing = [n for n in senior_names if n not in wf["tranches"]]
    if missing:
        raise ValueError(f"senior_names not found in waterfall: {missing}")
    coupons = wf["results"].set_index("tranche")["coupon"]

    # A tranche's begin-of-month balance = end + principal paid + writedown.
    senior_bal_begin = None
    senior_int_due = None
    for name in senior_names:
        cf = wf["tranches"][name]
        begin = cf["end_balance"] + cf["principal"] + cf["writedown"]
        int_due = coupons[name] / 100.0 / 12.0 * begin
        senior_bal_begin = begin if senior_bal_begin is None else senior_bal_begin + begin
        senior_int_due = int_due if senior_int_due is None else senior_int_due + int_due

    coll_bal = collateral_cf["begin_balance"].reset_index(drop=True)
    coll_int = collateral_cf["interest"].reset_index(drop=True)
    senior_bal_begin = senior_bal_begin.reset_index(drop=True).replace(0, float("nan"))
    senior_int_due = senior_int_due.reset_index(drop=True).replace(0, float("nan"))

    oc = coll_bal / senior_bal_begin
    ic = coll_int / senior_int_due
    return pd.DataFrame({
        "month": collateral_cf["month"].values,
        "oc_ratio": oc.values,
        "ic_ratio": ic.values,
        "oc_pass": (oc >= oc_trigger).values,
        "ic_pass": (ic >= ic_trigger).values,
    })


def subordination(tranches: List[Tranche]) -> pd.DataFrame:
    """Credit support beneath each tranche (sum of junior balances / total)."""
    total = sum(t.balance for t in tranches)
    rows = []
    for i, t in enumerate(tranches):
        junior = sum(x.balance for x in tranches[i + 1:])
        rows.append({"tranche": t.name,
                     "balance": t.balance,
                     "subordination_pct": junior / total if total else 0.0})
    return pd.DataFrame(rows)
