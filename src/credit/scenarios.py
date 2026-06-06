"""Macro credit scenarios.

A scenario translates a macro view into the collateral assumptions the cash-flow
engine needs: how fast loans default (CDR), how much is lost when they do
(severity / loss-given-default), and how prepayment behaves (a multiplier on the
Module-1 model CPR -- stress usually *slows* voluntary prepayment via lock-in).

These are deliberately simple, transparent levers. In a fuller build CDR and
severity would be functions of unemployment and home-price paths (FRED UNRATE,
CSUSHPISA); the hooks are noted where that would plug in.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Scenario:
    name: str
    cdr: float          # annual Conditional Default Rate (fraction of balance)
    severity: float     # loss given default (fraction of defaulted balance)
    prepay_mult: float  # multiplier on model CPR (lock-in in stress -> < 1)
    recovery_lag: int   # months between default and recovery cash
    description: str = ""


# Preset scenarios spanning a credit committee's typical grid.
BASE = Scenario(
    name="base", cdr=0.005, severity=0.25, prepay_mult=1.00, recovery_lag=6,
    description="Benign: low defaults, normal prepay.",
)
RECESSION = Scenario(
    name="recession", cdr=0.040, severity=0.45, prepay_mult=0.70, recovery_lag=12,
    description="Unemployment up, home prices down: defaults spike, severity high, "
                "prepay slows.",
)
RATE_SPIKE = Scenario(
    name="rate_spike", cdr=0.015, severity=0.30, prepay_mult=0.40, recovery_lag=9,
    description="Rates jump: prepay collapses (extension), modest credit "
                "deterioration.",
)

PRESETS = {s.name: s for s in (BASE, RECESSION, RATE_SPIKE)}


def from_macro(unemployment: float, hpi_change: float,
               name: str = "custom") -> Scenario:
    """Rough mapping from a macro view to a scenario (illustrative calibration).

    unemployment : level in % (e.g. 4.0 benign, 9.0 deep recession)
    hpi_change   : YoY home-price change in % (e.g. +5 benign, -20 crash)
    """
    # CDR rises with unemployment above a ~4% floor.
    cdr = max(0.003, 0.003 + 0.006 * max(0.0, unemployment - 4.0))
    # Severity rises as home prices fall (more underwater borrowers).
    severity = min(0.70, 0.25 + max(0.0, -hpi_change) * 0.012)
    # Prepay slows when the economy is weak.
    prepay_mult = max(0.4, min(1.1, 1.0 - 0.04 * max(0.0, unemployment - 4.0)))
    return Scenario(name=name, cdr=cdr, severity=severity,
                    prepay_mult=prepay_mult, recovery_lag=9,
                    description=f"derived: U={unemployment}%, HPI={hpi_change}%")
