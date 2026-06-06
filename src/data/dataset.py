"""Unified dataset entry point.

Returns the same triple whether the data is synthetic or real, so Module 1 (and
later modules) never branch on data source:

    static  : per-loan origination frame (schema.STATIC_FIELDS)
    dynamic : loan-month performance panel (schema.DYNAMIC_FIELDS)
    market  : prevailing 30y mortgage rate (%) as a Series indexed by 'YYYY-MM'

The refi incentive is then always  note_rate - market[period].
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import pandas as pd

from src.data import fannie, synthetic


def synthetic_dataset(n_loans: int = 6000, n_months: int = 60,
                      base_note_rate: float = 4.5
                      ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    static, dynamic, market_path = synthetic.generate(
        n_loans=n_loans, n_months=n_months, base_note_rate=base_note_rate)
    # Synthetic loans all originate 2021-01; map the market path to periods.
    periods = [synthetic._month_str(2021, 1, t + 1) for t in range(len(market_path))]
    market = pd.Series(market_path, index=periods, name="market_rate")
    return static, dynamic, market


def real_dataset(fannie_path: str | Path, nrows: Optional[int] = None
                 ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Load a real Fannie Mae file + FRED mortgage rates.

    Imports fred lazily so the synthetic path has no network dependency.
    """
    from src.data import fred

    static, dynamic = fannie.load(fannie_path, nrows=nrows)
    market = fred.mortgage_rate_monthly()  # indexed by 'YYYY-MM'
    market.name = "market_rate"
    return static, dynamic, market


def incentive_for_panel(dynamic: pd.DataFrame, static: pd.DataFrame,
                        market: pd.Series) -> Tuple[pd.Series, pd.Series]:
    """Align note rate and prevailing market rate to each loan-month row.

    Returns (note_rate, market_rate) Series aligned to `dynamic`'s index.
    """
    note_rate = dynamic["loan_id"].map(static.set_index("loan_id")["orig_rate"])
    market_rate = dynamic["period"].map(market)
    return note_rate, market_rate
