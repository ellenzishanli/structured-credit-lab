"""Fannie Mae Single-Family Loan Performance loader.

The raw file is pipe-delimited, no header, ~110 fields per loan-month. This loader
maps the fields we need into the project schema (schema.py) and -- crucially --
derives the prepayment split the prepayment model needs.

Two layout realities to know:

1. Field positions drift between Fannie's file-layout revisions. `DEFAULT_LAYOUT`
   below uses 1-based field numbers from the official layout; ALWAYS verify against
   the layout PDF for your vintage. `preview_raw(path)` prints indexed fields of
   the first row so you can confirm in a few seconds.

2. Prepayment split. Newer files include "Scheduled Principal Current" /
   "Unscheduled Principal Current" directly; older ones give only the per-month
   "Current Actual UPB", from which we derive the split by amortization:

       scheduled_principal_t = payment - interest_t            (level-pay amort)
       actual_paydown_t      = UPB_{t-1} - UPB_t
       unscheduled_t         = max(0, actual_paydown_t - scheduled_principal_t)

   On the payoff month (zero-balance code = 01) the entire remaining balance is
   treated as an unscheduled prepayment.

Download: https://capitalmarkets.fanniemae.com/credit-risk-transfer/single-family-credit-risk-transfer/fannie-mae-single-family-loan-performance-data
(free registration). Start with one quarterly file, e.g. 2021Q1.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from src.data.schema import ZB_PREPAID

# Official layout, 1-based field numbers (converted to 0-based on use). Verify
# against your file's layout PDF. Set a value to None if your file lacks it.
DEFAULT_LAYOUT: Dict[str, Optional[int]] = {
    "loan_id": 2,
    "period": 3,            # MMYYYY
    "orig_rate": 8,
    "orig_upb": 10,
    "orig_term": 12,
    "orig_date": 13,        # MMYYYY
    "loan_age": 15,
    "rem_term": 17,
    "oltv": 19,
    "odti": 22,
    "fico": 23,             # borrower credit score at origination
    "purpose": 26,
    "state": 30,
    "dlq_status": 39,
    "zb_code": 43,
    "current_upb": 45,      # "Current Actual UPB" -- VERIFY with preview_raw; layout-dependent
    # Optional direct prepayment split (newer files). None -> derive by amortization.
    "sched_principal": None,
    "unsched_principal": None,
}


def preview_raw(path: str | Path, n: int = 1) -> None:
    """Print indexed fields of the first `n` rows so you can confirm the layout."""
    path = Path(path)
    with path.open() as fh:
        for _ in range(n):
            line = fh.readline()
            if not line:
                break
            for i, val in enumerate(line.rstrip("\n").split("|"), start=1):
                print(f"  [{i:>3}] {val}")
            print("  " + "-" * 30)


def _col(layout: Dict[str, Optional[int]], key: str) -> Optional[int]:
    v = layout.get(key)
    return None if v is None else v - 1  # 1-based -> 0-based


def load_raw(path: str | Path, layout: Dict[str, Optional[int]] = DEFAULT_LAYOUT,
             nrows: Optional[int] = None) -> pd.DataFrame:
    """Read the needed columns from a raw Fannie Mae performance file."""
    usecols = {k: _col(layout, k) for k in layout if _col(layout, k) is not None}
    raw = pd.read_csv(path, sep="|", header=None, usecols=list(usecols.values()),
                      dtype=str, nrows=nrows, low_memory=False)
    out = pd.DataFrame({k: raw[idx] for k, idx in usecols.items()})

    # Types
    for c in ["orig_rate", "orig_upb", "orig_term", "loan_age", "rem_term",
              "oltv", "odti", "fico", "current_upb", "sched_principal",
              "unsched_principal"]:
        if c in out:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    # MMYYYY -> YYYY-MM
    for c in ["period", "orig_date"]:
        if c in out:
            out[c] = _mmyyyy_to_period(out[c])
    out["zb_code"] = out.get("zb_code", "").fillna("").str.strip()
    return out


def _mmyyyy_to_period(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.zfill(6)
    return s.str[2:6] + "-" + s.str[0:2]


def to_schema(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert a loaded raw frame into (static_df, dynamic_df) per schema.py.

    Derives scheduled / unscheduled principal from the per-month UPB if the file
    does not provide them directly.
    """
    raw = raw.sort_values(["loan_id", "period"]).reset_index(drop=True)

    # --- static: first record per loan ---
    first = raw.groupby("loan_id", as_index=False).first()
    static = first[["loan_id", "orig_date", "orig_rate", "orig_upb", "orig_term",
                    "oltv", "odti", "fico"]].copy()
    static["purpose"] = first.get("purpose", "")
    static["state"] = first.get("state", "")

    # --- dynamic: derive the prepayment split ---
    df = raw.copy()
    g = df.groupby("loan_id", group_keys=False)
    df["begin_upb"] = g["current_upb"].shift(1)
    # Month 1 has no prior UPB; seed from original balance.
    df = df.merge(static[["loan_id", "orig_upb", "orig_rate", "orig_term"]],
                  on="loan_id", how="left", suffixes=("", "_orig"))
    df["begin_upb"] = df["begin_upb"].fillna(df["orig_upb"])

    have_split = ("sched_principal" in df and df["sched_principal"].notna().any()
                  and "unsched_principal" in df and df["unsched_principal"].notna().any())
    if have_split:
        df["sched_principal"] = df["sched_principal"].fillna(0.0)
        df["unsched_principal"] = df["unsched_principal"].fillna(0.0)
    else:
        df = _derive_prepay(df)

    df["end_upb"] = df["current_upb"]
    df["dlq_status"] = pd.to_numeric(df.get("dlq_status"), errors="coerce").fillna(0)
    dynamic = df[["loan_id", "period", "loan_age", "rem_term", "begin_upb",
                  "sched_principal", "unsched_principal", "end_upb",
                  "dlq_status", "zb_code"]].copy()
    return static, dynamic


def _derive_prepay(df: pd.DataFrame) -> pd.DataFrame:
    """Split actual paydown into scheduled (amortization) and unscheduled (prepay)."""
    mrate = df["orig_rate"] / 100.0 / 12.0
    n = df["orig_term"].clip(lower=1)
    # Level mortgage payment on the original loan.
    pay = df["orig_upb"] * mrate / (1.0 - (1.0 + mrate) ** (-n))
    interest = df["begin_upb"] * mrate
    sched = (pay - interest).clip(lower=0.0)
    sched = np.minimum(sched, df["begin_upb"])

    paydown = (df["begin_upb"] - df["current_upb"]).clip(lower=0.0)
    unsched = (paydown - sched).clip(lower=0.0)

    # Payoff month: zero-balance prepay (code 01) -> whole remaining balance prepays.
    paid_off = df["zb_code"].isin(ZB_PREPAID)
    unsched = unsched.where(~paid_off, (df["begin_upb"] - sched).clip(lower=0.0))

    df["sched_principal"] = sched
    df["unsched_principal"] = unsched
    return df


def load(path: str | Path, layout: Dict[str, Optional[int]] = DEFAULT_LAYOUT,
         nrows: Optional[int] = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One-call: raw Fannie file -> (static_df, dynamic_df) in project schema."""
    return to_schema(load_raw(path, layout=layout, nrows=nrows))
