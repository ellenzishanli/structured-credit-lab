"""Fannie Mae Single-Family Loan Performance schema (relevant subset).

The real file is a pipe-delimited monthly panel with ~100+ columns. We model the
fields that matter for prepayment and credit work so synthetic data and real data
share one schema and the rest of the code never has to care which it is fed.

Reference: Fannie Mae "Single-Family Loan Performance Data" file layout.
"""
from dataclasses import dataclass

# --- Static (origination) fields: one row per loan ---------------------------
STATIC_FIELDS = [
    "loan_id",        # unique loan identifier
    "orig_date",      # origination month (YYYY-MM)
    "orig_rate",      # note rate at origination, % (a.k.a. WAC contribution)
    "orig_upb",       # original unpaid principal balance, $
    "orig_term",      # original amortization term, months (usually 360)
    "oltv",           # original loan-to-value, %
    "odti",           # original debt-to-income, %
    "fico",           # borrower credit score at origination (CSCORE_B)
    "purpose",        # P=purchase, C=cash-out refi, R=rate/term refi
    "state",          # property state
]

# --- Dynamic (monthly performance) fields: one row per loan-month ------------
DYNAMIC_FIELDS = [
    "loan_id",
    "period",         # reporting month (YYYY-MM)
    "loan_age",       # months since origination
    "rem_term",       # remaining months to maturity
    "begin_upb",      # actual UPB at start of month, $
    "sched_principal",  # scheduled principal due this month, $
    "unsched_principal",  # prepayment (curtailment/payoff) this month, $
    "end_upb",        # actual UPB at end of month, $
    "dlq_status",     # delinquency: 0=current, 1=30d, 2=60d, 3=90d+, ...
    "zb_code",        # zero-balance code: 01=prepaid, 03=short sale, 09=REO/default, ""=active
]

# Zero-balance codes we treat as a voluntary prepayment (vs. credit event)
ZB_PREPAID = {"01"}
ZB_DEFAULT = {"02", "03", "09", "15"}  # third-party sale / short sale / REO / note sale


@dataclass
class Pool:
    """A pool summary used by the cash-flow engine.

    A pool is the weighted aggregate of many loans: a single balance, a
    weighted-average coupon (WAC), and a weighted-average maturity (WAM).
    """
    balance: float      # current aggregate UPB, $
    wac: float          # weighted-average note rate, % (annual)
    wam: int            # weighted-average remaining term, months
    age: int = 0        # weighted-average loan age, months
    label: str = ""     # e.g. "FNMA 4.5 2021"
