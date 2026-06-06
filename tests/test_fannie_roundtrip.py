"""Offline validation of the Fannie Mae loader.

We cannot download the gated file in CI, so instead we *write* synthetic data out
in the raw Fannie pipe-delimited format (placing each field at its DEFAULT_LAYOUT
position), load it back through fannie.load, and check that:

  1. the loader reads the right columns by position, and
  2. the amortization-based prepayment derivation recovers the prepayment that the
     simulator actually applied.

This proves the real loader's logic is correct; on real data only the column
positions might need adjusting (use fannie.preview_raw).
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import fannie, synthetic
from src.prepay import cpr as P


def _write_fannie_format(static: pd.DataFrame, dynamic: pd.DataFrame,
                         path: Path) -> None:
    """Serialize synthetic loans to the raw Fannie layout (only mapped fields set).

    Writes ONLY the per-month current UPB (end_upb), not scheduled/unscheduled, so
    the loader must derive the prepayment split by amortization -- the path we want
    to test.
    """
    layout = fannie.DEFAULT_LAYOUT
    width = max(v for v in layout.values() if v is not None)
    s = static.set_index("loan_id")

    def mmyyyy(period: str) -> str:
        y, m = period.split("-")
        return f"{m}{y}"

    lines = []
    for _, r in dynamic.iterrows():
        st = s.loc[r["loan_id"]]
        fields = [""] * width
        def put(key, val):
            idx = layout[key]
            if idx is not None:
                fields[idx - 1] = str(val)
        put("loan_id", int(r["loan_id"]))
        put("period", mmyyyy(r["period"]))
        put("orig_rate", st["orig_rate"])
        put("orig_upb", st["orig_upb"])
        put("orig_term", int(st["orig_term"]))
        put("orig_date", mmyyyy(st["orig_date"]))
        put("loan_age", int(r["loan_age"]))
        put("rem_term", int(r["rem_term"]))
        put("oltv", int(st["oltv"]))
        put("odti", int(st["odti"]))
        put("fico", int(st["fico"]))
        put("purpose", st["purpose"])
        put("state", st["state"])
        put("dlq_status", int(r["dlq_status"]))
        put("zb_code", r["zb_code"])
        put("current_upb", round(float(r["end_upb"]), 2))
        lines.append("|".join(fields))
    path.write_text("\n".join(lines) + "\n")


def test_roundtrip_recovers_prepayment():
    static, dynamic, _ = synthetic.generate(n_loans=400, n_months=36, seed=7)

    with tempfile.TemporaryDirectory() as d:
        raw_path = Path(d) / "fnma_sample.txt"
        _write_fannie_format(static, dynamic, raw_path)
        st2, dy2 = fannie.load(raw_path)

    # Align loaded dynamic to the original on (loan_id, period). The loader keeps
    # loan_id as a string (real IDs can be alphanumeric), so match dtypes.
    dynamic = dynamic.copy()
    dynamic["loan_id"] = dynamic["loan_id"].astype(str)
    dy2 = dy2.copy()
    dy2["loan_id"] = dy2["loan_id"].astype(str)
    a = dynamic.set_index(["loan_id", "period"]).sort_index()
    b = dy2.set_index(["loan_id", "period"]).sort_index()
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]

    # Pool-level realized SMM should match closely: total unscheduled / available.
    def pool_smm(df):
        avail = (df["begin_upb"] - df["sched_principal"]).clip(lower=0)
        return df["unsched_principal"].sum() / avail.sum()

    smm_true = pool_smm(a)
    smm_load = pool_smm(b)
    assert abs(smm_true - smm_load) < 1e-3, (smm_true, smm_load)

    # And the begin balances should line up (column-position sanity).
    assert np.allclose(a["begin_upb"].values, b["begin_upb"].values, rtol=1e-4)


if __name__ == "__main__":
    test_roundtrip_recovers_prepayment()
    print("OK: Fannie loader round-trip recovers prepayment within tolerance.")
