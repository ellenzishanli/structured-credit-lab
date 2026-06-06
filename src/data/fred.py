"""FRED macro/rate loader.

Uses FRED's keyless CSV endpoint (no API key required) and caches each series to
disk, so you download once and work offline afterward. Standard library only.

Series we care about:
  MORTGAGE30US  30-Year Fixed Rate Mortgage Average (weekly)  -> refi incentive
  DGS10         10-Year Treasury constant maturity (daily)    -> rate environment
  UNRATE        Unemployment rate (monthly)                   -> credit scenarios
  CSUSHPISA     Case-Shiller US National Home Price Index      -> LTV / severity
"""
from __future__ import annotations

import io
import urllib.request
from typing import Optional

import pandas as pd

from src import config

_BASE = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"

SERIES = {
    "mortgage_30y": "MORTGAGE30US",
    "ust_10y": "DGS10",
    "unemployment": "UNRATE",
    "hpi": "CSUSHPISA",
}


def get_series(series_id: str, refresh: bool = False) -> pd.DataFrame:
    """Fetch one FRED series as a tidy DataFrame [date, value]. Cached to disk.

    Raises a clear error if offline and the series is not yet cached.
    """
    cache = config.CACHE_DIR / f"fred_{series_id}.csv"
    if cache.exists() and not refresh:
        return _parse(cache.read_text())

    url = _BASE.format(sid=series_id)
    try:
        with urllib.request.urlopen(url, timeout=15) as resp:  # noqa: S310 (trusted host)
            text = resp.read().decode("utf-8")
    except OSError as e:  # URLError, socket.timeout, connection errors all subclass this
        if cache.exists():
            return _parse(cache.read_text())
        raise RuntimeError(
            f"Could not download FRED series {series_id} and no cache exists "
            f"({e}). Run this where you have internet; it caches to "
            f"{config.CACHE_DIR}."
        ) from e

    cache.write_text(text)
    return _parse(text)


def _parse(text: str) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(text))
    df.columns = ["date", "value"]
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")  # FRED uses "." for NA
    return df.dropna().reset_index(drop=True)


def mortgage_rate_monthly(refresh: bool = False) -> pd.Series:
    """30y mortgage rate as a monthly series indexed by period 'YYYY-MM'.

    This is the prevailing-rate path the prepayment model joins against to form
    the refi incentive (note rate - market rate).
    """
    df = get_series(SERIES["mortgage_30y"], refresh=refresh)
    df["period"] = df["date"].dt.to_period("M").astype(str)
    return df.groupby("period")["value"].mean()


def latest_value(series_id: str, refresh: bool = False) -> tuple[float, str]:
    """Most recent (value, date 'YYYY-MM-DD') for a series."""
    df = get_series(series_id, refresh=refresh)
    row = df.iloc[-1]
    return float(row["value"]), row["date"].strftime("%Y-%m-%d")


def yoy_change(series_id: str, refresh: bool = False) -> float:
    """Year-over-year % change of the latest observation (e.g. home prices)."""
    df = get_series(series_id, refresh=refresh)
    if len(df) < 13:
        return 0.0
    latest = df["value"].iloc[-1]
    year_ago = df["value"].iloc[-13]
    return float((latest / year_ago - 1.0) * 100.0)


def name(friendly: str) -> str:
    """Map a friendly key (e.g. 'mortgage_30y') to its FRED series id."""
    return SERIES[friendly]


if __name__ == "__main__":
    s = mortgage_rate_monthly()
    print(f"MORTGAGE30US monthly: {len(s)} months, "
          f"{s.index.min()}..{s.index.max()}")
    print(s.tail(6))
