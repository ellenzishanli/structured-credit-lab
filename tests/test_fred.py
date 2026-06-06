"""Offline tests for the FRED loader and live macro-context layer.

We seed the on-disk cache with FRED-format CSVs so the loader runs without network,
then check parsing, YoY logic, and the live/fallback context paths.
"""
from __future__ import annotations

import pandas as pd
import pytest

from src import config
from src.data import fred, macro


@pytest.fixture(autouse=True)
def isolate_cache(tmp_path, monkeypatch):
    """Point the FRED cache at a temp dir so tests never touch the project cache."""
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    yield


def _seed(series_id: str, csv_text: str) -> None:
    (config.CACHE_DIR / f"fred_{series_id}.csv").write_text(csv_text)


def test_parse_handles_missing_values():
    txt = "DATE,VAL\n2024-01-01,3.0\n2024-02-01,.\n2024-03-01,3.4\n"
    df = fred._parse(txt)
    assert list(df["value"]) == [3.0, 3.4]          # "." rows dropped
    assert len(df) == 2


def test_latest_and_yoy_from_cache():
    # 13 monthly points: Jan-2023..Jan-2024, values 100..112.
    rows = ["DATE,HPI"]
    rows += [f"2023-{m:02d}-01,{100 + (m - 1)}" for m in range(1, 13)]  # 100..111
    rows += ["2024-01-01,112"]
    _seed(fred.SERIES["hpi"], "\n".join(rows) + "\n")
    val, _ = fred.latest_value(fred.SERIES["hpi"])
    assert val == 112.0
    yoy = fred.yoy_change(fred.SERIES["hpi"])           # latest(112) vs 13-back(100)
    assert abs(yoy - 12.0) < 1e-9


def test_market_context_live_from_cache():
    _seed(fred.SERIES["mortgage_30y"], "DATE,M\n2024-05-01,6.9\n2024-06-01,7.1\n")
    _seed(fred.SERIES["unemployment"], "DATE,U\n2024-05-01,3.9\n2024-06-01,4.1\n")
    # hpi cache seeded by the previous test; ensure present.
    _seed(fred.SERIES["hpi"], "DATE,HPI\n" +
          "".join(f"2023-{m:02d}-01,{100+m}\n" for m in range(1, 13)) +
          "2024-01-01,113\n")
    ctx = macro.get_market_context(refresh=False)
    assert ctx.live is True
    assert ctx.market_rate == 7.1
    assert ctx.unemployment == 4.1


def test_market_context_fallback_when_offline(monkeypatch):
    # Cache is already isolated+empty (autouse fixture); block the network -> fallback.
    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda *a, **k: (_ for _ in ()).throw(OSError("no net")))
    ctx = macro.get_market_context(refresh=True)
    assert ctx.live is False
    assert ctx.market_rate == macro._FALLBACK["market_rate"]


def test_scenarios_from_context_ordering():
    ctx = macro.MarketContext(6.8, 4.0, 3.0, "x", True)
    scen = macro.scenarios_from_context(ctx)
    # More severe macro -> higher default rate.
    assert scen["severe"].cdr >= scen["recession"].cdr >= scen["current"].cdr


if __name__ == "__main__":
    test_parse_handles_missing_values()
    test_latest_and_yoy_from_cache()
    test_market_context_live_from_cache()
    test_scenarios_from_context_ordering()
    print("OK: FRED parsing, latest/yoy, market context, scenarios.")
