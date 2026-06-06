"""Live macro context from FRED -> model inputs.

This is the "dynamic data source" layer: instead of hand-feeding a file, the
pipeline pulls the current rate environment and macro conditions from FRED
(keyless, auto-cached) and turns them into:

  * the prevailing mortgage rate that drives the refi incentive (Module 1), and
  * a set of credit scenarios anchored to *today's* unemployment and home prices
    (Modules 2-3).

It degrades gracefully: if FRED is unreachable and nothing is cached, it falls
back to documented defaults and flags `live=False`, so the pipeline never hard-
fails offline.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Dict

from src.credit import scenarios as SC
from src.data import fred

# Documented fallbacks (used only when FRED is unreachable and uncached).
_FALLBACK = {"market_rate": 6.8, "unemployment": 4.0, "hpi_yoy": 3.0}


@dataclass
class MarketContext:
    market_rate: float    # latest 30y fixed mortgage rate, %
    unemployment: float   # latest unemployment rate, %
    hpi_yoy: float        # latest home-price YoY change, %
    asof: str             # date of the latest observation
    live: bool            # True if fetched from FRED, False if fallback


def get_market_context(refresh: bool = False) -> MarketContext:
    """Pull the current rate + macro environment from FRED (or fall back)."""
    try:
        mr, asof = fred.latest_value(fred.SERIES["mortgage_30y"], refresh=refresh)
        ue, _ = fred.latest_value(fred.SERIES["unemployment"], refresh=refresh)
        hpi = fred.yoy_change(fred.SERIES["hpi"], refresh=refresh)
        return MarketContext(market_rate=mr, unemployment=ue, hpi_yoy=hpi,
                             asof=asof, live=True)
    except (RuntimeError, OSError) as e:
        warnings.warn(f"FRED unavailable ({e}); using fallback macro context. "
                      "Run with internet to use live data.")
        return MarketContext(asof="fallback", live=False, **_FALLBACK)


def scenarios_from_context(ctx: MarketContext) -> Dict[str, SC.Scenario]:
    """Build a credit-committee scenario grid anchored to the live macro context.

      current  : today's unemployment / home prices
      recession: unemployment +5pp, home prices -25pp from today
      severe   : unemployment +8pp, home prices -35pp (depression tail)
    """
    return {
        "current": SC.from_macro(ctx.unemployment, ctx.hpi_yoy, name="current"),
        "recession": SC.from_macro(ctx.unemployment + 5.0, ctx.hpi_yoy - 25.0,
                                   name="recession"),
        "severe": SC.from_macro(ctx.unemployment + 8.0, ctx.hpi_yoy - 35.0,
                                name="severe"),
    }
