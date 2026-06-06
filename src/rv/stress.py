"""Stress matrix (credit-committee view).

Sweeps a grid of macro conditions -- unemployment level x home-price change --
through `scenarios.from_macro`, the credit engine, and the waterfall, and reports
each tranche's loss across the surface. This is the table a credit committee reads:
"how bad does it get, and where does the senior finally break?"
"""
from __future__ import annotations

from typing import List, Sequence

import numpy as np
import pandas as pd

from src.credit import scenarios as SC
from src.credit import waterfall as W
from src.credit.engine import project_collateral
from src.data.schema import Pool
from src.prepay import cpr as P


def stress_matrix(pool: Pool, model: P.SCurveModel, market_rate: float,
                  tranches: List[W.Tranche], tranche_name: str,
                  unemployment: Sequence[float] = (4, 6, 8, 10, 12),
                  hpi_change: Sequence[float] = (5, 0, -10, -20, -30)
                  ) -> pd.DataFrame:
    """Loss (% of original) for one tranche across the macro grid.

    Rows = unemployment level, columns = home-price change. Values = tranche loss %.
    """
    grid = np.zeros((len(unemployment), len(hpi_change)))
    for i, u in enumerate(unemployment):
        for j, h in enumerate(hpi_change):
            scen = SC.from_macro(u, h)
            coll = project_collateral(pool, model, scen, market_rate)
            wf = W.run_waterfall(coll, tranches)
            res = wf["results"].set_index("tranche")
            grid[i, j] = res.loc[tranche_name, "loss_pct"] * 100.0
    return pd.DataFrame(grid,
                        index=pd.Index(unemployment, name="unemployment_%"),
                        columns=pd.Index(hpi_change, name="hpi_change_%"))
