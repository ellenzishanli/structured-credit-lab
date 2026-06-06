"""Fixed-Income Structured Credit Lab -- decision dashboard (Module 4).

Ties the whole chain together interactively:
  data/model -> prepayment & convexity -> credit stress & waterfall -> relative value

Run:  streamlit run app.py
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src.credit import plots as cplots
from src.credit import waterfall as W
from src.credit.engine import collateral_summary, project_collateral
from src.data import dataset, macro
from src.data.schema import Pool
from src.prepay import cpr as P
from src.prepay import plots as pplots
from src.rv import relative_value as RV

st.set_page_config(page_title="Fixed-Income Structured Credit Lab", layout="wide")


@st.cache_data(show_spinner="Fetching live macro context from FRED...")
def market_context():
    return macro.get_market_context()


@st.cache_data(show_spinner="Fitting prepayment model on loan data...")
def fit_model(real_path: str | None):
    if real_path:
        static, dynamic, market = dataset.real_dataset(real_path)
    else:
        static, dynamic, market = dataset.synthetic_dataset(n_loans=4000, n_months=60)
    note_rate, market_rate = dataset.incentive_for_panel(dynamic, static, market)
    points = P.binned_incentive_cpr(dynamic, note_rate, market_rate, min_age=24)
    model = P.fit_from_panel(dynamic, note_rate, market_rate, min_age=24)
    model.burnout = 0.35
    return model, points


# --- sidebar: assumptions ---------------------------------------------------
st.sidebar.title("Assumptions")
ctx = market_context()
_src = f"FRED live ({ctx.asof})" if ctx.live else "offline fallback"
st.sidebar.caption(f"Macro: {_src} · rate {ctx.market_rate:.2f}% · "
                   f"U {ctx.unemployment:.1f}% · HPI {ctx.hpi_yoy:+.1f}%")
real_path = st.sidebar.text_input("Real Fannie Mae file (optional)", value="")
market_rate = st.sidebar.slider("Prevailing mortgage rate (%)", 2.0, 9.0,
                                float(round(ctx.market_rate * 4) / 4), 0.25)

st.sidebar.subheader("Collateral")
wac = st.sidebar.slider("Collateral WAC (%)", 3.0, 8.0, 5.0, 0.25)
wam = st.sidebar.slider("WAM (months)", 120, 360, 336, 12)

st.sidebar.subheader("Capital structure (thickness %)")
a_thick = st.sidebar.slider("Senior A", 50, 95, 80) / 100
b_thick = st.sidebar.slider("Mezz B", 1, 30, 12) / 100
eq_thick = max(0.0, 1.0 - a_thick - b_thick)
a_cpn = st.sidebar.slider("A coupon (%)", 1.0, 8.0, 4.0, 0.25)
b_cpn = st.sidebar.slider("B coupon (%)", 1.0, 12.0, 6.5, 0.25)

st.sidebar.subheader("Scenario probabilities")
p_base = st.sidebar.slider("Current", 0.0, 1.0, 0.60, 0.05)
p_rec = st.sidebar.slider("Recession", 0.0, 1.0, 0.30, 0.05)
p_spike = st.sidebar.slider("Severe", 0.0, 1.0, 0.10, 0.05)

# --- model + structure ------------------------------------------------------
model, points = fit_model(real_path.strip() or None)
pool = Pool(balance=100.0, wac=wac, wam=wam, age=24, label="Collateral")
structure = W.make_structure(pool.balance, [
    ("A (senior)", a_thick, a_cpn), ("B (mezz)", b_thick, b_cpn),
    ("Equity", eq_thick, 0.0)])
scen = macro.scenarios_from_context(ctx)   # current / recession / severe
probs = {"current": p_base, "recession": p_rec, "severe": p_spike}

st.title("Fixed-Income Structured Credit Lab")
st.caption("Data → prepayment & convexity → credit stress & waterfall → relative value")

tab1, tab2, tab3 = st.tabs(
    ["1 · Prepayment & convexity", "2 · Credit stress & waterfall", "3 · Relative value"])

# === Tab 1: rates spine =====================================================
with tab1:
    st.subheader("Prepayment model and rate risk")
    coupons = [3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0]
    rows = []
    pools = {}
    for c in coupons:
        pl = Pool(balance=100.0, wac=c, wam=wam, age=24, label=f"FNMA {c}")
        pools[c] = pl
        rows.append({"coupon": c, **P.effective_risk(pl, model, market_rate)})
    risk_table = pd.DataFrame(rows)

    realized = points.rename(columns={"available": "w"})
    realized["w"] = 10 + 90 * realized["w"] / realized["w"].max()
    c1, c2 = st.columns(2)
    c1.image(str(pplots.plot_scurve_fit(model, realized=realized)),
             caption="Fitted prepayment S-curve")
    c2.image(str(pplots.plot_convexity_smile(risk_table)),
             caption="Convexity smile (MBS signature)")
    st.image(str(pplots.plot_price_rate_curve(pools[round(wac * 2) / 2
                 if round(wac * 2) / 2 in pools else 4.5], model, market_rate)),
             caption="Price–rate profile (negative convexity)")
    st.dataframe(risk_table.round(3), use_container_width=True)

# === Tab 2: credit ==========================================================
with tab2:
    st.subheader("Collateral stress and tranche waterfall")
    st.dataframe(W.subordination(structure).round(3), use_container_width=True)

    coll_by_scen = {}
    waterfalls = {}
    summ_rows = []
    for name, s in scen.items():
        coll = project_collateral(pool, model, s, market_rate)
        coll_by_scen[name] = coll
        waterfalls[name] = W.run_waterfall(coll, structure)
        cs = collateral_summary(coll, pool.balance)
        summ_rows.append({"scenario": name, "cum_loss_%": cs["cum_loss_pct"] * 100,
                          "WAL_y": cs["wal_years"]})
    st.dataframe(pd.DataFrame(summ_rows).round(2), use_container_width=True)
    st.image(str(cplots.plot_cumloss_by_scenario(coll_by_scen)),
             caption="Cumulative collateral loss by scenario")

    pick = st.selectbox("Waterfall detail for scenario", list(scen.keys()))
    st.dataframe(waterfalls[pick]["results"].round(3), use_container_width=True)

# === Tab 3: relative value ==================================================
with tab3:
    st.subheader("Risk-adjusted relative value")
    detail, summary = RV.evaluate_structure(
        pool, model, market_rate, structure, scen, probs, benchmark=4.0,
        base_scenario="current")
    rec = RV.recommend(summary)
    st.success(f"**Recommendation — BUY {rec['buy']}**  ·  {rec['rationale']}")
    c1, c2 = st.columns([3, 2])
    c1.dataframe(summary.round(2), use_container_width=True)
    c2.image(str(cplots.plot_rv(summary)), caption="Risk-adjusted spread by tranche")
    st.image(str(cplots.plot_tranche_loss(detail)),
             caption="Tranche loss by scenario")
