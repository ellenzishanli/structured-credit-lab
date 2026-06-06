"""Build a self-contained HTML decision report (offline deliverable).

Runs the whole chain -- prepayment/convexity -> credit stress/waterfall ->
relative value + OC/IC coverage + stress matrix -- and writes one shareable
HTML file with charts embedded as base64.

Run:  python -m scripts.build_report
      python -m scripts.build_report --real /path/to/2019Q1.csv
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
from pathlib import Path

import pandas as pd

from src import config
from src.credit import plots as cplots
from src.credit import waterfall as W
from src.credit.engine import collateral_summary, project_collateral
from src.data import dataset, macro
from src.data.schema import Pool
from src.prepay import cpr as P
from src.prepay import plots as pplots
from src.rv import relative_value as RV
from src.rv import stress as ST

OUT = config.ROOT / "outputs"


def _img(path: Path) -> str:
    b64 = base64.b64encode(Path(path).read_bytes()).decode()
    return f'<img src="data:image/png;base64,{b64}" style="max-width:100%;height:auto;"/>'


def _table(df: pd.DataFrame, fmt: str = "{:,.2f}") -> str:
    return df.to_html(index=False, float_format=lambda v: fmt.format(v),
                      classes="tbl", border=0)


def build(real_path: str | None = None) -> Path:
    # --- model + structure --------------------------------------------------
    if real_path:
        static, dynamic, market = dataset.real_dataset(real_path)
        src_label = f"real Fannie Mae file ({Path(real_path).name})"
    else:
        static, dynamic, market = dataset.synthetic_dataset(n_loans=6000, n_months=60)
        src_label = "synthetic pool (Fannie Mae schema)"
    note_rate, market_rate = dataset.incentive_for_panel(dynamic, static, market)
    points = P.binned_incentive_cpr(dynamic, note_rate, market_rate, min_age=24)
    model = P.fit_from_panel(dynamic, note_rate, market_rate, min_age=24)
    model.burnout = 0.35

    # Live market + macro context from FRED (falls back gracefully if offline).
    ctx = macro.get_market_context()
    mkt = ctx.market_rate
    macro_label = (f"FRED live (as of {ctx.asof}): 30y mortgage {ctx.market_rate:.2f}%, "
                   f"unemployment {ctx.unemployment:.1f}%, HPI YoY {ctx.hpi_yoy:+.1f}%"
                   if ctx.live else
                   "FRED offline — fallback macro context (run with internet for live)")
    pool = Pool(balance=100.0, wac=5.0, wam=336, age=24, label="Collateral")
    structure = W.make_structure(pool.balance, [
        ("A (senior)", 0.80, 4.0), ("B (mezz)", 0.12, 6.5), ("Equity", 0.08, 0.0)])
    scen = macro.scenarios_from_context(ctx)   # current / recession / severe
    probs = {"current": 0.60, "recession": 0.30, "severe": 0.10}
    base_key = "current"

    # --- Module 1: rate risk ------------------------------------------------
    coupons = [3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0]
    risk_rows, pools = [], {}
    for c in coupons:
        pl = Pool(balance=100.0, wac=c, wam=336, age=24, label=f"FNMA {c}")
        pools[c] = pl
        risk_rows.append({"coupon": c, **P.effective_risk(pl, model, mkt)})
    risk_table = pd.DataFrame(risk_rows)[
        ["coupon", "price_base", "eff_duration", "eff_convexity"]]
    risk_table.columns = ["coupon", "price", "eff_duration", "eff_convexity"]

    realized = points.rename(columns={"available": "w"})
    realized["w"] = 10 + 90 * realized["w"] / realized["w"].max()
    img_scurve = _img(pplots.plot_scurve_fit(model, realized=realized))
    img_smile = _img(pplots.plot_convexity_smile(pd.DataFrame(risk_rows)))
    img_price = _img(pplots.plot_price_rate_curve(pools[4.5], model, mkt))

    # --- Module 2: credit ---------------------------------------------------
    coll_by_scen, coll_summ = {}, []
    for name, s in scen.items():
        coll = project_collateral(pool, model, s, mkt)
        coll_by_scen[name] = coll
        cs = collateral_summary(coll, pool.balance)
        coll_summ.append({"scenario": name, "CDR_%": s.cdr * 100,
                          "severity_%": s.severity * 100,
                          "cum_loss_%": cs["cum_loss_pct"] * 100,
                          "WAL_y": cs["wal_years"]})
    img_cumloss = _img(cplots.plot_cumloss_by_scenario(coll_by_scen))

    # Coverage tests (base/current scenario).
    wf_base = W.run_waterfall(coll_by_scen[base_key], structure)
    cov = W.coverage_tests(coll_by_scen[base_key], wf_base, ["A (senior)"])
    cov_summary = pd.DataFrame([{
        "min_OC_ratio": cov["oc_ratio"].min(),
        "min_IC_ratio": cov["ic_ratio"].min(),
        "OC_breaches": int((~cov["oc_pass"]).sum()),
        "IC_breaches": int((~cov["ic_pass"]).sum()),
    }])

    # --- Module 3: relative value ------------------------------------------
    detail, summary = RV.evaluate_structure(pool, model, mkt, structure, scen, probs,
                                            base_scenario=base_key)
    rec = RV.recommend(summary)
    img_tloss = _img(cplots.plot_tranche_loss(detail))
    img_rv = _img(cplots.plot_rv(summary))

    # Stress matrix. Show the recommended (mezz) tranche -- it has the informative
    # gradient -- and report whether the senior survives the whole grid.
    mtx_mezz = ST.stress_matrix(pool, model, mkt, structure, "B (mezz)")
    mtx_senior = ST.stress_matrix(pool, model, mkt, structure, "A (senior)")
    senior_max = mtx_senior.values.max()
    senior_note = (f"The senior (A) takes <strong>zero loss</strong> across the entire "
                   f"grid — fully protected by subordination."
                   if senior_max < 1e-6 else
                   f"The senior (A) peaks at {senior_max:.1f}% loss in the worst cell.")
    img_stress = _img(cplots.plot_stress_heatmap(mtx_mezz, "B (mezz)"))

    # --- assemble HTML ------------------------------------------------------
    now = dt.date.today().isoformat()
    html = _TEMPLATE.format(
        date=now, source=src_label, macro_label=macro_label,
        rec_buy=rec["buy"], rec_rationale=rec["rationale"],
        img_scurve=img_scurve, img_smile=img_smile, img_price=img_price,
        risk_table=_table(risk_table, "{:,.3f}"),
        coll_table=_table(pd.DataFrame(coll_summ)),
        img_cumloss=img_cumloss,
        cov_table=_table(cov_summary, "{:,.3f}"),
        sub_table=_table(W.subordination(structure), "{:,.3f}"),
        rv_table=_table(summary), img_rv=img_rv, img_tloss=img_tloss,
        img_stress=img_stress, senior_note=senior_note,
    )
    out = OUT / "report.html"
    out.write_text(html)
    return out


_TEMPLATE = """<!doctype html><html><head><meta charset="utf-8">
<title>Fixed-Income Structured Credit Lab — Decision Report</title>
<style>
 body{{font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;
   max-width:1000px;margin:2rem auto;padding:0 1rem;color:#222;line-height:1.5}}
 h1{{margin-bottom:0}} .sub{{color:#666;margin-top:.25rem}}
 h2{{border-bottom:2px solid #eee;padding-bottom:.3rem;margin-top:2.2rem}}
 .rec{{background:#e8f5e9;border-left:5px solid #2e7d32;padding:1rem 1.2rem;
   border-radius:6px;font-size:1.05rem}}
 .grid{{display:flex;gap:1rem;flex-wrap:wrap}} .grid>div{{flex:1;min-width:320px}}
 table.tbl{{border-collapse:collapse;width:100%;font-size:.9rem;margin:.6rem 0}}
 table.tbl th,table.tbl td{{border-bottom:1px solid #eee;padding:.4rem .6rem;
   text-align:right}} table.tbl th:first-child,table.tbl td:first-child{{text-align:left}}
 .note{{color:#666;font-size:.85rem}}
</style></head><body>
<h1>Fixed-Income Structured Credit Lab</h1>
<p class="sub">Decision report &middot; {date} &middot; loans: {source}</p>
<p class="sub">{macro_label}</p>

<div class="rec"><strong>Recommendation — BUY {rec_buy}.</strong><br>{rec_rationale}</div>

<h2>1 · Prepayment &amp; convexity (rates spine)</h2>
<div class="grid"><div>{img_scurve}</div><div>{img_smile}</div></div>
{img_price}
<p class="note">Effective duration &amp; convexity by coupon (±25bp shock):</p>
{risk_table}

<h2>2 · Credit stress &amp; tranche waterfall</h2>
{coll_table}
{img_cumloss}
<div class="grid">
 <div><p class="note">Subordination by tranche:</p>{sub_table}</div>
 <div><p class="note">OC / IC coverage (base scenario):</p>{cov_table}</div>
</div>

<h2>3 · Relative value</h2>
{rv_table}
<div class="grid"><div>{img_rv}</div><div>{img_tloss}</div></div>

<h2>4 · Stress surface (recommended tranche)</h2>
<p class="note">Mezz (B) loss across the unemployment × home-price grid. {senior_note}</p>
{img_stress}

<p class="note">Generated by the Fixed-Income Structured Credit Lab pipeline.</p>
</body></html>"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default=None, help="path to a real Fannie Mae file")
    args = ap.parse_args()
    path = build(real_path=args.real)
    print(f"[report] wrote {path}")
