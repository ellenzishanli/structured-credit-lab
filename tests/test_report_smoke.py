"""End-to-end smoke test: the full pipeline builds a report without error.

Runs offline (FRED falls back), so this guards the whole chain -- data -> model ->
credit -> waterfall -> RV -> HTML -- in one shot.
"""
from __future__ import annotations

from scripts import build_report
from src.data import macro


def test_report_builds(tmp_path, monkeypatch):
    # Stub the macro context so the test is fast and offline (no 30s FRED timeout).
    ctx = macro.MarketContext(market_rate=6.5, unemployment=4.0, hpi_yoy=3.0,
                              asof="2026-01-01", live=False)
    monkeypatch.setattr(build_report.macro, "get_market_context", lambda *a, **k: ctx)

    # Redirect output so the test does not clobber the real outputs/ dir.
    monkeypatch.setattr(build_report, "OUT", tmp_path)
    for mod in (build_report.pplots, build_report.cplots):
        monkeypatch.setattr(mod, "OUT", tmp_path)

    path = build_report.build()
    assert path.exists()
    html = path.read_text()
    for marker in ["Decision report", "Prepayment", "Relative value",
                   "Recommendation", "Stress surface"]:
        assert marker in html, marker


if __name__ == "__main__":
    import tempfile, pathlib, types
    # minimal manual run
    from scripts import build_report as br
    d = pathlib.Path(tempfile.mkdtemp())
    br.OUT = br.pplots.OUT = br.cplots.OUT = d
    p = br.build()
    print("OK: report built at", p)
