"""Checks on the cleaned files. Run src/clean.py and src/shift_share.py first."""
from pathlib import Path

import pandas as pd
import pytest

P = Path(__file__).resolve().parents[1] / "data" / "processed"
RAW = P.parent / "raw"


@pytest.fixture(scope="module")
def sectors():
    return pd.read_csv(P / "cambodia_sectors.csv")


@pytest.fixture(scope="module")
def panel():
    return pd.read_csv(P / "panel.csv")


def test_keys_unique_and_values_positive(sectors, panel):
    assert not sectors.duplicated(["source", "year", "sector"]).any()
    assert not panel.duplicated(["iso3", "year"]).any()
    assert (sectors[["value_added", "employment", "productivity"]] > 0).all().all()


def test_job_shares_sum_to_one(sectors):
    assert sectors.groupby(["source", "year"]).job_share.sum().to_numpy() == pytest.approx(1)


def test_no_projection_years(sectors, panel):
    assert max(sectors.year.max(), panel.year.max()) <= 2025


def test_no_regional_aggregates(panel):
    assert not set(panel.iso3) & {"WLD", "EAS", "SAS", "LIC", "X01"}
    assert not (panel.region == "Aggregates").any()


def test_etd_total_matches_published_total():
    e = pd.read_excel(RAW / "etd.xlsx", sheet_name="Data")
    e = e[(e.cnt == "KHM")]
    for f in ("cambodia_sectors", "cambodia_sectors6"):
        d = pd.read_csv(P / f"{f}.csv")
        d = d[d.source == "ETD"].groupby("year")[["value_added", "employment"]].sum()
        for var, col, scale in (("VA_Q15", "value_added", 1e6), ("EMP", "employment", 1e3)):
            published = e[e["var"] == var].set_index("year").Total * scale
            assert d[col].to_numpy() == pytest.approx(published.loc[d.index].to_numpy(), rel=1e-6)


def test_no_sector_is_too_small_to_measure():
    d = pd.read_csv(P / "cambodia_sectors6.csv")
    assert d[d.year >= 1994].employment.min() > 5000


def test_ilostat_jobs_match_published_total(sectors):
    i = pd.read_csv(RAW / "ilostat_employment_by_sector_modelled.csv", low_memory=False)
    t = i[(i.ref_area == "KHM") & (i.classif1 == "ECO_SECTOR_TOTAL")].set_index("time").obs_value * 1000
    d = sectors[sectors.source == "ILOSTAT"].groupby("year").employment.sum()
    assert d.to_numpy() == pytest.approx(t.loc[d.index].to_numpy(), rel=1e-5)


def test_usable_panel_rows_have_no_gaps(panel):
    u = panel[panel.usable]
    cols = ["log_productivity", "agr_share", "trade_pct_gdp", "investment_pct_gdp", "fdi_pct_gdp", "urban_pct", "human_capital"]
    assert u[cols].notna().all().all()
    assert u.groupby("iso3").size().min() >= 10


def test_no_impossible_zeros(panel):
    for c in ("productivity", "trade_pct_gdp", "investment_pct_gdp", "capital_per_worker"):
        assert (panel[c].dropna() > 0).all()


def test_cambodia_has_no_false_collapse(panel):
    k = panel[panel.iso3 == "KHM"].set_index("year").log_productivity.dropna()
    assert k.index.min() == 1994 and k.diff().abs().max() < 0.2


def test_decomposition_adds_up():
    s = pd.read_csv(P / "shift_share_summary.csv")
    assert (s.within + s.static + s.dynamic).to_numpy() == pytest.approx(s.growth_pct.to_numpy())
    b = pd.read_csv(P / "shift_share_by_sector.csv").groupby(["source", "sectors", "start", "end"])[["within", "static", "dynamic"]].sum()
    assert b.sum(axis=1).sort_index().to_numpy() == pytest.approx(
        s.set_index(["source", "sectors", "start", "end"]).growth_pct.sort_index().to_numpy())
