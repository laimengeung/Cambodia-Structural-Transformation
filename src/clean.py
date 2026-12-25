"""Clean the raw files in data/raw and write tidy tables to data/processed.

Run from the project folder:  python src/clean.py

Outputs
  cambodia_sectors.csv    3 sectors, one block per data source (see SOURCES below)
  cambodia_sectors6.csv   ETD detail, 6 sectors (same grouping as ILOSTAT's broad aggregates)
  survey_breaks.csv       years ILOSTAT flags as a break in Cambodia's survey series
  panel.csv               country-year panel for the later panel FE and clustering steps
  panel_dropped.csv       ETD/ASEAN countries without enough complete rows, and why
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"

LAST_YEAR = 2025  # ILOSTAT's 2026 value is a projection
MIN_YEARS = 10  # a panel country needs at least this many complete years
SECTORS = ["Agriculture", "Industry", "Services"]
ASEAN = ["BRN", "IDN", "KHM", "LAO", "MMR", "MYS", "PHL", "SGP", "THA", "VNM"]

ILO_SECTORS = {"ECO_SECTOR_AGR": "Agriculture", "ECO_SECTOR_IND": "Industry", "ECO_SECTOR_SER": "Services"}
WDI_VALUE_ADDED = {"NV.AGR.TOTL.KD": "Agriculture", "NV.IND.TOTL.KD": "Industry", "NV.SRV.TOTL.KD": "Services"}
ETD_INDUSTRY = {"Mining", "Manufacturing", "Utilities", "Construction"}
# ILOSTAT's ECO_AGGREGATE grouping. ETD's full 12 sectors cannot be used for Cambodia: in 1994 finance has about
# 700 recorded workers and business services 4,600, so they look 50 times as productive as average and swamp the result.
ETD_SIX = {
    "Agriculture": "Agriculture", "Manufacturing": "Manufacturing", "Construction": "Construction",
    "Mining": "Mining and utilities", "Utilities": "Mining and utilities",
    "Trade services": "Market services", "Transport services": "Market services", "Business services": "Market services",
    "Financial services": "Market services", "Real estate": "Market services",
    "Government services": "Public and other services", "Other services": "Public and other services",
}
PANEL_INDICATORS = {
    "NY.GDP.MKTP.KD": "gdp_usd2015",
    "SL.GDP.PCAP.EM.KD": "gdp_per_worker_ppp",
    "NE.TRD.GNFS.ZS": "trade_pct_gdp",
    "NE.GDI.FTOT.ZS": "investment_pct_gdp",
    "BX.KLT.DINV.WD.GD.ZS": "fdi_pct_gdp",
    "SP.URB.TOTL.IN.ZS": "urban_pct",
}
# A row must have all of these to count as complete
PANEL_REQUIRED = ["productivity", "agr_share", "trade_pct_gdp", "investment_pct_gdp", "fdi_pct_gdp", "urban_pct", "human_capital"]


def assert_unique(df, keys):
    n = int(df.duplicated(keys).sum())
    if n:
        raise ValueError(f"{n} duplicate rows for {keys}")
    return df


def load_countries():
    # keep_default_na: otherwise pandas reads some short codes as missing
    c = pd.read_csv(RAW / "wdi_countries.csv", keep_default_na=False)
    return c[c.region != "Aggregates"]


def load_wdi(countries):
    w = pd.read_csv(RAW / "wdi_long.csv")
    w = w[w.iso3.isin(countries)]
    assert_unique(w, ["iso3", "year", "indicator"])
    return w.pivot(index=["iso3", "year"], columns="indicator", values="value")


def load_ilo(countries):
    """Employment by broad sector, in persons (raw file is in thousands)."""
    i = pd.read_csv(RAW / "ilostat_employment_by_sector_modelled.csv",
                    usecols=["ref_area", "classif1", "time", "obs_value"])
    i = i[i.ref_area.isin(countries) & i.classif1.isin(ILO_SECTORS) & (i.time <= LAST_YEAR)]
    assert_unique(i, ["ref_area", "time", "classif1"])
    t = i.pivot(index=["ref_area", "time"], columns="classif1", values="obs_value").rename(columns=ILO_SECTORS)
    return (t[SECTORS] * 1000).rename_axis(["iso3", "year"]).rename_axis(None, axis=1)


@lru_cache(maxsize=1)
def read_etd():
    return pd.read_excel(RAW / "etd.xlsx", sheet_name="Data")


def load_etd(iso3="KHM"):
    """ETD value added (constant 2015 local currency) and employment (persons), 12 sectors."""
    e = read_etd()
    e = assert_unique(e[e.cnt == iso3], ["var", "year"])
    sectors = [c for c in e.columns if c not in {"country", "cnt", "var", "year", "Total", "War flag"}]
    get = lambda var, scale: e[e["var"] == var].set_index("year")[sectors].astype(float) * scale
    return get("VA_Q15", 1e6), get("EMP", 1e3)


def to_three_sectors(wide):
    group = lambda s: "Agriculture" if s == "Agriculture" else "Industry" if s in ETD_INDUSTRY else "Services"
    return wide.T.groupby(group).sum().T[SECTORS]


def to_six_sectors(wide):
    return wide.T.groupby(ETD_SIX).sum().T


def tidy(source, currency, value_added, employment):
    va = value_added.rename_axis("year").rename_axis("sector", axis=1).stack().rename("value_added")
    emp = employment.rename_axis("year").rename_axis("sector", axis=1).stack().rename("employment")
    t = pd.concat([va, emp], axis=1).dropna().reset_index()
    t = t[t.groupby("year").sector.transform("size") == value_added.shape[1]]  # full years only
    t.insert(0, "source", source)
    t["currency"] = currency
    t["productivity"] = t.value_added / t.employment
    t["job_share"] = t.employment / t.groupby("year").employment.transform("sum")
    return t


def survey_breaks():
    s = pd.read_csv(RAW / "ilostat_cambodia_surveys.csv")
    b = s[(s.sex == "SEX_T") & (s.classif1 == "ECO_SECTOR_AGR") & (s.obs_status == "B")]
    return b[["time"]].rename(columns={"time": "year"}).drop_duplicates().sort_values("year")


def build_panel(wdi, ilo, countries):
    pwt = pd.read_excel(RAW / "pwt110.xlsx", sheet_name="Data", usecols=["countrycode", "year", "emp", "hc", "rnna"])
    pwt = pwt.rename(columns={"countrycode": "iso3", "hc": "human_capital"})
    pwt["capital_per_worker"] = pwt.rnna / pwt.emp
    pwt = assert_unique(pwt, ["iso3", "year"]).set_index(["iso3", "year"])[["human_capital", "capital_per_worker"]]

    jobs = ilo.sum(axis=1, min_count=3)
    p = wdi[list(PANEL_INDICATORS)].rename(columns=PANEL_INDICATORS).join(pwt)
    # WDI has Cambodia's GDP falling 35% in 1994 and farm output halving; ETD shows neither. The accounts changed, so the
    # earlier level cannot be compared with later years.
    iso, year = p.index.get_level_values("iso3"), p.index.get_level_values("year")
    p.loc[(iso == "KHM") & (year < 1994), ["gdp_usd2015", "gdp_per_worker_ppp"]] = np.nan
    # No economy has zero trade or investment. WDI has exact zeros for Venezuela 1991-2011: missing values, not data.
    for c in ("trade_pct_gdp", "investment_pct_gdp"):
        p[c] = p[c].where(p[c] > 0)
    p["productivity"] = p.gdp_usd2015 / jobs  # ILOSTAT jobs in every year
    for s, name in zip(SECTORS, ["agr_share", "ind_share", "srv_share"]):
        p[name] = ilo[s] / jobs * 100
    p["log_productivity"] = np.log(p.productivity)
    p = p[p.index.get_level_values("year") >= 1991].reset_index()

    etd = set(read_etd().cnt)
    p["in_etd"], p["asean"] = p.iso3.isin(etd), p.iso3.isin(ASEAN)
    p["complete"] = p[PANEL_REQUIRED].notna().all(axis=1)
    p["usable"] = p.complete & (p.groupby("iso3").complete.transform("sum") >= MIN_YEARS)
    p = countries[["iso3", "country", "region", "income"]].merge(p, on="iso3")

    rows = []
    for iso in sorted(etd | set(ASEAN)):
        q = p[p.iso3 == iso]
        if q.usable.any():
            continue
        missing = q[PANEL_REQUIRED].isna().mean()
        why = "not in WDI" if q.empty else ", ".join(f"{c} {m:.0%} missing" for c, m in missing.items() if m > 0.3)
        rows.append({"iso3": iso, "complete_years": int(q.complete.sum()), "reason": why})
    return assert_unique(p, ["iso3", "year"]), pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    countries = load_countries()
    wdi, ilo = load_wdi(countries.iso3), load_ilo(countries.iso3)

    wdi_va = wdi.loc["KHM"][list(WDI_VALUE_ADDED)].rename(columns=WDI_VALUE_ADDED)
    ilo_jobs = ilo.loc["KHM"]
    etd_va, etd_jobs = load_etd()
    va3, jobs3 = to_three_sectors(etd_va), to_three_sectors(etd_jobs)

    three = pd.concat([
        tidy("ILOSTAT", "2015 USD", wdi_va, ilo_jobs),  # WDI output + ILOSTAT jobs
        tidy("ETD", "2015 KHR", va3, jobs3),  # ETD output + ETD jobs
        tidy("WDI output + ETD jobs", "2015 USD", wdi_va, jobs3),  # shows whether jobs or output cause the gap
    ])
    six = tidy("ETD", "2015 KHR", to_six_sectors(etd_va), to_six_sectors(etd_jobs))
    panel, dropped = build_panel(wdi, ilo, countries)

    tables = {"cambodia_sectors": three, "cambodia_sectors6": six, "survey_breaks": survey_breaks(),
              "panel": panel, "panel_dropped": dropped}
    for name, t in tables.items():
        t.to_csv(OUT / f"{name}.csv", index=False)
        print(f"{name:20} {t.shape[0]:>6} rows")
    return tables


if __name__ == "__main__":
    main()
