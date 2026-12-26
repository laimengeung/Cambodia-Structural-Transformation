import streamlit as st

from ui import DATA, load

st.title("Data and limits")
st.link_button("View the presentation", "https://laimengeung.github.io/Cambodia-Structural-Transformation/slides/slides.html", icon=":material/slideshow:")
st.subheader("Sources")
st.markdown("""
| Source | Used for | Years |
|---|---|---|
| [World Development Indicators](https://databank.worldbank.org/source/world-development-indicators), World Bank | Output by sector, trade, investment, cities | 1990-2025 |
| [ILOSTAT](https://ilostat.ilo.org/) modelled estimates, ILO | Jobs by sector | 1991-2025 |
| [Penn World Table 11.0](https://www.rug.nl/ggdc/productivity/pwt/), Groningen | Education and capital | to 2023 |
| [Economic Transformation Database](https://www.rug.nl/ggdc/structuralchange/etd/), GGDC and UNU-WIDER | Second opinion on output and jobs | 1990-2018 |
""")
st.subheader("What was cleaned")
st.markdown("""
| Problem | What was done |
|---|---|
| Regions such as "Asia" mixed in with countries | Removed |
| Different units and layouts | Converted, then joined on country code and year with duplicate checks |
| World Bank farm shares drift from ILOSTAT in 2024-2025 | ILOSTAT jobs used for every year; its 2026 projection dropped |
| Gaps in trade and investment | Not filled in. Complete rows only, countries with 10 or more years |
| Zeros recorded for Venezuela's trade and investment, 1991-2011 | Treated as missing |
| World Bank GDP for Cambodia drops 35% in 1994, which ETD does not show | Cambodia starts in 1994 |
| ETD finance shows only about 700 workers in Cambodia in 1994 | Its 12 sectors combined into 6 |
""")
st.subheader("What cleaning cannot fix")
st.markdown("""
- **The sources disagree on farm jobs.** The long-run result is the same in both, but the timing is not.
- **The surveys changed.** ILOSTAT flags breaks for Cambodia in 2000, 2007, 2012 and 2019.
- **The recent stall rests on one source.** ETD stops in 2018.
- **ILOSTAT fills gaps with models.** If those models use GDP, part of the link with output per worker is built in. ETD gives a smaller effect.
- **Fixed effects shows association, not cause.**
- **Sectors add up to about 94% of GDP.** The rest is not assigned to a sector.
- **Penn World Table has no total factor productivity for Cambodia,** so the project uses output per worker.
""")
st.subheader("Countries left out of the main panel")
gone = load("panel_dropped").rename(columns={"iso3": "Country", "complete_years": "Complete years", "reason": "Why"})
gone["Country"] = gone.Country.replace({"MMR": "Myanmar", "MOZ": "Mozambique", "MWI": "Malawi", "NGA": "Nigeria", "TWN": "Taiwan", "TZA": "Tanzania"})
gone["Why"] = gone.Why.str.replace("trade_pct_gdp", "trade").str.replace("investment_pct_gdp", "investment").str.replace("WDI", "World Bank data")
st.dataframe(gone, hide_index=True, width="stretch")

st.subheader("Download the cleaned data")
for col, (name, label) in zip(st.columns(3), {"cambodia_sectors": "Cambodia by sector", "panel": "Country panel",
                                              "shift_share_summary": "Shift-share results"}.items()):
    col.download_button(label, (DATA / f"{name}.csv").read_bytes(), f"{name}.csv", "text/csv", icon=":material/download:")
