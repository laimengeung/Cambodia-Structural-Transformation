# Raw data (downloaded 2026-12-25, unmodified except WDI, which was reshaped from JSON to one long CSV)

| File | Source | Address |
|---|---|---|
| `wdi_long.csv` | World Bank, World Development Indicators, 20 indicators, 1990-2025 | https://api.worldbank.org/v2/country/all/indicator/{indicator} |
| `ilostat_employment_by_sector_modelled.csv` | ILOSTAT, employment by economic activity, ILO modelled estimates (`EMP_2EMP_SEX_ECO_NB_A`), 1991-2026 | https://rplumber.ilo.org/data/indicator/ |
| `ilostat_cambodia_surveys.csv` | ILOSTAT, Cambodia household and labour force surveys (`EMP_TEMP_SEX_ECO_NB_A`) | same |
| `pwt110.xlsx` | Penn World Table 11.0, 185 countries, 1950-2023 | https://dataverse.nl/api/access/datafile/554105 |
| `etd.xlsx` | GGDC/UNU-WIDER Economic Transformation Database, 51 economies, 12 sectors, 1990-2018 | https://doi.org/10.34894/LCH4CA |

WDI and ILOSTAT country files include regional aggregates (e.g. "Asia"); drop them before any panel work.

`wdi_countries.csv`: World Bank country list with region and income group, https://api.worldbank.org/v2/country (used to separate countries from regional aggregates).
