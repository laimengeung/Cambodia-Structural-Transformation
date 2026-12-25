# Structural Transformation and Productivity in Cambodia

**Live dashboard:** https://cambodia-structural-transformation.streamlit.app/

**Slides:** https://laimengeung.github.io/Cambodia-Structural-Transformation/slides/slides.html

**Question:** how much of Cambodia's growth came from workers moving out of farming, how much from sectors improving on their own, and has the moving stopped?

## Main findings

1. **Moving mattered.** It explains 55-56% of growth in output per worker from 1994 to 2018, in both data sources.
2. **It seems to have stalled since about 2016.** This rests on one source, so it is less certain.
3. **The link holds across 45 countries.** A farm share 1 point lower goes with about 1-2% higher output per worker. This is an association, not proof of cause.
4. **Cambodia changed group.** It used to resemble Kenya and Burkina Faso. Its closest match is now Vietnam.
5. **Growth is hard to predict.** The best model is only 6% better than guessing the average.

## Where to look

| Folder or file | What it is |
|---|---|
| `notebooks/` | **Start here.** The analysis step by step, 01 to 05, with results shown |
| `slides/slides.html` | The presentation. Opens in any browser, no internet needed |
| `app.py`, `views/`, `ui.py` | The Streamlit dashboard |
| `src/` | The analysis code used by the notebooks, dashboard and slides |
| `data/raw/` | Original data, never edited. Sources are listed in `SOURCES.md` |
| `data/processed/` | Cleaned data and saved results |
| `tests/` | 36 automated checks |

## The steps

| Step | Notebook | Code | Method |
|---|---|---|---|
| 1 | `01_data_cleaning` | `src/clean.py` | Fix errors, report disagreements |
| 2 | `02_shift_share` | `src/shift_share.py` | Shift-share decomposition |
| 3 | `03_panel_fixed_effects` | `src/panel_fe.py` | Country and year fixed effects |
| 4 | `04_clustering` | `src/clustering.py` | K-means, checked with hierarchical clustering |
| 5 | `05_prediction` | `src/predict.py` | Ridge, lasso, naive Bayes, decision tree |

## How to run

Made with Python 3.13. Install the packages, then open the dashboard:

```
pip install -r requirements.txt
streamlit run app.py
```

The dashboard follows your device's light or dark setting. To switch it yourself, open the ⋮ menu at the top right, then Settings.

To run the notebooks, or rebuild every result from the raw data, install the full list first. Run these in order, then the checks:

```
pip install -r requirements-dev.txt
python src/clean.py
python src/shift_share.py
python src/panel_fe.py
python src/clustering.py
python src/predict.py
python -m pytest
```

To rebuild the slides, install [Quarto](https://quarto.org) and run `quarto render slides/slides.qmd`.

## Data sources

- World Bank, World Development Indicators
- International Labour Organization, ILOSTAT modelled estimates
- Penn World Table 11.0, University of Groningen
- Economic Transformation Database, University of Groningen and UNU-WIDER

Photo credits are in `slides/img/CREDITS.md`.

## AI use

Claude (Anthropic) found and downloaded the data, wrote most of the code, ran the analysis, and drafted the notebooks, dashboard and slides.
