import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from panel_fe import CONTROLS, fit


def test_matches_statsmodels_with_dummies():
    p = pd.read_csv(ROOT / "data/processed/panel.csv")
    p = p[p.usable & p.in_etd]
    xs = ["agr_share", *CONTROLS]
    mine = fit(p, "log_productivity", xs)
    lib = smf.ols("log_productivity ~ " + " + ".join(xs) + " + C(iso3) + C(year)", p).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(p.iso3)[0]})
    assert mine.coef.to_numpy() == pytest.approx(lib.params[xs].to_numpy(), rel=1e-6)
    assert mine.se.to_numpy() == pytest.approx(lib.bse[xs].to_numpy(), rel=1e-6)


def test_recovers_a_known_effect_that_plain_ols_gets_wrong():
    rng = np.random.default_rng(1)
    rows = []
    for c in range(40):
        country = rng.normal()
        x = 3 * country + rng.normal(size=25)  # x is tied to a hidden country trait
        rows.append(pd.DataFrame({"iso3": f"C{c}", "year": range(25), "x": x,
                                  "y": -0.5 * x + 5 * country + 0.1 * np.arange(25) + rng.normal(scale=0.3, size=25)}))
    d = pd.concat(rows)
    assert fit(d, "y", ["x"]).coef[0] == pytest.approx(-0.5, abs=0.03)
    assert fit(d, "y", ["x"], effects="none").coef[0] > 0  # even the sign is wrong


def test_saved_results_agree_on_direction():
    r = pd.read_csv(ROOT / "data/processed/fe_results.csv")
    assert (r[r.variable == "agr_share"].coef < 0).all()
