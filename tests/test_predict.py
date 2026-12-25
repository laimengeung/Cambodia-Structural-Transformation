import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from predict import FEATURES, H, Clip, build, regressors, split


@pytest.fixture(scope="module")
def data():
    return build()


def test_training_outcomes_end_before_the_test_period_starts(data):
    tr, te = split(data)
    assert tr.year.max() + H <= te.year.min()


def test_target_and_past_growth_use_the_right_years(data):
    k = pd.read_csv(ROOT / "data/processed/panel.csv").query("iso3 == 'KHM'").set_index("year").productivity
    row = data[(data.iso3 == "KHM") & (data.year == 2010)].iloc[0]
    assert row.target == pytest.approx(np.log(k[2015] / k[2010]) / 5 * 100)
    assert row.past_growth == pytest.approx(np.log(k[2010] / k[2005]) / 5 * 100)


def test_clip_limits_come_from_training_data_only():
    c = Clip().fit(np.arange(101.0)[:, None])
    assert c.transform(np.array([[1e9], [-1e9]])).ravel().tolist() == [99, 1]


def test_models_find_a_signal_when_there_is_one(data):
    # Guards against a pipeline that is broken and only looks like "nothing is predictable"
    tr, te = split(data)
    rng = np.random.default_rng(0)
    make = lambda d: 0.1 * d.agr_share + rng.normal(scale=0.5, size=len(d))
    ytr, yte = make(tr), make(te)
    for name in ("Ridge", "Lasso"):
        m = regressors()[name].fit(tr[FEATURES], ytr, groups=tr.iso3)
        assert np.corrcoef(m.predict(te[FEATURES]), yte)[0, 1] > 0.9
