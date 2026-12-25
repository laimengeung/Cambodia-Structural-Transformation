import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from shift_share import decompose, summarise


def frame(a, b):
    return pd.DataFrame([a, b], index=[2000, 2010], columns=["farm", "factory"], dtype=float)


def test_hand_worked_example():
    # Farm: 80 -> 50 workers, output per worker 1 -> 2. Factory: 20 -> 50 workers, 5 -> 6.
    # P0 = .8*1 + .2*5 = 1.8 ; P1 = .5*2 + .5*6 = 4
    # within = .8*1 + .2*1 = 1.0 ; static = -.3*1 + .3*5 = 1.2 ; dynamic = -.3*1 + .3*1 = 0
    r = summarise(frame([80, 100], [100, 300]), frame([80, 20], [50, 50]), 2000, 2010)
    assert r["growth_pct"] == pytest.approx((4 / 1.8 - 1) * 100)
    assert r["within"] == pytest.approx(1.0 / 1.8 * 100)
    assert r["static"] == pytest.approx(1.2 / 1.8 * 100)
    assert r["dynamic"] == pytest.approx(0, abs=1e-9)


def test_nobody_moves_means_all_within():
    r = summarise(frame([80, 100], [160, 100]), frame([80, 20], [160, 40]), 2000, 2010)
    assert r["moving"] == pytest.approx(0, abs=1e-9)


def test_no_sector_improves_means_all_moving():
    r = summarise(frame([80, 100], [50, 250]), frame([80, 20], [50, 50]), 2000, 2010)
    assert r["within"] == pytest.approx(0, abs=1e-9)
    assert r["moving_share"] == pytest.approx(100)


def test_units_do_not_matter():
    va, emp = frame([80, 100], [100, 300]), frame([80, 20], [50, 50])
    a, b = summarise(va, emp, 2000, 2010), summarise(va * 4000, emp * 1000, 2000, 2010)
    assert a == pytest.approx(b)


def test_leaving_a_low_productivity_sector_is_a_gain():
    parts, _ = decompose(frame([80, 100], [50, 250]), frame([80, 20], [50, 50]), 2000, 2010)
    assert (parts.static > 0).all()
