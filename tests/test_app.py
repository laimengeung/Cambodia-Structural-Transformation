"""Every dashboard page must run without errors, including after its controls are changed."""
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
PAGES = sorted(p.name for p in (ROOT / "views").glob("*.py"))


def run(page):
    at = AppTest.from_file(str(ROOT / "views" / page), default_timeout=30).run()
    assert not at.exception, at.exception
    return at


@pytest.mark.parametrize("page", PAGES)
def test_page_runs_with_every_radio_option(page):
    at = run(page)
    for i in range(len(at.radio)):
        for option in at.radio[i].options:
            at.radio[i].set_value(option.lower() if option in ("Region", "Income", "Year") else option).run()
            assert not at.exception, (page, option, at.exception)


def test_shift_share_page_matches_saved_results():
    at = run("shift_share.py")
    assert at.metric[3].value == "56%"
    at.radio(key="s_source").set_value("ETD").run()
    assert at.metric[3].value == "55%"


def test_same_start_and_end_year_is_handled():
    at = run("shift_share.py")
    at.select_slider(key="period_ILOSTAT").set_range(2000, 2000).run()
    assert not at.exception and at.info


def test_night_mode_recolours_every_series(monkeypatch):
    import plotly.graph_objects as go
    import ui

    fig = go.Figure(go.Bar(x=[1, 2], y=[3, 4], marker_color=[ui.ACCENT, ui.CLUSTER[4]]))
    monkeypatch.setattr(ui.st, "context", type("C", (), {"theme": type("T", (), {"type": "dark"})}))
    assert list(ui.for_theme(fig).data[0].marker.color) == [ui.NIGHT[ui.ACCENT], ui.NIGHT[ui.CLUSTER[4]]]
    used = {*ui.SECTOR.values(), *ui.SOURCE.values(), *ui.PART.values(), *ui.CLUSTER.values(), ui.ACCENT, ui.HIGHLIGHT}
    assert used <= set(ui.NIGHT)
