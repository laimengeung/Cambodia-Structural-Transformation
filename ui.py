"""Shared by every page: data loading, colours and chart style."""
import re
import sys
from pathlib import Path

import pandas as pd
import plotly.io as pio
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed"
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))  # pages reuse the analysis code, so numbers cannot drift apart

# One set of colours per idea, used the same way on every page (checked for colour-blind safety)
SECTOR = {"Agriculture": "#00b894", "Industry": "#f2a600", "Services": "#ee7fac"}
SOURCE = {"ILOSTAT": "#257de0", "ETD": "#f47230"}
PART = {"Workers moving": "#6a4ce2", "Sectors improving": "#008a17"}
CLUSTER = {1: "#84b9f3", 2: "#338ced", 3: "#1b64be", 4: "#0e3d7e"}
CLUSTER_SHAPE = {1: "circle", 2: "square", 3: "triangle-up", 4: "cross"}  # so groups never rely on shade alone
ACCENT, HIGHLIGHT, GREY = "#257de0", "#dc3c3d", "#a3a3a3"
# Night mode: the same colours, re-stepped to stay readable on a dark page (also checked for colour-blind safety).
# The four cluster blues run the other way, so the richest group still stands out most.
NIGHT = {"#00b894": "#00a888", "#f2a600": "#d28e05", "#ee7fac": "#e24d8b", "#257de0": "#338ced", "#f47230": "#e76624",
         "#6a4ce2": "#9887ef", "#008a17": "#0aac23", "#dc3c3d": "#eb6263",
         "#84b9f3": "#1f63bd", "#338ced": "#338ced", "#1b64be": "#84b9f3", "#0e3d7e": "#cce3fd",
         '"white"': '"#12161d"'}  # outlines and hollow markers take the page colour
SOURCE_HELP = "ILOSTAT: World Bank output with ILOSTAT jobs, 1994-2025. ETD: Economic Transformation Database, 1990-2018."


@st.cache_data
def _read(path, modified):
    return pd.read_csv(path)


def load(name):
    path = DATA / f"{name}.csv"
    d = _read(str(path), path.stat().st_mtime)  # re-reads if the analysis is run again
    return d.replace({"country": {"Viet Nam": "Vietnam"}}) if "country" in d else d


def style(fig, height=380, x="", y="", legend=True):
    fig.update_layout(height=height, margin=dict(l=10, r=20, t=30, b=10), showlegend=legend, bargap=0.35, bargroupgap=0.08,
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, title=None), hoverlabel=dict(font_size=13))
    fig.update_xaxes(title=x, showgrid=False, zeroline=False)
    fig.update_yaxes(title=y, gridcolor="rgba(128,128,128,0.18)", zeroline=False)
    return fig


def end_label(fig, x, y, text, shift=0):
    fig.add_annotation(x=x, y=y, text=text, showarrow=False, xanchor="left", xshift=8, yshift=shift, font_size=13)


def for_theme(fig):
    if st.context.theme.type != "dark":
        return fig
    return pio.from_json(re.sub("|".join(NIGHT), lambda m: NIGHT[m[0]], fig.to_json()))


def show(fig, table=None, key=None):
    """A chart, with the numbers behind it one click away."""
    st.plotly_chart(for_theme(fig), width="stretch", key=key, config={"displayModeBar": False})
    if table is not None:
        with st.expander("Show the numbers"):
            st.dataframe(table, hide_index=True, width="stretch")


def pick_source(key):
    return st.radio("Data source", list(SOURCE), horizontal=True, key=key, help=SOURCE_HELP)
