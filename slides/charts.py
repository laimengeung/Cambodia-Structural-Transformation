"""Charts for the slides. All data comes from data/processed, the same files the dashboard reads."""
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from IPython.display import HTML, display
from plotly.offline import get_plotlyjs

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from ui import ACCENT, CLUSTER, CLUSTER_SHAPE, GREY, HIGHLIGHT, PART, SECTOR, SOURCE  # noqa: E402

INK, GRID = "#262730", "#ececef"
# A local copy, so the slides need no internet. Quarto folds it into the final file.
(Path(__file__).parent / "plotly.min.js").write_text(get_plotlyjs(), encoding="utf-8")


def load(name):
    d = pd.read_csv(ROOT / "data" / "processed" / f"{name}.csv")
    return d.replace({"country": {"Viet Nam": "Vietnam"}}) if "country" in d else d


_library = ["plotly.min.js"]


def show(fig):
    # Only the first chart brings the chart library with it. One copy per chart made the deck 61 MB.
    js = _library.pop() if _library else False
    display(HTML(fig.to_html(full_html=False, include_plotlyjs=js, include_mathjax=False, config={"displayModeBar": False})))


def base(fig, width, height, x="", y="", legend=False, left=60):
    fig.update_layout(template="plotly_white", width=width, height=height, margin=dict(l=left, r=10, t=34 if legend else 12, b=45),
                      font=dict(family="Source Sans Pro, Segoe UI, Arial", size=16, color=INK), showlegend=legend,
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, traceorder="normal"), bargap=0.35)
    fig.update_xaxes(title=x, showgrid=False, zeroline=False)
    fig.update_yaxes(title=y, gridcolor=GRID, zeroline=False)
    return fig


def label(fig, x, y, text, shift=0, color=INK):
    fig.add_annotation(x=x, y=y, text=text, showarrow=False, xanchor="left", xshift=7, yshift=shift, font=dict(size=16, color=color))


def cambodia(source="ILOSTAT"):
    d = load("cambodia_sectors")
    return d[d.source == source]


def farm_share(source="ILOSTAT"):
    d = cambodia(source)
    return d[d.sector == "Agriculture"].set_index("year").job_share * 100


def output_per_worker():
    t = cambodia().groupby("year")[["value_added", "employment"]].sum()
    return t.value_added / t.employment


def single_line(s, width, height, y, fmt, top):
    fig = go.Figure(go.Scatter(x=s.index, y=s, line=dict(color=ACCENT, width=3), hovertemplate="%{x}: %{y:,.0f}<extra></extra>"))
    label(fig, s.index[-1], s.iloc[-1], f"<b>{fmt.format(s.iloc[-1])}</b>")
    fig.add_annotation(x=s.index[0], y=s.iloc[0], text=f"<b>{fmt.format(s.iloc[0])}</b>", showarrow=False, yshift=16, xanchor="left", font_size=16)
    base(fig, width, height, y=y).update_yaxes(range=[0, top])
    return fig.update_xaxes(range=[1993, 2030], tickvals=list(range(1995, 2026, 5)))


def sources_disagree():
    fig = go.Figure()
    for b in load("survey_breaks").year:
        fig.add_vline(x=b, line=dict(color="#c9c9cf", width=1))
        fig.add_annotation(x=b, y=1, yref="paper", text=str(b), showarrow=False, yanchor="bottom", font=dict(size=13, color="#5a5b66"))
    for name, colour in SOURCE.items():
        s = farm_share(name)
        fig.add_scatter(x=s.index, y=s, name=name, line=dict(color=colour, width=3), hovertemplate="%{y:.0f}%<extra>" + name + "</extra>")
        label(fig, s.index[-1], s.iloc[-1], f"<b>{name}</b> {s.iloc[-1]:.0f}%")
    base(fig, 1200, 415, y="Farming, % of jobs").update_layout(margin_t=30, hovermode="x unified")
    fig.update_yaxes(range=[0, 92])
    return fig.update_xaxes(range=[1989.5, 2030])


def job_shares():
    d, fig = cambodia(), go.Figure()
    shift = {"Agriculture": 9, "Services": -9, "Industry": 0}
    for s, colour in SECTOR.items():
        g = d[d.sector == s]
        fig.add_scatter(x=g.year, y=g.job_share * 100, name=s, line=dict(color=colour, width=3), hovertemplate="%{y:.0f}%<extra>" + s + "</extra>")
        label(fig, g.year.iloc[-1], g.job_share.iloc[-1] * 100, f"{s} {g.job_share.iloc[-1]:.0%}", shift[s])
    base(fig, 650, 420, y="% of all jobs").update_yaxes(range=[0, 85])
    return fig.update_xaxes(range=[1993, 2036])


def output_gap():
    d = cambodia()
    d = d[d.year == d.year.max()].sort_values("productivity")
    fig = go.Figure(go.Bar(x=d.sector, y=d.productivity, marker_color=[SECTOR[s] for s in d.sector], width=0.55,
                           text=[f"<b>${v:,.0f}</b>" for v in d.productivity], textposition="outside", hoverinfo="skip"))
    return base(fig, 500, 420, y="Output per worker, 2015 US dollars").update_yaxes(range=[0, 8000])


def growth_split():
    s = load("shift_share_summary")
    s = s[(s.source == "ILOSTAT") & (s.sectors == 3)].set_index(["start", "end"])
    periods = [(1994, 2004), (2004, 2011), (2011, 2018), (2018, 2025)]
    q, labels = s.loc[periods], [f"{a}-{b}" for a, b in periods]
    moving = q.growth_per_year * q.moving_share / 100
    fig = go.Figure()
    for name, v in {"Workers moving": moving, "Sectors improving": q.growth_per_year - moving}.items():
        fig.add_bar(x=labels, y=v, name=name, marker=dict(color=PART[name], line=dict(color="white", width=2)), width=0.55,
                    text=[f"{x:.1f}" if x > 0.45 else "" for x in v], textposition="inside", insidetextanchor="middle",
                    textfont=dict(color="white", size=18), hovertemplate="%{y:.1f} points<extra>" + name + "</extra>")
    for x, total, m in zip(labels, q.growth_per_year, q.moving_share):
        fig.add_annotation(x=x, y=total, text=f"<b>{total:.1f}% a year</b><br>{m:.0f}% from moving", showarrow=False, yanchor="bottom",
                           yshift=4, font_size=17)
    base(fig, 1200, 455, y="Growth in output per worker, % a year", legend=True).update_layout(barmode="stack")
    return fig.update_yaxes(range=[0, 8.2])


def two_sources():
    s = load("shift_share_summary")
    s = s[(s.sectors == 3) & s.source.isin(SOURCE)].assign(period=lambda t: t.start.astype(str) + "-" + t.end.astype(str))
    periods = ["1994-2018", "1994-2004", "2004-2011", "2011-2018"]
    fig = go.Figure()
    for name, colour in SOURCE.items():
        v = s[s.source == name].set_index("period").moving_share.reindex(periods)
        fig.add_bar(x=["<b>1994-2018</b>", *periods[1:]], y=v, name=name, marker_color=colour, text=[f"{x:.0f}%" for x in v], textposition="outside",
                    hovertemplate="%{y:.0f}%<extra>" + name + "</extra>")
    base(fig, 680, 400, y="% of growth from moving", legend=True).update_layout(bargroupgap=0.06)
    return fig.update_yaxes(range=[0, 100])


def stall():
    z, fig = load("shift_share_all_dates"), go.Figure()
    for start, colour, width in ((2018, GREY, 2), (2016, SOURCE["ILOSTAT"], 3)):
        g = z[(z.source == "ILOSTAT") & (z.start == start) & (z.end >= 2021)]
        fig.add_scatter(x=g.end, y=g.moving_share, mode="lines+markers", marker_size=8, line=dict(color=colour, width=width),
                        hovertemplate="to %{x}: %{y:.0f}%<extra>from " + str(start) + "</extra>")
        label(fig, g.end.iloc[-1], g.moving_share.iloc[-1], f"from {start}")
    base(fig, 480, 400, x="End year", y="% of growth from moving").update_yaxes(range=[0, 100])
    return fig.update_xaxes(range=[2020.6, 2026.6], dtick=1, tickvals=[2021, 2022, 2023, 2024, 2025])


def forest(models, height=430):
    r = load("fe_results")
    r = r[r.variable == "agr_share"].set_index("model").loc[list(models)].iloc[::-1]
    names = [models[m] for m in r.index]
    solid = r.p_boot.fillna(r.p) < 0.05
    effect = -100 * r.coef
    colour = [HIGHLIGHT if "preferred" in m else ACCENT for m in r.index]
    fig = go.Figure(go.Scatter(
        x=effect, y=names, mode="markers", marker=dict(size=13, color=[c if s else "white" for c, s in zip(colour, solid)], line=dict(color=colour, width=2.5)),
        error_x=dict(type="data", symmetric=False, array=-100 * r.low - effect, arrayminus=effect + 100 * r.high, color=GREY, thickness=2, width=0),
        hovertemplate="%{y}: +%{x:.1f}%<extra></extra>"))
    for n, e, hi in zip(names, effect, -100 * r.low):
        fig.add_annotation(x=hi, y=n, text=f"+{e:.1f}%", showarrow=False, xanchor="left", xshift=8, font_size=16)
    fig.add_vline(x=0, line=dict(color="#a3a3a3", width=1))
    base(fig, 1200, height, x="% higher output per worker for a farm share 1 point lower (bars: 95% range)", left=10)
    fig.update_yaxes(showgrid=False, automargin=True)
    return fig.update_xaxes(range=[-0.3, 6.4])


def cluster_map(names):
    d, fig = load("clusters"), go.Figure()
    w = d[d.window == "late"]
    for c, g in w[w.iso3 != "KHM"].groupby("cluster"):
        fig.add_scatter(x=-g.pc1, y=g.pc2, mode="markers", name=names[c], text=g.country, hovertemplate="%{text}<extra>" + names[c] + "</extra>",
                        marker=dict(color=CLUSTER[c], symbol=CLUSTER_SHAPE[c], size=13, line=dict(color="white", width=1)))
    for iso, dx, dy, anchor in (("VNM", 9, 0, "left"), ("BGD", 0, -16, "center"), ("KEN", 0, -16, "center"), ("THA", 9, 0, "left"), ("SGP", 0, 16, "center"),
                                ("PHL", 9, 0, "left")):
        r = w[w.iso3 == iso].iloc[0]
        fig.add_annotation(x=-r.pc1, y=r.pc2, text=r.country, showarrow=False, xshift=dx, yshift=dy, xanchor=anchor, font=dict(size=14, color="#5a5b66"))
    k = d[d.iso3 == "KHM"].set_index("window")
    fig.add_annotation(x=-k.pc1["late"], y=k.pc2["late"], ax=-k.pc1["early"], ay=k.pc2["early"], xref="x", yref="y", axref="x", ayref="y", text="",
                       arrowhead=2, arrowwidth=2.5, arrowcolor=HIGHLIGHT, standoff=5)
    fig.add_scatter(x=-k.pc1, y=k.pc2, mode="markers+text", text=["<b>Cambodia 1996-2004</b>", "<b>Cambodia 2015-2023</b>"], showlegend=False,
                    textposition=["bottom right", "top center"], hoverinfo="skip", marker=dict(color=HIGHLIGHT, size=12, symbol="diamond"))
    base(fig, 830, 470, x="poorer, more farming  ←  →  richer, more urban", y="less  ←  investment  →  more", legend=True)
    return fig.update_yaxes(showgrid=False)


def model_errors():
    q = load("pred_numbers_scores").set_index("model").rmse.drop("Plain regression").sort_values(ascending=False)
    names = [n.replace(" (baseline)", "") for n in q.index]
    fig = go.Figure(go.Bar(x=q, y=names, orientation="h", marker_color=[GREY if "baseline" in n else ACCENT for n in q.index], width=0.6,
                           text=[f"{v:.2f}" for v in q], textposition="outside", hoverinfo="skip"))
    base(fig, 560, 260, x="Typical error, points a year (grey: baselines)", left=10).update_yaxes(showgrid=False, automargin=True)
    return fig.update_xaxes(range=[0, 3.7])


def cambodia_forecast():
    q = load("pred_numbers_test").query("iso3 == 'KHM'")
    fig = go.Figure()
    for col, name, colour in (("target", "Actual", HIGHLIGHT), ("Ridge", "Ridge", ACCENT)):
        fig.add_scatter(x=q.year, y=q[col], name=name, mode="lines+markers", marker_size=8, line=dict(color=colour, width=3),
                        hovertemplate="%{y:.1f}%<extra>" + name + "</extra>")
    base(fig, 600, 330, x="Year the prediction is made", y="Growth, next 5 years, % a year", legend=True).update_yaxes(range=[0, 6.3])
    return fig.update_xaxes(dtick=1)


# Laos is left out: ILOSTAT puts its farm share at 39%, the World Bank copy of the series at 69%
NEIGHBOURS = {"KHM": HIGHLIGHT, "VNM": ACCENT, "THA": "#8a8b95", "BGD": "#8a8b95"}


def neighbours(column, title, fmt, width=590, height=420, scale=1, top=None):
    """Cambodia against its neighbours. Cambodia and its closest match are coloured, the rest stay grey."""
    p, fig, ends = load("panel"), go.Figure(), []
    for iso, colour in reversed(NEIGHBOURS.items()):
        g = p[(p.iso3 == iso) & p[column].notna() & (p.year >= 1994)]
        name = g.country.iloc[0]
        fig.add_scatter(x=g.year, y=g[column] / scale, name=name, line=dict(color=colour, width=3.5 if iso == "KHM" else 2),
                        hovertemplate="%{y:,.0f}<extra>" + name + "</extra>")
        ends.append([g[column].iloc[-1] / scale, name, iso, g.year.iloc[-1]])
    base(fig, width, height, y=title)
    span, last = (top or max(e[0] for e in ends) * 1.1), None
    for value, name, iso, year in sorted(ends):  # push labels apart when lines end close together
        y = value if last is None else max(value, last + span * 0.055)
        text = f"{name} {fmt.format(value)}"
        label(fig, year, y, f"<b>{text}</b>" if iso == "KHM" else text)
        last = y
    fig.update_yaxes(range=[0, span])
    return fig.update_xaxes(range=[1993, 2037])


def gdp_break():
    """Cambodia's GDP in two sources, 1993 = 100. Only the World Bank series breaks in 1994."""
    w = pd.read_csv(ROOT / "data" / "raw" / "wdi_long.csv")
    w = w[(w.iso3 == "KHM") & (w.indicator == "NY.GDP.MKTP.KD")].set_index("year").value.sort_index()
    e = pd.read_excel(ROOT / "data" / "raw" / "etd.xlsx", sheet_name="Data")
    e = e[(e.cnt == "KHM") & (e["var"] == "VA_Q15")].set_index("year").Total
    fig = go.Figure()
    for s, name, colour in ((w, "World Bank", INK), (e, "ETD", SOURCE["ETD"])):
        s = (s / s[1993] * 100).loc[1990:2000]
        fig.add_scatter(x=s.index, y=s, name=name, mode="lines", line=dict(color=colour, width=3), hovertemplate="%{y:.0f}<extra>" + name + "</extra>")
        label(fig, 2000, s.iloc[-1], f"<b>{name}</b>")
    fig.add_annotation(x=1994, y=w[1994] / w[1993] * 100, text="<b>-35% in 1994</b>", showarrow=False, yshift=-16, xanchor="left", font_size=16)
    base(fig, 540, 330, left=40).update_yaxes(range=[0, 165])
    return fig.update_xaxes(range=[1989.5, 2003], tickvals=[1990, 1995, 2000])


def fixed_effects_view():
    """The same country-years before and after removing country and year averages."""
    from plotly.subplots import make_subplots
    import numpy as np
    from panel_fe import dummies, remove
    p = load("panel").query("usable and in_etd")
    x, y = p.agr_share.to_numpy(float), p.log_productivity.to_numpy(float)
    strip, _ = remove(dummies(p.iso3, p.year))
    fig = make_subplots(1, 2, horizontal_spacing=0.11, subplot_titles=["<b>All countries mixed</b>", "<b>Each against itself</b>"])
    fig.update_annotations(font=dict(size=19, color="#1f3b63"))
    kh = (p.iso3 == "KHM").to_numpy()
    for col, (a, b) in enumerate(((x, y), (strip(x), strip(y))), 1):
        slope, start = np.polyfit(a, b, 1)
        for who, colour, size, opacity in ((~kh, GREY, 5, 0.45), (kh, HIGHLIGHT, 8, 1)):
            fig.add_scatter(x=a[who], y=b[who], mode="markers", marker=dict(color=colour, size=size, opacity=opacity), text=(p.country + " " + p.year.astype(str))[who],
                            hovertemplate="%{text}<extra></extra>", row=1, col=col)
        ends = np.array([a.min(), a.max()])
        fig.add_scatter(x=ends, y=start + slope * ends, mode="lines", line=dict(color=ACCENT, width=3), hoverinfo="skip", row=1, col=col)
        fig.add_annotation(x=1, y=1, xref="x domain" if col == 1 else "x2 domain", yref="paper", xanchor="right", yanchor="top", showarrow=False, font_size=17,
                           text=f"<b>+{-100 * slope:.1f}% per point</b>")
    base(fig, 645, 420, x="Farm share of jobs", left=45).update_layout(margin_t=40)
    fig.update_yaxes(title="Output per worker (log)", col=1)
    return fig.update_xaxes(title="Farm share, against own average", col=2)
