import plotly.graph_objects as go
import streamlit as st

from ui import SECTOR, SOURCE, end_label, load, pick_source, show, style

st.title("How jobs moved")
d = load("cambodia_sectors")
source = pick_source("t_source")
q = d[d.source == source].copy()
q["output_share"] = q.value_added / q.groupby("year").value_added.transform("sum") * 100
q["job_pct"] = q.job_share * 100
total = q.groupby("year")[["value_added", "employment"]].sum()
q["relative"] = q.productivity / q.year.map(total.value_added / total.employment)
last = q.year.max()


def lines(column, unit, fmt, y):
    fig, ends = go.Figure(), []
    for s, colour in SECTOR.items():
        g = q[q.sector == s]
        fig.add_scatter(x=g.year, y=g[column], name=s, line=dict(color=colour, width=2), hovertemplate=f"%{{y:{fmt}}}{unit}")
        ends.append([g[column].iloc[-1], s])
    span, previous = q[column].max(), None
    for value, s in sorted(ends):  # nudge labels apart when lines end close together
        shift = max(0, 17 - (value - previous) / span * 260) if previous is not None else 0
        end_label(fig, last, value, s, shift)
        previous = value + shift * span / 260
    style(fig, y=y).update_layout(hovermode="x unified")
    fig.update_xaxes(range=[q.year.min() - 0.5, last + (last - q.year.min()) * 0.2])
    fig.update_yaxes(rangemode="tozero")
    table = q.pivot(index="year", columns="sector", values=column).round(2).reset_index()
    show(fig, table, key=column)


a, b = st.columns(2)
with a:
    st.subheader("Share of jobs")
    lines("job_pct", "%", ".1f", "% of all jobs")
with b:
    st.subheader("Share of output")
    lines("output_share", "%", ".1f", "% of output")

now = q[q.year == last].set_index("sector").productivity
st.subheader(f"In {last}, a worker in industry produced {now['Industry'] / now['Agriculture']:.1f} times as much as one in farming")
st.caption("Output per worker compared with the economy average (1 = average). This gap is why moving workers raises total output.")
lines("relative", " times", ".2f", "Times the average")
if source == "ILOSTAT":
    st.caption("The jump around 1997 comes from the jobs data, which switch between surveys, and not from a real change.")

st.divider()
st.subheader("The two sources disagree on farm jobs, most of all from 2004 to 2018")
breaks = load("survey_breaks").year.tolist()
fig = go.Figure()
for b_ in breaks:
    fig.add_vline(x=b_, line=dict(color="rgba(128,128,128,0.45)", width=1))
    fig.add_annotation(x=b_, y=1, yref="paper", text=str(b_), showarrow=False, yanchor="bottom", font_size=11)
farm = d[(d.sector == "Agriculture") & d.source.isin(SOURCE)]
for name, colour in SOURCE.items():
    g = farm[farm.source == name]
    fig.add_scatter(x=g.year, y=g.job_share * 100, name=name, line=dict(color=colour, width=2), hovertemplate="%{y:.1f}%")
    end_label(fig, g.year.iloc[-1], g.job_share.iloc[-1] * 100, name)
style(fig, y="Farming, % of jobs").update_layout(hovermode="x unified", legend_y=1.1)
fig.update_yaxes(range=[0, 90])
fig.update_xaxes(range=[1989.5, 2030])
show(fig, farm.pivot(index="year", columns="source", values="job_share").mul(100).round(1).reset_index(), key="farm")
st.caption("Vertical lines mark years where ILOSTAT flags a break in Cambodia's survey series. Part of any jump there may be a "
           "change in the survey and not a change in jobs. The lines are not smoothed.")
