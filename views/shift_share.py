import plotly.graph_objects as go
import streamlit as st

from ui import PART, SOURCE, load, pick_source, show, style
from shift_share import decompose, summarise, wide

MIN_GROWTH = 5  # below this, "share of growth" divides by almost nothing

st.title("Shift-share explorer")
st.markdown("Splits growth in output per worker into **workers moving** to more productive sectors and **sectors improving** on their own. "
            "Pick any two years.")

three, six = load("cambodia_sectors"), load("cambodia_sectors6")
a, b, c = st.columns([1, 1, 2])
with a:
    source = pick_source("s_source")
with b:
    detail = st.radio("Sectors", ["3", "6"], horizontal=True, disabled=source == "ILOSTAT", help="Six sectors are available for ETD only.")
data = six if source == "ETD" and detail == "6" else three
va, jobs = wide(data, source)
years = [int(y) for y in va.index]
with c:
    start, end = st.select_slider("Period", years, value=(1994, 2018), key=f"period_{source}")

if end - start < 1:
    st.info("Choose two different years.")
    st.stop()

r = summarise(va, jobs, start, end)
parts, _ = decompose(va, jobs, start, end)
clear = r["growth_pct"] >= MIN_GROWTH
m = st.columns(4)
m[0].metric("Growth in output per worker", f"{r['growth_pct']:.0f}%", f"{r['growth_per_year']:.1f}% a year", delta_color="off", delta_arrow="off", border=True, height="stretch")
m[1].metric("From workers moving", f"{r['moving']:.0f} points", border=True, height="stretch")
m[2].metric("From sectors improving", f"{r['within']:.0f} points", border=True, height="stretch")
m[3].metric("Share from moving", f"{r['moving_share']:.0f}%" if clear else "n/a", border=True, height="stretch",
            help=f"Midpoint weights, the main alternative, give {r['moving_share_mid']:.0f}%." if clear else None)
if not clear:
    st.info(f"Growth over this period is under {MIN_GROWTH}%, so a share of it would be misleading.")

parts["moving"] = parts.static + parts.dynamic
order = parts.assign(t=parts.moving + parts.within).sort_values("t").index
left, right = st.columns(2)
with left:
    st.subheader("Which sectors contributed")
    fig = go.Figure()
    for name, col in (("Sectors improving", "within"), ("Workers moving", "moving")):
        fig.add_bar(y=order, x=parts.loc[order, col], name=name, orientation="h", marker_color=PART[name], hovertemplate="%{x:.1f} points")
    style(fig, 400, x=f"Points of growth, {start} to {end}")
    fig.update_layout(legend_traceorder="reversed", hovermode="y unified")
    fig.add_vline(x=0, line=dict(color="rgba(128,128,128,0.6)", width=1))
    fig.update_yaxes(showgrid=False)
    show(fig, parts[["within", "static", "dynamic", "moving"]].round(1).reset_index(), key="sectors")
    st.caption("A sector gains from moving when workers enter it and it is above average, or leave it and it is below average. "
               "That is why farming shows a gain.")
with right:
    st.subheader(f"How the answer changes with the end year, starting in {start}")
    z = load("shift_share_all_dates")
    z = z[(z.start == start) & (z.growth_pct >= MIN_GROWTH) & z.source.isin(SOURCE)]
    fig = go.Figure()
    for name, colour in SOURCE.items():
        g = z[z.source == name]
        fig.add_scatter(x=g.end, y=g.moving_share, name=name, line=dict(color=colour, width=2), mode="lines+markers", marker_size=6,
                        hovertemplate="%{y:.0f}%")
    style(fig, 400, x="End year", y="% of growth from moving").update_layout(hovermode="x unified")
    fig.update_yaxes(rangemode="tozero")
    if z.empty:
        st.info("No period of at least 4 years starts in this year.")
    else:
        show(fig, z.pivot(index="end", columns="source", values="moving_share").round(0).reset_index(), key="ends")
        st.caption("Three sectors, periods of at least 4 years. A flat line means the result does not depend on the year "
                   "you stop. Above 100% means sectors on their own got worse.")

st.subheader("The long-run answer agrees across sources, the timing does not")
s = load("shift_share_summary")
s = s[(s.sectors == 3) & s.source.isin(SOURCE) & ~((s.start == 1994) & (s.end == 2025))].copy()
s["period"] = s.start.astype(str) + "-" + s.end.astype(str)
periods = ["1994-2018", "1994-2004", "2004-2011", "2011-2018", "2018-2025"]
fig = go.Figure()
for name, colour in SOURCE.items():
    g = s[s.source == name].set_index("period").moving_share.reindex(periods)
    fig.add_bar(x=periods, y=g, name=name, marker_color=colour, text=[f"{v:.0f}%" if v == v else "" for v in g], textposition="outside",
                hovertemplate="%{x}: %{y:.0f}%")
style(fig, 340, y="% of growth from moving")
fig.update_yaxes(range=[0, 100])
show(fig, s.pivot(index="period", columns="source", values="moving_share").round(0).reindex(periods).reset_index(), key="periods")
st.caption("ETD ends in 2018, so nothing checks the ILOSTAT result for 2018-2025.")

with st.expander("The formula"):
    st.latex(r"\Delta P=\underbrace{\sum_i s_{i,0}\,\Delta p_i}_{\text{sectors improving}}+"
             r"\underbrace{\sum_i \Delta s_i\,p_{i,0}+\sum_i \Delta s_i\,\Delta p_i}_{\text{workers moving}}")
    st.markdown("*P* is output per worker in the whole economy, *s* a sector's share of jobs and *p* its output per worker.")
