import plotly.graph_objects as go
import streamlit as st

from ui import ACCENT, SOURCE, end_label, load, show, style

st.title("Structural transformation and productivity in Cambodia")
st.markdown("Since the 1990s, Cambodia's workforce has shifted from farming towards factories and services.")
st.markdown("**How much of the country's growth came from workers moving, how much from sectors improving, and has the moving stopped?**")

d, s = load("cambodia_sectors"), load("shift_share_summary")
ilo = d[d.source == "ILOSTAT"]
total = ilo.groupby("year")[["value_added", "employment"]].sum()
output = total.value_added / total.employment
farm = {k: g[g.sector == "Agriculture"].set_index("year").job_share * 100 for k, g in d.groupby("source")}
first, last = output.index.min(), output.index.max()
moving = s[(s.sectors == 3) & (s.start == 1994) & (s.end == 2018)].set_index("source").moving_share
fe = load("fe_results")
effect = -100 * fe[(fe.model == "3 + controls (preferred)") & (fe.variable == "agr_share")].coef.item()

a, b, c, e = st.columns(4)
tile = dict(delta_color="off", delta_arrow="off", border=True, height="stretch")
a.metric("Jobs in farming", f"{farm['ILOSTAT'][last]:.0f}%", f"{farm['ILOSTAT'][last] - farm['ILOSTAT'][first]:.0f} points since {first}",
         **tile)
b.metric("Output per worker", f"${output[last]:,.0f}", f"{output[last] / output[first]:.1f} times {first}", **tile,
         help="Constant 2015 US dollars. World Bank output, ILOSTAT jobs.")
c.metric("Growth from moving", f"{moving['ILOSTAT']:.0f}%", f"{moving['ETD']:.0f}% with ETD data", **tile,
         help="Share of 1994-2018 growth in output per worker, from the shift-share method.")
e.metric("1 point less farming", f"+{effect:.1f}%", "output per worker", **tile,
         help="Panel fixed effects, preferred model, 45 countries. An association, not proof of cause.")

left, right = st.columns(2)
with left:
    st.subheader("Farming's share of jobs has more than halved")
    fig = go.Figure()
    for name in SOURCE:
        y = farm[name]
        fig.add_scatter(x=y.index, y=y, name=name, line=dict(color=SOURCE[name], width=2), hovertemplate="%{y:.1f}%")
        end_label(fig, y.index[-1], y.iloc[-1], f"{name} {y.iloc[-1]:.0f}%")
    style(fig, y="% of all jobs").update_layout(hovermode="x unified")
    fig.update_yaxes(range=[0, 90])
    fig.update_xaxes(range=[1989, 2036])
    show(fig, farm["ILOSTAT"].round(1).rename("ILOSTAT").to_frame().join(farm["ETD"].round(1).rename("ETD"), how="outer").reset_index())
with right:
    st.subheader("Output per worker has more than tripled")
    fig = go.Figure(go.Scatter(x=output.index, y=output, line=dict(color=ACCENT, width=2), hovertemplate="%{x}: $%{y:,.0f}<extra></extra>"))
    end_label(fig, last, output[last], f"${output[last]:,.0f}")
    style(fig, y="2015 US dollars", legend=False)
    fig.update_yaxes(rangemode="tozero")
    fig.update_xaxes(range=[1993, 2030])
    show(fig, output.round(0).rename("Output per worker").reset_index())

st.subheader("What the project found")
z = load("shift_share_all_dates")
stall = z[(z.source == "ILOSTAT") & (z.start == 2016) & (z.end >= 2021)].moving_share
near = load("cambodia_neighbours").query("window == 'late' and rank == 1").country.item()
n = load("pred_numbers_scores").set_index("model").rmse
st.markdown(f"""
1. **Moving mattered as much as improving.** It explains about {moving['ETD']:.0f}-{moving['ILOSTAT']:.0f}% of growth from 1994 to 2018 in both data sources.
2. **Moving seems to have stalled.** Measured from 2016, it explains only {stall.min():.0f}-{stall.max():.0f}% of growth. This rests on one source.
3. **The pattern holds across countries.** Less farming goes with higher output per worker, though much of the link runs alongside investment.
4. **Cambodia has changed company.** It used to resemble Kenya and Burkina Faso. Its closest match is now {near}.
5. **Growth is hard to predict.** Structure cuts the forecast error by only {100 * (1 - n['Lasso'] / n['Average (baseline)']):.0f}% compared with guessing the average.
""")
