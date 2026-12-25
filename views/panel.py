import numpy as np
import plotly.graph_objects as go
import streamlit as st

from ui import ACCENT, GREY, HIGHLIGHT, load, show, style
from panel_fe import dummies, remove

st.title("Panel fixed effects")
st.markdown("Is a smaller farm share linked to higher output per worker **within the same country over time**? "
            "45 countries, 1991-2023.")

res = load("fe_results")
farm = res[res.variable == "agr_share"].copy()
farm["effect"], farm["lo"], farm["hi"] = -100 * farm.coef, -100 * farm.high, -100 * farm.low
farm["p_used"] = farm.p_boot.fillna(farm.p)
farm["model"] = farm.model.str.replace(r"^\d ", "", regex=True)
e = farm.set_index("model").effect

m = st.columns(3)
m[0].metric("Without fixed effects", f"+{e['No fixed effects']:.1f}%", border=True)
m[1].metric("Preferred model", f"+{e['+ controls (preferred)']:.1f}%", border=True)
m[2].metric("Also adding education and capital", f"+{e['+ human and physical capital']:.1f}%", border=True)
st.caption("Higher output per worker linked to a farm share 1 point lower. An association, not proof of cause.")

st.subheader("Why fixed effects matter")
view = st.radio("Show", ["Raw data", "After removing country and year averages"], horizontal=True, label_visibility="collapsed")
p = load("panel")
p = p[p.usable & p.in_etd]
x, y = p.agr_share.to_numpy(float), p.log_productivity.to_numpy(float)
if view == "Raw data":
    slope = np.polyfit(x, y, 1)
    note = "Rich countries farm less, but they also differ in many other ways. The slope mixes all of those differences together."
    names = "Farm share of jobs (%)", "Output per worker (log)"
else:
    strip, _ = remove(dummies(p.iso3, p.year))
    x, y = strip(x), strip(y)
    slope = np.array([x @ y / (x @ x), 0])
    note = "Each country is now compared only with itself, net of worldwide ups and downs. The slope is much flatter."
    names = "Farm share, difference from expected (points)", "Output per worker, difference from expected (log)"
kh = (p.iso3 == "KHM").to_numpy()
hover = p.country + " " + p.year.astype(str)
fig = go.Figure()
fig.add_scatter(x=x[~kh], y=y[~kh], mode="markers", name="Other countries", text=hover[~kh], marker=dict(color=GREY, size=5, opacity=0.45),
                hovertemplate="%{text}<extra></extra>")
fig.add_scatter(x=x[kh], y=y[kh], mode="markers", name="Cambodia", text=hover[kh], hovertemplate="%{text}<extra></extra>",
                marker=dict(color=HIGHLIGHT, size=8, line=dict(color="white", width=1)))
ends = np.array([x.min(), x.max()])
fig.add_scatter(x=ends, y=np.polyval(slope, ends), mode="lines", name=f"Slope: {-100 * slope[0]:.1f}% per point", line=dict(color=ACCENT, width=2),
                hoverinfo="skip")
show(style(fig, 420, *names), key="scatter")
st.caption(note)

st.subheader("The direction always holds, the size does not")
q = farm.iloc[::-1]
solid = q.p_used < 0.05
fig = go.Figure(go.Scatter(
    x=q.effect, y=q.model, mode="markers", customdata=np.stack([q.lo, q.hi, q.p_used, q.countries, q.n], axis=1),
    error_x=dict(type="data", symmetric=False, array=q.hi - q.effect, arrayminus=q.effect - q.lo, color=GREY, thickness=2, width=0),
    marker=dict(size=11, color=[ACCENT if s else "white" for s in solid], line=dict(color=ACCENT, width=2)),
    hovertemplate="%{y}<br>+%{x:.1f}% (95% range %{customdata[0]:.1f} to %{customdata[1]:.1f})<br>p = %{customdata[2]:.3f}, "
                  "%{customdata[3]} countries, %{customdata[4]} rows<extra></extra>"))
fig.add_vline(x=0, line=dict(color="rgba(128,128,128,0.6)", width=1))
style(fig, 520, x="% higher output per worker for a farm share 1 point lower", legend=False)
fig.update_yaxes(showgrid=False)
table = farm[["model", "effect", "lo", "hi", "p", "p_boot", "countries", "n", "r2_within"]].round(3)
show(fig, table.rename(columns={"effect": "effect %", "lo": "low", "hi": "high", "p_boot": "bootstrap p", "n": "rows", "r2_within": "R2 within"}), key="forest")
loo = -100 * load("fe_leave_one_out").coef
st.caption(f"Hollow dots are not statistically significant at 5%, using the bootstrap where available because ordinary tests are "
           f"unreliable with few countries. Leaving out any one country keeps the preferred estimate between {loo.min():.1f}% and {loo.max():.1f}%.")

with st.expander("Full regression tables"):
    name = st.selectbox("Model", res.model.unique(), index=2)
    st.dataframe(res[res.model == name][["variable", "coef", "se", "t", "p", "low", "high"]].round(4), hide_index=True, width="stretch")
