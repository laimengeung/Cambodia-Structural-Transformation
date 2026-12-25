import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui import CLUSTER, CLUSTER_SHAPE, HIGHLIGHT, load, show, style

NAMES = {1: "Mostly farming", 2: "Industrialising", 3: "Service-based", 4: "Richer, more open"}
WINDOW = {"1996-2004": "early", "2015-2023": "late"}

st.title("Similar countries")
st.markdown("K-means groups 42 countries by seven features: income, farm and industry jobs, cities, education, investment and trade. "
            "Both periods are grouped together, so a country can be seen changing group.")
d = load("clusters")
a, b = st.columns([1, 2])
period = a.radio("Period", list(WINDOW), index=1, horizontal=True)
names = sorted(d.country.unique())
country = b.selectbox("Follow a country", names, index=names.index("Cambodia"))
w = d[d.window == WINDOW[period]]
path = d[d.country == country].set_index("window")
then, now = int(path.cluster["early"]), int(path.cluster["late"])

st.subheader(f"{country} moved from “{NAMES[then]}” to “{NAMES[now]}”" if then != now else f"{country} stayed in “{NAMES[now]}”")
fig = go.Figure()
for c, g in w.groupby("cluster"):
    fig.add_scatter(x=-g.pc1, y=g.pc2, mode="markers", name=NAMES[c], text=g.country, hovertemplate="%{text}<extra>" + NAMES[c] + "</extra>",
                    marker=dict(color=CLUSTER[c], symbol=CLUSTER_SHAPE[c], size=13, line=dict(color="white", width=1)))
fig.add_annotation(x=-path.pc1["late"], y=path.pc2["late"], ax=-path.pc1["early"], ay=path.pc2["early"], xref="x", yref="y", axref="x", ayref="y",
                   arrowhead=2, arrowwidth=2, arrowcolor=HIGHLIGHT, text="", standoff=4)
fig.add_scatter(x=-path.pc1, y=path.pc2, mode="markers+text", name=country, showlegend=False, text=["1996-2004", "2015-2023"],
                textposition=["bottom center", "top center"], hovertemplate=country + " %{text}<extra></extra>",
                marker=dict(color=HIGHLIGHT, size=11, symbol="diamond", line=dict(color="white", width=2)))
style(fig, 500, x="← poorer, more farming      richer, more urban →", y="less investment      more investment →")
fig.update_yaxes(showgrid=False)
groups = pd.DataFrame([{"Group": NAMES[c], "Countries": ", ".join(sorted(g.country))} for c, g in w.groupby("cluster")])
show(fig, groups, key="map")
st.caption("The seven features are squeezed into two axes for drawing, which keeps 70% of the variation. The grouping itself uses all seven.")

left, right = st.columns([2, 1])
with left:
    st.subheader("What each group looks like")
    prof = load("cluster_profiles").assign(cluster=lambda t: t.cluster.map(NAMES)).drop(columns="country_windows")
    prof["gdp_per_worker_ppp"] = prof.gdp_per_worker_ppp.map("${:,.0f}".format)
    prof["human_capital"] = prof.human_capital.map("{:.1f}".format)
    for c in ("agr_share", "ind_share", "urban_pct", "investment_pct_gdp", "trade_pct_gdp"):
        prof[c] = prof[c].map("{:.0f}%".format)
    prof.columns = ["Group", "GDP per worker", "Farm jobs", "Industry jobs", "Urban", "Education index", "Investment/GDP", "Trade/GDP"]
    st.table(prof.set_index("Group").T)
    st.caption("GDP per worker is adjusted for prices (PPP).")
with right:
    st.subheader("Cambodia's closest matches")
    near = load("cambodia_neighbours").pivot(index="rank", columns="window", values="country").head(6)
    near.columns = list(WINDOW)
    st.dataframe(near, width="stretch")

with st.expander("How solid are the groups?"):
    k = load("cluster_choice_of_k")
    st.markdown(f"The groups overlap: the silhouette score is {k[k.chosen].silhouette.item():.2f}, where 1 means perfectly separate. "
                "Treat them as similar countries, not sharp categories. Cambodia's move appears in 97% of 200 resampled runs. "
                "It disappears only when k-means is limited to 3 groups.")
    k = k.drop(columns="inertia").round(2)
    k.columns = ["Groups", "Silhouette", "Stability", "Agreement with hierarchical", "Smallest group", "Chosen"]
    st.dataframe(k, hide_index=True, width="stretch")
