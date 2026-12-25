import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui import ACCENT, GREY, HIGHLIGHT, load, show, style

AVG, SAME = "Average (baseline)", "Same as last 5 years (baseline)"
LABELS = {"log_productivity": "Output per worker now", "past_growth": "Growth, last 5 years", "agr_share": "Farm share", "agr_share_change": "Change in farm share",
          "ind_share": "Industry share", "log_trade": "Trade", "investment_pct_gdp": "Investment", "fdi_pct_gdp": "Foreign investment",
          "urban_pct": "Urban share", "human_capital": "Education", "log_capital_per_worker": "Capital per worker"}

st.title("Can structure predict growth?")
st.markdown("Models see a country's structure in one year and predict its yearly growth in output per worker over the next five. "
            "They learn from 1996-2008 and are tested on 2013-2020.")
num, cls, test = load("pred_numbers_scores"), load("pred_classes_scores"), load("pred_numbers_test")
rmse = num.set_index("model").rmse
best = rmse[["Ridge", "Lasso"]].idxmin()  # the same rule src/predict.py uses for its error analysis
scores, errors, lookup = st.tabs(["Scores", "Where it fails", "Look up a country"])


def ranked(df, value, fmt, x):
    q = df.sort_values(value, ascending=value == "auc")
    fig = go.Figure(go.Bar(x=q[value], y=q.model, orientation="h", marker_color=[GREY if "baseline" in n else ACCENT for n in q.model],
                           text=q[value].map(fmt.format), textposition="outside", hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
    style(fig, 300, x=x, legend=False)
    fig.update_yaxes(showgrid=False)
    fig.update_xaxes(range=[0, q[value].max() * 1.15])
    return fig


with scores:
    a, b = st.columns(2)
    with a:
        st.subheader(f"Growth rate: {best.lower()} cuts the error by {100 * (1 - rmse[best] / rmse[AVG]):.0f}%")
        show(ranked(num, "rmse", "{:.2f}", "Typical error, points a year (lower is better)"), num.round(2), key="rmse")
    with b:
        st.subheader("Fast or slow: no model beats a simple rule")
        show(ranked(cls, "auc", "{:.2f}", "AUC (0.5 = guessing, 1 = perfect)"), cls.round(2), key="auc")
    st.caption("Grey bars are baselines that need no model.")
    bt = load("pred_backtest").pivot(index="year", columns="model", values="rmse")
    st.subheader(f"Repeated from {len(bt)} starting years, {best.lower()} beats the average in {(bt[best] < bt[AVG]).sum()}")
    fig = go.Figure()
    for n, colour in ((AVG, GREY), (best, ACCENT)):
        fig.add_scatter(x=bt.index, y=bt[n], name=n, line=dict(color=colour, width=2), hovertemplate="%{y:.2f}")
    style(fig, 320, x="Year the prediction is made", y="Typical error, points").update_layout(hovermode="x unified")
    fig.update_yaxes(rangemode="tozero")
    show(fig, bt.round(2).reset_index(), key="backtest")
    st.subheader(f"What {best.lower()} relies on")
    co = load("pred_coefficients").assign(feature=lambda t: t.feature.map(LABELS)).sort_values(best, key=abs)
    fig = go.Figure(go.Bar(x=co[best], y=co.feature, orientation="h", marker_color=ACCENT, hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
    fig.add_vline(x=0, line=dict(color="rgba(128,128,128,0.6)", width=1))
    style(fig, 400, x="Change in predicted growth (points) for a typical-sized increase", legend=False).update_yaxes(showgrid=False)
    show(fig, co.iloc[::-1].round(2), key="coef")
    st.caption("Poorer countries catch up, education helps and past growth tends to continue.")

with errors:
    g = load("pred_errors_by_group")
    st.subheader(f"Predictions run {test.error.mean():.1f} points too high on average")
    st.caption("Growth slowed worldwide after the years the models learned from.")
    by = st.radio("Group errors by", ["region", "income", "year"], horizontal=True, format_func=str.capitalize)
    q = g[g.by == by].sort_values("rmse") if by != "year" else g[g.by == by].iloc[::-1]
    fig = go.Figure(go.Bar(x=q.rmse, y=q.group.astype(str), orientation="h", marker_color=ACCENT, text=q.rmse.map("{:.1f}".format),
                           textposition="outside", hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
    style(fig, 360, x=f"{best}'s typical error, points a year", legend=False).update_yaxes(showgrid=False, type="category")
    show(fig, q.drop(columns="by").round(2), key="bygroup")
    a, b = st.columns(2)
    with a:
        st.subheader("Biggest misses are collapses")
        w = load("pred_worst_countries")[["country", "actual", "predicted", "rmse"]].round(1)
        w.columns = ["Country", "Actual growth", "Predicted", "Typical error"]
        st.dataframe(w, hide_index=True, width="stretch")
    with b:
        st.subheader("Fast or slow: right and wrong calls")
        name = st.selectbox("Classifier", cls.model, index=2)
        c = cls.set_index("model").loc[name]
        st.dataframe(pd.DataFrame({"": ["Actually fast", "Actually slow"], "Predicted fast": [c.tp, c.fp], "Predicted slow": [c.fn, c.tn]}).astype(
            {"Predicted fast": int, "Predicted slow": int}), hide_index=True, width="stretch")
        st.markdown(f"Of the calls it made as fast, **{c.precision:.0%}** were right. It caught **{c.recall:.0%}** of the fast growers.")

with lookup:
    names = sorted(test.country.unique())
    country = st.selectbox("Country", names, index=names.index("Cambodia"))
    q = test[test.country == country]
    st.subheader(f"{country}: actual and predicted growth over the next 5 years")
    fig = go.Figure()
    for col, label, colour, dash in (("target", "Actual", HIGHLIGHT, "solid"), (best, best, ACCENT, "solid"), (AVG, AVG, GREY, "solid")):
        fig.add_scatter(x=q.year, y=q[col], name=label, mode="lines+markers", marker_size=8, line=dict(color=colour, width=2, dash=dash),
                        hovertemplate="%{y:.1f}%")
    fig.add_hline(y=0, line=dict(color="rgba(128,128,128,0.6)", width=1))
    style(fig, 400, x="Year the prediction is made", y="% a year").update_layout(hovermode="x unified")
    fig.update_xaxes(dtick=1)
    show(fig, q[["year", "target", "Lasso", "Ridge", AVG, SAME]].round(1).rename(columns={"target": "Actual"}), key="country")
