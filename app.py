"""Dashboard: Structural Transformation and Productivity in Cambodia.  Run: streamlit run app.py"""
import streamlit as st

st.set_page_config(page_title="Cambodia: structural transformation", page_icon=":material/monitoring:", layout="wide")

st.sidebar.caption(":material/dark_mode: Night mode: open the ⋮ menu at the top right, then Settings.")


@st.fragment(run_every=2)
def follow_theme(drawn_in):
    """Streamlit does not redraw the page when the theme is switched, so charts would keep the old colours."""
    if st.context.theme.type != drawn_in:
        st.rerun()


follow_theme(st.context.theme.type)

st.navigation({
    "Cambodia": [
        st.Page("views/overview.py", title="Overview", icon=":material/home:", default=True),
        st.Page("views/transformation.py", title="How jobs moved", icon=":material/swap_horiz:"),
        st.Page("views/shift_share.py", title="Shift-share explorer", icon=":material/stacked_bar_chart:"),
    ],
    "Across countries": [
        st.Page("views/panel.py", title="Panel fixed effects", icon=":material/scatter_plot:"),
        st.Page("views/clusters.py", title="Similar countries", icon=":material/bubble_chart:"),
        st.Page("views/prediction.py", title="Prediction", icon=":material/trending_up:"),
    ],
    "About": [st.Page("views/data_notes.py", title="Data and limits", icon=":material/database:")],
}).run()
