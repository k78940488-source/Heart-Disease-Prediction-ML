import streamlit as st
import plotly.express as px

from utils import load_csv, page_title, apply_theme
from config import IMPORTANCE_PATH

st.set_page_config(
    page_title="Feature Importance | Heart ML",
    page_icon="⚑",
    layout="wide"
)

apply_theme()

page_title(
    "Feature Importance",
    "Permutation importance calculated on held-out test data."
)

st.markdown("""
<div class="hero">
    <h2>Feature Importance Analysis</h2>
    <p>Understand which dataset features influence the model performance.</p>
</div>
""", unsafe_allow_html=True)

importance = load_csv(IMPORTANCE_PATH)

if importance is None:
    st.error(
        "Feature importance file not found. "
        "Run `python train_model.py` first."
    )
    st.stop()

st.subheader("Feature Importance Table")

st.dataframe(
    importance.style.format({
        "Importance": "{:.4f}"
    }),
    use_container_width=True
)

st.divider()

st.subheader("Permutation Feature Importance")

fig = px.bar(
    importance.sort_values("Importance", ascending=True),
    x="Importance",
    y="Feature",
    orientation="h",
    color="Importance",
    color_continuous_scale="Teal",
    title="Permutation Feature Importance"
)

fig.update_layout(
    yaxis_title="",
    xaxis_title="Mean decrease in F1 score",
    plot_bgcolor="white",
    paper_bgcolor="white"
)

st.plotly_chart(fig, use_container_width=True)

st.info(
    "Permutation importance measures the drop in model score "
    "when a feature is shuffled. It is not proof of causation."
)