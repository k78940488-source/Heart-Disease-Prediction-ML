import streamlit as st
import pandas as pd

from utils import load_csv, page_title, apply_theme
from config import HISTORY_PATH

st.set_page_config(
    page_title="Prediction History | Heart ML",
    page_icon="▦",
    layout="wide"
)

apply_theme()

page_title(
    "Prediction History",
    "Saved records from the Prediction page."
)

st.markdown("""
<div class="hero">
    <h2>Prediction History Dashboard</h2>
    <p>View and download previously saved ML prediction records.</p>
</div>
""", unsafe_allow_html=True)

history = load_csv(HISTORY_PATH)

if history is None or history.empty:
    st.info(
        "No saved predictions yet. "
        "Go to the Prediction page and submit a record."
    )
    st.stop()

st.subheader("Prediction Summary")

a, b, c = st.columns(3)

a.metric(
    "Total Predictions",
    len(history)
)

b.metric(
    "Class 1 - Heart Disease",
    int((history["Predicted_Class"] == 1).sum())
)

c.metric(
    "Class 0 - No Disease",
    int((history["Predicted_Class"] == 0).sum())
)

st.divider()

st.subheader("Saved Prediction Records")

sorted_history = history.sort_values(
    "Prediction_Date",
    ascending=False
)

st.dataframe(
    sorted_history,
    use_container_width=True
)

st.divider()

st.subheader("Download Prediction History")

st.download_button(
    "Download Prediction History CSV",
    data=history.to_csv(index=False).encode("utf-8"),
    file_name="heart_prediction_history.csv",
    mime="text/csv"
)