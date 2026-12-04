import streamlit as st
import plotly.express as px

from utils import load_csv, page_title, apply_theme
from config import COMPARISON_PATH

st.set_page_config(
    page_title="Model Comparison | Heart ML",
    page_icon="▤",
    layout="wide"
)

apply_theme()

page_title(
    "Machine Learning Model Comparison",
    "Compare different classification algorithms using evaluation metrics."
)

st.markdown("""
<div class="hero">
    <h2>Model Performance Analysis</h2>
    <p>Compare machine learning classifiers and identify their performance.</p>
</div>
""", unsafe_allow_html=True)

comparison = load_csv(COMPARISON_PATH)

if comparison is None:
    st.error(
        "Model comparison results not found. "
        "Run `python train_model.py` first."
    )
    st.stop()

st.subheader("Model Comparison Table")

st.dataframe(
    comparison.style.format({
        "CV Accuracy Mean": "{:.3f}",
        "CV Accuracy Std": "{:.3f}",
        "Test Accuracy": "{:.3f}",
        "Precision": "{:.3f}",
        "Recall": "{:.3f}",
        "F1 Score": "{:.3f}",
        "ROC AUC": "{:.3f}"
    }),
    use_container_width=True
)

st.divider()

st.subheader("Compare Model Metrics")

metric = st.selectbox(
    "Select Evaluation Metric",
    [
        "Test Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC AUC",
        "CV Accuracy Mean"
    ]
)

fig = px.bar(
    comparison.sort_values(metric, ascending=False),
    x="Model",
    y=metric,
    color=metric,
    text_auto=".3f",
    color_continuous_scale="Teal",
    title=f"Model Comparison - {metric}"
)

fig.update_layout(
    xaxis_title="Machine Learning Model",
    yaxis_title=metric,
    plot_bgcolor="white",
    paper_bgcolor="white"
)

st.plotly_chart(fig, use_container_width=True)

best_model = comparison.loc[
    comparison["Test Accuracy"].idxmax()
]

st.success(
    f"Highest Test Accuracy in this comparison: "
    f"{best_model['Model']} "
    f"({best_model['Test Accuracy']:.2%})"
)

st.info(
    "The final deployed model in this project is the tuned "
    "Logistic Regression pipeline."
)