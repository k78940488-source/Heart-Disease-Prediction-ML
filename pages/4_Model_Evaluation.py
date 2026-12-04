import streamlit as st
import plotly.figure_factory as ff
import plotly.express as px
import pandas as pd

from utils import (
    load_json, load_csv, page_title, apply_theme
)

from config import TEST_RESULTS_PATH

st.set_page_config(
    page_title="Model Evaluation | Heart ML",
    page_icon="◎",
    layout="wide"
)

apply_theme()

page_title(
    "Model Evaluation",
    "Test-set metrics and classification error analysis."
)

st.markdown("""
<div class="hero">
    <h2>Model Evaluation Dashboard</h2>
    <p>Analyze model accuracy, classification performance and ROC curve.</p>
</div>
""", unsafe_allow_html=True)

metrics = load_json()

if metrics is None:
    st.error(
        "Metrics not found. Run `python train_model.py` first."
    )
    st.stop()

st.subheader("Performance Metrics")

a, b, c, d = st.columns(4)

a.metric("Accuracy", f'{metrics["accuracy"]:.1%}')
b.metric("Precision", f'{metrics["precision"]:.1%}')
c.metric("Recall", f'{metrics["recall"]:.1%}')
d.metric("F1 Score", f'{metrics["f1_score"]:.1%}')

a, b, c = st.columns(3)

a.metric("ROC AUC", f'{metrics["roc_auc"]:.3f}')
b.metric("CV Accuracy", f'{metrics["best_cv_accuracy"]:.3f}')
c.metric("Test Records", metrics["test_rows"])

st.divider()

st.subheader("Confusion Matrix")

cm = metrics["confusion_matrix"]

fig = ff.create_annotated_heatmap(
    z=cm,
    x=["Predicted: No", "Predicted: Disease"],
    y=["Actual: No", "Actual: Disease"],
    colorscale="Teal",
    showscale=True
)

fig.update_layout(
    plot_bgcolor="white",
    paper_bgcolor="white"
)

st.plotly_chart(fig, use_container_width=True)

st.divider()

st.subheader("Classification Report")

report = metrics["classification_report"]

rows = []

for label in ["No Disease", "Heart Disease"]:
    r = report[label]

    rows.append({
        "Class": label,
        "Precision": r["precision"],
        "Recall": r["recall"],
        "F1 Score": r["f1-score"],
        "Support": int(r["support"])
    })

st.dataframe(
    pd.DataFrame(rows).style.format({
        "Precision": "{:.3f}",
        "Recall": "{:.3f}",
        "F1 Score": "{:.3f}"
    }),
    use_container_width=True
)

st.divider()

test = load_csv(TEST_RESULTS_PATH)

if test is not None:

    st.subheader("ROC Curve")

    from sklearn.metrics import roc_curve

    fpr, tpr, _ = roc_curve(
        test["Actual"],
        test["Positive_Probability"]
    )

    roc_df = pd.DataFrame({
        "False Positive Rate": fpr,
        "True Positive Rate": tpr
    })

    fig = px.line(
        roc_df,
        x="False Positive Rate",
        y="True Positive Rate",
        title=f'ROC Curve (AUC = {metrics["roc_auc"]:.3f})'
    )

    fig.update_traces(line=dict(color="#16877a", width=3))

    fig.add_shape(
        type="line",
        x0=0,
        y0=0,
        x1=1,
        y1=1,
        line=dict(dash="dash", color="gray")
    )

    fig.update_layout(
        plot_bgcolor="white",
        paper_bgcolor="white"
    )

    st.plotly_chart(fig, use_container_width=True)