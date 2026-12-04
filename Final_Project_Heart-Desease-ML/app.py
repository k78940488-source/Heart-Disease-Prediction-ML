import streamlit as st
import plotly.express as px
from utils import load_data, load_json, page_title

st.set_page_config(
    page_title="Heart ML | Dashboard",
    page_icon="♥",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1450px;}
[data-testid="stSidebar"] {background: #111827;}
[data-testid="stSidebar"] * {color: #f9fafb;}
div[data-testid="stMetric"] {
    background: #f8fafc; border: 1px solid #e5e7eb;
    padding: 15px 17px; border-radius: 12px;
}
.hero {
    padding: 26px 30px; border-radius: 16px;
    background: linear-gradient(115deg,#123b50,#176b68);
    color: white; margin-bottom: 22px;
}
.hero h2 {color: white; margin: 0 0 8px 0;}
.hero p {color: #e2f3f1; margin: 0;}
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("# ♥ Heart ML")
    st.caption("Machine Learning Analytics")
    st.markdown("---")
    st.write("Use the pages below to explore the ML workflow.")

page_title("Heart Disease | ML Dashboard", "Dataset overview, model training results and classification analytics.")

try:
    df = load_data()
except Exception as e:
    st.error(str(e))
    st.stop()

metrics = load_json()
total = len(df)
disease = int((df["HeartDisease"] == 1).sum())
no_disease = int((df["HeartDisease"] == 0).sum())
disease_rate = disease / total * 100 if total else 0

st.markdown("""
<div class="hero">
<h2>Machine Learning Project Overview</h2>
<p>Heart Disease Classification • Exploratory Data Analysis • Model Evaluation</p>
</div>
""", unsafe_allow_html=True)

c1,c2,c3,c4 = st.columns(4)
c1.metric("Total Records", f"{total:,}")
c2.metric("Heart Disease", f"{disease:,}")
c3.metric("No Disease", f"{no_disease:,}")
c4.metric("Disease Rate", f"{disease_rate:.1f}%")

left,right = st.columns(2)
with left:
    st.subheader("Target Class Distribution")
    target_counts = df["HeartDisease"].value_counts().rename(index={0:"No Disease",1:"Heart Disease"}).reset_index()
    target_counts.columns = ["Class","Records"]
    fig = px.pie(target_counts, names="Class", values="Records", hole=0.62,
                 color="Class", color_discrete_map={"No Disease":"#16877a","Heart Disease":"#e28b45"})
    fig.update_layout(margin=dict(t=10,b=10,l=10,r=10), legend_title=None)
    st.plotly_chart(fig, use_container_width=True)
with right:
    st.subheader("Age Distribution")
    fig = px.histogram(df, x="Age", color="HeartDisease", nbins=25,
                       color_discrete_map={0:"#16877a",1:"#e28b45"},
                       labels={"HeartDisease":"Target"})
    fig.update_layout(margin=dict(t=10,b=10,l=10,r=10))
    st.plotly_chart(fig, use_container_width=True)

st.subheader("Final Model Snapshot")
if metrics:
    a,b,c,d = st.columns(4)
    a.metric("Final Model", metrics["final_model"])
    b.metric("Test Accuracy", f'{metrics["accuracy"]:.1%}')
    c.metric("F1 Score", f'{metrics["f1_score"]:.1%}')
    d.metric("ROC AUC", f'{metrics["roc_auc"]:.1%}')
else:
    st.info("Run `python train_model.py` to generate ML model results.")

st.caption("Educational ML project. Model predictions are not medical diagnoses.")
