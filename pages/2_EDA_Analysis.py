import streamlit as st
import plotly.express as px

from utils import load_data, page_title, apply_theme

st.set_page_config(
    page_title="EDA | Heart ML",
    page_icon="▥",
    layout="wide"
)

apply_theme()

page_title(
    "Exploratory Data Analysis",
    "Understand dataset structure, distributions and relationships."
)

st.markdown("""
<div class="hero">
    <h2>Dataset Analysis</h2>
    <p>Explore heart disease data through statistical summaries and visualizations.</p>
</div>
""", unsafe_allow_html=True)

df = load_data()

a, b, c, d = st.columns(4)

a.metric("Total Rows", f"{df.shape[0]:,}")
b.metric("Total Columns", df.shape[1])
c.metric("Missing Values", int(df.isna().sum().sum()))
d.metric("Duplicate Rows", int(df.duplicated().sum()))

st.divider()

with st.expander("View Dataset Sample"):
    st.dataframe(df.head(15), use_container_width=True)

with st.expander("View Statistical Summary"):
    st.dataframe(
        df.describe(include="all").T,
        use_container_width=True
    )

st.divider()

left, right = st.columns(2)

with left:
    st.subheader("Heart Disease by Sex")

    fig = px.histogram(
        df,
        x="Sex",
        color="HeartDisease",
        barmode="group",
        color_discrete_map={
            0: "#16877a",
            1: "#e28b45"
        }
    )

    fig.update_layout(
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin=dict(t=25, b=20)
    )

    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Chest Pain Type vs Target")

    fig = px.histogram(
        df,
        x="ChestPainType",
        color="HeartDisease",
        barmode="group",
        color_discrete_map={
            0: "#16877a",
            1: "#e28b45"
        }
    )

    fig.update_layout(
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin=dict(t=25, b=20)
    )

    st.plotly_chart(fig, use_container_width=True)

left, right = st.columns(2)

with left:
    st.subheader("Age vs Maximum Heart Rate")

    fig = px.scatter(
        df,
        x="Age",
        y="MaxHR",
        color="HeartDisease",
        color_discrete_map={
            0: "#16877a",
            1: "#e28b45"
        }
    )

    fig.update_layout(
        plot_bgcolor="white",
        paper_bgcolor="white"
    )

    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Cholesterol Distribution")

    fig = px.box(
        df,
        x="HeartDisease",
        y="Cholesterol",
        color="HeartDisease",
        color_discrete_map={
            0: "#16877a",
            1: "#e28b45"
        }
    )

    fig.update_layout(
        plot_bgcolor="white",
        paper_bgcolor="white"
    )

    st.plotly_chart(fig, use_container_width=True)

st.divider()

st.subheader("Numerical Feature Correlation")

numeric = df.select_dtypes(include="number")

fig = px.imshow(
    numeric.corr().round(2),
    text_auto=True,
    aspect="auto",
    color_continuous_scale="RdBu_r",
    zmin=-1,
    zmax=1
)

fig.update_layout(
    plot_bgcolor="white",
    paper_bgcolor="white"
)

st.plotly_chart(fig, use_container_width=True)