import json
import joblib
import pandas as pd
import streamlit as st

from config import (
    DATA_PATH, MODEL_PATH, METRICS_PATH, COMPARISON_PATH,
    TEST_RESULTS_PATH, IMPORTANCE_PATH, HISTORY_PATH
)


# ---------------- COMMON THEME ----------------

def apply_theme():
    st.markdown("""
    <style>
    .stApp {
        background-color: #f8fafc;
    }

    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2rem;
        max-width: 1450px;
    }

    [data-testid="stSidebar"] {
        background: #111827;
    }

    [data-testid="stSidebar"] * {
        color: #f9fafb;
    }

    [data-testid="stSidebar"] hr {
        border-color: #374151;
    }

    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        padding: 15px 17px;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }

    div[data-testid="stMetric"] label {
        color: #64748b;
    }

    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #123b50;
        font-weight: 700;
    }

    .hero {
        padding: 26px 30px;
        border-radius: 16px;
        background: linear-gradient(115deg, #123b50, #176b68);
        color: white;
        margin-bottom: 22px;
    }

    .hero h2 {
        color: white;
        margin: 0 0 8px 0;
    }

    .hero p {
        color: #e2f3f1;
        margin: 0;
    }

    h1, h2, h3 {
        color: #123b50;
    }

    div.stButton > button,
    div.stFormSubmitButton > button {
        background-color: #176b68;
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
    }

    div.stButton > button:hover,
    div.stFormSubmitButton > button:hover {
        background-color: #123b50;
        color: white;
        border: none;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #e5e7eb;
        border-radius: 10px;
    }

    [data-testid="stExpander"] {
        border: 1px solid #e5e7eb;
        border-radius: 10px;
        background: #ffffff;
    }

    </style>
    """, unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("# ♥ Heart ML")
        st.caption("Machine Learning Analytics")
        st.markdown("---")


# ---------------- DATA FUNCTIONS ----------------

@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset file missing: {DATA_PATH}\n"
            "Place heart.csv inside the data folder."
        )

    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None

    return joblib.load(MODEL_PATH)


def load_json(path=METRICS_PATH):
    if not path.exists():
        return None

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_csv(path):
    if not path.exists():
        return None

    return pd.read_csv(path)


# ---------------- PREDICTION HISTORY ----------------

def save_prediction(input_data, predicted_class, probability):
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)

    row = dict(input_data)
    row["Predicted_Class"] = int(predicted_class)
    row["Positive_Class_Probability"] = round(
        float(probability), 5
    )
    row["Prediction_Date"] = pd.Timestamp.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    new_row = pd.DataFrame([row])

    if HISTORY_PATH.exists():
        old = pd.read_csv(HISTORY_PATH)
        new_row = pd.concat(
            [old, new_row],
            ignore_index=True
        )

    new_row.to_csv(HISTORY_PATH, index=False)


# ---------------- PAGE TITLE ----------------

def page_title(title, subtitle):
    st.title(title)
    st.caption(subtitle)
    st.divider()