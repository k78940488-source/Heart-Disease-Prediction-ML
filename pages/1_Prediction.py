import streamlit as st
import pandas as pd

from utils import (
    load_model, save_prediction, page_title, apply_theme
)

st.set_page_config(
    page_title="Prediction | Heart ML",
    page_icon="♥",
    layout="wide"
)

apply_theme()

page_title(
    "Heart Disease Prediction",
    "Enter dataset features and view the trained machine learning model output."
)

model = load_model()

if model is None:
    st.error(
        "Trained pipeline not found. "
        "Run `python train_model.py` from the project root first."
    )
    st.stop()


st.markdown("""
<div class="hero">
    <h2>Heart Disease Prediction</h2>
    <p>Enter the required health-related features to generate an ML prediction.</p>
</div>
""", unsafe_allow_html=True)


with st.form("prediction_form"):

    st.subheader("Patient Feature Input")

    c1, c2, c3 = st.columns(3)

    with c1:
        age = st.number_input(
            "Age", min_value=1, max_value=120, value=50
        )

        sex = st.selectbox("Sex", ["M", "F"])

        chest = st.selectbox(
            "Chest Pain Type", ["TA", "ATA", "NAP", "ASY"]
        )

        resting_bp = st.number_input(
            "Resting Blood Pressure",
            min_value=0, max_value=300, value=130
        )

    with c2:
        cholesterol = st.number_input(
            "Cholesterol",
            min_value=0, max_value=800, value=200
        )

        fasting_bs = st.selectbox(
            "Fasting Blood Sugar", [0, 1]
        )

        ecg = st.selectbox(
            "Resting ECG", ["Normal", "ST", "LVH"]
        )

        max_hr = st.number_input(
            "Maximum Heart Rate",
            min_value=1, max_value=250, value=150
        )

    with c3:
        angina = st.selectbox(
            "Exercise Angina", ["N", "Y"]
        )

        oldpeak = st.number_input(
            "Oldpeak",
            min_value=-5.0,
            max_value=10.0,
            value=1.0,
            step=0.1
        )

        slope = st.selectbox(
            "ST Slope", ["Up", "Flat", "Down"]
        )

    submitted = st.form_submit_button(
        "Run ML Prediction",
        type="primary",
        use_container_width=True
    )


if submitted:

    patient = pd.DataFrame([{
        "Age": age,
        "Sex": sex,
        "ChestPainType": chest,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": fasting_bs,
        "RestingECG": ecg,
        "MaxHR": max_hr,
        "ExerciseAngina": angina,
        "Oldpeak": oldpeak,
        "ST_Slope": slope
    }])

    prediction = int(model.predict(patient)[0])
    probability = float(model.predict_proba(patient)[0, 1])

    st.divider()
    st.subheader("Prediction Result")

    result_col1, result_col2 = st.columns(2)

    with result_col1:
        if prediction == 1:
            st.error("Model Class: Heart Disease (1)")
        else:
            st.success("Model Class: No Heart Disease (0)")

    with result_col2:
        st.metric(
            "Predicted Probability for Class 1",
            f"{probability:.1%}"
        )

    save_prediction(
        patient.iloc[0].to_dict(),
        prediction,
        probability
    )

    st.success("Prediction record saved successfully.")


st.warning(
    "For educational demonstration only. "
    "This model output is not a medical diagnosis."
)