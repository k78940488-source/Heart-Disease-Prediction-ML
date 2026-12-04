import streamlit as st

from utils import page_title, apply_theme

st.set_page_config(
    page_title="About | Heart ML",
    page_icon="i",
    layout="wide"
)

apply_theme()

page_title(
    "About the Machine Learning Project",
    "Heart Disease Classification using supervised machine learning."
)

st.markdown("""
<div class="hero">
    <h2>Heart Disease ML Project</h2>
    <p>Machine Learning • Data Analysis • Model Evaluation • Prediction</p>
</div>
""", unsafe_allow_html=True)

st.subheader("Project Objective")

st.write(
    "Build and evaluate classification models to predict the "
    "HeartDisease target from the supplied heart.csv dataset."
)

st.divider()

st.subheader("Machine Learning Workflow")

st.markdown("""
1. Load the dataset and inspect its shape, data types and target distribution.
2. Remove duplicate records.
3. Treat zero RestingBP and Cholesterol values as missing markers.
4. Split data using stratified train-test split.
5. Impute missing numerical and categorical values.
6. Scale numerical features and one-hot encode categorical features.
7. Compare Logistic Regression, Decision Tree, Random Forest, SVM, Naive Bayes and KNN.
8. Tune Logistic Regression with 5-fold Stratified Cross Validation and GridSearchCV.
9. Evaluate using Accuracy, Precision, Recall, F1 Score, ROC-AUC and Confusion Matrix.
10. Save the trained pipeline and dashboard outputs.
""")

st.divider()

st.subheader("Tools and Libraries")

st.write(
    "Python • Pandas • NumPy • Scikit-learn • Streamlit • Plotly • Joblib"
)

st.divider()

st.subheader("Target Variable")

st.success("0 — No Heart Disease")
st.error("1 — Heart Disease")

st.divider()

st.subheader("Project Information")

col1, col2 = st.columns(2)

with col1:
    st.markdown("**Project Type**")
    st.write("Supervised Machine Learning")

    st.markdown("**Problem Type**")
    st.write("Binary Classification")

with col2:
    st.markdown("**Final Model**")
    st.write("Tuned Logistic Regression")

    st.markdown("**Dataset**")
    st.write("heart.csv")

st.warning(
    "This project is for academic demonstration only. "
    "It is not a medical diagnostic system."
)