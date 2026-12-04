# Heart Disease ML Dashboard

આ પ્રોજેક્ટ આપેલી Jupyter Notebook ના ML workflow પ્રમાણે બનાવેલો છે.
અહીં model training અને evaluation મુખ્ય છે; Streamlit dashboard પરિણામો બતાવે છે.

## Setup
1. ZIP Extract કરો.
2. `heart.csv` `data` folder માં છે તેની ખાતરી કરો.
3. VS Code માં project root folder ખોલો.
4. Terminal માં:

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Train ML models
```bash
python train_model.py
```

આ command models અને outputs folder માં નીચેની ફાઇલો બનાવે છે:
- `models/best_heart_pipeline.pkl`
- `outputs/model_metrics.json`
- `outputs/model_comparison.csv`
- `outputs/test_predictions.csv`
- `outputs/feature_importance.csv`

## Run Dashboard
```bash
streamlit run app.py
```

## Pages
- Dashboard Overview
- Prediction
- Exploratory Data Analysis
- Model Comparison
- Model Evaluation
- Feature Importance
- Prediction History
- About Project

## Important
The final deployed pipeline is tuned Logistic Regression. The other classifiers are evaluated for comparison.
This is an educational project, not a medical diagnosis.
