import json
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from sklearn.inspection import permutation_importance

from config import (
    DATA_PATH, MODEL_PATH, METRICS_PATH, COMPARISON_PATH,
    TEST_RESULTS_PATH, IMPORTANCE_PATH, RANDOM_STATE, TEST_SIZE, TARGET
)

def make_preprocessor(X):
    numeric_cols = X.select_dtypes(include="number").columns.tolist()
    categorical_cols = X.select_dtypes(exclude="number").columns.tolist()

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric_cols),
        ("categorical", categorical_pipe, categorical_cols)
    ])

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {DATA_PATH}. Copy heart.csv into data/."
        )

    df = pd.read_csv(DATA_PATH)
    if TARGET not in df.columns:
        raise ValueError(f"Required target column '{TARGET}' is missing.")

    df = df.drop_duplicates().copy()
    X = df.drop(columns=[TARGET]).copy()
    y = df[TARGET].astype(int).copy()

    if set(y.unique()) != {0, 1}:
        raise ValueError("HeartDisease target must contain 0 and 1.")

    # In this dataset, zero is treated as a missing marker for these measures.
    for col in ["RestingBP", "Cholesterol"]:
        if col in X.columns:
            X[col] = X[col].replace(0, np.nan)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # Compare common classifiers using the same leakage-safe preprocessing.
    model_definitions = {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=250, random_state=RANDOM_STATE, n_jobs=-1),
        "SVM": SVC(probability=True, random_state=RANDOM_STATE),
        "Naive Bayes": GaussianNB(),
        "KNN": KNeighborsClassifier(n_neighbors=7)
    }

    comparison_rows = []
    for model_name, estimator in model_definitions.items():
        pipeline = Pipeline([
            ("preprocessor", make_preprocessor(X_train)),
            ("model", estimator)
        ])
        cv_scores = cross_val_score(
            pipeline, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1
        )
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]

        comparison_rows.append({
            "Model": model_name,
            "CV Accuracy Mean": float(cv_scores.mean()),
            "CV Accuracy Std": float(cv_scores.std()),
            "Test Accuracy": float(accuracy_score(y_test, y_pred)),
            "Precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "Recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "F1 Score": float(f1_score(y_test, y_pred, zero_division=0)),
            "ROC AUC": float(roc_auc_score(y_test, y_prob))
        })

    # Tune Logistic Regression to match the final leakage-safe pipeline workflow.
    logistic_pipeline = Pipeline([
        ("preprocessor", make_preprocessor(X_train)),
        ("model", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE))
    ])
    param_grid = {"model__C": [0.01, 0.1, 1, 10, 100]}
    grid = GridSearchCV(
        logistic_pipeline, param_grid, cv=cv,
        scoring="accuracy", n_jobs=-1
    )
    grid.fit(X_train, y_train)
    best_pipeline = grid.best_estimator_

    final_pred = best_pipeline.predict(X_test)
    final_prob = best_pipeline.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, final_pred, labels=[0, 1])

    metrics = {
        "final_model": "Tuned Logistic Regression",
        "accuracy": float(accuracy_score(y_test, final_pred)),
        "precision": float(precision_score(y_test, final_pred, zero_division=0)),
        "recall": float(recall_score(y_test, final_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, final_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, final_prob)),
        "best_parameters": grid.best_params_,
        "best_cv_accuracy": float(grid.best_score_),
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_test, final_pred, labels=[0, 1],
            target_names=["No Disease", "Heart Disease"],
            output_dict=True, zero_division=0
        ),
        "test_rows": int(len(y_test)),
        "training_rows": int(len(y_train))
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_pipeline, MODEL_PATH)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    comparison = pd.DataFrame(comparison_rows).sort_values(
        "Test Accuracy", ascending=False
    )
    comparison.to_csv(COMPARISON_PATH, index=False)

    test_results = X_test.copy()
    test_results["Actual"] = y_test
    test_results["Predicted"] = final_pred
    test_results["Positive_Probability"] = final_prob
    test_results.to_csv(TEST_RESULTS_PATH, index=True, index_label="Original_Index")

    # Permutation importance is calculated on held-out raw test data.
    perm = permutation_importance(
        best_pipeline, X_test, y_test, n_repeats=8,
        random_state=RANDOM_STATE, scoring="f1", n_jobs=-1
    )
    importance = pd.DataFrame({
        "Feature": X_test.columns,
        "Importance": perm.importances_mean
    }).sort_values("Importance", ascending=False)
    importance.to_csv(IMPORTANCE_PATH, index=False)

    print("\n========== TRAINING COMPLETE ==========")
    print("Final model: Tuned Logistic Regression")
    print(f"Test Accuracy: {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"F1 Score: {metrics['f1_score']:.4f}")
    print(f"ROC AUC: {metrics['roc_auc']:.4f}")
    print("\nModel comparison:")
    print(comparison.to_string(index=False))
    print("\nSaved model and evaluation files in models/ and outputs/.")

if __name__ == "__main__":
    main()
