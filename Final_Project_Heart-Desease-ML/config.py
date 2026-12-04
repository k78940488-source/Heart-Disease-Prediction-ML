from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

DATA_PATH = DATA_DIR / "heart.csv"
MODEL_PATH = MODEL_DIR / "best_heart_pipeline.pkl"
METRICS_PATH = OUTPUT_DIR / "model_metrics.json"
COMPARISON_PATH = OUTPUT_DIR / "model_comparison.csv"
TEST_RESULTS_PATH = OUTPUT_DIR / "test_predictions.csv"
IMPORTANCE_PATH = OUTPUT_DIR / "feature_importance.csv"
HISTORY_PATH = OUTPUT_DIR / "prediction_history.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.20
TARGET = "HeartDisease"
