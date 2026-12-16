"""Central configuration, paths, and schema constants for the freight rate project."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

TRAIN_PATH = ROOT_DIR / "train-test.csv"
VALIDATION_PATH = ROOT_DIR / "validation.csv"
VALIDATION_TEMPLATE_PATH = ROOT_DIR / "validation-predictions-template.csv"
DECEMBER_INPUTS_PATH = ROOT_DIR / "december-chart-inputs.csv"

VALIDATION_OUTPUT_PATH = ROOT_DIR / "validation_predictions.csv"
SCORER_RESULTS_DIR = ROOT_DIR / "scorer_results"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RANDOM_SEED = 42
TARGET_COL = "posted_rate"
ID_COL = "load_id"
DATE_COL = "date"

CATEGORICAL_COLS = ["pickup", "delivery", "equipment"]
COORDINATE_COLS = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
MARKET_COLS = ["market_index", "quote_signal"]
CORE_NUMERIC_COLS = ["distance", "weight"]

