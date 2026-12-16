"""End-to-end inference script generating validation_predictions.csv and december-chart-inputs.csv."""

from __future__ import annotations

import pickle
import numpy as np
import pandas as pd

from src.config import (
    ARTIFACTS_DIR,
    DECEMBER_INPUTS_PATH,
    VALIDATION_OUTPUT_PATH,
    VALIDATION_PATH,
    VALIDATION_TEMPLATE_PATH,
)
from src.features import build_features


def main() -> None:
    bundle_path = ARTIFACTS_DIR / "model_bundle.pkl"
    if not bundle_path.is_file():
        raise FileNotFoundError(
            f"Model bundle not found at {bundle_path}. Run `python -m src.train` first."
        )

    with open(bundle_path, "rb") as f:
        bundle = pickle.load(f)

    cleaner = bundle["cleaner"]
    full_models = bundle["full_models"]
    core_models = bundle["core_models"]

    # 1. Predict validation.csv using regularized XGBoost (best 4-month & 3-fold temporal CV)
    val_df = pd.read_csv(VALIDATION_PATH)
    val_clean = cleaner.transform(val_df)
    X_val = build_features(val_clean, include_market_signals=True)[bundle["full_feature_cols"]]
    val_rpm = full_models["XGBoost"].predict(X_val)
    val_pred = np.round(np.clip(val_rpm * val_clean["distance"].to_numpy(), 1.0, None), 2)

    pred_map = dict(zip(val_df["load_id"], val_pred))
    template = pd.read_csv(VALIDATION_TEMPLATE_PATH)
    template["predicted_rate"] = template["load_id"].map(pred_map)
    if template["predicted_rate"].isna().any():
        raise ValueError("Missing predicted_rate values after mapping load_id.")
    template.to_csv(VALIDATION_OUTPUT_PATH, index=False)

    print(
        f"Saved {len(template):,} rows to {VALIDATION_OUTPUT_PATH} | "
        f"min=${val_pred.min():.2f}, mean=${val_pred.mean():.2f}, max=${val_pred.max():.2f}"
    )

    # 2. Predict december-chart-inputs.csv using Core-Schema XGBoost (LogRPM + Duan smearing)
    dec_df = pd.read_csv(DECEMBER_INPUTS_PATH)
    dec_clean = cleaner.transform(dec_df)
    X_dec = build_features(dec_clean, include_market_signals=False)[bundle["core_feature_cols"]]
    smear = bundle.get("core_smear_factor", 1.0)
    dec_rpm = np.exp(core_models["XGBoost"].predict(X_dec)) * smear
    dec_pred = np.round(np.clip(dec_rpm * dec_clean["distance"].to_numpy(), 1.0, None), 2)

    dec_df["predicted_rate"] = dec_pred
    dec_df.to_csv(DECEMBER_INPUTS_PATH, index=False)

    print(
        f"Updated {len(dec_df)} rows in {DECEMBER_INPUTS_PATH} | "
        f"min=${dec_pred.min():.2f}, mean=${dec_pred.mean():.2f}, max=${dec_pred.max():.2f}"
    )


if __name__ == "__main__":
    main()

