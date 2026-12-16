"""Temporal validation splitting, evaluation metrics, and baseline benchmarks."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import DATE_COL, TARGET_COL, TRAIN_PATH


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute regression metrics for freight rate predictions."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mape": float(mean_absolute_percentage_error(y_true, y_pred) * 100.0),
        "r2": float(r2_score(y_true, y_pred)),
    }


def get_holdout_split(
    df: pd.DataFrame, val_start: str = "2025-09-01"
) -> tuple[np.ndarray, np.ndarray]:
    """Return train and validation index arrays split strictly by date."""
    dates = pd.to_datetime(df[DATE_COL])
    cutoff = pd.Timestamp(val_start)
    train_mask = (dates < cutoff).to_numpy()
    val_mask = (dates >= cutoff).to_numpy()
    return np.where(train_mask)[0], np.where(val_mask)[0]


def get_expanding_folds(
    df: pd.DataFrame,
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Return 3 expanding-window 2-month validation folds across 2025."""
    dates = pd.to_datetime(df[DATE_COL])
    fold_specs = [
        ("Fold1_MayJun", "2025-05-01", "2025-07-01"),
        ("Fold2_JulAug", "2025-07-01", "2025-09-01"),
        ("Fold3_SepOct", "2025-09-01", "2025-11-01"),
    ]
    folds = []
    for name, start_s, end_s in fold_specs:
        start_dt = pd.Timestamp(start_s)
        end_dt = pd.Timestamp(end_s)
        tr_idx = np.where((dates < start_dt).to_numpy())[0]
        va_idx = np.where(((dates >= start_dt) & (dates < end_dt)).to_numpy())[0]
        folds.append((name, tr_idx, va_idx))
    return folds


def evaluate_baselines(df: pd.DataFrame) -> None:
    """Run simple RPM and Ridge baselines across expanding folds and holdout."""
    folds = get_expanding_folds(df)
    print("=" * 72)
    print("TEMPORAL VALIDATION FOLDS & BASELINE BENCHMARKS")
    print("=" * 72)

    # Baseline 1: Equipment-level median RPM * distance
    rpm_scores = []
    ridge_scores = []

    for name, tr_idx, va_idx in folds:
        tr = df.iloc[tr_idx].copy()
        va = df.iloc[va_idx].copy()
        y_tr = tr[TARGET_COL].to_numpy()
        y_va = va[TARGET_COL].to_numpy()

        # Baseline 1: Equipment median RPM * distance
        tr_rpm = y_tr / tr["distance"].to_numpy()
        eq_rpm = pd.Series(tr_rpm).groupby(tr["equipment"].values).median().to_dict()
        global_rpm = float(np.median(tr_rpm))
        pred_rpm = va["equipment"].map(eq_rpm).fillna(global_rpm).to_numpy() * va["distance"].to_numpy()
        m1 = compute_metrics(y_va, pred_rpm)
        rpm_scores.append(m1)

        # Baseline 2: Ridge on basic numeric + equipment
        tr["abs_weight"] = tr["weight"].abs()
        va["abs_weight"] = va["weight"].abs()
        num_cols = ["distance", "abs_weight", "market_index", "quote_signal"]
        cat_cols = ["equipment"]
        pre = ColumnTransformer(
            [
                ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
                ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ]
        )
        model = Pipeline([("pre", pre), ("reg", Ridge(alpha=1.0))])
        model.fit(tr[num_cols + cat_cols], y_tr)
        pred_ridge = np.clip(model.predict(va[num_cols + cat_cols]), 1.0, None)
        m2 = compute_metrics(y_va, pred_ridge)
        ridge_scores.append(m2)

        print(
            f"{name} (n_tr={len(tr):,}, n_va={len(va):,}) | "
            f"RPM-Baseline RMSE={m1['rmse']:.2f}, MAE={m1['mae']:.2f}, MAPE={m1['mape']:.2f}% | "
            f"Ridge RMSE={m2['rmse']:.2f}, MAE={m2['mae']:.2f}, MAPE={m2['mape']:.2f}%"
        )

    print("-" * 72)
    for label, scores in [("RPM-Baseline Mean", rpm_scores), ("Ridge-Baseline Mean", ridge_scores)]:
        mean_m = {k: np.mean([s[k] for s in scores]) for k in scores[0]}
        print(
            f"{label}: RMSE={mean_m['rmse']:.2f}, MAE={mean_m['mae']:.2f}, "
            f"MAPE={mean_m['mape']:.2f}%, R2={mean_m['r2']:.4f}"
        )


if __name__ == "__main__":
    df_train = pd.read_csv(TRAIN_PATH)
    evaluate_baselines(df_train)

