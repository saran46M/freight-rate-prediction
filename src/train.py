"""Model training, temporal CV comparison, hyperparameter selection, and error analysis."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.cleaning import DataCleaner, filter_training_outliers
from src.config import (
    ARTIFACTS_DIR,
    DECEMBER_INPUTS_PATH,
    FIGURES_DIR,
    RANDOM_SEED,
    TARGET_COL,
    TRAIN_PATH,
)
from src.features import build_features
from src.validation import compute_metrics, get_expanding_folds


def make_models() -> dict[str, object]:
    """Return candidate model estimators for comparison."""
    return {
        "Ridge_Engineered": Pipeline(
            [("scaler", StandardScaler()), ("reg", Ridge(alpha=10.0))]
        ),
        "HistGBR": HistGradientBoostingRegressor(
            learning_rate=0.04,
            max_iter=600,
            max_leaf_nodes=45,
            min_samples_leaf=40,
            l2_regularization=3.0,
            random_state=RANDOM_SEED,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=800,
            learning_rate=0.025,
            max_depth=4,
            subsample=0.80,
            colsample_bytree=0.80,
            reg_alpha=5.0,
            reg_lambda=20.0,
            min_child_weight=40,
            tree_method="hist",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
    }


def evaluate_experiment(
    df: pd.DataFrame,
    include_market_signals: bool = True,
    predict_rpm: bool = True,
    filter_outliers: bool = True,
) -> tuple[dict[str, dict[str, float]], dict[str, np.ndarray]]:
    """Run 3-fold expanding temporal CV for all candidate models + ensemble."""
    folds = get_expanding_folds(df)
    model_names = list(make_models().keys()) + ["Ensemble_HGB_XGB"]
    fold_metrics: dict[str, list[dict[str, float]]] = {m: [] for m in model_names}
    last_fold_preds: dict[str, np.ndarray] = {}

    for fold_name, tr_idx, va_idx in folds:
        tr_raw = df.iloc[tr_idx].copy()
        va_raw = df.iloc[va_idx].copy()

        cleaner = DataCleaner().fit(tr_raw)
        tr_clean = cleaner.transform(tr_raw)
        va_clean = cleaner.transform(va_raw)

        if filter_outliers:
            tr_clean = filter_training_outliers(tr_clean)

        X_tr = build_features(tr_clean, include_market_signals=include_market_signals)
        X_va = build_features(va_clean, include_market_signals=include_market_signals)

        y_va = va_raw[TARGET_COL].to_numpy()
        if predict_rpm:
            y_tr_fit = (tr_clean[TARGET_COL] / tr_clean["distance"]).to_numpy()
        else:
            y_tr_fit = tr_clean[TARGET_COL].to_numpy()

        preds_va: dict[str, np.ndarray] = {}
        for m_name, model in make_models().items():
            model.fit(X_tr, y_tr_fit)
            raw_pred = model.predict(X_va)
            if predict_rpm:
                pred = raw_pred * va_clean["distance"].to_numpy()
            else:
                pred = raw_pred
            pred = np.clip(pred, 1.0, None)
            preds_va[m_name] = pred
            fold_metrics[m_name].append(compute_metrics(y_va, pred))

        # 75/25 weighted blend of HistGBR + XGBoost
        ens_pred = 0.75 * preds_va["HistGBR"] + 0.25 * preds_va["XGBoost"]
        preds_va["Ensemble_HGB_XGB"] = ens_pred
        fold_metrics["Ensemble_HGB_XGB"].append(compute_metrics(y_va, ens_pred))

        if fold_name == "Fold3_SepOct":
            last_fold_preds = preds_va

    summary = {}
    for m_name, scores in fold_metrics.items():
        summary[m_name] = {k: float(np.mean([s[k] for s in scores])) for k in scores[0]}
    return summary, last_fold_preds


def run_error_analysis(df: pd.DataFrame, preds_sep_oct: np.ndarray) -> None:
    """Analyze Fold3_SepOct residuals by equipment and distance bucket."""
    _, _, va_idx = get_expanding_folds(df)[-1]
    va = df.iloc[va_idx].copy()
    va["pred"] = preds_sep_oct
    va["abs_err"] = (va[TARGET_COL] - va["pred"]).abs()
    va["pct_err"] = va["abs_err"] / va[TARGET_COL] * 100.0
    va["rpm"] = va[TARGET_COL] / va["distance"]

    clean_mask = (va["rpm"] >= 1.0) & (va["rpm"] <= 6.0)
    print("\n--- Fold3 (Sep-Oct) Error Analysis ---")
    m_all = compute_metrics(va[TARGET_COL], va["pred"])
    m_clean = compute_metrics(va.loc[clean_mask, TARGET_COL], va.loc[clean_mask, "pred"])
    print(f"All rows ({len(va):,}):   RMSE={m_all['rmse']:.2f}, MAE={m_all['mae']:.2f}, MAPE={m_all['mape']:.2f}%, R2={m_all['r2']:.4f}")
    print(f"Clean RPM ({clean_mask.sum():,}): RMSE={m_clean['rmse']:.2f}, MAE={m_clean['mae']:.2f}, MAPE={m_clean['mape']:.2f}%, R2={m_clean['r2']:.4f}")

    print("\nBy Equipment (All Fold3 rows):")
    print(va.groupby("equipment")[["abs_err", "pct_err"]].mean().round(2).to_string())

    va["dist_bin"] = pd.cut(va["distance"], bins=[0, 300, 750, 1500, 4000], labels=["<300", "300-750", "750-1500", "1500+"])
    print("\nBy Distance Bucket (All Fold3 rows):")
    print(va.groupby("dist_bin", observed=False)[["abs_err", "pct_err"]].mean().round(2).to_string())

    # Save residual diagnostic plot
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)
    sub = va.loc[clean_mask]
    axes[0].scatter(sub[TARGET_COL], sub["pred"], s=4, alpha=0.25, color="#064A56")
    lim = max(sub[TARGET_COL].max(), sub["pred"].max())
    axes[0].plot([0, lim], [0, lim], "--", color="#E76F51", linewidth=1.2)
    axes[0].set_title("Fold 3 (Sep-Oct): Actual vs Predicted (Clean RPM)")
    axes[0].set_xlabel("Actual posted_rate ($)")
    axes[0].set_ylabel("Predicted rate ($)")

    resid = sub[TARGET_COL] - sub["pred"]
    axes[1].hist(resid.clip(-800, 800), bins=60, color="#1D7A8C", alpha=0.85)
    axes[1].axvline(0, color="#E76F51", linestyle="--", linewidth=1.2)
    axes[1].set_title("Fold 3 Residuals Distribution (clipped +-800)")
    axes[1].set_xlabel("Actual - Predicted ($)")
    axes[1].set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "validation_error_analysis.png")
    plt.close(fig)


def train_and_save_final_artifacts(df: pd.DataFrame) -> None:
    """Fit finalized Full-Schema and Core-Schema models on all training data."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    cleaner = DataCleaner().fit(df)
    df_clean = filter_training_outliers(cleaner.transform(df))
    y_rpm = (df_clean[TARGET_COL] / df_clean["distance"]).to_numpy()
    y_log_rpm = np.log(y_rpm)

    # 1. Full-schema models (for validation.csv; RPM target)
    X_full = build_features(df_clean, include_market_signals=True)
    full_models = {
        name: make_models()[name].fit(X_full, y_rpm)
        for name in ["HistGBR", "XGBoost"]
    }

    # 2. Core-schema model (for december-chart-inputs.csv; NoDOY + LogRPM + Duan smearing)
    X_core = build_features(df_clean, include_market_signals=False)
    core_xgb = make_models()["XGBoost"].fit(X_core, y_log_rpm)
    core_smear = float(np.mean(np.exp(y_log_rpm - core_xgb.predict(X_core))))
    core_hgb = make_models()["HistGBR"].fit(X_core, y_rpm)
    core_models = {"XGBoost": core_xgb, "HistGBR": core_hgb}

    bundle = {
        "cleaner": cleaner,
        "full_models": full_models,
        "core_models": core_models,
        "core_smear_factor": core_smear,
        "full_feature_cols": list(X_full.columns),
        "core_feature_cols": list(X_core.columns),
    }
    out_path = ARTIFACTS_DIR / "model_bundle.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(bundle, f)
    print(f"\nSaved finalized model bundle to {out_path} (core_smear={core_smear:.5f})")

    # Quick sanity preview of December curve
    dec = pd.read_csv(DECEMBER_INPUTS_PATH)
    dec_clean = cleaner.transform(dec)
    X_dec = build_features(dec_clean, include_market_signals=False)
    dec_rpm = np.exp(core_models["XGBoost"].predict(X_dec)) * core_smear
    dec_pred = dec_rpm * dec_clean["distance"].to_numpy()
    print(f"December 2025 Fixed-Lane Preview: min=${dec_pred.min():.2f}, mean=${dec_pred.mean():.2f}, max=${dec_pred.max():.2f}")


def main() -> None:
    df = pd.read_csv(TRAIN_PATH)

    print("=" * 72)
    print("PHASE 4: MODEL & STRATEGY COMPARISON (3-FOLD EXPANDING TEMPORAL CV)")
    print("=" * 72)

    configs = [
        ("Full + Direct Target + No Filter", True, False, False),
        ("Full + Direct Target + Outlier Filter", True, False, True),
        ("Full + RPM Target    + Outlier Filter", True, True, True),
        ("Core + RPM Target    + Outlier Filter", False, True, True),
    ]

    best_sep_oct_preds = None
    all_summaries = {}
    for label, inc_mkt, pred_rpm, filt in configs:
        print(f"\n>>> Experiment: {label}")
        summary, sep_oct_preds = evaluate_experiment(
            df,
            include_market_signals=inc_mkt,
            predict_rpm=pred_rpm,
            filter_outliers=filt,
        )
        all_summaries[label] = summary
        for m_name, metrics in summary.items():
            print(
                f"  {m_name:18s} | RMSE={metrics['rmse']:7.2f} | MAE={metrics['mae']:6.2f} | "
                f"MAPE={metrics['mape']:5.2f}% | R2={metrics['r2']:.4f}"
            )
        if label == "Full + RPM Target    + Outlier Filter":
            best_sep_oct_preds = sep_oct_preds["Ensemble_HGB_XGB"]

    if best_sep_oct_preds is not None:
        run_error_analysis(df, best_sep_oct_preds)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(ARTIFACTS_DIR / "cv_summary.json", "w", encoding="utf-8") as f:
        json.dump(all_summaries, f, indent=2)

    train_and_save_final_artifacts(df)


if __name__ == "__main__":
    main()

