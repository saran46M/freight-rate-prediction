"""Error segmentation, leak-free ensemble weight selection, and residual correction test."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.cleaning import DataCleaner, filter_training_outliers
from src.config import DATE_COL, RANDOM_SEED, TARGET_COL, TRAIN_PATH
from src.features import build_features
from src.validation import compute_metrics, get_expanding_folds


def _make_base_models():
    hgb = HistGradientBoostingRegressor(
        learning_rate=0.04,
        max_iter=600,
        max_leaf_nodes=45,
        min_samples_leaf=40,
        l2_regularization=3.0,
        random_state=RANDOM_SEED,
    )
    xgb = XGBRegressor(
        n_estimators=700,
        learning_rate=0.03,
        max_depth=5,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=2.0,
        reg_lambda=10.0,
        min_child_weight=30,
        tree_method="hist",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    return hgb, xgb


def run_nested_audit(df: pd.DataFrame) -> None:
    folds = get_expanding_folds(df)
    oof_frames = []

    base_fold_metrics = []
    corr_ridge_metrics = []
    corr_hgb_metrics = []

    print("=" * 76)
    print("NESTED TEMPORAL CV: LEAK-FREE WEIGHT SELECTION & RESIDUAL CORRECTION")
    print("=" * 76)

    for fold_name, tr_idx, va_idx in folds:
        tr_raw = df.iloc[tr_idx].copy()
        va_raw = df.iloc[va_idx].copy()

        # Inner temporal split: last 30 days of tr_raw used ONLY for weight + residual model fitting
        tr_dates = pd.to_datetime(tr_raw[DATE_COL])
        inner_cutoff = tr_dates.max() - pd.Timedelta(days=30)
        inner_tr = tr_raw.loc[tr_dates <= inner_cutoff].copy()
        inner_va = tr_raw.loc[tr_dates > inner_cutoff].copy()

        cl_in = DataCleaner().fit(inner_tr)
        in_tr_c = filter_training_outliers(cl_in.transform(inner_tr))
        in_va_c = cl_in.transform(inner_va)
        X_in_tr = build_features(in_tr_c, True)
        X_in_va = build_features(in_va_c, True)
        y_in_tr_rpm = (in_tr_c[TARGET_COL] / in_tr_c["distance"]).to_numpy()

        hgb_in, xgb_in = _make_base_models()
        hgb_in.fit(X_in_tr, y_in_tr_rpm)
        xgb_in.fit(X_in_tr, y_in_tr_rpm)

        p_in_h = np.clip(hgb_in.predict(X_in_va) * in_va_c["distance"].to_numpy(), 1.0, None)
        p_in_x = np.clip(xgb_in.predict(X_in_va) * in_va_c["distance"].to_numpy(), 1.0, None)
        y_in_va = inner_va[TARGET_COL].to_numpy()

        # Select ensemble weight w on inner_va (minimizing MAE, untouched outer va_raw!)
        best_w, best_mae = 0.75, float("inf")
        for w in [0.0, 0.25, 0.5, 0.65, 0.75, 0.85, 1.0]:
            m = compute_metrics(y_in_va, w * p_in_h + (1.0 - w) * p_in_x)["mae"]
            if m < best_mae:
                best_mae = m
                best_w = w

        p_in_ens = best_w * p_in_h + (1.0 - best_w) * p_in_x
        # Fit residual correction models on clean-range inner_va residuals
        in_rpm_actual = y_in_va / inner_va["distance"].to_numpy()
        clean_in = (in_rpm_actual >= 1.0) & (in_rpm_actual <= 6.0)
        in_resid = y_in_va[clean_in] - p_in_ens[clean_in]

        X_res_in = X_in_va.loc[clean_in].copy()
        X_res_in["base_pred"] = p_in_ens[clean_in]

        res_ridge = Pipeline([("sc", StandardScaler()), ("reg", Ridge(alpha=50.0))])
        res_ridge.fit(X_res_in, in_resid)

        res_hgb = HistGradientBoostingRegressor(
            learning_rate=0.03,
            max_iter=150,
            max_leaf_nodes=15,
            min_samples_leaf=50,
            l2_regularization=10.0,
            random_state=RANDOM_SEED,
        )
        res_hgb.fit(X_res_in, in_resid)

        # Now fit base models on FULL outer training fold (tr_raw) and evaluate on untouched va_raw
        cl_out = DataCleaner().fit(tr_raw)
        tr_c = filter_training_outliers(cl_out.transform(tr_raw))
        va_c = cl_out.transform(va_raw)
        X_tr = build_features(tr_c, True)
        X_va = build_features(va_c, True)
        y_tr_rpm = (tr_c[TARGET_COL] / tr_c["distance"]).to_numpy()

        hgb_out, xgb_out = _make_base_models()
        hgb_out.fit(X_tr, y_tr_rpm)
        xgb_out.fit(X_tr, y_tr_rpm)

        p_h = np.clip(hgb_out.predict(X_va) * va_c["distance"].to_numpy(), 1.0, None)
        p_x = np.clip(xgb_out.predict(X_va) * va_c["distance"].to_numpy(), 1.0, None)
        p_base = best_w * p_h + (1.0 - best_w) * p_x

        X_res_va = X_va.copy()
        X_res_va["base_pred"] = p_base
        p_corr_ridge = np.clip(p_base + res_ridge.predict(X_res_va), 1.0, None)
        p_corr_hgb = np.clip(p_base + res_hgb.predict(X_res_va), 1.0, None)

        y_va = va_raw[TARGET_COL].to_numpy()
        mb = compute_metrics(y_va, p_base)
        mr = compute_metrics(y_va, p_corr_ridge)
        mh = compute_metrics(y_va, p_corr_hgb)
        base_fold_metrics.append(mb)
        corr_ridge_metrics.append(mr)
        corr_hgb_metrics.append(mh)

        print(
            f"{fold_name} (inner best_w={best_w:.2f}) | "
            f"Base: MAE={mb['mae']:.2f}, RMSE={mb['rmse']:.2f}, MAPE={mb['mape']:.2f}% | "
            f"+RidgeResid: MAE={mr['mae']:.2f}, RMSE={mr['rmse']:.2f} | "
            f"+HGBResid: MAE={mh['mae']:.2f}, RMSE={mh['rmse']:.2f}"
        )

        va_seg = va_raw.copy()
        va_seg["fold"] = fold_name
        va_seg["pred"] = p_base
        va_seg["resid"] = va_seg[TARGET_COL] - va_seg["pred"]
        va_seg["abs_err"] = va_seg["resid"].abs()
        va_seg["pct_err"] = va_seg["abs_err"] / va_seg[TARGET_COL] * 100.0
        va_seg["rpm"] = va_seg[TARGET_COL] / va_seg["distance"]
        oof_frames.append(va_seg)

    print("-" * 76)
    for label, lst in [
        ("Base Ensemble (Inner-Tuned w)", base_fold_metrics),
        ("+ Ridge Residual Correction", corr_ridge_metrics),
        ("+ HGB Residual Correction", corr_hgb_metrics),
    ]:
        mean_m = {k: float(np.mean([s[k] for s in lst])) for k in lst[0]}
        print(
            f"{label:32s} | RMSE={mean_m['rmse']:.2f}, MAE={mean_m['mae']:.2f}, "
            f"MAPE={mean_m['mape']:.2f}%, R2={mean_m['r2']:.4f}"
        )

    # Error segmentation across all 3 outer folds (clean RPM slice + all rows)
    oof = pd.concat(oof_frames, ignore_index=True)
    clean_oof = oof.loc[(oof["rpm"] >= 1.0) & (oof["rpm"] <= 6.0)].copy()

    print("\n" + "=" * 76)
    print("ERROR SEGMENTATION ON UNTOUCHED 3-FOLD OOF (CLEAN RPM 98.7%, N={:,})".format(len(clean_oof)))
    print("=" * 76)

    print("\n1. By Equipment (signed resid = actual - pred):")
    print(clean_oof.groupby("equipment")[["resid", "abs_err", "pct_err"]].agg(["count", "mean", "median"]).round(2).to_string())

    clean_oof["dist_bin"] = pd.cut(
        clean_oof["distance"], bins=[0, 300, 750, 1500, 4000], labels=["<300", "300-750", "750-1500", "1500+"]
    )
    print("\n2. By Distance Range:")
    print(clean_oof.groupby("dist_bin", observed=False)[["resid", "abs_err", "pct_err"]].mean().round(2).to_string())

    clean_oof["price_quartile"] = pd.qcut(clean_oof["pred"], q=4, labels=["Q1_Cheapest", "Q2", "Q3", "Q4_Expensive"])
    print("\n3. By Predicted Shipment Price Quartile:")
    print(clean_oof.groupby("price_quartile", observed=False)[["pred", "resid", "abs_err", "pct_err"]].mean().round(2).to_string())

    print("\n4. Top 5 Highest-MAE Pickup Cities (n >= 50):")
    p_stats = clean_oof.groupby("pickup").agg(n=("resid", "count"), mean_resid=("resid", "mean"), mae=("abs_err", "mean"), mape=("pct_err", "mean"))
    print(p_stats.loc[p_stats["n"] >= 50].nlargest(5, "mae").round(2).to_string())

    print("\n5. Top 5 Highest-MAE Delivery Cities (n >= 50):")
    d_stats = clean_oof.groupby("delivery").agg(n=("resid", "count"), mean_resid=("resid", "mean"), mae=("abs_err", "mean"), mape=("pct_err", "mean"))
    print(d_stats.loc[d_stats["n"] >= 50].nlargest(5, "mae").round(2).to_string())


if __name__ == "__main__":
    run_nested_audit(pd.read_csv(TRAIN_PATH))

