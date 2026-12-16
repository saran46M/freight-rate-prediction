"""Feature engineering pipeline for both full-schema and core-schema inference."""

from __future__ import annotations

import numpy as np
import pandas as pd

EQUIPMENT_CATEGORIES = ["Dry Van", "Flatbed", "Reefer"]


def haversine_miles(
    lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series
) -> pd.Series:
    """Compute great-circle distance in miles."""
    r_miles = 3958.7613
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return 2.0 * r_miles * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _add_calendar_features(df: pd.DataFrame, include_doy_cyclical: bool = True)  -> pd.DataFrame:
    dt = pd.to_datetime(df["date"]) 
    out = pd.DataFrame(index=df.index)
    day_of_year = dt.dt.dayofyear
    out["day_of_month"] = dt.dt.day
    out["day_of_week"] = dt.dt.dayofweek

    # Cyclical calendar encodings
    out["sin_dow"] = np.sin(2.0 * np.pi * out["day_of_week"] / 7.0)
    out["cos_dow"] = np.cos(2.0 * np.pi * out["day_of_week"] / 7.0)
    if include_doy_cyclical:
        out["sin_doy"] = np.sin(2.0 * np.pi * day_of_year / 365.25)
        out["cos_doy"] = np.cos(2.0 * np.pi * day_of_year / 365.25)
    out["sin_dom"] = np.sin(2.0 * np.pi * out["day_of_month"] / 31.0)
    out["cos_dom"] = np.cos(2.0 * np.pi * out["day_of_month"] / 31.0)

    # Freight calendar flags
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["is_month_start"] = (out["day_of_month"] <= 3).astype(int)
    out["is_month_end"] = (out["day_of_month"] >= 28).astype(int)
    return out


def _add_geospatial_and_load_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["distance"] = df["distance"].astype(float)
    out["log_distance"] = np.log1p(out["distance"])
    out["is_short_haul"] = (out["distance"] < 250.0).astype(int)
    out["is_long_haul"] = (out["distance"] >= 1500.0).astype(int)

    out["weight_clean"] = df["weight_clean"].astype(float)
    out["weight_was_missing"] = df["weight_was_missing"].astype(int)
    out["weight_was_negative"] = df["weight_was_negative"].astype(int)
    out["weight_tons"] = out["weight_clean"] / 2000.0
    out["is_heavy_load"] = (out["weight_clean"] >= 40000.0).astype(int)
    out["distance_x_weight_tons"] = out["distance"] * out["weight_tons"]

    # Equipment indicators (always fixed order)
    for eq in EQUIPMENT_CATEGORIES:
        col_name = f"eq_{eq.lower().replace(' ', '_')}"
        out[col_name] = (df["equipment"] == eq).astype(int)

    # Geospatial features (generalize to unseen cities; preserve NaN + explicit indicators if unresolved)
    out["pickup_lat"] = df["pickup_lat"].astype(float)
    out["pickup_lon"] = df["pickup_lon"].astype(float)
    out["delivery_lat"] = df["delivery_lat"].astype(float)
    out["delivery_lon"] = df["delivery_lon"].astype(float)
    out["pickup_coords_missing"] = df["pickup_coords_missing"].astype(int) if "pickup_coords_missing" in df.columns else out["pickup_lat"].isna().astype(int)
    out["delivery_coords_missing"] = df["delivery_coords_missing"].astype(int) if "delivery_coords_missing" in df.columns else out["delivery_lat"].isna().astype(int)

    hav = haversine_miles(
        out["pickup_lat"], out["pickup_lon"], out["delivery_lat"], out["delivery_lon"]
    )
    out["haversine_miles"] = hav
    out["circuity_ratio"] = np.clip(out["distance"] / np.maximum(hav, 1.0), 1.0, 3.0)

    dlat = out["delivery_lat"] - out["pickup_lat"]
    dlon = out["delivery_lon"] - out["pickup_lon"]
    out["delta_lat"] = dlat
    out["delta_lon"] = dlon
    out["abs_delta_lat"] = dlat.abs()
    out["abs_delta_lon"] = dlon.abs()

    bearing = np.arctan2(dlon, dlat)
    out["bearing_sin"] = np.sin(bearing)
    out["bearing_cos"] = np.cos(bearing)
    return out


def build_features(
    df: pd.DataFrame,
    include_market_signals: bool = True,
    include_doy_cyclical: bool | None = None,
) -> pd.DataFrame:
    """Construct model feature matrix from a cleaned dataframe.

    Args:
        df: Cleaned dataframe produced by DataCleaner.transform().
        include_market_signals: If True, includes market_index and quote_signal
            interactions (for train-test.csv and validation.csv). If False,
            uses only core + calendar + geospatial features (for december-chart-inputs.csv).
        include_doy_cyclical: Defaults to True when include_market_signals is True,
            and False when include_market_signals is False (prevents Core-Schema
            from overfitting to 2025's single-year seasonal wave).
    """
    if include_doy_cyclical is None:
        include_doy_cyclical = include_market_signals
    cal = _add_calendar_features(df, include_doy_cyclical=include_doy_cyclical)
    geo_load = _add_geospatial_and_load_features(df)
    parts = [cal, geo_load]

    if include_market_signals:
        mkt = pd.DataFrame(index=df.index)
        mkt["market_index_clean"] = df["market_index_clean"].astype(float)
        mkt["market_index_was_missing"] = df["market_index_was_missing"].astype(int)
        mkt["quote_signal"] = df["quote_signal"].astype(float)
        mkt["market_x_quote"] = mkt["market_index_clean"] * mkt["quote_signal"]
        mkt["market_x_distance"] = mkt["market_index_clean"] * geo_load["distance"]
        mkt["quote_x_distance"] = mkt["quote_signal"] * geo_load["distance"]
        parts.append(mkt)

    return pd.concat(parts, axis=1)

