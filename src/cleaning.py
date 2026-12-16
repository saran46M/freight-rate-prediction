"""Data cleaning, anomaly handling, and leak-free imputation utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import pandas as pd

from src.config import TARGET_COL


@dataclass
class DataCleaner:
    """Fits leak-free imputation statistics and city coordinate lookups on training data."""

    equipment_weight_medians: dict[str, float] = field(default_factory=dict)
    global_weight_median: float = 31400.0
    dow_market_medians: dict[int, float] = field(default_factory=dict)
    global_market_median: float = 1.05
    city_coords: dict[str, tuple[float, float]] = field(default_factory=dict)

    def fit(self, df: pd.DataFrame) -> "DataCleaner":
        """Learn imputation medians and city->(lat, lon) mapping from training rows only."""
        abs_weight = df["weight"].abs()
        self.global_weight_median = float(abs_weight.median())
        self.equipment_weight_medians = (
            abs_weight.groupby(df["equipment"]).median().dropna().to_dict()
        )

        if "market_index" in df.columns:
            self.global_market_median = float(df["market_index"].median())
            dow = pd.to_datetime(df["date"]).dt.dayofweek
            self.dow_market_medians = (
                df["market_index"].groupby(dow).median().dropna().to_dict()
            )

        # Build city -> (lat, lon) from both pickup and delivery columns
        p_map = (
            df[["pickup", "pickup_lat", "pickup_lon"]]
            .dropna()
            .drop_duplicates("pickup")
            .set_index("pickup")
        )
        d_map = (
            df[["delivery", "delivery_lat", "delivery_lon"]]
            .dropna()
            .drop_duplicates("delivery")
            .set_index("delivery")
        )
        coords: dict[str, tuple[float, float]] = {}
        for city, row in p_map.iterrows():
            coords[str(city)] = (float(row["pickup_lat"]), float(row["pickup_lon"]))
        for city, row in d_map.iterrows():
            coords.setdefault(str(city), (float(row["delivery_lat"]), float(row["delivery_lon"])))
        self.city_coords = coords
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply deterministic cleaning and missing-value imputation to a dataframe."""
        out = df.copy()

        # 1. Strip categorical strings
        for col in ["pickup", "delivery", "equipment"]:
            if col in out.columns:
                out[col] = out[col].astype(str).str.strip()

        # 2. Fix sign-flipped weights and impute missing values
        out["weight_was_missing"] = out["weight"].isna().astype(int)
        out["weight_was_negative"] = (out["weight"] < 0).fillna(False).astype(int)
        abs_w = out["weight"].abs()
        eq_fill = out["equipment"].map(self.equipment_weight_medians).fillna(self.global_weight_median)
        out["weight_clean"] = abs_w.fillna(eq_fill).astype(float)

        # 3. Attach coordinates from training lookup if missing (e.g., december-chart-inputs.csv)
        # Preserve NaN when coordinates cannot be resolved and record explicit indicators.
        if "pickup_lat" not in out.columns:
            out["pickup_lat"] = out["pickup"].map(lambda c: self.city_coords.get(c, (np.nan, np.nan))[0])
            out["pickup_lon"] = out["pickup"].map(lambda c: self.city_coords.get(c, (np.nan, np.nan))[1])
        else:
            missing_p = out["pickup_lat"].isna() | out["pickup_lon"].isna()
            if missing_p.any():
                out.loc[missing_p, "pickup_lat"] = out.loc[missing_p, "pickup"].map(
                    lambda c: self.city_coords.get(c, (np.nan, np.nan))[0]
                )
                out.loc[missing_p, "pickup_lon"] = out.loc[missing_p, "pickup"].map(
                    lambda c: self.city_coords.get(c, (np.nan, np.nan))[1]
                )

        if "delivery_lat" not in out.columns:
            out["delivery_lat"] = out["delivery"].map(lambda c: self.city_coords.get(c, (np.nan, np.nan))[0])
            out["delivery_lon"] = out["delivery"].map(lambda c: self.city_coords.get(c, (np.nan, np.nan))[1])
        else:
            missing_d = out["delivery_lat"].isna() | out["delivery_lon"].isna()
            if missing_d.any():
                out.loc[missing_d, "delivery_lat"] = out.loc[missing_d, "delivery"].map(
                    lambda c: self.city_coords.get(c, (np.nan, np.nan))[0]
                )
                out.loc[missing_d, "delivery_lon"] = out.loc[missing_d, "delivery"].map(
                    lambda c: self.city_coords.get(c, (np.nan, np.nan))[1]
                )

        out["pickup_coords_missing"] = (out["pickup_lat"].isna() | out["pickup_lon"].isna()).astype(int)
        out["delivery_coords_missing"] = (out["delivery_lat"].isna() | out["delivery_lon"].isna()).astype(int)

        # 4. Handle market_index if present
        if "market_index" in out.columns:
            out["market_index_was_missing"] = out["market_index"].isna().astype(int)
            dow = pd.to_datetime(out["date"]).dt.dayofweek
            mkt_fill = dow.map(self.dow_market_medians).fillna(self.global_market_median)
            out["market_index_clean"] = out["market_index"].fillna(mkt_fill).astype(float)

        return out


def filter_training_outliers(
    df: pd.DataFrame, min_rpm: float = 1.0, max_rpm: float = 6.0
) -> pd.DataFrame:
    """Remove extreme corrupted target rows from training data only."""
    rpm = df[TARGET_COL] / df["distance"]
    mask = (df[TARGET_COL] > 0) & (rpm >= min_rpm) & (rpm <= max_rpm)
    return df.loc[mask].reset_index(drop=True)

