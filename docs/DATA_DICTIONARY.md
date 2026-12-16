# Data Dictionary

Complete inventory of raw input columns and all `44` engineered features (`36` Core + `2` DOY cyclical + `6` Market) in [src/cleaning.py](../src/cleaning.py) and [src/features.py](../src/features.py).

## 1. Raw Input Columns
| Column | Type | Source | Missing Handling | Availability at Prediction |
| :--- | :--- | :--- | :--- | :--- |
| `load_id` | string | `train-test`, `validation` | None (0 missing) | `validation.csv` only (ID) |
| `pickup` | string | All 3 CSVs | `.strip()` | Both (`validation`, `december`) |
| `delivery` | string | All 3 CSVs | `.strip()` | Both |
| `pickup_lat`, `pickup_lon` | float | `train-test`, `validation` | City lookup from train | `validation.csv` (lookup for `december`) |
| `delivery_lat`, `delivery_lon` | float | `train-test`, `validation` | City lookup from train | `validation.csv` (lookup for `december`) |
| `distance` | float | All 3 CSVs | None (0 missing) | Both |
| `equipment` | string | All 3 CSVs | `.strip()` | Both (`Dry Van`, `Flatbed`, `Reefer`) |
| `weight` | float | All 3 CSVs | `abs()`, equipment median | Both |
| `date` | string | All 3 CSVs | Parsed via `pd.to_datetime` | Both |
| `market_index` | float | `train-test`, `validation` | Train DoW median | `validation.csv` only |
| `quote_signal` | float | `train-test`, `validation` | None (0 missing) | `validation.csv` only |
| `posted_rate` | float | `train-test` only | Target (`$1–$6/mi` train filter) | Target (unavailable at inference) |

## 2. Engineered Features (44 Full-Schema / 36 Core-Schema)

### Calendar & Cyclical Features (11 Full / 9 Core)
| Feature | Description | Type | Schema |
| :--- | :--- | :---: | :---: |
| `day_of_month` | Day of month (`1–31`) | int | Core & Full |
| `day_of_week` | Day of week (`0=Mon .. 6=Sun`) | int | Core & Full |
| `sin_dow`, `cos_dow` | Cyclical encoding of `day_of_week` (`period=7`) | float | Core & Full |
| `sin_doy`, `cos_doy` | Cyclical encoding of `day_of_year` (`period=365.25`) | float | Full only |
| `sin_dom`, `cos_dom` | Cyclical encoding of `day_of_month` (`period=31`) | float | Core & Full |
| `is_weekend` | `1` if Saturday/Sunday else `0` | int | Core & Full |
| `is_month_start` | `1` if `day_of_month <= 3` else `0` | int | Core & Full |
| `is_month_end` | `1` if `day_of_month >= 28` else `0` | int | Core & Full |

### Distance, Weight & Equipment Features (13)
| Feature | Description | Type | Schema |
| :--- | :--- | :---: | :---: |
| `distance` | Shipment distance in miles | float | Core & Full |
| `log_distance` | `log1p(distance)` | float | Core & Full |
| `is_short_haul` | `1` if `distance < 250` else `0` | int | Core & Full |
| `is_long_haul` | `1` if `distance >= 1500` else `0` | int | Core & Full |
| `weight_clean` | `abs(weight)` imputed with train equipment median | float | Core & Full |
| `weight_was_missing` | `1` if raw `weight` was `NaN` | int | Core & Full |
| `weight_was_negative` | `1` if raw `weight < 0` | int | Core & Full |
| `weight_tons` | `weight_clean / 2000.0` | float | Core & Full |
| `is_heavy_load` | `1` if `weight_clean >= 40000` else `0` | int | Core & Full |
| `distance_x_weight_tons` | `distance * weight_tons` | float | Core & Full |
| `eq_dry_van`, `eq_flatbed`, `eq_reefer` | One-hot equipment indicators | int | Core & Full |

### Geospatial & Route Features (14)
| Feature | Description | Type | Schema |
| :--- | :--- | :---: | :---: |
| `pickup_lat`, `pickup_lon` | Origin coordinates (looked up for December; `NaN` if unresolved) | float | Core & Full |
| `delivery_lat`, `delivery_lon` | Destination coordinates (looked up for December; `NaN` if unresolved) | float | Core & Full |
| `pickup_coords_missing`, `delivery_coords_missing` | `1` if resolved coordinates are `NaN` else `0` | int | Core & Full |
| `haversine_miles` | Great-circle distance between pickup & delivery | float | Core & Full |
| `circuity_ratio` | `clip(distance / max(haversine_miles, 1.0), 1.0, 3.0)` | float | Core & Full |
| `delta_lat`, `delta_lon` | Signed coordinate deltas (`delivery - pickup`) | float | Core & Full |
| `abs_delta_lat`, `abs_delta_lon` | Absolute coordinate deltas | float | Core & Full |
| `bearing_sin`, `bearing_cos` | `sin/cos` of `arctan2(delta_lon, delta_lat)` | float | Core & Full |

### Market & Quote Features (6 — Full-Schema Only)
| Feature | Description | Type | Schema |
| :--- | :--- | :---: | :---: |
| `market_index_clean` | `market_index` imputed with train DoW median | float | Full only |
| `market_index_was_missing` | `1` if raw `market_index` was `NaN` | int | Full only |
| `quote_signal` | Raw quote signal indicator | float | Full only |
| `market_x_quote` | `market_index_clean * quote_signal` | float | Full only |
| `market_x_distance` | `market_index_clean * distance` | float | Full only |
| `quote_x_distance` | `quote_signal * distance` | float | Full only |

