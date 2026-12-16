# Spotter Freight Rate Prediction — Complete Project Development Documentation

> **Project:** Spotter Machine Learning Engineer Assessment  
> **Repository Root:** `e:\spotter`  
> **Python Runtime Verified:** Python `3.14.3`  
> **Primary Deliverables:** `validation_predictions.csv`, `december-chart-inputs.csv`, `scorer_results/candidate_december.png`, `reports/Spotter_ML_Assessment_Report.pdf`, `src/` pipeline, and `docs/` documentation.

---

## Chapter 1: Executive Summary

The **Spotter Freight Rate Prediction** project builds an end-to-end, leak-free machine learning pipeline to predict truckload freight shipping prices (`posted_rate`, in US dollars) for future shipments.

In truckload brokerage, accurate rate forecasting allows brokers and shippers to price loads competitively before dispatching trucks, manage margin risk across seasonal market swings, and anticipate daily price movements on key lanes.

### Key Deliverables Produced
1. **Modular ML Pipeline (`src/`):** Reproducible Python modules covering EDA, leak-free data cleaning, dual-schema feature engineering, expanding-window temporal validation, model training/comparison, error analysis, inference, and PDF report generation.
2. **Future Shipment Predictions ([validation_predictions.csv](../validation_predictions.csv)):** `12,000` load-level rate predictions for November–December 2025 (`TE-000001` to `TE-012000`), validated by [score.py](../score.py).
3. **Fixed-Lane December Forecast ([december-chart-inputs.csv](../december-chart-inputs.csv) & [candidate_december.png](../scorer_results/candidate_december.png)):** `31` daily predictions (`2025-12-01` to `2025-12-31`) for `Lexington -> Fort Wayne` (`360` miles, `Dry Van`, `32,000 lb`), validated and plotted by [score.py](../score.py).
4. **Assessment Report & Loom Script:** [Spotter_ML_Assessment_Report.pdf](../reports/Spotter_ML_Assessment_Report.pdf) and [loom_script.md](../reports/loom_script.md).

### Selected Models & Final Validation Results (3-Fold Expanding Temporal CV, v2)
* **Full-Schema Model (for `validation.csv`):** Regularized `XGBRegressor` (`44` features, predicting `rate_per_mile * distance` with training-only outlier filtering):
  * **3-Fold Expanding CV:** `RMSE = $632.60` | `MAE = $121.97` | `MAPE = 5.15%` | `R² = 0.8270`
  * **4-Month Progressive CV (`Jul–Oct`):** `RMSE = $628.79` | `MAE = $116.94` | `MAPE = 5.03%` | `R² = 0.8261`
  * **1–3 Month Forward Horizons:** Stable (`MAE $107.96–$127.66`, `R² 0.8236–0.8313`).
* **Core-Schema Model (for `december-chart-inputs.csv`):** Regularized `XGBRegressor` (`36` features, `NoDOY`, `LogRPM` + Duan smearing `1.001505`, excluding `market_index` and `quote_signal`):
  * **3-Fold Expanding CV:** `RMSE = $636.82` | `MAE = $132.02` | `MAPE = 5.54%` | `R² = 0.8248`
  * **4-Month Progressive CV (`Jul–Oct`):** `RMSE = $626.29` | `MAE = $104.99` | `MAPE = 4.54%` | `R² = 0.8274`
  * **8-City Unseen Geographic Holdout (`Sep–Oct`, coords supplied):** `1-endpoint unseen MAE = $124.00`, `2-endpoint unseen MAE = $128.44` (zero coordinate leakage).

### Important Limitations
* Ground-truth `posted_rate` labels for `validation.csv` (Nov–Dec 2025) are withheld by Spotter and scored only after submission; all local metrics reflect out-of-time cross-validation on Jan–Oct 2025.
* Roughly `1.25%` of historical records contain extreme `posted_rate` outliers (`<$1.00/mi` or `>$6.00/mi`), which inflate all-row `RMSE` (`~$633`) relative to `MAE` (`~$123`).

---

## Chapter 2: Business Problem and Requirements

### Problem Framing: Supervised Regression
The objective is to predict a continuous dollar amount (`posted_rate > 0`) for each truckload shipment given its route, load characteristics, timing, and market indicators. Because the target is a continuous monetary value rather than discrete categories, this is a **supervised regression** problem (specifically, **temporal/out-of-time tabular regression**).

### Prediction Horizons & Dual-Schema Requirement
* **Historical Development Data (`train-test.csv`):** `48,000` labeled shipments spanning **January 1, 2025 to October 31, 2025**.
* **Future Validation Horizon (`validation.csv`):** `12,000` unlabeled shipments spanning **November 1, 2025 to December 31, 2025** (`Full-Schema`, containing `13` input columns including coordinates, `market_index`, and `quote_signal`).
* **December Fixed-Lane Chart (`december-chart-inputs.csv`):** `31` daily rows spanning **December 1, 2025 to December 31, 2025** (`Core-Schema`, containing only `6` input columns: `pickup`, `delivery`, `distance`, `equipment`, `weight`, `date`—with no coordinates, `market_index`, or `quote_signal`).

### Domain Metrics: `posted_rate` vs. Rate Per Mile (`RPM`)
* **`posted_rate`:** Total dollar price of moving the load from origin to destination.
* **Rate Per Mile (`RPM = posted_rate / distance`):** Industry-standard normalized freight rate (`$/mile`). While `posted_rate` varies from `~$57` to `>$25,000` depending on haul length, `RPM` is much more stationary (`~$1.40–$4.00/mile` for `98.6%` of loads), making it a superior modeling target when paired with `distance` multiplication at inference.

### Business & Technical Constraints
* All predictions must be strictly positive (`predicted_rate > 0`), finite, and match exact ID/column schemas enforced by [score.py](../score.py).
* No future data or validation-set statistics may leak into training or preprocessing.

---

## Chapter 3: Dataset Understanding and EDA

Exploratory diagnostics are implemented in [src/eda.py](../src/eda.py), producing summary tables and two figures:
* [eda_target_distributions.png](../reports/figures/eda_target_distributions.png)
* [eda_temporal_trends.png](../reports/figures/eda_temporal_trends.png)

### Dataset Overview
| Dataset | Rows | Columns | Date Range | Target Present |
| :--- | :---: | :---: | :---: | :---: |
| [train-test.csv](../train-test.csv) | 48,000 | 14 | `2025-01-01` $\rightarrow$ `2025-10-31` | Yes (`posted_rate`) |
| [validation.csv](../validation.csv) | 12,000 | 13 | `2025-11-01` $\rightarrow$ `2025-12-31` | No |
| [december-chart-inputs.csv](../december-chart-inputs.csv) | 31 | 7 | `2025-12-01` $\rightarrow$ `2025-12-31` | No (`predicted_rate` blank) |

### Key Statistical & Quality Findings
1. **No Duplicates or String Hygiene Issues:** `0` exact duplicate rows, `0` duplicate `load_id`s, `0` duplicate feature rows, and `0` whitespace issues in `pickup`, `delivery`, or `equipment`. `0` missing calendar days in both train and validation.
2. **Missing Values:**
   * `weight`: `300` missing in train (`0.62%`), `165` missing in validation (`1.38%`).
   * `market_index`: `374` missing in train (`0.78%`), `249` missing in validation (`2.08%`).
3. **Sign-Flipped `weight` Anomaly:**
   * `292` training rows and `145` validation rows have negative weights (`-47,500` to `-5,000` lb in train; `-47,500` to `-8,229` lb in validation), mirroring valid positive weights (`5,000` to `47,500` lb).
   * Taking `abs(weight)` increases Pearson correlation with `RPM` from `0.0745` to `0.0928`.
4. **Target (`posted_rate`) & `RPM` Outliers:**
   * `posted_rate` ranges from `$57.22` to `$25,533.00` (median `$2,030.76`).
   * `47,323` of `48,000` training loads (`98.6%`) have `RPM` in `[1.40, 4.00]` $/mi (median `$2.145/mi`).
   * Extreme tails: `329` rows with `RPM < $1.00/mi` (down to `$0.334/mi`) and `270` rows with `RPM > $6.00/mi` (up to `$14.125/mi`).
5. **Equipment & Distance Drivers:**
   * `distance` correlates at `0.9085` with `posted_rate` and `-0.3346` with `RPM` (longer hauls have lower per-mile rates).
   * Equipment counts (train / val): `Dry Van` (`27,202` / `6,780`), `Reefer` (`12,045` / `3,051`), `Flatbed` (`8,753` / `2,169`). Mean `RPM` in train: `Dry Van` `$2.115/mi`, `Flatbed` `$2.295/mi`, `Reefer` `$2.383/mi`.
6. **Geospatial & Unseen-City Generalization:**
   * `validation.csv` introduces **8 unseen cities** (`Allentown`, `Charlotte`, `Chicago`, `Jackson`, `Knoxville`, `Laredo`, `Norfolk`, `San Diego`) and **736 unseen lanes** (`4,214` val lanes vs `4,014` train lanes).
   * Median `distance / haversine` circuity is `1.182`, with `12` train rows and `11` validation rows exceeding `2.5` (e.g., `New Orleans <-> Shreveport` with `7.27 mi` Haversine vs `70.0 mi` listed distance).
7. **Temporal Regime & Weekly Cycles:**
   * `market_index` follows a sharp weekly cycle (peaking Wed/Thu `1.15–1.18`, dipping Sun/Mon `0.99–1.00`) and seasonal regime shifts: rising Jan–Jun (`0.93` $\rightarrow$ `1.30`), dropping sharply in late July/August (`0.98` $\rightarrow$ `0.89`), and stabilizing around `0.92–0.96` in Oct–Dec.

---

## Chapter 4: Data Cleaning and Preprocessing

All cleaning logic resides in [src/cleaning.py](../src/cleaning.py) via `DataCleaner` (fit/transform) and `filter_training_outliers()`.

```mermaid
flowchart LR
    A[Raw Split Data] --> B[Strip Categorical Strings]
    B --> C["Fix Negative Weight: abs(weight) + flags"]
    C --> D["Impute Missing Weight (Equipment Median from Train)"]
    D --> E["Impute Missing market_index (DoW Median from Train)"]
    E --> F["Attach City Coords (Train Lookup if missing)"]
    F --> G{"Training Fold?"}
    G -- Yes --> H["Filter Target Outliers (1.0 <= RPM <= 6.0)"]
    G -- No --> I[Keep All Rows Untouched]
```

### Implemented Rules & Leak-Free Design
1. **String Normalization:** `.strip()` on `pickup`, `delivery`, and `equipment`.
2. **Negative & Missing `weight`:**
   * Flags `weight_was_missing` and `weight_was_negative` are recorded before repair.
   * `abs(weight)` corrects sign-flipped values.
   * Missing `weight` is imputed using **training-fold equipment-level medians** (falling back to global training median).
3. **Missing `market_index`:**
   * Flag `market_index_was_missing` is recorded.
   * Missing values are imputed using **training-fold day-of-week medians** (preserving the strong weekly market cycle without touching validation rows).
4. **City Coordinate Lookup:** `DataCleaner.fit()` builds a unique `city -> (lat, lon)` dictionary from training `pickup` and `delivery` coordinates. During `transform()`, if `pickup_lat`/`delivery_lat` are absent (as in `december-chart-inputs.csv`), coordinates are populated from this training lookup. (`Lexington` and `Fort Wayne` are both present in `train-test.csv`.)
5. **Training-Only Outlier Filtering (`$1.00 <= RPM <= $6.00`):**
   * `filter_training_outliers()` removes `599` corrupted target rows (`1.25%` of `48,000`, leaving `47,401` clean rows) **strictly from training folds**.
   * **Rationale & Limitation:** Prevents squared-error loss from chasing corrupted spikes (`$0.33/mi` or `$14.13/mi`), cutting validation MAE by `~$35`. However, validation folds retain all raw rows so evaluation remains honest; consequently, all-row `RMSE` stays around `~$633` due to the ~1.25% un-filtered validation outliers.

---

## Chapter 5: Feature Engineering

Feature generation is implemented in [src/features.py](../src/features.py) via `build_features(df, include_market_signals=...)`.

### Feature Counts
* **Full-Schema (`include_market_signals=True`):** **44 features** (used for `train-test.csv` and `validation.csv`).
* **Core-Schema (`include_market_signals=False`):** **36 features** (used for `december-chart-inputs.csv`, omitting `sin_doy`/`cos_doy` and the 6 market/quote features).

### Feature Groups
1. **Calendar & Cyclical Date Features (12):** `day_of_month`, `day_of_week`, `sin_dow`, `cos_dow`, `sin_doy`, `cos_doy`, `sin_dom`, `cos_dom`, `is_weekend`, `is_month_start` (`<=3`), `is_month_end` (`>=28`), `is_late_december` (`month==12 & day>=20`).
2. **Distance Features (4):** `distance`, `log_distance` (`log1p`), `is_short_haul` (`<250`), `is_long_haul` (`>=1500`).
3. **Weight & Load Features (5):** `weight_clean`, `weight_was_missing`, `weight_was_negative`, `weight_tons` (`weight_clean / 2000`), `is_heavy_load` (`>=40,000`).
4. **Equipment Features (3):** One-hot indicators `eq_dry_van`, `eq_flatbed`, `eq_reefer`.
5. **Geographic & Route Features (12):** `pickup_lat`, `pickup_lon`, `delivery_lat`, `delivery_lon`, `haversine_miles`, `circuity_ratio` (`clip(distance / max(hav, 1), 1.0, 3.0)`), `delta_lat`, `delta_lon`, `abs_delta_lat`, `abs_delta_lon`, `bearing_sin`, `bearing_cos`.
6. **Load Interaction (1):** `distance_x_weight_tons`.
7. **Market & Quote Features (6, Full-Schema only):** `market_index_clean`, `market_index_was_missing`, `quote_signal`, `market_x_quote`, `market_x_distance`, `quote_x_distance`.

### Key Design Decision: Removal of Monotonic Calendar Features
Originally, `features.py` included `month`, `day_of_year`, and `week_of_year` (`46` full / `40` core features). Because `train-test.csv` ends on October 31 (`month=10`, `day_of_year=304`), tree models split on `day_of_year` and clamped Nov–Dec predictions to October's higher rate level. Removing those 3 monotonic columns and relying on cyclical `sin_doy`/`cos_doy` allowed smooth seasonal wrap-around into winter, improving CV MAE (`$126.37` $\rightarrow$ `$123.46`) and aligning December predictions with historical winter levels.

### Handling Unseen Cities
Rather than one-hot encoding city names (which fails on the 8 unseen cities in `validation.csv`), all route representation uses continuous coordinates, `haversine_miles`, directional bearing, and `circuity_ratio`, enabling zero-shot generalization.

---

## Chapter 6: Validation Strategy

Implemented in [src/validation.py](../src/validation.py).

### Why Random Splitting Is Invalid
Because `train-test.csv` covers Jan–Oct 2025 and `validation.csv` predicts Nov–Dec 2025, a random split leaks same-day and future `market_index` regimes into training, artificially inflating CV scores.

### 3-Fold Expanding-Window Temporal Cross-Validation
Mirrors the 2-month future forecasting horizon:

```mermaid
gantt
    title Expanding-Window Temporal Validation Folds (2025)
    dateFormat  YYYY-MM-DD
    section Fold 1
    Train (19,110)       :a1, 2025-01-01, 2025-04-30
    Validate (9,696)     :crit, a2, 2025-05-01, 2025-06-30
    section Fold 2
    Train (28,806)       :b1, 2025-01-01, 2025-06-30
    Validate (9,671)     :crit, b2, 2025-07-01, 2025-08-31
    section Fold 3 (Primary)
    Train (38,477)       :c1, 2025-01-01, 2025-08-31
    Validate (9,523)     :crit, c2, 2025-09-01, 2025-10-31
    section Test Submission
    Train Full (48,000)  :d1, 2025-01-01, 2025-10-31
    Predict Val (12,000) :active, d2, 2025-11-01, 2025-12-31
```

In every fold, `DataCleaner`, outlier filtering, and model fitting occur strictly on the training window; validation rows are never filtered or used to compute statistics.

---

## Chapter 7: Model Development and Experiments

All experiments were evaluated on the identical 3-fold expanding temporal CV using `compute_metrics()`.

| Experiment / Model | Schema | Target | Outlier Filter | RMSE ($) | MAE ($) | MAPE (%) | R² | Decision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Equipment Median RPM $\times$ Dist | Minimal | RPM | No | 662.57 | 219.34 | 10.53% | 0.8101 | Baseline |
| Ridge Baseline (5 raw feats) | Minimal | `posted_rate` | No | 642.07 | 161.58 | 8.94% | 0.8218 | Baseline |
| `HistGBR` (initial, w/ mono dates) | Full (46) | `posted_rate` | No | 647.97 | 165.71 | 7.19% | 0.8183 | Rejected |
| `HistGBR` (initial, w/ mono dates) | Full (46) | `posted_rate` | Yes | 634.87 | 130.61 | 5.44% | 0.8257 | Superseded |
| `HistGBR` (initial, w/ mono dates) | Full (46) | RPM | Yes | 632.99 | 126.37 | 5.27% | 0.8267 | Superseded |
| `HistGBR` + Target Encoding (`pickup/del/lane`) | Full+TE | RPM | Yes | 639.17 | 129.17 | 5.40% | 0.8232 | Rejected (overfit) |
| `HistGBR` (`absolute_error` loss) | Full+TE | RPM | Yes | 637.75 | 140.95 | 6.05% | 0.8242 | Rejected |
| **`HistGBR` (NoMono + Reg, Final)** | **Full (43)** | **RPM** | **Yes** | **632.66** | **123.46** | **5.23%** | **0.8269** | **Accepted (Val)** |
| `XGBoost` (NoMono + Reg) | Full (43) | RPM | Yes | 634.04 | 127.30 | 5.29% | 0.8262 | Retained (comp.) |
| `Ensemble_HGB_XGB` (75/25 tuned on CV) | Full (43) | RPM | Yes | 632.55 | 123.04 | 5.18% | 0.8270 | Rejected (weight leakage) |
| Nested-CV Base Ensemble (inner-tuned `w`) | Full (43) | RPM | Yes | 634.01 | 126.95 | 5.38% | 0.8262 | Diagnostic |
| Nested-CV + Ridge Residual Correction | Full (43) | Residual | Yes | 656.03 | 206.39 | 10.24% | 0.8139 | Rejected |
| Nested-CV + HGB Residual Correction | Full (43) | Residual | Yes | 698.35 | 259.97 | 13.52% | 0.7880 | Rejected |
| `HistGBR` (NoMono + Reg) | Core (37) | RPM | Yes | 640.25 | 152.91 | 6.30% | 0.8228 | Comparison |
| **`XGBoost` (NoMono + Reg, Final)** | **Core (37)** | **RPM** | **Yes** | **638.54** | **147.87** | **6.19%** | **0.8238** | **Accepted (Dec)** |

---

## Chapter 8: Model Improvement Journey

1. **Initial Baselines:** Equipment-RPM (`MAE $219.34`) and Ridge (`MAE $161.58`) established the temporal benchmark.
2. **Data Cleaning & Outlier Filtering:** Fixing sign-flipped weights and filtering training-only `RPM` outliers (`$1–$6/mi`) dropped `HistGBR` MAE from `$165.71` to `$130.61`.
3. **Feature Engineering & RPM Target:** Adding geospatial/cyclical/market-interaction features and predicting stationary `RPM * distance` lowered `HistGBR` MAE to `$126.37`.
4. **Failed Target Encoding & L1 Loss Test:** In-fold smoothed target encoding for cities/lanes plus deeper trees (`max_leaf_nodes=127`) overfit (`MAE $129.17`), and `absolute_error` loss degraded MAE (`$140.95`). Both were rejected.
5. **Calendar Clamping Fix & Regularization:** Removing monotonic `month`/`day_of_year`/`week_of_year` and strengthening regularization (`max_leaf_nodes=45, min_samples_leaf=40, l2=3.0`) lowered `HistGBR` MAE to **`$123.46`** and `XGBoost` MAE to **`$127.30`**.
6. **Weighted Ensemble & Leakage Audit:** A `75/25` `HistGBR + XGBoost` blend initially scored `MAE $123.04`, but because the `75/25` weights were chosen after inspecting the 3-fold CV results, a strict nested-CV audit ([src/error_analysis.py](../src/error_analysis.py)) was run. Inner-tuned weights yielded `MAE $126.95`, and both second-stage residual correction models (`Ridge` and `HGB`) severely hurt performance (`MAE $206.39` and `$259.97`).
7. **Final Standalone Selection:** To guarantee zero weight-selection leakage and maximum generalization, the final pipeline uses standalone **`HistGBR`** for `validation.csv` and standalone **`XGBoost`** for `december-chart-inputs.csv`.

---

## Chapter 9: Error Analysis and Model Diagnostics

Out-of-fold error analysis was conducted in [src/error_analysis.py](../src/error_analysis.py) on `28,540` clean-RPM (`$1–$6/mi`, `98.7%`) untouched outer-fold predictions, using `residual = actual - predicted` (positive = underprediction, negative = overprediction).

### 1. By Equipment Type
| Equipment | Count | Mean Residual ($) | MAE ($) | MAPE (%) |
| :--- | :---: | :---: | :---: | :---: |
| `Dry Van` | 16,194 | +6.52 | 76.94 | 3.01% |
| `Flatbed` | 5,193 | +27.05 | 89.81 | 3.46% |
| `Reefer` | 7,153 | +46.63 | 85.99 | 3.39% |

### 2. By Distance Range
| Distance Bucket | Mean Residual ($) | MAE ($) | MAPE (%) |
| :--- | :---: | :---: | :---: |
| `<300 mi` | +15.03 | 20.45 | 3.99% |
| `300–750 mi` | +22.51 | 36.16 | 2.87% |
| `750–1500 mi` | +32.41 | 75.32 | 3.15% |
| `1500+ mi` | +5.05 | 153.46 | 3.32% |

### 3. By Predicted Shipment Price Quartile
| Price Quartile | Avg Predicted ($) | Mean Residual ($) | MAE ($) | MAPE (%) |
| :--- | :---: | :---: | :---: | :---: |
| `Q1_Cheapest` | 853.37 | +17.55 | 26.57 | 3.21% |
| `Q2` | 1,642.39 | +32.93 | 55.38 | 3.11% |
| `Q3` | 2,593.63 | +30.48 | 82.97 | 3.02% |
| `Q4_Expensive` | 4,375.35 | +0.26 | 161.28 | 3.41% |

Expensive loads show near-zero bias (`+$0.26`); dollar MAE scales naturally with load value while percentage error stays flat (`3.02%–3.41%`).

### 4. Geographic Error Segmentation & Reno Bias
Top highest-MAE cities (`n >= 50`) are long-haul West Coast / Western hubs:
* **Pickup:** `San Francisco` (`MAE $169.33`, `resid +$17.61`), `Reno` (`MAE $161.84`, **`resid -$65.08`**), `Los Angeles` (`$149.24`), `Fresno` (`$146.56`), `Phoenix` (`$134.94`).
* **Delivery:** `Fresno` (`MAE $164.94`, `resid +$28.46`), `Phoenix` (`$141.48`), `San Francisco` (`$134.42`), `Reno` (`MAE $132.81`, **`resid -$48.03`**), `Los Angeles` (`$118.52`).
* **Reno Pattern:** The model consistently overpredicts Reno outbound (`-$65.08`) and inbound (`-$48.03`) rates, likely reflecting regional backhaul/headhaul pricing not fully captured by raw coordinates.

### 5. All-Row vs. Clean-RPM & MAE vs. RMSE
In Fold 3 (`Sep–Oct`), `HistGBR` achieves `RMSE = $632.90` / `MAE = $110.63` across all `9,523` rows, vs. `RMSE = $253.07` / `MAE = $63.81` (`R² = 0.9675`) on the `9,397` clean-RPM rows. Because `RMSE` squares errors, the `~1.3%` extreme target outliers dominate `RMSE` while `MAE` reflects typical load accuracy.

Diagnostic figure: [validation_error_analysis.png](../reports/figures/validation_error_analysis.png).

---

## Chapter 10: Rejected Experiments and Lessons Learned

1. **Second-Stage Residual Correction (`Ridge` & `HistGBR`):** Degraded outer CV MAE from `$126.95` to `$206.39` (Ridge) and `$259.97` (HGB). Fitting residuals on a trailing 30-day window captures temporary `market_index` drift that reverses or shifts in the following 2 months.
2. **Outer-CV Tuned Ensemble Weights (`75/25`):** Rejected to avoid using evaluation observations for hyperparameter/weight selection.
3. **Smoothed City/Lane Target Encoding:** Overfit training folds (`MAE $129.17` vs `$123.46`) and weakened generalization to unseen validation cities.
4. **Monotonic Calendar Features (`month`, `day_of_year`, `week_of_year`):** Caused tree models to clamp Nov–Dec predictions to October levels.

---

## Chapter 11: Final Model Architecture

Two separate models are maintained in [artifacts/model_bundle.pkl](../artifacts/model_bundle.pkl) because `validation.csv` provides `market_index` and `quote_signal` while `december-chart-inputs.csv` does not:

* **Full-Schema Model (`validation.csv`):** `XGBRegressor` (`n_estimators=800`, `learning_rate=0.025`, `max_depth=4`, `subsample=0.80`, `colsample_bytree=0.80`, `reg_alpha=5.0`, `reg_lambda=20.0`, `min_child_weight=40`, `tree_method="hist"`, `random_state=42`) on `44` features (`RPM` target; 3-fold `MAE $121.97`, `MAPE 5.15%`, `RMSE $632.60`, `R² 0.8270`).
* **Core-Schema Model (`december-chart-inputs.csv`):** `XGBRegressor` (same hyperparameters, `NoDOY`, `LogRPM` + Duan smearing `1.001505`) on `36` features (`3-fold MAE $132.02`, `MAPE 5.54%`, `RMSE $636.82`, `R² 0.8248`).

---

## Chapter 12: Model Evaluation and Performance

### Final Leak-Free 3-Fold Temporal CV Summary (All Raw Rows, v2)
| Model | Schema | RMSE ($) | MAE ($) | MAPE (%) | 100% - MAPE (Complement) | R² |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full-Schema `XGBoost`** | 44 feats | **632.60** | **121.97** | **5.15%** | 94.85% | **0.8270** |
| **Core-Schema `XGBoost`** | 36 feats | **636.82** | **132.02** | **5.54%** | 94.46% | **0.8248** |

*(Note: `100% - MAPE` is the complement of MAPE, not a classification accuracy metric; `R²` measures variance explained, not classification accuracy. Final Nov–Dec 2025 performance on `validation.csv` is unknown until Spotter scores the submission. Synthetic 2026 inference checks verify pipeline stability only, not real-world predictive accuracy.)*

---

## Chapter 13: Prediction Pipeline

```mermaid
flowchart LR
    V[validation.csv] --> C[DataCleaner.transform]
    D[december-chart-inputs.csv] --> C
    C --> F1["build_features(True) -> 43 cols"]
    C --> F2["build_features(False) -> 37 cols"]
    F1 --> M1["XGBoost (RPM) * distance"]
    F2 --> M2["XGBoost (LogRPM) * smear * distance"]
    M1 --> O1[validation_predictions.csv]
    M2 --> O2[december-chart-inputs.csv]
    O1 --> S[score.py]
    O2 --> S
    S --> P[scorer_results/candidate_december.png]
```

Implemented in [src/predict.py](../src/predict.py) and validated by [score.py](../score.py):
* [validation_predictions.csv](../validation_predictions.csv): `12,000` rows (`load_id,predicted_rate`), `min = $171.49`, `mean = $2,275.40`, `max = $6,623.97`.
* [december-chart-inputs.csv](../december-chart-inputs.csv): `31` rows (`pickup,delivery,distance,equipment,weight,date,predicted_rate`), `min = $807.86`, `mean = $820.83`, `max = $836.82`.
* [score.py](../score.py) exits `0`, confirming exact IDs, positive rates, and generating [candidate_december.png](../scorer_results/candidate_december.png).

---

## Chapter 14: December Forecast

* **Route & Load:** `Lexington` $\rightarrow$ `Fort Wayne` | `360` miles | `Dry Van` | `32,000 lb` | `2025-12-01` to `2025-12-31` (`31` days).
* **Predicted Range:** `min = $807.86`, `mean = $820.83`, `max = $836.82`.
* **Interpretation:** Because `market_index` and `quote_signal` are not provided in `december-chart-inputs.csv`, the Core-Schema `XGBoost` model predicts based on route, load, and cyclical calendar patterns. This is a structural estimate (capturing realistic winter Dry Van pricing and mid-week peaks / weekend dips) rather than live spot market pricing.

![Candidate December 2025 Predicted Load Rate](../scorer_results/candidate_december.png)

---

## Chapter 15: Limitations and Risks

1. **Withheld Validation Labels:** True Nov–Dec 2025 metrics cannot be verified locally prior to submission.
2. **Extreme Target Outliers:** Unpredictable `~$1.25%` extreme-rate loads dominate `RMSE` (`~$633` vs clean-load `~$253`).
3. **Regional Bias:** Consistent overprediction on `Reno` (`-$65.08` pickup residual) indicates room for region-specific features.
4. **Market Regime Shifts:** Sudden macro shifts (like the July 2025 `market_index` drop) cause temporary error spikes (`Fold 2`).
5. **Missing December Market Signals:** The December chart relies on `37` core features without live `market_index` or `quote_signal`.

---

## Chapter 16: Reproducibility and Execution Instructions

* **Verified Environment:** Python `3.14.3` with dependencies in [requirements.txt](../requirements.txt) (`matplotlib>=3.8,<4`, `numpy>=1.26,<3`, `pandas>=2.0,<3`, `scikit-learn>=1.5,<2`, `scipy>=1.12,<2`, `xgboost>=2.0,<4`).
* **Execution Order (from repository root `e:\spotter`):**
  1. `pip install -r requirements.txt`
  2. `python -m src.eda` *(EDA & figures)*
  3. `python -m src.validation` *(Baseline benchmarks)*
  4. `python -m src.train` *(3-fold CV & saves `artifacts/model_bundle.pkl`)*
  5. `python -m src.error_analysis` *(Nested CV & error segmentation)*
  6. `python -m src.predict` *(Generates `validation_predictions.csv` & updates `december-chart-inputs.csv`)*
  7. `python score.py --predictions validation_predictions.csv --december-predictions december-chart-inputs.csv`
  8. `python -m src.build_report` *(Generates `reports/Spotter_ML_Assessment_Report.pdf`)*

---

## Chapter 17: Final Conclusion and Future Improvements

### Summary
The project delivers a clean, leak-free freight rate prediction pipeline. Regularized `XGBoost` was selected for `validation.csv` (`44` features, `MAE $121.97`, `MAPE 5.15%`, `RMSE $632.60`) and regularized `XGBoost` (`36` features, `NoDOY + LogRPM + Duan smearing`) for `december-chart-inputs.csv` (`MAE $132.02`, `MAPE 5.54%`, `RMSE $636.82`), while target encoding, monotonic date features, CV-tuned ensemble weights, and second-stage residual correction were rigorously tested and rejected.

### Targeted Future Improvements
1. **Out-of-Fold Regional/Hub Features:** Address the `Reno` overprediction bias (`-$65.08`) using distance-to-major-freight-hubs or state/region market balance features rather than raw city IDs.
2. **Quantile / Interval Prediction:** Pair point estimates with prediction intervals to flag high-variance lanes (`San Francisco`, `Fresno`) and short-haul `<300 mi` loads (`3.99%` MAPE).
3. **Market Index Forecasting:** Train a time-series model for `market_index` so reduced-schema forecasts like `december-chart-inputs.csv` can incorporate projected macro-market conditions.

