# Project Timeline — Spotter Freight Rate Prediction

Chronological record of all development phases, engineering changes, and experiment outcomes.

| Phase | Activity & Key Actions | Outcome / Measured Impact |
| :--- | :--- | :--- |
| **Phase 1: EDA & Data Audit** | Created `src/config.py` and `src/eda.py`. Audited `train-test.csv` (`48,000` rows), `validation.csv` (`12,000` rows), `december-chart-inputs.csv` (`31` rows). | Found `292` train / `145` val negative weights, `weight`/`market_index` nulls, `599` extreme RPM outliers (`<1` or `>6`), `8` unseen val cities, and missing `market_index`/`quote_signal`/coords in December inputs. |
| **Phase 2: Temporal Validation & Baselines** | Created `src/validation.py` with 3 expanding 2-month folds (`May–Jun`, `Jul–Aug`, `Sep–Oct`). | Equipment-RPM baseline: `MAE $219.34`, `RMSE $662.57`. Ridge baseline: `MAE $161.58`, `RMSE $642.07`, `MAPE 8.94%`. |
| **Phase 3: Cleaning & Feature Engineering** | Created `src/cleaning.py` (`DataCleaner`, `filter_training_outliers`) and `src/features.py` (dual-schema `build_features`). | Verified zero NaNs and zero infinities across train, validation, and December matrices. |
| **Phase 4: Initial Modeling & Error Analysis** | Created `src/train.py`. Compared direct `posted_rate` vs `RPM` target, raw vs outlier-filtered training, and `Ridge`/`HistGBR`/`XGBoost`. | Training outlier filter + `RPM` target cut `HistGBR` MAE from `$165.71` to `$126.37` (`MAPE 5.27%`). |
| **Phase 5: Initial Inference & Scorer Check** | Created `src/predict.py` and ran `score.py`. | Passed all `12,000` validation and `31` December checks; generated `candidate_december.png`. |
| **Phase 6: Improvement Iterations** | Tested target encoding & `L1` loss (rejected: overfit). Removed monotonic `month`/`day_of_year`/`week_of_year`, tuned regularization, and tested `75/25` ensemble. | v1 `HistGBR` MAE improved to `$123.46` (`RMSE $632.66`, `MAPE 5.23%`). |
| **Phase 7: Nested CV & Leakage Audit** | Created `src/error_analysis.py`. Tested inner-tuned ensemble weights, `Ridge`/`HGB` residual correction, and OOF error segmentation. | Rejected residual correction (`MAE` worsened to `$206.39`/`$259.97`) and rejected CV-tuned ensemble weights (`75/25`). |
| **Phase 8: Final v2 Upgrade (Unseen-Date & City)** | Created `src/improve_experiments.py`, `src/test_combined.py`, `src/future_robustness_test.py`. Added missing-coord indicators; disabled `sin_doy`/`cos_doy` in Core-Schema; switched Full to regularized `XGBoost` (`44` feats, `RPM`) and Core to regularized `XGBoost` (`36` feats, `LogRPM` + Duan smearing `1.001505`). | Full `XGBoost` 3-fold MAE **`$121.97`** (`MAPE 5.15%`), 4M MAE **`$116.94`**. Core `XGBoost` 3-fold MAE **`$132.02`** (`MAPE 5.54%`), 4M MAE **`$104.99`**. Forward 1–3M horizons & 8-city holdout verified stable. |
| **Phase 9: Final Sync & Packaging** | Synced `readme.md`, `build_report.py`, `Spotter_ML_Assessment_Report.pdf`, `loom_script.md`, and `docs/` to v2 without modifying frozen model/prediction hashes. | Final v2 documentation & `score.py` verified. |

