# Validation Methodology and Metrics

Detailed specification of [src/validation.py](../src/validation.py) and [src/error_analysis.py](../src/error_analysis.py).

## 1. Expanding-Window Temporal Split
| Fold | Training Window | Train Rows | Validation Window | Val Rows |
| :--- | :--- | :---: | :--- | :---: |
| **Fold 1** | `2025-01-01` $\rightarrow$ `2025-04-30` | 19,110 | `2025-05-01` $\rightarrow$ `2025-06-30` | 9,696 |
| **Fold 2** | `2025-01-01` $\rightarrow$ `2025-06-30` | 28,806 | `2025-07-01` $\rightarrow$ `2025-08-31` | 9,671 |
| **Fold 3 (Primary)** | `2025-01-01` $\rightarrow$ `2025-08-31` | 38,477 | `2025-09-01` $\rightarrow$ `2025-10-31` | 9,523 |

## 2. Leakage Prevention Rules
* `DataCleaner` (`weight` medians, `market_index` DoW medians, city coordinates) is fitted **strictly** on `tr_raw`.
* `filter_training_outliers()` (`1.0 <= RPM <= 6.0`) is applied **strictly** to `tr_clean`. Validation folds retain 100% of raw rows.
* Final standalone v2 models (`XGBoost` for Full, `XGBoost` `NoDOY+LogRPM` for Core) require **zero** outer-fold ensemble weight tuning.

## 3. Metric Definitions
* **RMSE:** $\sqrt{\frac{1}{n}\sum (y_i - \hat{y}_i)^2}$ — sensitive to extreme outliers.
* **MAE:** $\frac{1}{n}\sum |y_i - \hat{y}_i|$ — average dollar error per load.
* **MAPE:** $\frac{100}{n}\sum \frac{|y_i - \hat{y}_i|}{|y_i|}$ — scale-independent percentage error.
* **R²:** $1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$ — proportion of target variance explained.

## 4. Final Leak-Free 3-Fold CV Metrics (v2)
* **Full-Schema `XGBoost` (`44` feats, `RPM`):** `RMSE = $632.60`, `MAE = $121.97`, `MAPE = 5.15%`, `R² = 0.8270` (`4M Jul–Oct MAE = $116.94`, `MAPE = 5.03%`)
* **Core-Schema `XGBoost` (`36` feats, `NoDOY + LogRPM`):** `RMSE = $636.82`, `MAE = $132.02`, `MAPE = 5.54%`, `R² = 0.8248` (`4M Jul–Oct MAE = $104.99`, `MAPE = 4.54%`)

