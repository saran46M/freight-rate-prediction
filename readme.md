# Spotter Freight Rate Prediction Challenge

End-to-end machine learning pipeline for predicting truckload freight `posted_rate` across future months (`validation.csv`, Nov–Dec 2025) and generating the 31-day December 2025 fixed-lane forecast (`december-chart-inputs.csv`).

## Project Structure

```text
├── src/
│   ├── config.py        # Paths, column schemas, and constants
│   ├── eda.py           # Exploratory data analysis & data-quality audit
│   ├── cleaning.py      # Leak-free imputation, weight sign fix, city lookup, outlier filter
│   ├── features.py      # Calendar, geospatial, route, load, and market features
│   ├── validation.py    # 3-fold expanding temporal CV splitter & baseline benchmarks
│   ├── train.py         # Model comparison, error analysis, and final bundle training
│   ├── predict.py       # Generates validation_predictions.csv & december-chart-inputs.csv
│   └── build_report.py  # Generates reports/Spotter_ML_Assessment_Report.pdf
├── artifacts/           # Saved model_bundle.pkl and cv_summary.json
├── reports/             # Diagnostic figures, PDF report, and Loom script
├── scorer_results/      # Output from score.py (candidate_december.png)
├── score.py             # Provided validation & December chart script
└── requirements.txt     # Python dependencies
```

## Setup & Run Instructions

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run EDA & Data-Quality Audit (optional, saves diagnostic plots):**
   ```bash
   python -m src.eda
   ```

3. **Run Temporal CV & Train Final Models:**
   ```bash
   python -m src.train
   ```

4. **Generate Final Predictions:**
   ```bash
   python -m src.predict
   ```

5. **Validate Outputs & Generate December Chart:**
   ```bash
   python score.py --predictions validation_predictions.csv --december-predictions december-chart-inputs.csv
   ```

6. **Build PDF Report (optional):**
   ```bash
   python -m src.build_report
   ```

## Solution Summary

* **Validation Strategy:** 3-fold expanding-window temporal CV (`May–Jun`, `Jul–Aug`, `Sep–Oct`) plus 4 progressive monthly folds (`Jul`, `Aug`, `Sep`, `Oct`) and forward-horizon checks (1–3 months) mirroring the Jan–Oct $\rightarrow$ Nov–Dec forecasting horizon.
* **Data Cleaning:** Fixed sign-flipped negative `weight` values (`abs(weight)`), imputed missing `weight` and `market_index` using training-fold medians (with missingness indicators), preserved `NaN` with explicit missing-coordinate flags when cities cannot be resolved, and filtered `1.25%` corrupted target outliers (`rpm < $1/mi` or `> $6/mi`) from training folds only.
* **Modeling (Final v2):**
  * **Full-Schema (`validation.csv`):** Regularized `XGBoost` (`44` features, `RPM` target $\times$ `distance`) achieved **MAE `$121.97`**, **RMSE `$632.60`**, **MAPE `5.15%`**, **R² `0.8270`** across 3 expanding temporal folds (and **MAE `$116.94`**, **MAPE `5.03%`** across 4 monthly folds `Jul–Oct`).
  * **Core-Schema (`december-chart-inputs.csv`):** Regularized `XGBoost` (`36` features, `NoDOY`, `LogRPM` + Duan smearing `1.001505`) achieved **MAE `$132.02`**, **RMSE `$636.82`**, **MAPE `5.54%`**, **R² `0.8248`** across 3 expanding folds (**MAE `$104.99`**, **MAPE `4.54%`** across 4 monthly folds).
  * **December Forecast (`Lexington -> Fort Wayne`, 360 mi, Dry Van, 32,000 lb):** `min = $807.86`, `mean = $820.83`, `max = $836.82`.
  * *(Note: Actual Nov–Dec 2025 predictive accuracy on `validation.csv` remains unverified until Spotter scores the submission against withheld labels.)*

## Documentation

* **[Project Development Documentation](docs/PROJECT_DEVELOPMENT_DOCUMENTATION.md)** — Complete 17-chapter technical lifecycle documentation.
* **[Project Timeline](docs/PROJECT_TIMELINE.md)** — Chronological development phases and outcomes.
* **[Model Decision Log](docs/MODEL_DECISION_LOG.md)** — All candidate models, CV metrics, and accept/reject decisions.
* **[Data Dictionary](docs/DATA_DICTIONARY.md)** — Raw inputs and all 44 engineered features (`36` Core + `8` Market/DOY).
* **[Validation & Metrics](docs/VALIDATION_AND_METRICS.md)** — Expanding temporal CV specification and leakage rules.
* **[Reproducibility Guide](docs/REPRODUCIBILITY_GUIDE.md)** — Environment setup and step-by-step execution commands.
* **[Documentation Audit](docs/DOCUMENTATION_AUDIT.md)** — Verification log of sources, metrics, and links.
