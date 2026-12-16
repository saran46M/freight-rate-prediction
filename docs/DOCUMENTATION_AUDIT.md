# Documentation Audit

Verification record for all project documentation in `docs/` and [readme.md](../readme.md).

## 1. Documents Created / Updated
* [docs/PROJECT_DEVELOPMENT_DOCUMENTATION.md](PROJECT_DEVELOPMENT_DOCUMENTATION.md) (17 chapters)
* [docs/PROJECT_TIMELINE.md](PROJECT_TIMELINE.md)
* [docs/MODEL_DECISION_LOG.md](MODEL_DECISION_LOG.md)
* [docs/DATA_DICTIONARY.md](DATA_DICTIONARY.md)
* [docs/VALIDATION_AND_METRICS.md](VALIDATION_AND_METRICS.md)
* [docs/REPRODUCIBILITY_GUIDE.md](REPRODUCIBILITY_GUIDE.md)
* [docs/DOCUMENTATION_AUDIT.md](DOCUMENTATION_AUDIT.md)
* [readme.md](../readme.md) (added Documentation links section only; no code or predictions modified)

## 2. Source Files & Artifacts Inspected
* Code: `src/config.py`, `src/eda.py`, `src/cleaning.py`, `src/features.py`, `src/validation.py`, `src/train.py`, `src/error_analysis.py`, `src/predict.py`, `src/build_report.py`, `score.py`
* Config & Deps: `requirements.txt`, `readme.md`
* Results & Outputs: `artifacts/cv_summary.json`, `validation_predictions.csv`, `december-chart-inputs.csv`, `scorer_results/candidate_december.png`, `reports/figures/eda_target_distributions.png`, `reports/figures/eda_temporal_trends.png`, `reports/figures/validation_error_analysis.png`, `reports/Spotter_ML_Assessment_Report.pdf`, `reports/loom_script.md`

## 3. Metrics & Hyperparameters Verified (v2)
* **Full-Schema `XGBoost`** (`n_estimators=800`, `learning_rate=0.025`, `max_depth=4`, `subsample=0.80`, `colsample_bytree=0.80`, `reg_alpha=5.0`, `reg_lambda=20.0`, `min_child_weight=40`, `tree_method="hist"`, `random_state=42`): 3-fold CV `RMSE = $632.60`, `MAE = $121.97`, `MAPE = 5.15%`, `R² = 0.8270` (`4M Jul–Oct MAE = $116.94`, `MAPE = 5.03%`) — verified against `src/train.py` and `artifacts/cv_summary.json`.
* **Core-Schema `XGBoost`** (same hyperparameters, `NoDOY`, `LogRPM` + Duan smearing `1.001505`): 3-fold CV `RMSE = $636.82`, `MAE = $132.02`, `MAPE = 5.54%`, `R² = 0.8248` (`4M Jul–Oct MAE = $104.99`, `MAPE = 4.54%`) — verified against `src/train.py` and `src/improve_experiments.py`.
* **Feature Counts:** `44` Full-Schema features, `36` Core-Schema features — verified programmatically from `artifacts/model_bundle.pkl`.
* **Final Selection Match:** `src/predict.py` uses `full_models["XGBoost"]` for `validation_predictions.csv` (`12,000` rows, `$171.49`–`$6,623.97`, mean `$2,275.40`) and `core_models["XGBoost"]` (`LogRPM` + `core_smear_factor`) for `december-chart-inputs.csv` (`31` rows, `$807.86`–`$836.82`, mean `$820.83`).
* **Rejected Approaches:** `75/25` ensemble, `Ridge` & `HGB` residual correction, city/lane target encoding, `absolute_error` loss, and monotonic calendar columns (`month`, `day_of_year`, `week_of_year`) are clearly marked as rejected.

## 4. Missing Information & Limitations
* **Git History:** Unavailable (`git status` returned exit code `128`; repository is not yet initialized with Git).
* **Final Test Metrics:** Ground-truth `posted_rate` labels for `validation.csv` (Nov–Dec 2025) are withheld by Spotter and scored after submission.
* **Inconsistencies Checked:** Earlier `readme.md` noted `data/` folder paths from the original assessment template, whereas workspace CSVs sit in the repository root with hyphens (`train-test.csv`, `validation.csv`, etc.); documented accurately in `REPRODUCIBILITY_GUIDE.md` and `PROJECT_DEVELOPMENT_DOCUMENTATION.md`.

