# Reproducibility Guide

Verified setup and execution instructions for `e:\spotter` (Python `3.14.3`).

## 1. Environment & Dependencies
Install dependencies from [requirements.txt](../requirements.txt):
```bash
pip install -r requirements.txt
```
Verified package versions in this workspace: `pandas 3.0.1`, `numpy 2.4.2`, `scipy 1.17.0`, `scikit-learn 1.8.0`, `xgboost 3.2.0`, `matplotlib 3.10.8`, `seaborn 0.13.2`.

## 2. Required Input Files (Repository Root)
* `train-test.csv` (`48,000` rows)
* `validation.csv` (`12,000` rows)
* `validation-predictions-template.csv` (`12,000` rows)
* `december-chart-inputs.csv` (`31` rows)

## 3. Execution Order
```bash
# 1. Exploratory data analysis & diagnostic figures
python -m src.eda

# 2. Temporal baseline benchmarks
python -m src.validation

# 3. Model comparison, error analysis & save artifacts/model_bundle.pkl
python -m src.train

# 4. Nested CV error segmentation & residual correction audit
python -m src.error_analysis

# 5. Generate validation_predictions.csv & update december-chart-inputs.csv
python -m src.predict

# 6. Validate schemas & generate scorer_results/candidate_december.png
python score.py --predictions validation_predictions.csv --december-predictions december-chart-inputs.csv

# 7. Generate reports/Spotter_ML_Assessment_Report.pdf
python -m src.build_report
```

## 4. Expected Outputs
* `validation_predictions.csv`: `12,000` rows, columns `load_id,predicted_rate`
* `december-chart-inputs.csv`: `31` rows, columns `pickup,delivery,distance,equipment,weight,date,predicted_rate`
* `scorer_results/candidate_december.png`: December 2025 daily rate chart
* `reports/Spotter_ML_Assessment_Report.pdf`: Assessment report

