# 2–3 Minute Loom Walkthrough Script (Camera On)

**Target length:** ~2 min 30 sec

---

### 1. Intro & Problem Framing (~15s)
> "Hi, I'm walking through my solution for the Spotter Freight Rate Prediction challenge. The goal is to predict truckload `posted_rate` for 12,000 future loads in November–December 2025 using 48,000 historical loads from January–October 2025, plus a 31-day December forecast for a fixed lane."

### 2. Key EDA Findings (~30s)
> "Exploring the data revealed three major patterns:
> First, `distance` is the primary driver (`0.91` correlation with rate), while `rate_per_mile` is much more stationary around `$2.15/mi`, varying cleanly by equipment—Dry Van (`$2.12`), Flatbed (`$2.30`), and Reefer (`$2.38`).
> Second, `market_index` and rates show strong weekly cycles—peaking mid-week and dipping on weekends—along with seasonal shifts.
> Third, `validation.csv` introduces 8 unseen cities and 736 unseen lanes, meaning coordinate-based geospatial features are essential for generalization."

### 3. Data-Quality Issues & Fixes (~35s)
> "I found and fixed four data-quality issues in `src/cleaning.py`:
> 1. **Sign-flipped weights:** 292 training rows and 145 validation rows had negative weights (`-47,500` to `-5,000` lb). Taking `abs(weight)` restored valid values and improved correlation with rate-per-mile.
> 2. **Missing values:** `weight` and `market_index` had ~0.6–2.1% missing values; I imputed them using training-fold medians (by equipment and day-of-week) alongside missingness indicator flags.
> 3. **Extreme target outliers:** About 1.25% of training rows had corrupted rates (`<$1/mi` or `>$6/mi`). Filtering those from training folds only—never from validation—cut MAE by roughly $35.
> 4. **Reduced schema in December chart:** `december-chart-inputs.csv` lacks coordinates, `market_index`, and `quote_signal`, so I built a city-coordinate lookup from training data and a dedicated core-feature pipeline."

### 4. Validation Split & Model Reasoning (~35s)
> "Because `validation.csv` is strictly in the future (Nov–Dec), a random split would leak future market regimes. In `src/validation.py`, I used a **3-fold expanding-window temporal split** (`May–Jun`, `Jul–Aug`, and `Sep–Oct`), plus 1-to-3-month forward-horizon checks and an 8-city geographic holdout. I also removed monotonic time IDs (`month`, `day_of_year`) so trees don't clamp at October's price level, and disabled `sin_doy`/`cos_doy` in Core-Schema so it doesn't overfit to a single year's summer wave.
> In `src/train.py`, modeling stationary `rate_per_mile * distance` with regularized `XGBoost` (`44` features) beat `HistGBR` and Ridge, cutting 3-fold mean MAE from `$161.58` (Ridge baseline) down to **`$121.97`** (`RMSE $632.60`, `MAPE 5.15%`, `R² 0.8270`), with zero outer-fold weight tuning. We also tested a second-stage residual correction model via nested CV and rejected it because it overfit to short-term drift. For the December chart, regularized `XGBoost` on `36` core features (`LogRPM + Duan smearing`) achieved **`$132.02` MAE (`5.54%` MAPE)** and produced realistic `$808–$837` weekly cycles."

### 5. Brief Code Walkthrough (~25s)
*(Show `src/` folder in editor while speaking)*
> "I structured the code into clean, single-responsibility modules: `config.py` for schemas, `eda.py` for diagnostics, `cleaning.py` for leak-free repairs, `features.py` for calendar/geospatial/market features, `validation.py` for temporal folds, `train.py` for model comparison, and `predict.py` to export `validation_predictions.csv` and `december-chart-inputs.csv`, both verified with `score.py`. Thanks!"

