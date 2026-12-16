# Model Decision Log

Record of all candidate models, feature sets, and modeling strategies evaluated on 3-fold expanding temporal CV.

| ID | Model / Strategy | Schema | 3-Fold RMSE ($) | 3-Fold MAE ($) | 3-Fold MAPE (%) | 3-Fold R² | Decision | Reasoning |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **D1** | Equipment Median RPM $\times$ Dist | Minimal | 662.57 | 219.34 | 10.53% | 0.8101 | **Baseline** | Simple non-ML reference. |
| **D2** | Ridge Baseline (5 raw features) | Minimal | 642.07 | 161.58 | 8.94% | 0.8218 | **Baseline** | Linear reference benchmark. |
| **D3** | `HistGBR` (Direct Target, No Filter) | Full (46) | 647.97 | 165.71 | 7.19% | 0.8183 | **Rejected** | Extreme training outliers distorted splits. |
| **D4** | `HistGBR` (Direct Target, Filtered) | Full (46) | 634.87 | 130.61 | 5.44% | 0.8257 | **Superseded** | Outlier filtering helped; RPM target did better. |
| **D5** | `HistGBR` (RPM Target, Filtered) | Full (46) | 632.99 | 126.37 | 5.27% | 0.8267 | **Superseded** | Stationary RPM target reduced MAE across all distances. |
| **D6** | `HistGBR` + City/Lane Target Encoding | Full+TE | 639.17 | 129.17 | 5.40% | 0.8232 | **Rejected** | In-fold TE + `max_leaf_nodes=127` overfit training data. |
| **D7** | `HistGBR` (`absolute_error` loss) | Full+TE | 637.75 | 140.95 | 6.05% | 0.8242 | **Rejected** | Significantly worse MAE/MAPE than squared error on RPM. |
| **D8** | `HistGBR` (NoMono + Regularized, v1) | Full (43) | 632.66 | 123.46 | 5.23% | 0.8269 | **Superseded by D14** | Strong v1 model; beaten on 3-fold and 4-month CV by regularized `XGBoost`. |
| **D9** | `XGBoost` (NoMono + `max_depth=5`) | Full (43) | 634.04 | 127.30 | 5.29% | 0.8262 | **Superseded by D14** | Stronger regularization (`max_depth=4`, `reg_lambda=20`) improved further. |
| **D10** | `75/25 HistGBR + XGBoost` Blend | Full (43) | 632.55 | 123.04 | 5.18% | 0.8270 | **Rejected** | Weights (`75/25`) were tuned after viewing 3-fold CV scores. |
| **D11** | Nested-CV `HistGBR+XGB` + Ridge Resid | Full (43) | 656.03 | 206.39 | 10.24% | 0.8139 | **Rejected** | Overfit to trailing 30-day drift; hurt outer CV. |
| **D12** | Nested-CV `HistGBR+XGB` + HGB Resid | Full (43) | 698.35 | 259.97 | 13.52% | 0.7880 | **Rejected** | Severe overfitting to short-term residual drift. |
| **D13** | `XGBoost` (Core v1, w/ `sin/cos_doy`) | Core (37) | 638.54 | 147.87 | 6.19% | 0.8238 | **Superseded by D15** | `sin_doy`/`cos_doy` caused overfitting to 2025's single summer wave. |
| **D14** | **`XGBoost` (`max_depth=4, reg_lambda=20`, v2)** | **Full (44)** | **632.60** | **121.97** | **5.15%** | **0.8270** | **Accepted (Val v2)** | Best 3-fold & 4-month (`MAE $116.94`) generalization; zero weight-tuning leakage. |
| **D15** | **`XGBoost` (`NoDOY + LogRPM + Smear`, v2)** | **Core (36)** | **636.82** | **132.02** | **5.54%** | **0.8248** | **Accepted (Dec v2)** | Best Core generalization (`4M MAE $104.99`, `Fold3 MAE $97.91`). |

