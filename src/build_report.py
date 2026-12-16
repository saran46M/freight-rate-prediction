"""Generate the Spotter ML Assessment PDF report with validation details and December chart."""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.image as mpimg
import matplotlib.pyplot as plt

from src.config import FIGURES_DIR, REPORTS_DIR, SCORER_RESULTS_DIR


def _add_text_page(pdf: PdfPages, title: str, sections: list[tuple[str, str]]) -> None:
    fig = plt.figure(figsize=(8.5, 11), dpi=150)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.08, 0.06, 0.84, 0.88])
    ax.axis("off")

    y = 0.98
    ax.text(0.0, y, title, fontsize=16, fontweight="bold", color="#064A56", va="top")
    y -= 0.04
    ax.plot([0.0, 1.0], [y, y], color="#064A56", linewidth=1.2, transform=ax.transAxes)
    y -= 0.03

    for heading, body in sections:
        ax.text(0.0, y, heading, fontsize=11.5, fontweight="bold", color="#1D3557", va="top")
        y -= 0.028
        ax.text(
            0.01,
            y,
            body,
            fontsize=9.5,
            color="#222222",
            va="top",
            linespacing=1.42,
            family="sans-serif",
        )
        n_lines = body.count("\n") + 1
        y -= n_lines * 0.022 + 0.025

    pdf.savefig(fig)
    plt.close(fig)


def _add_chart_page(
    pdf: PdfPages,
    title: str,
    image_path: Path,
    caption: str,
    secondary_image: Path | None = None,
    secondary_caption: str = "",
) -> None:
    fig = plt.figure(figsize=(8.5, 11), dpi=150)
    fig.patch.set_facecolor("white")

    fig.text(0.08, 0.95, title, fontsize=15, fontweight="bold", color="#064A56", va="top")

    if secondary_image is not None and secondary_image.is_file():
        ax1 = fig.add_axes([0.08, 0.53, 0.84, 0.36])
        ax1.imshow(mpimg.imread(image_path))
        ax1.axis("off")
        fig.text(0.08, 0.51, caption, fontsize=9.2, color="#333333", va="top")

        ax2 = fig.add_axes([0.08, 0.12, 0.84, 0.35])
        ax2.imshow(mpimg.imread(secondary_image))
        ax2.axis("off")
        fig.text(0.08, 0.10, secondary_caption, fontsize=9.2, color="#333333", va="top")
    else:
        ax1 = fig.add_axes([0.06, 0.38, 0.88, 0.48])
        ax1.imshow(mpimg.imread(image_path))
        ax1.axis("off")
        fig.text(0.08, 0.35, caption, fontsize=9.5, color="#333333", va="top", linespacing=1.45)

    pdf.savefig(fig)
    plt.close(fig)


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_pdf = REPORTS_DIR / "Spotter_ML_Assessment_Report.pdf"

    page1_sections = [
        (
            "1. Problem & Dataset Overview",
            "Objective: Predict truckload freight posted_rate ($) for 12,000 future loads in\n"
            "validation.csv (Nov-Dec 2025) and 31 daily December 2025 loads on a fixed lane\n"
            "(Lexington -> Fort Wayne, 360 mi, Dry Van, 32,000 lb) using 48,000 historical loads\n"
            "(Jan-Oct 2025) in train-test.csv.",
        ),
        (
            "2. Data-Quality Findings & Cleaning",
            "- Sign-flipped weights: 292 train rows and 145 validation rows had negative weights\n"
            "  (-47,500 to -5,000 lb). Applying abs(weight) restored valid loads and raised\n"
            "  weight-to-RPM correlation from 0.0745 to 0.0928.\n"
            "- Missing values: Imputed weight (by equipment median) and market_index (by\n"
            "  day-of-week median) strictly from training folds, paired with missingness flags.\n"
            "- Target outliers: 98.75% of training loads fell cleanly in $1.00-$6.00/mile.\n"
            "  Removing the 599 corrupted extremes (<$1/mi or >$6/mi) from training folds only\n"
            "  cut validation MAE by ~35 dollars without altering validation targets.\n"
            "- Unseen validation cities: validation.csv contains 8 unseen cities and 736 unseen\n"
            "  lanes, so geospatial features (lat/lon, haversine, bearing) were prioritized.",
        ),
        (
            "3. Validation & Data Split Approach",
            "Because train-test.csv covers Jan-Oct 2025 and validation.csv covers Nov-Dec 2025,\n"
            "random splitting leaks future market regimes. I used a 3-fold expanding-window\n"
            "temporal validation strategy matching the 2-month forecast horizon:\n"
            "  - Fold 1: Train Jan-Apr (19,110 rows) -> Validate May-Jun (9,696 rows)\n"
            "  - Fold 2: Train Jan-Jun (28,806 rows) -> Validate Jul-Aug (9,671 rows)\n"
            "  - Fold 3 (Primary Holdout): Train Jan-Aug (38,477) -> Validate Sep-Oct (9,523)",
        ),
        (
            "4. Model Selection & Cross-Validation Results (Final v2)",
            "Modeling stationary rate-per-mile (RPM) outperformed direct dollar prediction:\n"
            "  - Phase 2 Ridge Baseline (3-fold):   RMSE=$642.07 | MAE=$161.58 | MAPE=8.94%\n"
            "  - Full-Schema XGBoost (44 feats):    RMSE=$632.60 | MAE=$121.97 | MAPE=5.15% | R2=0.8270\n"
            "  - Core-Schema XGBoost (36 feats):    RMSE=$636.82 | MAE=$132.02 | MAPE=5.54% | R2=0.8248\n"
            "  - Forward Horizons (1M-3M Jul-Oct):  Stable (Full MAE $107.96-$127.66; Core $95.71-$126.22)\n"
            "  - 8-City Unseen Holdout (Sep-Oct):   1-unseen MAE=$124.00 | 2-unseen MAE=$128.44\n"
            "  - Rejected: Nested trailing residual correction degraded every month; tuned blends.",
        ),
    ]

    dec_chart = SCORER_RESULTS_DIR / "candidate_december.png"
    eda_chart = FIGURES_DIR / "eda_temporal_trends.png"
    err_chart = FIGURES_DIR / "validation_error_analysis.png"

    with PdfPages(out_pdf) as pdf:
        _add_text_page(pdf, "Spotter ML Engineering Assessment Report", page1_sections)
        _add_chart_page(
            pdf,
            "Fixed December 2025 Prediction Chart (score.py)",
            dec_chart,
            "Generated by score.py from december-chart-inputs.csv using the Core-Schema\n"
            "XGBoost model (36 features, NoDOY + LogRPM + Duan smearing 1.001505, without\n"
            "market_index/quote_signal). Predictions range from $807.86 to $836.82 (mean $820.83),\n"
            "capturing realistic Dry Van pricing, mid-week peaks, and weekend dips.",
        )
        if eda_chart.is_file() and err_chart.is_file():
            _add_chart_page(
                pdf,
                "Supporting Diagnostics: Temporal Trends & Error Analysis",
                eda_chart,
                "Top: Daily rate-per-mile and market_index across Jan-Oct (train) and Nov-Dec (val).",
                secondary_image=err_chart,
                secondary_caption="Bottom: Fold 3 (Sep-Oct) actual vs. predicted rates and centered residual distribution.",
            )

    print(f"Created PDF report: {out_pdf}")


if __name__ == "__main__":
    main()

