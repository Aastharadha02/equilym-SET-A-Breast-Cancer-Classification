"""Standalone Exploratory Data Analysis (EDA) script for the Breast Cancer dataset.

Reuses the existing dataset loader from src/preprocessing.py and saves all
mandatory EDA tables, text summaries, observations, and figures without
modifying models/model.joblib, predict.py, app.py, or the train/test split.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Ensure project root is importable when invoked as `python src/eda.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import TARGET_LABELS, load_breast_cancer_dataframe

FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"


def ensure_directories() -> None:
    """Create output directories if missing."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)


def save_dataset_overview_reports(
    df: pd.DataFrame,
    feature_names: List[str],
    target_labels: Dict[int, str],
) -> Dict[str, object]:
    """Compute dataset overview tables and save TXT + CSV reports."""
    # Verify expected dataset properties dynamically
    n_rows, n_cols = df.shape
    n_features = len(feature_names)
    unique_targets = sorted(int(v) for v in df["target"].unique())
    if n_rows != 569 or n_features != 30 or unique_targets != [0, 1]:
        raise ValueError(
            f"Unexpected dataset properties: shape={df.shape}, features={n_features}, targets={unique_targets}"
        )

    # 1. Missing values report
    missing_series = df.isnull().sum()
    total_missing = int(missing_series.sum())
    missing_df = pd.DataFrame(
        {
            "column": missing_series.index,
            "dtype": [str(df[col].dtype) for col in missing_series.index],
            "missing_count": missing_series.values.astype(int),
            "missing_percentage": (missing_series.values / n_rows) * 100.0,
        }
    )
    missing_df.to_csv(METRICS_DIR / "missing_values.csv", index=False)

    # 2. Summary statistics via describe()
    summary_stats_df = df.describe().T
    summary_stats_df.index.name = "column"
    summary_stats_df.reset_index().to_csv(METRICS_DIR / "summary_statistics.csv", index=False)

    # 3. Class distribution with counts and percentages
    class_counts = df["target"].value_counts().sort_index()
    class_dist_rows = []
    for class_id, count in class_counts.items():
        cid = int(class_id)
        cnt = int(count)
        pct = round((cnt / n_rows) * 100.0, 2)
        class_dist_rows.append(
            {
                "class_id": cid,
                "class_label": target_labels[cid],
                "count": cnt,
                "percentage": pct,
            }
        )
    class_dist_df = pd.DataFrame(class_dist_rows)
    class_dist_df.to_csv(METRICS_DIR / "class_distribution.csv", index=False)

    # 4. Duplicate row check
    duplicate_rows = int(df.duplicated().sum())
    duplicate_feature_vectors = int(df[feature_names].duplicated().sum())

    # 5. Write complete human-readable eda_summary.txt
    summary_lines = [
        "=" * 80,
        "BREAST CANCER WISCONSIN DATASET - EXPLORATORY DATA ANALYSIS (EDA) SUMMARY",
        "=" * 80,
        "",
        "1. DATASET DIMENSIONS",
        f"   Rows (samples)     : {n_rows}",
        f"   Columns (total)    : {n_cols} ({n_features} numerical features + 1 target column)",
        "",
        "2. TARGET CLASS LABELS",
        "   0 -> Malignant",
        "   1 -> Benign",
        "",
        "3. CLASS DISTRIBUTION (COUNTS AND PERCENTAGES)",
        class_dist_df.to_string(index=False),
        "",
        "4. MISSING VALUES CHECK",
        f"   Total missing values across entire dataset: {total_missing}",
        "",
        missing_df.to_string(index=False),
        "",
        "5. DUPLICATE ROWS CHECK",
        f"   Exact duplicate rows (features + target): {duplicate_rows}",
        f"   Duplicate feature vectors               : {duplicate_feature_vectors}",
        "   Handling: 0 duplicates found, so all 569 samples were retained as-is.",
        "",
        "6. COLUMN NAMES AND DATA TYPES",
        df.dtypes.to_string(),
        "",
        "7. FIRST 10 ROWS OF THE DATASET",
        df.head(10).to_string(),
        "",
        "8. DESCRIPTIVE SUMMARY STATISTICS (df.describe())",
        summary_stats_df.to_string(),
        "",
    ]
    (METRICS_DIR / "eda_summary.txt").write_text("\n".join(summary_lines), encoding="utf-8")

    return {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "n_features": n_features,
        "total_missing": total_missing,
        "duplicate_rows": duplicate_rows,
        "duplicate_feature_vectors": duplicate_feature_vectors,
        "class_dist_df": class_dist_df,
    }


def generate_eda_plots(df: pd.DataFrame, feature_names: List[str]) -> None:
    """Generate and save the two mandatory EDA figures in outputs/figures/."""
    sns.set_theme(style="whitegrid", context="notebook")

    # Graph 1: Class Distribution
    plot_df = df.copy()
    plot_df["Diagnosis"] = plot_df["target"].map({0: "Malignant (Class 0)", 1: "Benign (Class 1)"})
    palette = {"Malignant (Class 0)": "#d95f02", "Benign (Class 1)": "#1b9e77"}

    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    sns.countplot(
        data=plot_df,
        x="Diagnosis",
        hue="Diagnosis",
        order=["Malignant (Class 0)", "Benign (Class 1)"],
        palette=palette,
        legend=False,
        ax=ax,
    )
    max_height = 0
    for patch in ax.patches:
        height = int(patch.get_height())
        if height > 0:
            max_height = max(max_height, height)
            pct = (height / len(df)) * 100.0
            ax.annotate(
                f"{height} samples ({pct:.2f}%)",
                (patch.get_x() + patch.get_width() / 2.0, height),
                ha="center",
                va="bottom",
                fontsize=11,
                fontweight="bold",
                xytext=(0, 5),
                textcoords="offset points",
            )
    ax.set_title("Breast Cancer Dataset Class Distribution (n = 569)", fontsize=14, fontweight="bold", pad=14)
    ax.set_xlabel("Diagnosis Class", fontsize=12)
    ax.set_ylabel("Sample Count", fontsize=12)
    ax.tick_params(axis="both", labelsize=11)
    ax.set_ylim(0, max_height * 1.16)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "class_distribution.png", dpi=200)
    plt.close(fig)

    # Graph 2: Feature Correlation Heatmap (30 numerical features)
    corr_matrix = df[feature_names].corr(method="pearson")
    fig, ax = plt.subplots(figsize=(19, 16))
    sns.heatmap(
        corr_matrix,
        cmap="coolwarm",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        square=True,
        linewidths=0.35,
        cbar_kws={"shrink": 0.78, "label": "Pearson Correlation Coefficient"},
        ax=ax,
    )
    ax.set_title(
        "Feature Correlation Heatmap — 30 Numerical Breast Cancer Features",
        fontsize=16,
        fontweight="bold",
        pad=16,
    )
    ax.set_xlabel("Numerical Features", fontsize=12, labelpad=10)
    ax.set_ylabel("Numerical Features", fontsize=12, labelpad=10)
    ax.tick_params(axis="x", labelsize=9, rotation=90)
    ax.tick_params(axis="y", labelsize=9, rotation=0)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "correlation_heatmap.png", dpi=200)
    plt.close(fig)


def identify_top5_informative_features(df: pd.DataFrame, feature_names: List[str]) -> pd.DataFrame:
    """Rank features by absolute Pearson correlation magnitude with target (0=Mal, 1=Ben)."""
    signed_corr = df[feature_names].corrwith(df["target"])
    top5_series = signed_corr.reindex(signed_corr.abs().sort_values(ascending=False).index).head(5)

    top5_df = pd.DataFrame(
        {
            "rank": range(1, 6),
            "feature_name": top5_series.index,
            "signed_correlation_with_target": [round(float(v), 6) for v in top5_series.values],
            "abs_correlation": [round(float(abs(v)), 6) for v in top5_series.values],
        }
    )
    top5_df.to_csv(METRICS_DIR / "top5_informative_features.csv", index=False)
    return top5_df


def save_two_observations(
    df: pd.DataFrame,
    overview: Dict[str, object],
    top5_df: pd.DataFrame,
) -> List[str]:
    """Derive and save two data-supported observations to eda_observations.txt."""
    class_dist_df: pd.DataFrame = overview["class_dist_df"]  # type: ignore[assignment]
    mal_row = class_dist_df[class_dist_df["class_id"] == 0].iloc[0]
    ben_row = class_dist_df[class_dist_df["class_id"] == 1].iloc[0]

    top1 = top5_df.iloc[0]
    top5 = top5_df.iloc[4]
    radius_area_corr = float(df["mean radius"].corr(df["mean area"]))

    obs_1 = (
        f"Observation 1 (Class Imbalance): The dataset contains {int(ben_row['count'])} Benign "
        f"(Class 1, {ben_row['percentage']:.2f}%) samples and {int(mal_row['count'])} Malignant "
        f"(Class 0, {mal_row['percentage']:.2f}%) samples out of {overview['n_rows']} total records. "
        "Because benign cases outnumber malignant cases by roughly 1.68 to 1, evaluating a model by "
        "overall accuracy alone can mask missed malignant cases, making malignant-class recall essential."
    )
    obs_2 = (
        f"Observation 2 (Feature Associations & Multicollinearity): Ranked by absolute Pearson "
        f"correlation with the target (0 = Malignant, 1 = Benign), the top five associated features "
        f"are {', '.join(top5_df['feature_name'].tolist())}, with |r| ranging from "
        f"{top5['abs_correlation']:.4f} to {top1['abs_correlation']:.4f} (e.g., '{top1['feature_name']}' "
        f"has signed r = {top1['signed_correlation_with_target']:.4f}). All five show negative signed "
        "correlations, indicating that higher measurements tend to co-occur with Malignant (0) samples "
        f"(note: correlation indicates statistical association, not causation). Additionally, size "
        f"features exhibit strong collinearity (mean radius vs. mean area r = {radius_area_corr:.4f})."
    )

    content = "\n".join(
        [
            "BREAST CANCER DATASET — TWO DATA-SUPPORTED EDA OBSERVATIONS",
            "=" * 65,
            "",
            obs_1,
            "",
            obs_2,
            "",
        ]
    )
    (METRICS_DIR / "eda_observations.txt").write_text(content, encoding="utf-8")
    return [obs_1, obs_2]


def main() -> None:
    ensure_directories()
    df, feature_names, _ = load_breast_cancer_dataframe()

    overview = save_dataset_overview_reports(df, feature_names, TARGET_LABELS)
    generate_eda_plots(df, feature_names)
    top5_df = identify_top5_informative_features(df, feature_names)
    observations = save_two_observations(df, overview, top5_df)

    print("EDA completed successfully.")
    print(f"Dimensions: {overview['n_rows']} rows x {overview['n_cols']} columns ({overview['n_features']} features)")
    print(f"Missing values: {overview['total_missing']} | Duplicate rows: {overview['duplicate_rows']}")
    print("\nClass Distribution:")
    print(overview["class_dist_df"].to_string(index=False))
    print("\nTop 5 Informative Features (Correlation with Target):")
    print(top5_df.to_string(index=False))
    print("\nObservations:")
    for obs in observations:
        print(f"- {obs}")


if __name__ == "__main__":
    main()

