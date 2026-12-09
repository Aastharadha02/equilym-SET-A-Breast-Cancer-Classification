"""End-to-end training, exploration, cross-validation, evaluation, and serialization.

Educational Breast Cancer Wisconsin binary classification project (0=Malignant, 1=Benign).
Not a clinically validated diagnostic tool.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for reproducible figure generation
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate

from src.preprocessing import (
    RANDOM_STATE,
    TARGET_LABELS,
    build_model_pipelines,
    load_breast_cancer_dataframe,
    split_features_and_target,
)

PROJECT_ROOT = Path(__file__).resolve().parent
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "model.joblib"


def ensure_output_directories() -> None:
    """Create output directories if they do not exist."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (PROJECT_ROOT / "data").mkdir(parents=True, exist_ok=True)


def run_exploratory_data_analysis(
    df: pd.DataFrame,
    feature_names: List[str],
    target_labels: Dict[int, str],
) -> Dict[str, Any]:
    """Task 1: Perform EDA, print diagnostics, and generate visualizations."""
    print("=" * 80)
    print("TASK 1: EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 80)

    pd.set_option("display.max_columns", 10)
    pd.set_option("display.width", 120)

    print("\n1. First 10 rows of the dataset:")
    print(df.head(10))

    print(f"\n2. Dataset dimensions: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"   ({len(feature_names)} numerical features + 1 target column)")

    print("\n3. Column names and data types:")
    print(df.dtypes)

    print("\n4. Descriptive statistics (summary via describe()):")
    print(df.describe().T[["count", "mean", "std", "min", "50%", "max"]])

    class_counts = df["target"].value_counts().sort_index()
    print("\n5. Target labels and class counts:")
    for label_id, count in class_counts.items():
        pct = (count / len(df)) * 100.0
        print(f"   Class {label_id} ({target_labels[int(label_id)]}): {count} samples ({pct:.2f}%)")

    missing_counts = df.isnull().sum()
    total_missing = int(missing_counts.sum())
    print(f"\n6. Missing values check: {total_missing} total missing values across all columns.")

    duplicate_rows = int(df.duplicated().sum())
    feature_duplicates = int(df[feature_names].duplicated().sum())
    print(f"\n7. Duplicate rows check: {duplicate_rows} exact duplicate rows "
          f"({feature_duplicates} duplicate feature vectors).")
    duplicate_policy = (
        "No duplicate rows were found in the dataset (0 duplicates), so no rows were removed. "
        "If exact duplicates were encountered, we would first verify whether they represent "
        "independent patient measurements or data-entry artifacts before deduplicating, and "
        "perform any deduplication strictly in a leak-free manner without sharing samples across splits."
    )
    print(f"8. Duplicate handling policy: {duplicate_policy}")

    # Plot 1: Class distribution count plot
    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(8, 5.5))
    plot_df = df.copy()
    plot_df["Class Label"] = plot_df["target"].map({0: "Malignant (0)", 1: "Benign (1)"})
    palette = {"Malignant (0)": "#d95f02", "Benign (1)": "#1b9e77"}
    sns.countplot(
        data=plot_df,
        x="Class Label",
        hue="Class Label",
        order=["Malignant (0)", "Benign (1)"],
        palette=palette,
        legend=True,
        ax=ax,
    )
    for patch in ax.patches:
        height = patch.get_height()
        if height > 0:
            pct = (height / len(df)) * 100.0
            ax.annotate(
                f"{int(height)} ({pct:.1f}%)",
                (patch.get_x() + patch.get_width() / 2.0, height),
                ha="center",
                va="bottom",
                fontsize=11,
                fontweight="bold",
                xytext=(0, 4),
                textcoords="offset points",
            )
    ax.set_title("Breast Cancer Dataset Class Distribution (n = 569)", fontsize=14, fontweight="bold", pad=14)
    ax.set_xlabel("Diagnosis Class", fontsize=12)
    ax.set_ylabel("Number of Samples", fontsize=12)
    ax.set_ylim(0, max(class_counts.values) * 1.15)
    ax.legend(title="Target Encoding", loc="upper left")
    fig.tight_layout()
    class_dist_path = FIGURES_DIR / "class_distribution.png"
    fig.savefig(class_dist_path, dpi=200)
    plt.close(fig)

    # Plot 2: Feature-correlation heatmap across all 30 numerical features
    corr_matrix = df[feature_names].corr()
    fig, ax = plt.subplots(figsize=(18, 15))
    sns.heatmap(
        corr_matrix,
        cmap="coolwarm",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        square=True,
        linewidths=0.3,
        cbar_kws={"shrink": 0.75, "label": "Pearson Correlation Coefficient"},
        ax=ax,
    )
    ax.set_title("Feature Correlation Heatmap (30 Wisconsin Breast Cancer Features)", fontsize=16, fontweight="bold", pad=16)
    ax.set_xlabel("Features", fontsize=12)
    ax.set_ylabel("Features", fontsize=12)
    ax.tick_params(axis="x", labelsize=8, rotation=90)
    ax.tick_params(axis="y", labelsize=8, rotation=0)
    fig.tight_layout()
    heatmap_path = FIGURES_DIR / "correlation_heatmap.png"
    fig.savefig(heatmap_path, dpi=200)
    plt.close(fig)

    # Identify 5 informative features using absolute Pearson correlation with target
    target_corr = df[feature_names].corrwith(df["target"]).sort_values(key=lambda s: s.abs(), ascending=False)
    top5_features = target_corr.head(5)

    print("\n9. Five informative features (highest |Pearson correlation| with target):")
    for rank, (feat, corr_val) in enumerate(top5_features.items(), start=1):
        print(f"   {rank}. {feat}: r = {corr_val:.4f}")

    # Plot 3: Standardized distributions of the top 5 informative features by class
    fig, axes = plt.subplots(1, 5, figsize=(20, 5), sharey=False)
    for ax, feat in zip(axes, top5_features.index):
        sns.boxplot(
            data=plot_df,
            x="Class Label",
            y=feat,
            hue="Class Label",
            order=["Malignant (0)", "Benign (1)"],
            palette=palette,
            legend=False,
            ax=ax,
        )
        ax.set_title(f"{feat}\n(|r| = {abs(top5_features[feat]):.3f})", fontsize=10, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("Measurement Value" if ax is axes[0] else "")
        ax.tick_params(axis="x", rotation=15, labelsize=9)
    fig.suptitle("Top 5 Informative Features by Diagnosis Class", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    top5_path = FIGURES_DIR / "top5_informative_features.png"
    fig.savefig(top5_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Check scale disparity and multicollinearity for data-supported observations
    min_mean = float(df[feature_names].mean().min())
    max_mean = float(df[feature_names].mean().max())
    radius_area_corr = float(df["mean radius"].corr(df["mean area"]))
    worst_radius_area_corr = float(df["worst radius"].corr(df["worst area"]))

    observations = [
        (
            f"Moderate class imbalance exists: Benign (1) accounts for {int(class_counts[1])} samples "
            f"({class_counts[1] / len(df) * 100:.2f}%), while Malignant (0) accounts for "
            f"{int(class_counts[0])} samples ({class_counts[0] / len(df) * 100:.2f}%). Because benign "
            f"cases are the majority, accuracy alone can look artificially acceptable even when a model "
            f"misses malignant tumors."
        ),
        (
            f"Strong multicollinearity and wide feature scale differences are present: 'mean radius' and "
            f"'mean area' have Pearson correlation r = {radius_area_corr:.4f} ('worst radius' vs "
            f"'worst area': r = {worst_radius_area_corr:.4f}), and feature means span from "
            f"{min_mean:.4f} to {max_mean:.2f}. This makes feature standardization (StandardScaler) "
            f"essential for distance- and margin-based models such as Logistic Regression and SVM."
        ),
        (
            f"All top-5 correlated features ({', '.join(top5_features.index)}) show negative correlation "
            f"with target (r between {top5_features.min():.3f} and {top5_features.max():.3f}), meaning "
            f"larger values of worst concave points, perimeter, radius, and area are strongly "
            f"associated with Malignant tumors (class 0)."
        ),
    ]

    print("\n10. Meaningful data-supported observations:")
    for idx, obs in enumerate(observations, start=1):
        print(f"    Observation {idx}: {obs}")

    print(f"\nSaved EDA figures to: {FIGURES_DIR}")

    return {
        "n_samples": int(df.shape[0]),
        "n_features": len(feature_names),
        "class_counts": {str(int(k)): int(v) for k, v in class_counts.items()},
        "total_missing_values": total_missing,
        "duplicate_rows": duplicate_rows,
        "duplicate_feature_vectors": feature_duplicates,
        "duplicate_policy": duplicate_policy,
        "top5_informative_features": {feat: round(float(val), 4) for feat, val in top5_features.items()},
        "observations": observations,
        "figures": [str(class_dist_path.name), str(heatmap_path.name), str(top5_path.name)],
    }


def run_cross_validation(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> Tuple[pd.DataFrame, Dict[str, Any], str]:
    """Task 3: Run 5-fold StratifiedKFold CV on training data and select final model."""
    print("\n" + "=" * 80)
    print("TASK 3: MODEL DEVELOPMENT AND 5-FOLD STRATIFIED CROSS-VALIDATION")
    print("=" * 80)

    pipelines = build_model_pipelines(random_state=RANDOM_STATE)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    scoring = {
        "accuracy": "accuracy",
        "precision_macro": make_scorer(precision_score, average="macro", zero_division=0),
        "recall_macro": make_scorer(recall_score, average="macro", zero_division=0),
        "f1_macro": make_scorer(f1_score, average="macro", zero_division=0),
        "malignant_precision": make_scorer(precision_score, pos_label=0, zero_division=0),
        "malignant_recall": make_scorer(recall_score, pos_label=0, zero_division=0),
        "malignant_f1": make_scorer(f1_score, pos_label=0, zero_division=0),
    }

    rows: List[Dict[str, Any]] = []
    detailed_cv: Dict[str, Any] = {}

    for model_name, pipeline in pipelines.items():
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            return_train_score=False,
        )

        row = {"model": model_name}
        model_detail: Dict[str, Any] = {}
        for metric_key in scoring:
            vals = scores[f"test_{metric_key}"]
            mean_val = float(np.mean(vals))
            std_val = float(np.std(vals))
            row[f"{metric_key}_mean"] = mean_val
            row[f"{metric_key}_std"] = std_val
            model_detail[metric_key] = {
                "mean": round(mean_val, 4),
                "std": round(std_val, 4),
                "folds": [round(float(v), 4) for v in vals],
            }
        rows.append(row)
        detailed_cv[model_name] = model_detail

    cv_df = pd.DataFrame(rows)

    print("\n5-Fold Stratified Cross-Validation Results (Training Set Only, n = 455):")
    display_cols = [
        "model",
        "accuracy_mean",
        "malignant_recall_mean",
        "malignant_f1_mean",
        "malignant_precision_mean",
        "f1_macro_mean",
    ]
    print(cv_df[display_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Save CV table
    cv_csv_path = METRICS_DIR / "cv_comparison.csv"
    cv_df.to_csv(cv_csv_path, index=False)

    # Plot CV model comparison
    fig, ax = plt.subplots(figsize=(10, 5.5))
    melted = cv_df.melt(
        id_vars="model",
        value_vars=["accuracy_mean", "malignant_recall_mean", "malignant_f1_mean", "f1_macro_mean"],
        var_name="Metric",
        value_name="Mean Score",
    )
    metric_labels = {
        "accuracy_mean": "Accuracy",
        "malignant_recall_mean": "Malignant Recall (Class 0)",
        "malignant_f1_mean": "Malignant F1 (Class 0)",
        "f1_macro_mean": "Macro F1",
    }
    melted["Metric"] = melted["Metric"].map(metric_labels)
    sns.barplot(data=melted, x="model", y="Mean Score", hue="Metric", palette="Set2", ax=ax)
    ax.set_title("5-Fold Stratified CV Comparison (Training Set)", fontsize=14, fontweight="bold", pad=32)
    ax.set_xlabel("Model", fontsize=12)
    ax.set_ylabel("Mean Cross-Validation Score", fontsize=12)
    ax.set_ylim(0, 1.08)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.09),
        ncol=4,
        frameon=True,
        fontsize=9,
    )
    fig.tight_layout()
    cv_fig_path = FIGURES_DIR / "cv_model_comparison.png"
    fig.savefig(cv_fig_path, dpi=200)
    plt.close(fig)

    # Model selection: rank candidate ML models (exclude Dummy baseline) primarily by
    # malignant recall (cost of missed cancer), then malignant F1, then macro F1 / accuracy.
    candidates = cv_df[cv_df["model"] != "Dummy Classifier"].sort_values(
        by=["malignant_recall_mean", "malignant_f1_mean", "f1_macro_mean", "accuracy_mean"],
        ascending=False,
    )
    selected_model_name = str(candidates.iloc[0]["model"])
    selected_row = candidates.iloc[0]

    print(
        f"\nSelected Final Model: {selected_model_name}\n"
        f"Selection Criteria: Prioritized Malignant-Class Recall ({selected_row['malignant_recall_mean']:.4f}) "
        f"and Malignant F1 ({selected_row['malignant_f1_mean']:.4f}) alongside Macro F1 "
        f"({selected_row['f1_macro_mean']:.4f}) and Accuracy ({selected_row['accuracy_mean']:.4f}), "
        f"rather than accuracy alone."
    )

    return cv_df, detailed_cv, selected_model_name


def evaluate_on_test_set(
    selected_model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Tuple[Any, Dict[str, Any]]:
    """Task 4: Fit selected pipeline on full training data and evaluate once on test set."""
    print("\n" + "=" * 80)
    print("TASK 4: HELD-OUT TEST EVALUATION AND ERROR ANALYSIS")
    print("=" * 80)

    pipelines = build_model_pipelines(random_state=RANDOM_STATE)
    final_pipeline = pipelines[selected_model_name]
    final_pipeline.fit(X_train, y_train)

    y_pred = final_pipeline.predict(X_test)
    y_proba = final_pipeline.predict_proba(X_test)

    # Confusion matrix with explicit label ordering: row/col 0 = Malignant, 1 = Benign
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn_or_tp_mal = int(cm[0, 0])  # Actual Malignant, Predicted Malignant
    fn_malignant_missed = int(cm[0, 1])  # Actual Malignant, Predicted Benign
    fp_benign_alarm = int(cm[1, 0])  # Actual Benign, Predicted Malignant
    tn_benign_correct = int(cm[1, 1])  # Actual Benign, Predicted Benign

    accuracy = float(accuracy_score(y_test, y_pred))
    precision_weighted = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
    recall_weighted = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
    f1_weighted = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

    precision_macro = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    recall_macro = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))

    malignant_precision = float(precision_score(y_test, y_pred, pos_label=0, zero_division=0))
    malignant_recall = float(recall_score(y_test, y_pred, pos_label=0, zero_division=0))
    malignant_f1 = float(f1_score(y_test, y_pred, pos_label=0, zero_division=0))

    benign_precision = float(precision_score(y_test, y_pred, pos_label=1, zero_division=0))
    benign_recall = float(recall_score(y_test, y_pred, pos_label=1, zero_division=0))
    benign_f1 = float(f1_score(y_test, y_pred, pos_label=1, zero_division=0))

    print(f"\nHeld-Out Test Metrics ({selected_model_name}, n = {len(y_test)}):")
    print(f"  Accuracy                     : {accuracy:.4f}")
    print(f"  Precision (Weighted / Macro) : {precision_weighted:.4f} / {precision_macro:.4f}")
    print(f"  Recall    (Weighted / Macro) : {recall_weighted:.4f} / {recall_macro:.4f}")
    print(f"  F1-Score  (Weighted / Macro) : {f1_weighted:.4f} / {f1_macro:.4f}")
    print(f"  Malignant Precision (Class 0): {malignant_precision:.4f}")
    print(f"  Malignant Recall    (Class 0): {malignant_recall:.4f}")
    print(f"  Malignant F1-Score  (Class 0): {malignant_f1:.4f}")
    print(f"  Benign Recall       (Class 1): {benign_recall:.4f}")
    print(f"  Malignant cases missed (FN)  : {fn_malignant_missed} out of {tn_or_tp_mal + fn_malignant_missed}")
    print(f"  Benign false alarms    (FP)  : {fp_benign_alarm} out of {fp_benign_alarm + tn_benign_correct}")

    print("\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Malignant (0)", "Benign (1)"], digits=4))

    print("Confusion Matrix (Rows = Actual, Columns = Predicted):")
    cm_df = pd.DataFrame(
        cm,
        index=["Actual: Malignant (0)", "Actual: Benign (1)"],
        columns=["Predicted: Malignant (0)", "Predicted: Benign (1)"],
    )
    print(cm_df)

    # Misclassified test cases for transparent error analysis
    misclassified_records: List[Dict[str, Any]] = []
    for pos, (sample_idx, actual_val, pred_val) in enumerate(zip(X_test.index, y_test.values, y_pred)):
        if int(actual_val) != int(pred_val):
            misclassified_records.append(
                {
                    "dataset_index": int(sample_idx),
                    "actual_class": int(actual_val),
                    "actual_label": TARGET_LABELS[int(actual_val)],
                    "predicted_class": int(pred_val),
                    "predicted_label": TARGET_LABELS[int(pred_val)],
                    "prob_malignant": round(float(y_proba[pos, 0]), 4),
                    "prob_benign": round(float(y_proba[pos, 1]), 4),
                }
            )

    print(f"\nMisclassified Held-Out Test Cases ({len(misclassified_records)} total):")
    for rec in misclassified_records:
        print(
            f"  - Sample index {rec['dataset_index']}: Actual={rec['actual_label']} ({rec['actual_class']}), "
            f"Predicted={rec['predicted_label']} ({rec['predicted_class']}), "
            f"P(Malignant)={rec['prob_malignant']:.4f}, P(Benign)={rec['prob_benign']:.4f}"
        )

    print("\nError Analysis Summary (Educational Context Only — Not for Clinical Use):")
    print(
        f"  - False Negative (missed malignancy): Actual Malignant (0) predicted as Benign (1). "
        f"Held-out count = {fn_malignant_missed}. Clinically dangerous because delayed treatment allows progression."
    )
    print(
        f"  - False Positive (benign false alarm): Actual Benign (1) predicted as Malignant (0). "
        f"Held-out count = {fp_benign_alarm}. Triggers follow-up testing/biopsy and patient anxiety, "
        f"which is less severe than missing cancer."
    )
    print(
        "  - Optimizing for malignant recall (e.g., lowering the probability threshold required to flag "
        "Malignant) reduces missed cancers but typically increases benign false alarms (lower benign specificity). "
        "Monitor this trade-off via Precision-Recall curves, ROC curves, confusion matrices across thresholds, "
        "and probability calibration."
    )

    # Plot labeled confusion matrix
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=True,
        xticklabels=["Malignant (0)", "Benign (1)"],
        yticklabels=["Malignant (0)", "Benign (1)"],
        annot_kws={"size": 14, "weight": "bold"},
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {selected_model_name} (Test Set, n = {len(y_test)})", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Class", fontsize=12)
    ax.set_ylabel("Actual Class", fontsize=12)
    fig.tight_layout()
    cm_fig_path = FIGURES_DIR / "confusion_matrix.png"
    fig.savefig(cm_fig_path, dpi=200)
    plt.close(fig)

    test_metrics = {
        "selected_model": selected_model_name,
        "test_samples": int(len(y_test)),
        "accuracy": round(accuracy, 4),
        "precision_weighted": round(precision_weighted, 4),
        "recall_weighted": round(recall_weighted, 4),
        "f1_weighted": round(f1_weighted, 4),
        "precision_macro": round(precision_macro, 4),
        "recall_macro": round(recall_macro, 4),
        "f1_macro": round(f1_macro, 4),
        "malignant_class_0": {
            "precision": round(malignant_precision, 4),
            "recall": round(malignant_recall, 4),
            "f1": round(malignant_f1, 4),
            "support": int(tn_or_tp_mal + fn_malignant_missed),
        },
        "benign_class_1": {
            "precision": round(benign_precision, 4),
            "recall": round(benign_recall, 4),
            "f1": round(benign_f1, 4),
            "support": int(fp_benign_alarm + tn_benign_correct),
        },
        "confusion_matrix": {
            "labels": ["Malignant (0)", "Benign (1)"],
            "matrix": cm.tolist(),
            "malignant_correctly_predicted_malignant": tn_or_tp_mal,
            "malignant_incorrectly_predicted_benign_FN": fn_malignant_missed,
            "benign_incorrectly_predicted_malignant_FP": fp_benign_alarm,
            "benign_correctly_predicted_benign": tn_benign_correct,
        },
        "misclassified_cases": misclassified_records,
    }

    return final_pipeline, test_metrics


def main() -> None:
    ensure_output_directories()

    # Load dataset
    df, feature_names, target_labels = load_breast_cancer_dataframe()

    # Task 1: EDA
    eda_summary = run_exploratory_data_analysis(df, feature_names, target_labels)

    # Task 2: Preprocessing & Stratified 80/20 Split
    print("\n" + "=" * 80)
    print("TASK 2: PREPROCESSING AND STRATIFIED TRAIN-TEST SPLIT")
    print("=" * 80)
    X_train, X_test, y_train, y_test = split_features_and_target(df, feature_names)
    print(f"Training set shape: {X_train.shape} (80%)")
    print(f"Test set shape    : {X_test.shape} (20% — held out until final evaluation)")
    print("Training target counts:", y_train.value_counts().sort_index().to_dict())
    print("Test target counts    :", y_test.value_counts().sort_index().to_dict())

    # Task 3: Cross-Validation (Training set only)
    _, cv_details, selected_model_name = run_cross_validation(X_train, y_train)

    # Task 4: Held-Out Test Evaluation & Error Analysis
    final_pipeline, test_metrics = evaluate_on_test_set(
        selected_model_name, X_train, y_train, X_test, y_test
    )

    # Task 5: Save complete pipeline using joblib
    print("\n" + "=" * 80)
    print("TASK 5: MODEL SERIALIZATION")
    print("=" * 80)
    joblib.dump(final_pipeline, MODEL_PATH)
    print(f"Saved complete preprocessing + classifier pipeline to: {MODEL_PATH}")

    # Persist structured metrics summary
    summary = {
        "disclaimer": (
            "Educational machine learning classification project on the Scikit-learn Breast Cancer "
            "Wisconsin dataset. Not a clinically validated diagnostic tool."
        ),
        "split": {
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "stratified": True,
            "random_state": RANDOM_STATE,
            "train_class_counts": {str(int(k)): int(v) for k, v in y_train.value_counts().sort_index().items()},
            "test_class_counts": {str(int(k)): int(v) for k, v in y_test.value_counts().sort_index().items()},
        },
        "eda": eda_summary,
        "cross_validation": cv_details,
        "test_evaluation": test_metrics,
        "model_artifact": str(MODEL_PATH.relative_to(PROJECT_ROOT)),
    }
    metrics_json_path = METRICS_DIR / "metrics_summary.json"
    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved evaluation metrics summary to: {metrics_json_path}")


if __name__ == "__main__":
    main()

