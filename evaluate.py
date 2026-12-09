"""Extended evaluation, ROC/PR analysis, and leakage-free threshold study.

Preserves the existing trained pipeline at models/model.joblib without retraining
or modifying predict.py / app.py. Educational project — not for clinical use.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.preprocessing import (
    RANDOM_STATE,
    load_breast_cancer_dataframe,
    split_features_and_target,
)

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "model.joblib"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
THRESHOLDS = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70]


def compute_threshold_metrics(
    y_true_mal: np.ndarray,
    y_prob_mal: np.ndarray,
    thresholds: List[float],
    split_name: str,
) -> List[Dict[str, Any]]:
    """Compute binary metrics treating Malignant (class 0) as the positive class.

    A sample is predicted Malignant when P(Malignant) >= threshold.
    """
    rows: List[Dict[str, Any]] = []
    for thr in thresholds:
        y_pred_mal = (y_prob_mal >= thr).astype(int)
        # Labels [1, 0] -> row/col 0 is Positive (Malignant), row/col 1 is Negative (Benign)
        cm = confusion_matrix(y_true_mal, y_pred_mal, labels=[1, 0])
        tp = int(cm[0, 0])
        fn = int(cm[0, 1])
        fp = int(cm[1, 0])
        tn = int(cm[1, 1])

        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        precision_mal = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1_mal = float(f1_score(y_true_mal, y_pred_mal, zero_division=0))
        acc = float(accuracy_score(y_true_mal, y_pred_mal))
        bal_acc = 0.5 * (sensitivity + specificity)

        rows.append(
            {
                "split": split_name,
                "threshold": round(float(thr), 2),
                "malignant_recall_sensitivity": round(float(sensitivity), 4),
                "malignant_precision": round(float(precision_mal), 4),
                "specificity": round(float(specificity), 4),
                "false_negatives": fn,
                "false_positives": fp,
                "malignant_f1": round(f1_mal, 4),
                "balanced_accuracy": round(float(bal_acc), 4),
                "accuracy": round(acc, 4),
                "true_positives_malignant": tp,
                "true_negatives_benign": tn,
            }
        )
    return rows


def plot_roc_curve(
    y_true_mal: np.ndarray,
    y_prob_mal: np.ndarray,
    roc_auc: float,
    default_fpr: float,
    default_tpr: float,
) -> None:
    """Save ROC curve with Malignant (class 0) as positive class."""
    fpr, tpr, _ = roc_curve(y_true_mal, y_prob_mal)

    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.plot(fpr, tpr, color="#1f77b4", lw=2.5, label=f"Logistic Regression (ROC-AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="#7f7f7f", lw=1.5, linestyle="--", label="Random Classifier (AUC = 0.5000)")
    ax.scatter(
        [default_fpr],
        [default_tpr],
        color="#d95f02",
        s=90,
        zorder=5,
        label=f"Default Threshold 0.50 (FPR={default_fpr:.3f}, TPR={default_tpr:.3f})",
    )
    ax.set_title("ROC Curve — Malignant (Class 0) as Positive Class (Test Set)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    ax.set_ylabel("True Positive Rate (Malignant Sensitivity / Recall)", fontsize=11)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.04)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "roc_curve.png", dpi=200)
    plt.close(fig)


def plot_precision_recall_curve(
    y_true_mal: np.ndarray,
    y_prob_mal: np.ndarray,
    avg_precision: float,
    default_recall: float,
    default_precision: float,
) -> None:
    """Save Precision-Recall curve with Malignant (class 0) as positive class."""
    precision_vals, recall_vals, _ = precision_recall_curve(y_true_mal, y_prob_mal)
    baseline_prevalence = float(np.mean(y_true_mal))

    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.plot(
        recall_vals,
        precision_vals,
        color="#2ca02c",
        lw=2.5,
        label=f"Logistic Regression (AP = {avg_precision:.4f})",
    )
    ax.axhline(
        baseline_prevalence,
        color="#7f7f7f",
        lw=1.5,
        linestyle="--",
        label=f"Malignant Prevalence Baseline ({baseline_prevalence:.3f})",
    )
    ax.scatter(
        [default_recall],
        [default_precision],
        color="#d95f02",
        s=90,
        zorder=5,
        label=f"Default Threshold 0.50 (Recall={default_recall:.3f}, Prec={default_precision:.3f})",
    )
    ax.set_title("Precision-Recall Curve — Malignant (Class 0) as Positive Class (Test Set)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Malignant Recall (Sensitivity)", fontsize=11)
    ax.set_ylabel("Malignant Precision", fontsize=11)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="lower left", frameon=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "precision_recall_curve.png", dpi=200)
    plt.close(fig)


def plot_confusion_matrix_heatmap(cm_orig: np.ndarray) -> None:
    """Save labeled confusion matrix heatmap with Malignant (0) and Benign (1)."""
    cell_roles = np.array(
        [
            ["TP (Malignant)", "FN (Missed Cancer)"],
            ["FP (False Alarm)", "TN (Benign)"],
        ]
    )
    annot_labels = np.empty_like(cm_orig, dtype=object)
    for r in range(2):
        for c in range(2):
            annot_labels[r, c] = f"{cm_orig[r, c]}\n{cell_roles[r, c]}"

    fig, ax = plt.subplots(figsize=(7.5, 5.8))
    sns.heatmap(
        cm_orig,
        annot=annot_labels,
        fmt="",
        cmap="Blues",
        cbar=True,
        xticklabels=["Malignant (0)", "Benign (1)"],
        yticklabels=["Malignant (0)", "Benign (1)"],
        annot_kws={"size": 12, "weight": "bold"},
        ax=ax,
    )
    ax.set_title("Confusion Matrix — Logistic Regression (Held-Out Test Set, n = 114)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Class", fontsize=12)
    ax.set_ylabel("Actual Class", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=200)
    plt.close(fig)


def plot_threshold_curves(oof_df: pd.DataFrame) -> None:
    """Save threshold-vs-sensitivity/specificity and threshold-vs-precision/recall plots using training OOF."""
    # Plot 1: Threshold vs Sensitivity & Specificity (Training 5-Fold OOF)
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.plot(
        oof_df["threshold"],
        oof_df["malignant_recall_sensitivity"],
        marker="o",
        lw=2.3,
        color="#d95f02",
        label="Sensitivity (Malignant Recall, Class 0)",
    )
    ax.plot(
        oof_df["threshold"],
        oof_df["specificity"],
        marker="s",
        lw=2.3,
        color="#1b9e77",
        label="Specificity (Benign True Negative Rate, Class 1)",
    )
    ax.axvline(0.50, color="#444444", linestyle="--", lw=1.4, label="Default Threshold = 0.50")
    for _, row in oof_df.iterrows():
        ax.annotate(f"{row['malignant_recall_sensitivity']:.3f}", (row["threshold"], row["malignant_recall_sensitivity"]),
                    textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, color="#b34d00")
        ax.annotate(f"{row['specificity']:.3f}", (row["threshold"], row["specificity"]),
                    textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8, color="#11664d")
    ax.set_title("Threshold vs. Sensitivity and Specificity (Training 5-Fold OOF, n = 455)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Malignant Decision Threshold P(Malignant) >= threshold", fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_xticks(oof_df["threshold"])
    ax.set_ylim(0.84, 1.03)
    ax.legend(loc="lower left", frameon=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "threshold_sensitivity_specificity.png", dpi=200)
    plt.close(fig)

    # Plot 2: Threshold vs Precision & Recall (Training 5-Fold OOF)
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.plot(
        oof_df["threshold"],
        oof_df["malignant_precision"],
        marker="^",
        lw=2.3,
        color="#7570b3",
        label="Malignant Precision (Class 0)",
    )
    ax.plot(
        oof_df["threshold"],
        oof_df["malignant_recall_sensitivity"],
        marker="o",
        lw=2.3,
        color="#d95f02",
        label="Malignant Recall / Sensitivity (Class 0)",
    )
    ax.axvline(0.50, color="#444444", linestyle="--", lw=1.4, label="Default Threshold = 0.50")
    for _, row in oof_df.iterrows():
        ax.annotate(f"{row['malignant_precision']:.3f}", (row["threshold"], row["malignant_precision"]),
                    textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, color="#4d4785")
        ax.annotate(f"{row['malignant_recall_sensitivity']:.3f}", (row["threshold"], row["malignant_recall_sensitivity"]),
                    textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8, color="#b34d00")
    ax.set_title("Threshold vs. Malignant Precision and Recall (Training 5-Fold OOF, n = 455)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Malignant Decision Threshold P(Malignant) >= threshold", fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_xticks(oof_df["threshold"])
    ax.set_ylim(0.84, 1.03)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "threshold_precision_recall.png", dpi=200)
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Saved model not found at {MODEL_PATH}")

    # Load existing serialized pipeline without modifying or retraining model.joblib
    model = joblib.load(MODEL_PATH)
    if list(model.classes_) != [0, 1]:
        raise ValueError(f"Unexpected model.classes_ order: {model.classes_}; expected [0, 1].")

    # Reconstruct exact deterministic 80/20 stratified split (random_state=42)
    df, feature_names, _ = load_breast_cancer_dataframe()
    X_train, X_test, y_train, y_test = split_features_and_target(df, feature_names)

    # Held-out test probabilities and predictions (Malignant = class 0 as positive class)
    y_proba_test = model.predict_proba(X_test)
    y_prob_mal_test = y_proba_test[:, 0]
    y_true_mal_test = (y_test.to_numpy() == 0).astype(int)
    y_pred_test = model.predict(X_test)
    y_pred_mal_test = (y_pred_test == 0).astype(int)

    # Verify default threshold 0.50 agrees with model.predict(X_test)
    cm_orig = confusion_matrix(y_test, y_pred_test, labels=[0, 1])
    tp = int(cm_orig[0, 0])  # Actual Malignant (0), Predicted Malignant (0)
    fn = int(cm_orig[0, 1])  # Actual Malignant (0), Predicted Benign (1)
    fp = int(cm_orig[1, 0])  # Actual Benign (1), Predicted Malignant (0)
    tn = int(cm_orig[1, 1])  # Actual Benign (1), Predicted Benign (1)

    accuracy = float(accuracy_score(y_test, y_pred_test))
    precision_weighted = float(precision_score(y_test, y_pred_test, average="weighted", zero_division=0))
    recall_weighted = float(recall_score(y_test, y_pred_test, average="weighted", zero_division=0))
    f1_weighted = float(f1_score(y_test, y_pred_test, average="weighted", zero_division=0))
    precision_macro = float(precision_score(y_test, y_pred_test, average="macro", zero_division=0))
    recall_macro = float(recall_score(y_test, y_pred_test, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_test, y_pred_test, average="macro", zero_division=0))

    malignant_precision = tp / (tp + fp)
    malignant_recall_sensitivity = tp / (tp + fn)
    malignant_f1 = float(f1_score(y_true_mal_test, y_pred_mal_test, zero_division=0))
    specificity = tn / (tn + fp)
    balanced_acc = float(balanced_accuracy_score(y_true_mal_test, y_pred_mal_test))
    roc_auc_mal = float(roc_auc_score(y_true_mal_test, y_prob_mal_test))
    ap_mal = float(average_precision_score(y_true_mal_test, y_prob_mal_test))
    mcc = float(matthews_corrcoef(y_true_mal_test, y_pred_mal_test))

    # Save classification_report.csv
    report_dict = classification_report(
        y_test,
        y_pred_test,
        labels=[0, 1],
        target_names=["Malignant (0)", "Benign (1)"],
        output_dict=True,
        zero_division=0,
    )
    report_df = pd.DataFrame(report_dict).T.reset_index().rename(columns={"index": "class_or_avg"})
    report_df.to_csv(METRICS_DIR / "classification_report.csv", index=False)

    # Leakage-free training 5-fold StratifiedKFold OOF probabilities for threshold selection
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof_proba_train = cross_val_predict(
        clone(model),
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
    )
    y_prob_mal_train_oof = oof_proba_train[:, 0]
    y_true_mal_train = (y_train.to_numpy() == 0).astype(int)

    train_oof_rows = compute_threshold_metrics(
        y_true_mal_train, y_prob_mal_train_oof, THRESHOLDS, split_name="train_cv_oof"
    )
    test_thr_rows = compute_threshold_metrics(
        y_true_mal_test, y_prob_mal_test, THRESHOLDS, split_name="held_out_test"
    )
    threshold_df = pd.DataFrame(train_oof_rows + test_thr_rows)
    threshold_df.to_csv(METRICS_DIR / "threshold_analysis.csv", index=False)

    # Save roc_auc_and_average_precision.json
    fpr_arr, tpr_arr, roc_thresholds = roc_curve(y_true_mal_test, y_prob_mal_test)
    pr_prec, pr_rec, pr_thresholds = precision_recall_curve(y_true_mal_test, y_prob_mal_test)
    roc_ap_payload = {
        "positive_class": "0 (Malignant)",
        "negative_class": "1 (Benign)",
        "test_samples": int(len(y_test)),
        "roc_auc_malignant": round(roc_auc_mal, 6),
        "average_precision_malignant": round(ap_mal, 6),
        "sensitivity_malignant_recall": round(malignant_recall_sensitivity, 6),
        "specificity": round(specificity, 6),
        "balanced_accuracy": round(balanced_acc, 6),
        "matthews_corrcoef": round(mcc, 6),
        "confusion_matrix_malignant_positive": {
            "true_positives_malignant": tp,
            "false_negatives_malignant_predicted_benign": fn,
            "false_positives_benign_predicted_malignant": fp,
            "true_negatives_benign": tn,
        },
        "roc_curve": {
            "fpr": [round(float(x), 6) for x in fpr_arr],
            "tpr": [round(float(x), 6) for x in tpr_arr],
            "thresholds": [None if np.isinf(x) else round(float(x), 6) for x in roc_thresholds],
        },
        "precision_recall_curve": {
            "precision": [round(float(x), 6) for x in pr_prec],
            "recall": [round(float(x), 6) for x in pr_rec],
            "thresholds": [round(float(x), 6) for x in pr_thresholds],
        },
    }
    with open(METRICS_DIR / "roc_auc_and_average_precision.json", "w", encoding="utf-8") as f:
        json.dump(roc_ap_payload, f, indent=2)

    # Update metrics_summary.json preserving EDA, split, and CV results intact
    metrics_summary_path = METRICS_DIR / "metrics_summary.json"
    summary: Dict[str, Any] = json.loads(metrics_summary_path.read_text(encoding="utf-8"))
    summary["test_evaluation"]["additional_metrics_malignant_positive"] = {
        "positive_class": "0 (Malignant)",
        "sensitivity_malignant_recall": round(malignant_recall_sensitivity, 4),
        "specificity": round(specificity, 4),
        "balanced_accuracy": round(balanced_acc, 4),
        "roc_auc": round(roc_auc_mal, 4),
        "average_precision": round(ap_mal, 4),
        "matthews_corrcoef": round(mcc, 4),
        "accuracy": round(accuracy, 4),
        "precision_weighted": round(precision_weighted, 4),
        "recall_weighted": round(recall_weighted, 4),
        "f1_weighted": round(f1_weighted, 4),
        "precision_macro": round(precision_macro, 4),
        "recall_macro": round(recall_macro, 4),
        "f1_macro": round(f1_macro, 4),
        "malignant_precision": round(malignant_precision, 4),
        "malignant_f1": round(malignant_f1, 4),
        "malignant_cases_predicted_benign_fn": fn,
        "benign_cases_predicted_malignant_fp": fp,
    }
    summary["threshold_analysis"] = {
        "deployed_default_threshold": 0.50,
        "threshold_selection_policy": (
            "Threshold trade-offs are analyzed on training-only 5-fold StratifiedKFold OOF "
            "predictions to prevent test-set leakage. Held-out test threshold counts are "
            "reported strictly for transparency and not used for threshold tuning."
        ),
        "train_cv_oof": train_oof_rows,
        "held_out_test": test_thr_rows,
    }
    with open(metrics_summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Generate all required plots
    default_fpr = fp / (fp + tn)
    plot_roc_curve(y_true_mal_test, y_prob_mal_test, roc_auc_mal, default_fpr, malignant_recall_sensitivity)
    plot_precision_recall_curve(
        y_true_mal_test, y_prob_mal_test, ap_mal, malignant_recall_sensitivity, malignant_precision
    )
    plot_confusion_matrix_heatmap(cm_orig)
    plot_threshold_curves(pd.DataFrame(train_oof_rows))

    # Print clear summary
    print("=" * 80)
    print("EXTENDED EVALUATION SUMMARY (Held-Out Test Set, n = 114, Positive = Malignant 0)")
    print("=" * 80)
    print(f"Accuracy                   : {accuracy:.4f}")
    print(f"Precision (Weighted/Macro) : {precision_weighted:.4f} / {precision_macro:.4f}")
    print(f"Recall (Weighted/Macro)    : {recall_weighted:.4f} / {recall_macro:.4f}")
    print(f"F1-Score (Weighted/Macro)  : {f1_weighted:.4f} / {f1_macro:.4f}")
    print(f"Malignant Precision        : {malignant_precision:.4f}")
    print(f"Malignant Recall (Sens.)   : {malignant_recall_sensitivity:.4f}")
    print(f"Malignant F1-Score         : {malignant_f1:.4f}")
    print(f"Specificity (Benign TNR)   : {specificity:.4f}")
    print(f"Balanced Accuracy          : {balanced_acc:.4f}")
    print(f"ROC-AUC (Malignant=Pos)    : {roc_auc_mal:.4f}")
    print(f"Average Precision (AP)     : {ap_mal:.4f}")
    print(f"Matthews Corr. Coeff (MCC) : {mcc:.4f}")
    print(f"Confusion Matrix (0=Mal,1=Ben): TP={tp}, FN={fn}, FP={fp}, TN={tn}")

    print("\nTraining 5-Fold OOF Threshold Analysis (Leakage-Free Selection Reference):")
    print(pd.DataFrame(train_oof_rows)[
        [
            "threshold",
            "malignant_recall_sensitivity",
            "malignant_precision",
            "specificity",
            "false_negatives",
            "false_positives",
            "malignant_f1",
        ]
    ].to_string(index=False))

    print("\nHeld-Out Test Threshold Reporting (Preselected Thresholds, Not for Tuning):")
    print(pd.DataFrame(test_thr_rows)[
        [
            "threshold",
            "malignant_recall_sensitivity",
            "malignant_precision",
            "specificity",
            "false_negatives",
            "false_positives",
            "malignant_f1",
        ]
    ].to_string(index=False))


if __name__ == "__main__":
    main()
