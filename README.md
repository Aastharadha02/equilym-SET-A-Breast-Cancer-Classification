# Breast Cancer Classification Using Machine Learning

> **Educational Disclaimer:** This project is an educational binary classification exercise built for the Equilym AI/ML Campus Recruitment assessment. It is **not** a clinically validated diagnostic tool and must **not** be used for medical decision-making.

---

## 1. Project Introduction

This repository implements an end-to-end, reproducible, leakage-safe machine learning system to classify breast tissue measurements from digitized fine-needle aspirate (FNA) images as **Malignant (`0`)** or **Benign (`1`)**. The workflow covers exploratory data analysis (EDA), stratified splitting, Scikit-learn `Pipeline`-encapsulated preprocessing, 5-fold stratified cross-validation, held-out test evaluation, error analysis, Joblib model serialization, CLI inference (`predict.py`), and a FastAPI prediction service (`app.py`).

## 2. Problem Statement

Given 30 continuous numerical measurements computed from digitized cell nuclei (radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, and fractal dimension — each measured as mean, standard error, and worst/largest value), predict whether a sample belongs to:

- **Class `0`:** Malignant
- **Class `1`:** Benign

In medical screening contexts, missing a malignant case (a false negative) carries a much higher clinical cost than flagging a benign case for follow-up review (a false positive). Therefore, model comparison and evaluation emphasize **malignant-class recall** and **malignant F1-score** alongside overall accuracy.

## 3. Dataset Description

- **Source:** Official Scikit-learn `sklearn.datasets.load_breast_cancer()` (Breast Cancer Wisconsin Diagnostic dataset)
- **Total samples:** 569
- **Numerical features:** 30 (`float64`, original Scikit-learn feature names preserved)
- **Classes:** 2
  - `0` = Malignant: **212 samples** (37.26%)
  - `1` = Benign: **357 samples** (62.74%)
- **Missing values:** 0
- **Duplicate rows:** 0

## 4. Technology Stack

- **Language:** Python 3.10+ (verified on Python 3.14.6)
- **Data & Numerics:** NumPy, Pandas
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning & Serialization:** Scikit-learn, Joblib
- **Inference API (Bonus):** FastAPI, Pydantic, Uvicorn

## 5. Project Structure

```text
├── data/
│   └── README.md                         # Dataset source documentation
├── models/
│   └── model.joblib                      # Serialized StandardScaler + Logistic Regression pipeline
├── outputs/
│   ├── figures/
│   │   ├── class_distribution.png              # Target class count plot
│   │   ├── correlation_heatmap.png             # 30x30 Pearson correlation matrix
│   │   ├── top5_informative_features.png       # Boxplots for top 5 correlated features
│   │   ├── cv_model_comparison.png             # 5-fold CV score comparison
│   │   ├── confusion_matrix.png                # Held-out test confusion matrix
│   │   ├── roc_curve.png                       # ROC curve (Malignant class 0 positive)
│   │   ├── precision_recall_curve.png          # PR curve (Malignant class 0 positive)
│   │   ├── threshold_sensitivity_specificity.png # Threshold vs sensitivity/specificity (OOF)
│   │   └── threshold_precision_recall.png      # Threshold vs precision/recall (OOF)
│   └── metrics/
│       ├── classification_report.csv           # Per-class & averaged held-out metrics
│       ├── cv_comparison.csv                   # Cross-validation summary table
│       ├── metrics_summary.json                # Complete EDA, CV, test & threshold metrics
│       ├── roc_auc_and_average_precision.json  # ROC-AUC, AP, MCC & curve coordinates
│       └── threshold_analysis.csv              # Threshold sweep (train_cv_oof & held_out_test)
├── src/
│   ├── __init__.py
│   └── preprocessing.py                        # Data loading, stratified split, pipelines, validation
├── train.py                                    # EDA, CV, model selection, test eval, serialization
├── evaluate.py                                 # Extended metrics, ROC/PR & threshold analysis
├── predict.py                                  # CLI prediction script with strict input validation
├── app.py                                      # FastAPI inference service (/health, /predict)
├── sample_input.json                     # Valid 30-feature example payload (held-out benign sample)
├── requirements.txt                      # Python dependencies
├── .gitignore
└── README.md
```

## 6. Installation Instructions

1. Ensure Python 3.10 or higher is installed:
   ```bash
   python --version
   ```
2. (Optional, recommended) Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # Linux/macOS:
   source .venv/bin/activate
   ```
3. Install required packages:
   ```bash
   pip install -r requirements.txt
   ```

## 7. Data Exploration Findings

Running `python train.py` inspects the first 10 rows, dataset shape (`569 x 31`), column dtypes, `describe()` summary statistics, target encoding, missing values, and duplicate rows:

- **Missing values & duplicates:** 0 missing values and 0 exact duplicate rows (0 duplicate feature vectors). If duplicates were present in future data, they would first be audited to distinguish genuine repeated clinical measurements from data-entry duplication, and handled without sharing identical records across train/test splits.
- **Top 5 Informative Features** (ranked by absolute Pearson correlation with `target`):
  1. `worst concave points` (`r = -0.7936`)
  2. `worst perimeter` (`r = -0.7829`)
  3. `mean concave points` (`r = -0.7766`)
  4. `worst radius` (`r = -0.7765`)
  5. `mean perimeter` (`r = -0.7426`)
- **Key Data-Supported Observations:**
  1. **Moderate class imbalance:** Benign samples make up 62.74% (357/569) while Malignant samples make up 37.26% (212/569). A naive majority-class classifier achieves 62.64% CV accuracy while detecting 0% of malignant tumors.
  2. **Multicollinearity and wide scale disparities:** `mean radius` and `mean area` correlate at `r = 0.9874` (`worst radius` vs `worst area`: `r = 0.9840`), and feature means span from `0.0038` (`fractal dimension error`) to `880.58` (`worst area`), making feature standardization (`StandardScaler`) critical for Logistic Regression and SVM.
  3. **Directional separation:** All top-5 correlated features correlate negatively with `target` (`r` between `-0.794` and `-0.743`), showing that larger cell-nucleus perimeter, radius, and concave-point measurements strongly correspond to Malignant (`0`) cases.

Visualizations are saved to `outputs/figures/` (`class_distribution.png`, `correlation_heatmap.png`, `top5_informative_features.png`).

## 8. Preprocessing Methodology

Implemented in `src/preprocessing.py`:

1. Separate the 30 numerical input features `X` (preserving official Scikit-learn order) and target `y` (`0 = Malignant`, `1 = Benign`).
2. Split into **80% training (`455` samples: `170` malignant, `285` benign)** and **20% held-out testing (`114` samples: `42` malignant, `72` benign)** using `train_test_split(..., test_size=0.20, stratify=y, random_state=42)`.
3. Keep the test set completely untouched during exploratory correlation checks on model design, cross-validation, and model selection.
4. Encapsulate `StandardScaler()` inside `sklearn.pipeline.Pipeline` alongside each scaling-sensitive classifier so mean and variance parameters are fitted **only** on each training fold during CV and on `X_train` during final training — preventing data leakage.

## 9. Model Descriptions

Because the prompt leaves the two ML classifiers to the candidate's engineering choice, **Logistic Regression** and **Support Vector Machine (SVM)** were selected alongside the required **Dummy Classifier** baseline:

1. **Dummy Classifier (Baseline):** `DummyClassifier(strategy="most_frequent", random_state=42)`. Always predicts the majority class (`Benign`, `1`) to establish a floor showing why accuracy alone is misleading.
2. **Logistic Regression:** `Pipeline([("scaler", StandardScaler()), ("classifier", LogisticRegression(max_iter=1000, random_state=42))])`. A well-calibrated, interpretable linear classifier that outputs well-behaved class probabilities and handles correlated tabular features cleanly under L2 regularization.
3. **Support Vector Machine (SVM):** `Pipeline([("scaler", StandardScaler()), ("classifier", SVC(kernel="rbf", probability=True, random_state=42))])`. A non-linear RBF-kernel margin classifier capable of capturing curved decision boundaries after feature standardization.

## 10. Cross-Validation Results

Evaluated strictly on the training set (`n = 455`) using `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`:

| Model | Mean Accuracy | Mean Malignant Recall (Class 0) | Mean Malignant F1 (Class 0) | Mean Malignant Precision (Class 0) | Mean Macro F1 |
|---|---:|---:|---:|---:|---:|
| Dummy Classifier | 0.6264 | 0.0000 | 0.0000 | 0.0000 | 0.3851 |
| **Logistic Regression** | **0.9780** | **0.9647** | **0.9703** | **0.9770** | **0.9764** |
| Support Vector Machine | 0.9692 | 0.9529 | 0.9583 | 0.9649 | 0.9669 |

## 11. Final Evaluation Metrics (Held-Out Test Set)

After refitting the selected **Logistic Regression** pipeline on the full training set (`n = 455`), it was evaluated once on the held-out test set (`n = 114`):

- **Accuracy:** `0.9825` (112 / 114 correct)
- **Precision (Weighted / Macro):** `0.9825` / `0.9812`
- **Recall (Weighted / Macro):** `0.9825` / `0.9812`
- **F1-Score (Weighted / Macro):** `0.9825` / `0.9812`
- **Malignant Class (Label `0`):**
  - Precision: `0.9762`
  - **Malignant Recall:** `0.9762` (41 / 42 detected)
  - F1-Score: `0.9762`
- **Benign Class (Label `1`):**
  - Precision: `0.9861`
  - Recall: `0.9861` (71 / 72 detected)
  - F1-Score: `0.9861`
- **Malignant cases incorrectly predicted as Benign:** **1** out of 42

## 12. Confusion Matrix Interpretation

From `outputs/figures/confusion_matrix.png` (`n = 114`):

| | Predicted: Malignant (`0`) | Predicted: Benign (`1`) |
|---|---:|---:|
| **Actual: Malignant (`0`)** | **41** (Correctly detected malignancy) | **1** (Missed malignancy / False Negative) |
| **Actual: Benign (`1`)** | **1** (Benign false alarm / False Positive) | **71** (Correctly cleared benign) |

Observed misclassified test samples:
- **Sample index `73` (False Negative for malignancy):** Actual = `Malignant (0)`, Predicted = `Benign (1)` with `P(Malignant) = 0.0913`, `P(Benign) = 0.9087`.
- **Sample index `541` (False Positive for malignancy):** Actual = `Benign (1)`, Predicted = `Malignant (0)` with `P(Malignant) = 0.6341`, `P(Benign) = 0.3659`.

## 13. Error Analysis

- **What is a False Positive (in malignant screening)?** Predicting `Malignant (0)` when the true label is `Benign (1)` (sample index `541` above). This triggers a false alarm — additional imaging, follow-up biopsy, healthcare cost, and patient anxiety — but does not leave a cancer untreated.
- **What is a False Negative (in malignant screening)?** Predicting `Benign (1)` when the true label is `Malignant (0)` (sample index `73` above).
- **Why are False Negatives particularly dangerous?** A missed malignancy can delay diagnosis and treatment, allowing a tumor to progress and worsen patient prognosis.
- **Why is high overall accuracy insufficient in healthcare?** Because benign samples form ~62.7% of the dataset, even a trivial `DummyClassifier` reaches 62.64% accuracy while missing **100%** of cancers (`Malignant Recall = 0.0000`). Even at 95%+ accuracy, a model could concentrate errors on the minority malignant class unless class-specific recall is tracked.
- **Why is Malignant-class recall important?** Malignant recall (`TP_malignant / (TP_malignant + FN_malignant)`) directly measures the proportion of actual cancer cases successfully flagged by the system.
- **Special Reasoning — Does optimizing for malignant recall increase benign false alarms, and how should this trade-off be monitored?**
  - **Yes.** When you optimize for malignant recall (for example, by lowering the malignant probability decision threshold below `0.50`, or increasing class weight on class `0`), the classifier flags more borderline cases as malignant. While this reduces missed cancers (fewer false negatives), it generally increases benign false alarms (more false positives, lowering malignant precision and benign specificity).
  - **How to monitor the trade-off:**
    1. Plot and inspect **Precision–Recall curves** (specifically for class `0`) and **ROC curves** across decision thresholds.
    2. Track the **confusion matrix** (false negatives vs. false positives) at candidate operating thresholds rather than relying on a single scalar accuracy number.
    3. Monitor **probability calibration** (e.g., Brier score / calibration curves) so predicted probabilities remain trustworthy when setting risk thresholds.
    4. In any real clinical workflow, define acceptable false-alarm tolerances jointly with clinicians and pair automated screening scores with confirmatory diagnostic testing.

## 14. Model Selection Reasoning

**Logistic Regression** was selected over SVM and the Dummy baseline based on 5-fold stratified cross-validation on the training set:

- It achieved the highest **Malignant-Class Recall** (`0.9647` vs. SVM `0.9529` and Dummy `0.0000`) and highest **Malignant F1-Score** (`0.9703` vs. SVM `0.9583`).
- It also achieved higher **Macro F1** (`0.9764` vs. `0.9669`) and **Accuracy** (`0.9780` vs. `0.9692`) with lower fold-to-fold variance.
- Logistic Regression directly provides calibrated log-odds probabilities without needing internal Platt-scaling cross-fitting (`SVC(probability=True)`), and its linear coefficients make feature contributions transparent and explainable.

## 15. How to Run Training

Run the complete EDA, 5-fold CV, held-out evaluation, figure generation, and model serialization:

```bash
python train.py
```

This generates `models/model.joblib`, all plots in `outputs/figures/`, and metrics in `outputs/metrics/`.

## 16. How to Make Predictions

### Option A: CLI Prediction Script (`predict.py`)

Using the included `sample_input.json` (30 ordered features):

```bash
python predict.py --input sample_input.json
```

Expected output:

```text
Prediction: Benign
Class: 1
Probability of Malignant: 0.0000
Probability of Benign: 1.0000
```

Passing 30 ordered numbers directly on the command line:

```bash
python predict.py --features 11.13 16.62 70.47 381.1 0.08151 0.03834 0.01369 0.0137 0.1511 0.06148 0.1415 0.9671 0.968 9.704 0.005883 0.006263 0.009398 0.006189 0.02009 0.002377 11.68 20.29 74.35 421.1 0.103 0.06219 0.0458 0.04044 0.2383 0.07083
```

`predict.py` validates input length (`30`), rejects missing/NaN values, and rejects non-numeric inputs with a descriptive error and non-zero exit code.

### Option B: FastAPI Service (`app.py` — Bonus)

See the dedicated [Running FastAPI with Uvicorn](#running-fastapi-with-uvicorn) section below.

## Running FastAPI with Uvicorn

### Installation

```bash
pip install -r requirements.txt
```

### Start server

Run from the project root directory (ensure `models/model.joblib` exists):

```bash
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

### Swagger UI

Open interactive API documentation in your browser:

- `http://127.0.0.1:8000/docs`
- OpenAPI JSON specification: `http://127.0.0.1:8000/openapi.json`

### Health endpoint

```text
GET http://127.0.0.1:8000/health
```

Verified response (`HTTP 200`):

```json
{
  "status": "healthy",
  "model_loaded": true,
  "expected_features": 30
}
```

### Prediction endpoint

```text
POST http://127.0.0.1:8000/predict
```

Send a JSON request body containing a `"features"` array with **exactly 30 ordered finite numerical values** matching the official Scikit-learn Breast Cancer Wisconsin feature order (`mean radius` through `worst fractal dimension`). Invalid feature counts, missing/`null` values, strings, booleans, `NaN`/`Infinity`, or malformed JSON return `HTTP 422` without crashing the server.

Example request (`sample_input.json`):

```json
{
  "features": [
    11.13, 16.62, 70.47, 381.1, 0.08151, 0.03834, 0.01369, 0.0137, 0.1511, 0.06148,
    0.1415, 0.9671, 0.968, 9.704, 0.005883, 0.006263, 0.009398, 0.006189, 0.02009, 0.002377,
    11.68, 20.29, 74.35, 421.1, 0.103, 0.06219, 0.0458, 0.04044, 0.2383, 0.07083
  ]
}
```

Example PowerShell / curl call:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/predict" -Method Post -ContentType "application/json" -InFile "sample_input.json"
```

Verified response (`HTTP 200`):

```json
{
  "prediction": "Benign",
  "predicted_class": 1,
  "probabilities": {
    "malignant": 0.000011,
    "benign": 0.999989
  },
  "disclaimer": "Educational demonstration only; not a clinically validated diagnostic tool."
}
```

## Comprehensive Model Evaluation

To inspect the saved `models/model.joblib` pipeline thoroughly without retraining or altering the model, run:

```bash
python evaluate.py
```

All metrics below are computed directly from the saved Logistic Regression pipeline on the held-out test set (`n = 114`, `42` Malignant, `72` Benign), treating **Malignant (`0`) as the positive class** (`y_test == 0`, probability column `predict_proba(X_test)[:, 0]`).

### 1. Summary of Mandatory & Additional Held-Out Test Metrics

| Metric | Value | Plain-English Meaning |
|---|---:|---|
| **Accuracy** | `0.9825` | 112 out of 114 test cases were classified correctly overall. |
| **Precision (Weighted / Macro)** | `0.9825` / `0.9812` | Average precision across classes, weighted by support or unweighted. |
| **Recall (Weighted / Macro)** | `0.9825` / `0.9812` | Average recall across classes, weighted by support or unweighted. |
| **F1-Score (Weighted / Macro)** | `0.9825` / `0.9812` | Harmonic mean of precision and recall across classes. |
| **Malignant Precision (Class 0)** | `0.9762` | When the model flags a tumor as Malignant, it is right 97.62% of the time (41 / 42). |
| **Malignant Recall / Sensitivity** | `0.9762` | Out of 42 actual Malignant tumors, the model caught 41 (missed 1). |
| **Specificity (Benign TNR)** | `0.9861` | Out of 72 actual Benign tumors, the model correctly cleared 71 (1 false alarm). |
| **Balanced Accuracy** | `0.9812` | Average of Sensitivity (`0.9762`) and Specificity (`0.9861`); prevents the majority benign class from hiding errors on malignant cases. |
| **ROC-AUC (Malignant = Positive)** | `0.9954` | Across all thresholds, there is a 99.54% chance a randomly chosen Malignant case receives a higher malignant probability than a Benign case. |
| **Average Precision (AP)** | `0.9940` | Area summary of the Malignant Precision–Recall curve (compared against the 0.368 malignant prevalence baseline). |
| **Matthews Correlation Coefficient (MCC)** | `0.9623` | Single balanced correlation score (`-1` to `+1`) considering all four confusion-matrix cells (`TP, FN, FP, TN`). |
| **Malignant Cases Predicted Benign (FN)** | `1` | 1 actual Malignant tumor was misclassified as Benign. |

### 2. Confusion Matrix, ROC Curve, and Precision–Recall Curve

- **Confusion Matrix (`outputs/figures/confusion_matrix.png`):** With Malignant (`0`) as positive, `TP = 41`, `FN = 1` (sample index `73`), `FP = 1` (sample index `541`), and `TN = 71`.
- **ROC Curve (`outputs/figures/roc_curve.png`):** Plots **Sensitivity (True Positive Rate)** against **False Positive Rate (`1 - Specificity`)** as the malignant decision threshold varies. `ROC-AUC = 0.9954` indicates strong ranking separation between Malignant and Benign samples.
- **Precision–Recall Curve (`outputs/figures/precision_recall_curve.png`):** Focuses specifically on the positive (Malignant) class without giving credit for true negatives. `AP = 0.9940` confirms high malignant precision can be maintained across high sensitivity levels.
- **Sensitivity vs. Specificity in Simple Terms:**
  - **Sensitivity (Malignant Recall)** answers: *"Of all people who actually have a malignant tumor, how many did the model catch?"* (`41 / 42 = 97.62%`).
  - **Specificity** answers: *"Of all people whose tumor is actually benign, how many did the model correctly avoid alarming?"* (`71 / 72 = 98.61%`).

### 3. Leakage-Free Threshold Analysis (`0.10` – `0.70`)

A sample is predicted **Malignant (`0`)** whenever `P(Malignant) >= threshold`. **Threshold trade-offs must never be tuned on the held-out test set**; therefore, candidate thresholds are evaluated on **training-only 5-fold StratifiedKFold out-of-fold (OOF) predictions** (`n = 455`, saved in `outputs/metrics/threshold_analysis.csv` and plotted in `outputs/figures/threshold_sensitivity_specificity.png` and `outputs/figures/threshold_precision_recall.png`):

| Threshold (`train_cv_oof`) | Malignant Recall (Sensitivity) | Malignant Precision | Specificity | False Negatives (Missed Cancers) | False Positives (Benign Alarms) | Malignant F1 |
|---:|---:|---:|---:|---:|---:|---:|
| `0.10` | `0.9882` | `0.8660` | `0.9088` | `2` | `26` | `0.9231` |
| `0.20` | `0.9824` | `0.9227` | `0.9509` | `3` | `14` | `0.9516` |
| `0.30` | `0.9824` | `0.9435` | `0.9649` | `3` | `10` | `0.9625` |
| `0.40` | `0.9765` | `0.9595` | `0.9754` | `4` | `7` | `0.9679` |
| **`0.50` (Deployed Default)** | **`0.9647`** | **`0.9762`** | **`0.9860`** | **`6`** | **`4`** | **`0.9704`** |
| `0.60` | `0.9412` | `0.9877` | `0.9930` | `10` | `2` | `0.9639` |
| `0.70` | `0.9235` | `0.9937` | `0.9965` | `13` | `1` | `0.9573` |

For transparency, applying the preselected default threshold `0.50` to the held-out test set (`n = 114`) yields `Sensitivity = 0.9762`, `Specificity = 0.9861`, `FN = 1`, and `FP = 1`. The deployed threshold in `predict.py` and `app.py` remains `0.50` so all inference paths stay consistent.

### 4. False-Negative & False-Positive Analysis + Special Reasoning Question

> **Special Reasoning Question:** *Does optimizing for malignant recall increase benign false alarms, and how would you monitor that trade-off?*

- **What a False Negative means:** The model predicts **Benign (`1`)** for a tumor that is actually **Malignant (`0`)**. Missing a malignant case is particularly dangerous because it can delay confirmatory biopsy and treatment, allowing cancer to progress undetected.
- **What a False Positive means:** The model predicts **Malignant (`0`)** for a tumor that is actually **Benign (`1`)**. This causes a false alarm (follow-up screening, biopsy, cost, and anxiety), which is generally less severe than missing cancer.
- **Why optimizing for malignant recall increases benign false alarms:** Lowering the malignant probability threshold (for instance, from `0.50` down to `0.20` or `0.10`) tells the model to flag borderline samples as Malignant. In the 5-fold OOF table above, lowering the threshold from `0.50` to `0.10` increases **Sensitivity (Malignant Recall)** from `0.9647` to `0.9882` (cutting false negatives from `6` to `2`), but simultaneously drops **Specificity** from `0.9860` to `0.9088` and increases **benign false alarms (FP)** from `4` to `26`.
- **How Sensitivity and Specificity move with the threshold:** As the threshold decreases, Sensitivity rises and Specificity falls. As the threshold increases (e.g., to `0.70`), Specificity rises (`0.9965`, only `1` FP) while Sensitivity drops (`0.9235`, `13` FN).
- **How to monitor the trade-off:** Use the **2×2 confusion matrix** at each candidate threshold alongside **ROC**, **Precision–Recall**, and **Threshold vs. Sensitivity/Specificity** plots to track exact `FN` and `FP` counts rather than relying on overall accuracy alone.
- **Why the threshold depends on the use case:** In an initial cancer screening triage tool where missing cancer is far costlier than a follow-up test, a lower threshold (prioritizing high Sensitivity) would be preferred; in a confirmatory setting where over-treatment is costly, higher Specificity may be required. This educational model is **not** clinically validated and should never be used for patient diagnosis.

### 5. Known Limitations (Evaluation Context)

- **Small sample size:** Only `114` held-out test samples (`42` malignant), so a single misclassified sample shifts sensitivity by ~`2.4%`.
- **Historical single-center cohort:** Collected at the University of Wisconsin in the 1990s; not representative of diverse modern clinical cohorts.
- **Educational purpose only:** No external validation or regulatory clearance has been performed.

## 17. Known Limitations

- **Small historical dataset:** Only 569 samples from a single 1990s clinical center (University of Wisconsin), which does not represent modern imaging pipelines or diverse global populations.
- **No external validation:** Performance is measured on an internal 20% split of the same cohort; real-world generalization across scanners and laboratories is untested.
- **Fixed decision threshold (`0.50`):** Threshold tuning for clinical recall/specificity trade-offs was not applied to avoid fitting threshold choices on the limited test set without an external calibration cohort.
- **Educational scope:** Not cleared by any regulatory body and must not be used for patient diagnosis.

## 18. Dataset Source & References

- **Scikit-learn API:** https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html
- **Original Dataset:** Street, W.N., Wolberg, W.H., & Mangasarian, O.L. (1993). *Nuclear feature extraction for breast tumor diagnosis*. IS&T/SPIE 1993 International Symposium on Electronic Imaging: Science and Technology, Vol. 1905, pp. 861–870. UCI Machine Learning Repository (Breast Cancer Wisconsin Diagnostic).

## 19. Disclosure of AI Assistance

Substantive AI coding assistance (Google Antigravity) was used to scaffold the modular Python scripts, visualization formatting, FastAPI schema validation, and documentation structure. All training runs, cross-validation scores, held-out test metrics, confusion matrix counts, and inference outputs reported in this repository were generated directly by executing the project scripts in this workspace, and the code and ML design decisions have been structured for full human review and explanation.

