# Dataset Note

This project loads the official **Breast Cancer Wisconsin (Diagnostic)** dataset directly from Scikit-learn:

```python
from sklearn.datasets import load_breast_cancer
data = load_breast_cancer()
```

- **Samples:** 569
- **Features:** 30 numerical features
- **Target Mapping:** `0` = Malignant, `1` = Benign
- **Reference:** https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html

