# 07-solutions

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Arpit-mhjn1/07-solutions/blob/main/07_Solutions_Section.ipynb)

**By Arpit Mahajan**

End-to-end data cleaning, exploratory data analysis, feature engineering, and Random Forest classification on the **Loan Prediction Problem Dataset** from Kaggle.

---

## Repository Structure

```text
07-solutions/
├── 07_Solutions_Section.ipynb        # Original Google Colab notebook with outputs
├── 07_Solutions_Section.py           # Extracted Python script (# %% cell format)
├── dataset/
│   ├── train_u6lujuX_CVtuZ9i.csv     # Training dataset (614 rows, 13 columns)
│   └── test_Y3wMUE5_7gLdaTN.csv      # Test dataset (367 rows, 12 columns)
└── README.md
```

---

## Dataset

- **Source:** [Loan Prediction Problem Dataset on Kaggle](https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset) (`altruistdelhite04/loan-prediction-problem-dataset`)
- **Files included in `dataset/`:**
  - `train_u6lujuX_CVtuZ9i.csv` — 614 rows × 13 columns (`Loan_ID`, `Gender`, `Married`, `Dependents`, `Education`, `Self_Employed`, `ApplicantIncome`, `CoapplicantIncome`, `LoanAmount`, `Loan_Amount_Term`, `Credit_History`, `Property_Area`, `Loan_Status`)
  - `test_Y3wMUE5_7gLdaTN.csv` — 367 rows × 12 columns (same feature columns without `Loan_Status`)

---

## Workflow Summary

### Section 1 — Data Cleaning & Exploratory Analysis
1. **Load data** (`train_u6lujuX_CVtuZ9i.csv`) using `kagglehub.dataset_load` with `KaggleDatasetAdapter.PANDAS`.
2. **Remove duplicates:** Checked `614` rows (`0` duplicates found).
3. **Handle missing values:** Dropped rows containing `NaN` values (`614` → `480` rows; `134` rows dropped).
4. **Numeric mapping:** Converted text labels (`Yes`/`Y`/`Graduate`/`Urban` → `1`, `No`/`N`/`Not Graduate`/`Rural` → `0`).
5. **Exploratory queries:**
   - Loan status breakdown (`Approved (1)`: `332`, `Not Approved (0)`: `148`)
   - Average `ApplicantIncome` and `LoanAmount` grouped by `Property_Area`
   - Top 5 applicants by `ApplicantIncome`
   - Average `LoanAmount` grouped by `Credit_History` (`0.0`: `152.67`, `1.0`: `143.38`)
   - Engineered `TotalIncome = ApplicantIncome + CoapplicantIncome` and compared averages by `Loan_Status`

### Section 2 — Preprocessing, Feature Engineering & Modeling
1. **Categorical encoding & cleanup:** One-hot encoded `Gender`, `Dependents`, and `Property_Area` (`drop_first=True`, cast booleans to `int`) and dropped `Loan_ID`.
2. **Feature engineering:** Created `TotalIncome`, `Income_to_Loan_Ratio = TotalIncome / (LoanAmount + 1)`, and `Loan_to_Term_Ratio = LoanAmount / (Loan_Amount_Term + 1)`.
3. **Feature scaling:** Applied `StandardScaler` to numerical columns (`fit_transform` on training split only, `transform` on test split).
4. **Train/test split:** Stratified 80/20 split (`random_state=42`, `stratify=y`).
5. **Model training:** `RandomForestClassifier(random_state=42, n_estimators=100)`.
6. **Evaluation & visualization:** Reported Accuracy, F1-Score, classification report, probability MSE/RMSE, and plotted the confusion matrix heatmap (`matplotlib` / `seaborn`).

---

## Model Evaluation Results

Results recorded in `07_Solutions_Section.ipynb` on the 96-sample stratified test set (`30` class `0`, `66` class `1`):

| Metric | Value |
| --- | --- |
| Accuracy | `0.8333` |
| F1-Score (positive class `1`) | `0.8824` |
| MSE (predicted probabilities) | `0.1379` |
| RMSE (predicted probabilities) | `0.3714` |

Confusion matrix:

```text
[[20 10]
 [ 6 60]]
```

---

## Usage

### Run in Google Colab
Click the **Open In Colab** badge at the top of this README to open and run `07_Solutions_Section.ipynb`.

### Run Locally
Install the packages used by the notebook/script:

```bash
pip install "kagglehub[pandas-datasets]" pandas numpy scikit-learn matplotlib seaborn
```

Run the extracted script (which includes `# %%` cell markers for interactive editors and a `display = print` fallback for standard Python execution):

```bash
python 07_Solutions_Section.py
```

> **Note:** `07_Solutions_Section.py` loads `train_u6lujuX_CVtuZ9i.csv` via `kagglehub.dataset_load(...)` as written in the notebook. Local copies of the CSV files are also provided under `dataset/`.
