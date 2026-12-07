# Loan Approval Prediction using Logistic Regression

An end-to-end machine learning project that predicts loan approval status (`0 = Rejected`, `1 = Approved`) from applicant demographic, financial, and credit-history attributes using a scikit-learn `LogisticRegression` pipeline.

---

## Certification

- **Great Learning Project Certificate:** [Verify Certificate](https://www.mygreatlearning.com/project-certificate/PC-5F819EDEB83DD183) (`PC-5F819EDEB83DD183`)

---

## Project Highlights

- **Dataset:** `data/raw/loan_data.csv` (`45,000` raw rows → `44,993` cleaned rows after deduplication and removing `person_age >= 100`).
- **Split:** 80/20 stratified train/test split (`35,994` train / `8,999` test, `random_state=42`).
- **Preprocessing:** `ColumnTransformer` with median imputation, `log1p` transform + `StandardScaler` for skewed numeric features (`person_income`, `loan_amnt`, `cb_person_cred_hist_length`), `StandardScaler` for remaining numeric features, and most-frequent imputation + `OneHotEncoder(drop="if_binary", handle_unknown="ignore")` for categorical features.
- **Model:** `LogisticRegression(max_iter=1000, random_state=42)` with interactive CLI prediction support in `src/main.py`.

---

## Model Scores & Evaluation

Results recorded in [`reports/metrics.json`](reports/metrics.json) and [`reports/evaluation_summary.md`](reports/evaluation_summary.md):

| Split / Variant | Accuracy | Precision (1) | Recall (1) | F1-Score (1) | ROC-AUC |
| --- | :---: | :---: | :---: | :---: | :---: |
| **Train** (default `LogisticRegression`) | 0.8997 | 0.7835 | 0.7581 | 0.7706 | 0.9570 |
| **Test** (default `LogisticRegression`) | **0.9004** | **0.7840** | **0.7620** | **0.7728** | **0.9555** |
| **Test** (`class_weight="balanced"`) | 0.8577 | 0.6208 | 0.9240 | 0.7426 | 0.9554 |

### Test Set Confusion Matrix (Default Model, `n = 8,999`)

|  | Predicted Rejected (`0`) | Predicted Approved (`1`) |
| --- | :---: | :---: |
| **Actual Rejected (`0`)** | **6,579** (TN) | 420 (FP) |
| **Actual Approved (`1`)** | 476 (FN) | **1,524** (TP) |

- **Class 0 (Rejected, support = 6,999):** Precision `0.93`, Recall `0.94`, F1 `0.94`
- **Class 1 (Approved, support = 2,000):** Precision `0.78`, Recall `0.76`, F1 `0.77`

### Top 10 Predictors (Coefficients & Odds Ratios)

| Feature | Coefficient | Odds Ratio |
| --- | :---: | :---: |
| `cat__previous_loan_defaults_on_file_Yes` | -7.9565 | 0.0004 |
| `cat__person_home_ownership_OWN` | -1.5432 | 0.2137 |
| `num__loan_percent_income` | +1.5388 | 4.6590 |
| `num__loan_int_rate` | +1.0050 | 2.7318 |
| `cat__loan_intent_VENTURE` | -0.8528 | 0.4262 |
| `skewed__loan_amnt` | -0.8305 | 0.4358 |
| `cat__person_home_ownership_RENT` | +0.6446 | 1.9052 |
| `cat__loan_intent_EDUCATION` | -0.5147 | 0.5977 |
| `num__credit_score` | -0.4531 | 0.6356 |
| `cat__loan_intent_HOMEIMPROVEMENT` | +0.4272 | 1.5330 |

Visualizations are available in [`reports/evaluation_plots.png`](reports/evaluation_plots.png).

---

## The Goods (Strengths)

- **Strong Discrimination & Generalization:** Achieves `0.9555` test ROC-AUC with virtually no train-to-test accuracy gap (`0.8997` train vs. `0.9004` test).
- **Leak-Free Pipeline:** Imputation, log transforms, scaling, and one-hot encoding are encapsulated inside a scikit-learn `Pipeline` / `ColumnTransformer` fit strictly on the training split.
- **Skewness & Unknown-Category Handling:** Applies `np.log1p` to heavy-tailed financial features (`person_income`, `loan_amnt`, `cb_person_cred_hist_length`) and uses `handle_unknown="ignore"` for unseen categories at inference time.
- **High Interpretability:** Logistic regression coefficients and odds ratios clearly surface key decision drivers (e.g., prior defaults, home ownership, loan-to-income ratio, interest rate).
- **Interactive Inference:** `src/main.py` includes a validated CLI prompt to score new loan applications with predicted class and approval probability.
- **Reproducible Environment:** Dependencies are pinned via `pyproject.toml` and `uv.lock` (Python `>=3.10`).

---

## The Bads (Limitations & Current Gaps)

- **Linear Decision Boundary:** Logistic Regression cannot capture complex non-linear feature interactions without manual feature engineering; tree-based ensembles (e.g., XGBoost, LightGBM, Random Forest) are not yet benchmarked.
- **Precision–Recall Trade-off on Imbalanced Classes:** With ~22.2% approved loans (`2,000 / 8,999` in test), the default model misses `476` approvals (`0.7620` recall), while `class_weight="balanced"` boosts recall to `0.9240` at the cost of `1,129` false positives (`0.6208` precision — higher credit risk exposure).
- **No Hyperparameter or Threshold Tuning:** Uses default regularization (`C=1.0`, `l2`) and the default `0.5` probability threshold without cross-validated tuning.
- **Retrains on Every CLI Run:** `src/main.py` fits the model from scratch on `data/raw/loan_data.csv` each time rather than loading the saved artifact in `models/logistic_regression_model.joblib`.
- **Incomplete Package Scaffolding & Tests:**
  - `src/loan_approval/preprocessing.py`, `src/loan_approval/model.py`, `src/loan_approval/__main__.py`, and `tests/test_pipeline.py` are currently empty placeholders (`pytest` collects `0` tests).
  - The `loan-approval` script entry point in `pyproject.toml` (`loan_approval:main`) currently prints `"Hello from loan-approval!"` instead of launching `src/main.py`.

---

## Project Structure

```text
Loan_Approval_using_Logistic_Regression/
├── data/
│   ├── raw/loan_data.csv                  # Raw dataset (45,000 rows)
│   └── processed/loan_data_clean.csv      # Cleaned dataset (44,993 rows)
├── models/
│   └── logistic_regression_model.joblib   # Saved model artifact
├── notebooks/
│   └── eda.ipynb                          # Exploratory data analysis
├── reports/
│   ├── evaluation_plots.png               # Evaluation charts
│   ├── evaluation_summary.md              # Markdown evaluation report
│   └── metrics.json                       # Full train/test metrics & coefficients
├── src/
│   ├── main.py                            # Standalone train, evaluate & interactive CLI
│   └── loan_approval/                     # Package scaffolding (in progress)
├── tests/
│   └── test_pipeline.py                   # Test placeholder
├── pyproject.toml
└── uv.lock
```

---

## Quickstart

### 1. Install Dependencies

Using [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync
```

Or with `pip`:

```bash
pip install -e .
```

### 2. Run Training, Evaluation & Interactive Prediction

```bash
python src/main.py
```

This loads `data/raw/loan_data.csv`, trains the Logistic Regression pipeline, prints test metrics and top predictors, and prompts whether you want to score a new applicant interactively.

---

