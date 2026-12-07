# Loan Approval Logistic Regression Evaluation

## Dataset Summary
- Raw rows: `45000`
- Cleaned rows (`person_age < 100`, duplicates removed): `44993`

## Performance Metrics
| Split / Variant | Accuracy | Precision (1) | Recall (1) | F1-Score (1) | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Train (default `LogisticRegression`) | 0.8997 | 0.7835 | 0.7581 | 0.7706 | 0.9570 |
| Test (default `LogisticRegression`) | 0.9004 | 0.7840 | 0.7620 | 0.7728 | 0.9555 |
| Test (`class_weight="balanced"`) | 0.8577 | 0.6208 | 0.9240 | 0.7426 | 0.9554 |

## Test Confusion Matrix Analysis (Default Model)
- **True Negatives (`TN = 6579`):** Rejected loans correctly predicted as rejected.
- **False Positives (`FP = 420`):** Rejected loans incorrectly predicted as approved (credit risk exposure).
- **False Negatives (`FN = 476`):** Approved loans incorrectly predicted as rejected (missed business opportunity).
- **True Positives (`TP = 1524`):** Approved loans correctly predicted as approved.
- Using `class_weight="balanced"` increases approved-loan recall from `0.7620` to `0.9240`, while lowering precision from `0.7840` to `0.6208`.

## Top 10 Predictors (Logistic Regression Coefficients)
| Feature | Coefficient | Odds Ratio |
| --- | --- | --- |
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
