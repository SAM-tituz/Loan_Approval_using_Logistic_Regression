"""Standalone interactive Logistic Regression script for loan approval prediction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler,
)

SKEWED_NUMERIC_COLUMNS = ("person_income", "loan_amnt", "cb_person_cred_hist_length")


# Load and preprocess the dataset
def load_and_preprocess(
    file_path: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, ColumnTransformer]:
    """Load loan CSV, clean invalid records, split train/test, and build preprocessor."""
    df = pd.read_csv(file_path)
    df = df.drop_duplicates()
    df = df[df["person_age"] < 100].reset_index(drop=True)

    X = df.drop(columns=["loan_status"])
    y = df["loan_status"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    skewed_cols = [col for col in SKEWED_NUMERIC_COLUMNS if col in numeric_cols]
    other_num_cols = [col for col in numeric_cols if col not in skewed_cols]
    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    skewed_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scaler", StandardScaler()),
        ]
    )
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(drop="if_binary", handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("skewed", skewed_pipeline, skewed_cols),
            ("num", numeric_pipeline, other_num_cols),
            ("cat", categorical_pipeline, cat_cols),
        ]
    )

    return X_train, X_test, y_train, y_test, preprocessor


# Train logistic regression model
def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    preprocessor: ColumnTransformer,
) -> Pipeline:
    """Fit a preprocessing + LogisticRegression pipeline on training data."""
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    model.fit(X_train, y_train)
    return model


# Evaluate the model
def evaluate_model(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Print classification metrics, confusion matrix, and top predictors."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    feature_names = model.named_steps["preprocessor"].get_feature_names_out()
    coefs = pd.Series(model.named_steps["classifier"].coef_[0], index=feature_names)
    top_predictors = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(
        10
    )

    print("\n=== Model Evaluation (Test Set) ===")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"ROC-AUC  : {roc_auc:.4f}")
    print("\nConfusion Matrix ([[TN, FP], [FN, TP]]):")
    print(cm)
    print("\nClassification Report:")
    print(report)
    print("Top 10 Predictors (Logistic Regression Coefficients):")
    for name, coef in top_predictors.items():
        print(f"  {name:<42} {coef:+.4f}")

    return {
        "accuracy": float(accuracy),
        "roc_auc": float(roc_auc),
        "confusion_matrix": cm,
        "classification_report": report,
        "top_predictors": top_predictors,
    }


# Predict loan approval
def predict_loan_status(
    model: Pipeline,
    user_input: dict[str, Any] | pd.DataFrame,
) -> tuple[int, float]:
    """Predict loan status (1=Approved, 0=Rejected) and approval probability."""
    input_df = (
        pd.DataFrame([user_input]) if isinstance(user_input, dict) else user_input
    )
    prediction = int(model.predict(input_df)[0])
    probability = float(model.predict_proba(input_df)[0, 1])
    return prediction, probability


def _prompt_value(
    label: str, default: Any, caster: Any, choices: tuple[str, ...] | None = None
) -> Any:
    """Prompt the user with a default value and basic validation."""
    hint = f" ({'/'.join(choices)})" if choices else ""
    while True:
        raw = input(f"{label}{hint} [{default}]: ").strip()
        if not raw:
            return default
        if choices is not None:
            matched = next((c for c in choices if c.lower() == raw.lower()), None)
            if matched is not None:
                return matched
            print(f"Please choose one of: {', '.join(choices)}")
            continue
        try:
            return caster(raw)
        except ValueError:
            print(f"Invalid input for {label}. Please try again.")


def _collect_user_input() -> dict[str, Any]:
    """Interactively collect loan application attributes."""
    print("\nEnter applicant details (press Enter to use the shown default):")
    age = _prompt_value("Age (person_age)", 26.0, float)
    gender = _prompt_value("Gender (person_gender)", "female", str, ("female", "male"))
    education = _prompt_value(
        "Education (person_education)",
        "Bachelor",
        str,
        ("High School", "Associate", "Bachelor", "Master", "Doctorate"),
    )
    income = _prompt_value("Annual income (person_income)", 65000.0, float)
    emp_exp = _prompt_value("Employment experience years (person_emp_exp)", 4, int)
    home_ownership = _prompt_value(
        "Home ownership (person_home_ownership)",
        "RENT",
        str,
        ("RENT", "MORTGAGE", "OWN", "OTHER"),
    )
    loan_amnt = _prompt_value("Loan amount (loan_amnt)", 10000.0, float)
    loan_intent = _prompt_value(
        "Loan intent (loan_intent)",
        "EDUCATION",
        str,
        (
            "EDUCATION",
            "MEDICAL",
            "VENTURE",
            "PERSONAL",
            "DEBTCONSOLIDATION",
            "HOMEIMPROVEMENT",
        ),
    )
    loan_int_rate = _prompt_value("Interest rate % (loan_int_rate)", 11.0, float)
    default_pct = round(loan_amnt / income, 2) if income > 0 else 0.15
    loan_percent_income = _prompt_value(
        "Loan percent of income (loan_percent_income)", default_pct, float
    )
    cred_hist = _prompt_value(
        "Credit history length (cb_person_cred_hist_length)", 4.0, float
    )
    credit_score = _prompt_value("Credit score (credit_score)", 650, int)
    prev_defaults = _prompt_value(
        "Previous loan defaults on file (previous_loan_defaults_on_file)",
        "No",
        str,
        ("No", "Yes"),
    )

    return {
        "person_age": age,
        "person_gender": gender,
        "person_education": education,
        "person_income": income,
        "person_emp_exp": emp_exp,
        "person_home_ownership": home_ownership,
        "loan_amnt": loan_amnt,
        "loan_intent": loan_intent,
        "loan_int_rate": loan_int_rate,
        "loan_percent_income": loan_percent_income,
        "cb_person_cred_hist_length": cred_hist,
        "credit_score": credit_score,
        "previous_loan_defaults_on_file": prev_defaults,
    }


# Main interactive program
def main() -> None:
    """Train, evaluate, and run interactive loan approval predictions."""
    default_csv = Path(__file__).resolve().parents[1] / "data" / "raw" / "loan_data.csv"
    print(f"Loading dataset from: {default_csv}")

    X_train, X_test, y_train, y_test, preprocessor = load_and_preprocess(default_csv)
    model = train_model(X_train, y_train, preprocessor)
    evaluate_model(model, X_test, y_test)

    while True:
        try:
            choice = (
                input("\nPredict a new loan application? (y/n) [n]: ").strip().lower()
            )
        except EOFError:
            break
        if choice not in {"y", "yes"}:
            break

        try:
            applicant = _collect_user_input()
        except EOFError:
            break

        status, probability = predict_loan_status(model, applicant)
        label = "Approved (1)" if status == 1 else "Rejected (0)"
        print(f"\nPrediction: {label} | Approval probability: {probability:.2%}")


if __name__ == "__main__":
    main()
