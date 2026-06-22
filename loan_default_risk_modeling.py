"""Loan default risk modeling pipeline.

This script is the reproducible version of the portfolio notebook. It reads the
LendingClub CSV, builds application-time features, trains/evaluates several
imbalanced-class models, tunes the final logistic regression model, and writes
summary outputs to the outputs directory.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from imblearn.ensemble import BalancedRandomForestClassifier
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


warnings.filterwarnings("ignore")

RANDOM_STATE = 42
DEFAULT_DATA_PATHS = [
    Path(r"C:\Users\Krafc\Downloads\MSBA Capstone\loan.csv"),
    Path("data/loan.csv"),
    Path("loan.csv"),
]

STATUS_MAPPING = {
    "Fully Paid": "Paid",
    "Does not meet the credit policy. Status:Fully Paid": "Paid",
    "Charged Off": "Defaulted",
    "Default": "Defaulted",
    "Does not meet the credit policy. Status:Charged Off": "Defaulted",
}

FEATURE_COLUMNS = [
    "loan_amnt",
    "term",
    "int_rate",
    "installment",
    "grade",
    "sub_grade",
    "emp_length",
    "home_ownership",
    "annual_inc",
    "verification_status",
    "purpose",
    "dti",
    "delinq_2yrs",
    "earliest_cr_line",
    "issue_d",
    "inq_last_6mths",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "initial_list_status",
    "application_type",
    "desc",
    "loan_status",
]


def resolve_data_path(path_arg: str | None) -> Path:
    if path_arg:
        path = Path(path_arg)
        if path.exists():
            return path
        raise FileNotFoundError(f"Data file not found: {path}")

    for path in DEFAULT_DATA_PATHS:
        if path.exists():
            return path

    searched = ", ".join(str(path) for path in DEFAULT_DATA_PATHS)
    raise FileNotFoundError(f"Could not find loan.csv. Searched: {searched}")


def make_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(drop="first", handle_unknown="ignore", sparse=False)


def load_loan_data(data_path: Path) -> pd.DataFrame:
    header = pd.read_csv(data_path, nrows=0).columns
    usecols = [col for col in FEATURE_COLUMNS if col in header]
    missing = sorted(set(FEATURE_COLUMNS) - set(usecols))

    if missing:
        print(f"Skipping columns not found in source CSV: {missing}")

    df = pd.read_csv(data_path, usecols=usecols, low_memory=False)
    print(f"Loaded source data: {df.shape}")

    df["desc"] = df["desc"].replace(" ", np.nan)
    df = df[df["desc"].notna()].copy()
    print(f"Rows with borrower descriptions: {df.shape}")

    df["loan_risk"] = df["loan_status"].map(STATUS_MAPPING)
    df = df[df["loan_risk"].isin(["Paid", "Defaulted"])].copy()
    print(f"Completed binary-outcome loans: {df.shape}")

    return df


def clean_numeric_fields(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["emp_length"] = (
        df["emp_length"]
        .astype("string")
        .replace("n/a", pd.NA)
        .str.replace(r"\+ years", "", regex=True)
        .str.replace(r" years", "", regex=True)
        .str.replace(r" year", "", regex=True)
        .str.replace(r"< 1", "0", regex=True)
    )
    df["emp_length"] = pd.to_numeric(df["emp_length"], errors="coerce")

    df["term"] = pd.to_numeric(
        df["term"].astype("string").str.extract(r"(\d+)")[0],
        errors="coerce",
    )

    for col in ["int_rate", "revol_util"]:
        df[col] = pd.to_numeric(
            df[col].astype("string").str.replace("%", "", regex=False),
            errors="coerce",
        )

    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = clean_numeric_fields(df)

    df["interest_burden"] = df["installment"] / (df["annual_inc"] / 12 + 1)
    df["loan_size_per_income"] = df["loan_amnt"] / (df["annual_inc"] + 1)

    df["earliest_cr_line"] = pd.to_datetime(df["earliest_cr_line"], errors="coerce")
    df["issue_d"] = pd.to_datetime(df["issue_d"], errors="coerce")
    df["credit_history_months"] = (
        (df["issue_d"] - df["earliest_cr_line"]).dt.days // 30
    )

    model_columns = [
        "loan_size_per_income",
        "interest_burden",
        "credit_history_months",
        "loan_amnt",
        "term",
        "int_rate",
        "installment",
        "grade",
        "sub_grade",
        "emp_length",
        "home_ownership",
        "annual_inc",
        "verification_status",
        "purpose",
        "dti",
        "delinq_2yrs",
        "inq_last_6mths",
        "open_acc",
        "pub_rec",
        "revol_bal",
        "revol_util",
        "total_acc",
        "initial_list_status",
        "application_type",
        "loan_risk",
    ]

    return df[model_columns].copy()


def split_data(model_df: pd.DataFrame):
    X = model_df.drop(columns="loan_risk")
    y = model_df["loan_risk"].map({"Paid": 0, "Defaulted": 1})

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=y_temp,
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def preprocess_splits(X_train, X_val, X_test):
    X_train = X_train.copy()
    X_val = X_val.copy()
    X_test = X_test.copy()

    numeric_cols = X_train.select_dtypes(include=np.number).columns
    train_medians = X_train[numeric_cols].median()

    for frame in [X_train, X_val, X_test]:
        frame[numeric_cols] = frame[numeric_cols].fillna(train_medians)

    grade_order = list("ABCDEFG")
    subgrade_order = [f"{grade}{num}" for grade in grade_order for num in range(1, 6)]
    grade_map = {grade: idx for idx, grade in enumerate(grade_order)}
    subgrade_map = {subgrade: idx for idx, subgrade in enumerate(subgrade_order)}

    for frame in [X_train, X_val, X_test]:
        frame["grade"] = frame["grade"].map(grade_map)
        frame["sub_grade"] = frame["sub_grade"].map(subgrade_map)

    nominal_cols = [
        "home_ownership",
        "verification_status",
        "purpose",
        "initial_list_status",
        "application_type",
    ]
    encoder = make_one_hot_encoder()
    train_encoded = encoder.fit_transform(X_train[nominal_cols])
    val_encoded = encoder.transform(X_val[nominal_cols])
    test_encoded = encoder.transform(X_test[nominal_cols])
    encoded_cols = encoder.get_feature_names_out(nominal_cols)

    def attach_encoded(frame, encoded):
        encoded_df = pd.DataFrame(encoded, columns=encoded_cols, index=frame.index)
        return pd.concat([frame.drop(columns=nominal_cols), encoded_df], axis=1)

    X_train = attach_encoded(X_train, train_encoded)
    X_val = attach_encoded(X_val, val_encoded)
    X_test = attach_encoded(X_test, test_encoded)

    skewed_cols = ["annual_inc", "revol_bal", "dti", "loan_size_per_income"]
    skewed_cols = [col for col in skewed_cols if col in X_train.columns]
    for frame in [X_train, X_val, X_test]:
        for col in skewed_cols:
            frame[col] = np.log1p(frame[col].clip(lower=0))

    redundant_cols = ["installment", "interest_burden", "grade"]
    for frame in [X_train, X_val, X_test]:
        frame.drop(columns=[col for col in redundant_cols if col in frame], inplace=True)

    numeric_cols = X_train.select_dtypes(include=np.number).columns
    scaler = StandardScaler()
    X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
    X_val[numeric_cols] = scaler.transform(X_val[numeric_cols])
    X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])

    return X_train, X_val, X_test


def evaluate_predictions(y_true, y_pred, y_prob) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auc": roc_auc_score(y_true, y_prob),
    }


def compare_models(X_train, y_train, X_test, y_test) -> pd.DataFrame:
    samplers = {
        "none": None,
        "smote": SMOTE(random_state=RANDOM_STATE),
        "oversample": RandomOverSampler(random_state=RANDOM_STATE),
        "undersample": RandomUnderSampler(random_state=RANDOM_STATE),
    }

    models = {
        "logistic": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "random_forest": RandomForestClassifier(
            n_estimators=100, random_state=RANDOM_STATE
        ),
        "balanced_rf": BalancedRandomForestClassifier(random_state=RANDOM_STATE),
        "neural_net": MLPClassifier(
            hidden_layer_sizes=(64, 32), max_iter=300, random_state=RANDOM_STATE
        ),
        "xgboost": XGBClassifier(eval_metric="logloss", random_state=RANDOM_STATE),
    }

    rows = []

    for sampler_name, sampler in samplers.items():
        if sampler is None:
            X_res, y_res = X_train, y_train
        else:
            X_res, y_res = sampler.fit_resample(X_train, y_train)

        for model_name, model in models.items():
            model.fit(X_res, y_res)
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1]
            metrics = evaluate_predictions(y_test, y_pred, y_prob)
            rows.append({"model": model_name, "sampling": sampler_name, **metrics})

    return pd.DataFrame(rows).sort_values("auc", ascending=False)


def tune_final_logistic(X_train, y_train) -> tuple[Pipeline, dict[str, float]]:
    param_grid = {
        "C": [0.01, 0.1, 1, 10],
        "penalty": ["l1", "l2"],
        "solver": ["liblinear", "saga"],
    }
    thresholds = np.linspace(0.05, 0.50, 100)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    best_config = None

    for C in param_grid["C"]:
        for penalty in param_grid["penalty"]:
            for solver in param_grid["solver"]:
                if penalty == "l1" and solver not in {"liblinear", "saga"}:
                    continue

                pipeline = Pipeline(
                    steps=[
                        ("sampler", RandomUnderSampler(random_state=RANDOM_STATE)),
                        (
                            "model",
                            LogisticRegression(
                                C=C,
                                penalty=penalty,
                                solver=solver,
                                max_iter=2000,
                                random_state=RANDOM_STATE,
                            ),
                        ),
                    ]
                )

                oof_prob = np.zeros(len(y_train))
                for train_idx, val_idx in cv.split(X_train, y_train):
                    pipeline.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
                    oof_prob[val_idx] = pipeline.predict_proba(
                        X_train.iloc[val_idx]
                    )[:, 1]

                f1_scores = [
                    f1_score(y_train, (oof_prob >= threshold).astype(int))
                    for threshold in thresholds
                ]
                best_idx = int(np.argmax(f1_scores))
                config = {
                    "C": C,
                    "penalty": penalty,
                    "solver": solver,
                    "threshold": float(thresholds[best_idx]),
                    "cv_f1": float(f1_scores[best_idx]),
                    "cv_auc": float(roc_auc_score(y_train, oof_prob)),
                }

                if best_config is None or config["cv_f1"] > best_config["cv_f1"]:
                    best_config = config

    final_model = Pipeline(
        steps=[
            ("sampler", RandomUnderSampler(random_state=RANDOM_STATE)),
            (
                "model",
                LogisticRegression(
                    C=best_config["C"],
                    penalty=best_config["penalty"],
                    solver=best_config["solver"],
                    max_iter=2000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    final_model.fit(X_train, y_train)
    return final_model, best_config


def score_split(model, threshold, X_split, y_split, split_name):
    y_prob = model.predict_proba(X_split)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)
    metrics = evaluate_predictions(y_split, y_pred, y_prob)
    cm = confusion_matrix(y_split, y_pred)
    return {"split": split_name, **metrics}, cm


def main() -> None:
    parser = argparse.ArgumentParser(description="Run loan default risk modeling.")
    parser.add_argument(
        "--data-path",
        default=None,
        help="Path to loan.csv. Defaults to the local MSBA Capstone path, then data/loan.csv.",
    )
    parser.add_argument("--output-dir", default="outputs", help="Directory for outputs.")
    args = parser.parse_args()

    data_path = resolve_data_path(args.data_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)

    print(f"Using data: {data_path}")
    raw_df = load_loan_data(data_path)
    model_df = build_features(raw_df)

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(model_df)
    X_train, X_val, X_test = preprocess_splits(X_train, X_val, X_test)

    comparison_df = compare_models(X_train, y_train, X_test, y_test)
    comparison_df.to_csv(output_dir / "model_comparison.csv", index=False)
    print("\nTop model comparison rows:")
    print(comparison_df.head(10).to_string(index=False))

    final_model, best_config = tune_final_logistic(X_train, y_train)
    print("\nBest logistic configuration:")
    print(best_config)

    metric_rows = []
    confusion_matrices = {}
    for split_name, X_split, y_split in [
        ("train", X_train, y_train),
        ("validation", X_val, y_val),
        ("test", X_test, y_test),
    ]:
        metrics, cm = score_split(
            final_model,
            best_config["threshold"],
            X_split,
            y_split,
            split_name,
        )
        metric_rows.append(metrics)
        confusion_matrices[split_name] = cm

    final_metrics = pd.DataFrame(metric_rows)
    final_metrics.to_csv(output_dir / "final_model_metrics.csv", index=False)
    print("\nFinal logistic model metrics:")
    print(final_metrics.to_string(index=False))

    for split_name, cm in confusion_matrices.items():
        pd.DataFrame(
            cm,
            index=["actual_paid", "actual_defaulted"],
            columns=["pred_paid", "pred_defaulted"],
        ).to_csv(output_dir / f"confusion_matrix_{split_name}.csv")


if __name__ == "__main__":
    main()
