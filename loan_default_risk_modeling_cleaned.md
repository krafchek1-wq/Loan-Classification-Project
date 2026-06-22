# Loan Default Risk Modeling

This cleaned notebook version turns the original exploratory script into a concise, presentation-ready workflow. It keeps the project organized around the core data science story: define the credit-risk problem, prepare application-time features, compare imbalanced-class modeling strategies, tune the final model, and interpret the results.

## 1. Problem

The objective is to predict whether a loan will be **Paid** or **Defaulted** using borrower, loan, and credit attributes available at application time. Because defaulted loans are the minority class, the model is evaluated primarily with default-class recall, F1, and ROC-AUC rather than accuracy alone.

## 2. Data

```python
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from imblearn.ensemble import BalancedRandomForestClassifier
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler

import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

import shap
import torch
from transformers import AutoModel, AutoTokenizer
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
DATA_PATH = Path(r"C:\Users\Krafc\Downloads\MSBA Capstone\loan.csv")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


def make_one_hot_encoder():
    try:
        return OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(drop="first", handle_unknown="ignore", sparse=False)
```

```python
raw_df = pd.read_csv(DATA_PATH, low_memory=False)
print(f"Original shape: {raw_df.shape}")

raw_df["desc"] = raw_df["desc"].replace(" ", np.nan)
raw_df = raw_df[raw_df["desc"].notna()].copy()
print(f"Rows with borrower descriptions: {raw_df.shape}")
```

The source dataset contains 2,260,668 loan records and 145 columns. Because the text experiment uses borrower descriptions, the modeling dataset is restricted to the 125,813 loans with non-empty `desc` values.

## 3. Methodology

### 3.1 Target Definition

```python
STATUS_MAPPING = {
    "Fully Paid": "Paid",
    "Does not meet the credit policy. Status:Fully Paid": "Paid",
    "Charged Off": "Defaulted",
    "Default": "Defaulted",
    "Does not meet the credit policy. Status:Charged Off": "Defaulted",
}

raw_df["loan_risk"] = raw_df["loan_status"].map(STATUS_MAPPING)
raw_df[["loan_status", "loan_risk"]].drop_duplicates()
```

Only completed outcomes are kept. In-progress statuses such as `Current`, `Late`, and `In Grace Period` are excluded because their final outcome is unknown.

### 3.2 Feature Engineering

```python
def build_application_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["interest_burden"] = df["installment"] / (df["annual_inc"] / 12 + 1)
    df["loan_size_per_income"] = df["loan_amnt"] / (df["annual_inc"] + 1)

    df["earliest_cr_line"] = pd.to_datetime(df["earliest_cr_line"], errors="coerce")
    df["issue_d"] = pd.to_datetime(df["issue_d"], errors="coerce")
    df["credit_history_months"] = (
        (df["issue_d"] - df["earliest_cr_line"]).dt.days // 30
    )

    selected_features = [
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
        "desc",
    ]

    available_features = [col for col in selected_features if col in df.columns]
    return df[available_features + ["loan_risk"]].copy()


loan_df = build_application_features(raw_df)
loan_df = loan_df[loan_df["loan_risk"].isin(["Paid", "Defaulted"])].copy()
print(loan_df.shape)
```

### 3.3 Cleaning and Missing Values

```python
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


loan_df = clean_numeric_fields(loan_df)

numeric_cols_with_na = loan_df.select_dtypes(include=np.number).columns[
    loan_df.select_dtypes(include=np.number).isna().any()
]

for col in numeric_cols_with_na:
    loan_df[col] = loan_df[col].fillna(loan_df[col].median())

loan_df.isna().sum().sort_values(ascending=False).head()
```

Median imputation is used because the numerical variables with missingness are skewed and have relatively low missingness.

### 3.4 Train, Validation, and Test Split

```python
tabular_df = loan_df.drop(columns=["desc"]).copy()
tabular_df["loan_risk"] = tabular_df["loan_risk"].map({"Paid": 0, "Defaulted": 1})

X = tabular_df.drop(columns=["loan_risk"])
y = tabular_df["loan_risk"]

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
```

### 3.5 Encoding, Scaling, and Multicollinearity

```python
def encode_credit_grades(train, val, test):
    grade_order = list("ABCDEFG")
    subgrade_order = [f"{grade}{num}" for grade in grade_order for num in range(1, 6)]

    grade_map = {grade: idx for idx, grade in enumerate(grade_order)}
    subgrade_map = {subgrade: idx for idx, subgrade in enumerate(subgrade_order)}

    for frame in [train, val, test]:
        frame["grade"] = frame["grade"].map(grade_map)
        frame["sub_grade"] = frame["sub_grade"].map(subgrade_map)

    return train, val, test


def one_hot_encode(train, val, test):
    nominal_cols = [
        "home_ownership",
        "verification_status",
        "purpose",
        "initial_list_status",
        "application_type",
    ]
    nominal_cols = [col for col in nominal_cols if col in train.columns]

    encoder = make_one_hot_encoder()
    train_encoded = encoder.fit_transform(train[nominal_cols])
    val_encoded = encoder.transform(val[nominal_cols])
    test_encoded = encoder.transform(test[nominal_cols])

    encoded_cols = encoder.get_feature_names_out(nominal_cols)

    def combine(frame, encoded):
        encoded_df = pd.DataFrame(encoded, columns=encoded_cols, index=frame.index)
        return pd.concat([frame.drop(columns=nominal_cols), encoded_df], axis=1)

    return combine(train, train_encoded), combine(val, val_encoded), combine(test, test_encoded)


X_train, X_val, X_test = [frame.copy() for frame in (X_train, X_val, X_test)]
X_train, X_val, X_test = encode_credit_grades(X_train, X_val, X_test)
X_train, X_val, X_test = one_hot_encode(X_train, X_val, X_test)

skewed_cols = ["annual_inc", "revol_bal", "dti", "loan_size_per_income"]
skewed_cols = [col for col in skewed_cols if col in X_train.columns]

for frame in [X_train, X_val, X_test]:
    for col in skewed_cols:
        frame[col] = np.log1p(frame[col].clip(lower=0))

for col in ["installment", "interest_burden"]:
    if col in X_train.columns:
        X_train = X_train.drop(columns=col)
        X_val = X_val.drop(columns=col)
        X_test = X_test.drop(columns=col)

if "grade" in X_train.columns:
    X_train = X_train.drop(columns="grade")
    X_val = X_val.drop(columns="grade")
    X_test = X_test.drop(columns="grade")

scaler = StandardScaler()
num_cols = X_train.select_dtypes(include=np.number).columns
X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
X_val[num_cols] = scaler.transform(X_val[num_cols])
X_test[num_cols] = scaler.transform(X_test[num_cols])
```

The original notebook included both correlation and VIF checks. `installment`, `interest_burden`, and `grade` were removed because they were redundant with stronger or more granular features.

## 4. Analysis

### 4.1 Model Evaluation Helpers

```python
def evaluate_predictions(y_true, y_pred, y_prob):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auc": roc_auc_score(y_true, y_prob),
    }


def fit_and_score(model, X_tr, y_tr, X_te, y_te, name):
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    y_prob = model.predict_proba(X_te)[:, 1]
    scores = evaluate_predictions(y_te, y_pred, y_prob)
    scores["model"] = name
    return scores
```

### 4.2 Sampling and Model Comparison

```python
samplers = {
    "none": None,
    "smote": SMOTE(random_state=RANDOM_STATE),
    "oversample": RandomOverSampler(random_state=RANDOM_STATE),
    "undersample": RandomUnderSampler(random_state=RANDOM_STATE),
}

models = {
    "logistic": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "random_forest": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
    "balanced_rf": BalancedRandomForestClassifier(random_state=RANDOM_STATE),
    "neural_net": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=RANDOM_STATE),
    "xgboost": XGBClassifier(eval_metric="logloss", random_state=RANDOM_STATE),
}

comparison_rows = []

for sampler_name, sampler in samplers.items():
    if sampler is None:
        X_res, y_res = X_train, y_train
    else:
        X_res, y_res = sampler.fit_resample(X_train, y_train)

    for model_name, model in models.items():
        scores = fit_and_score(
            model,
            X_res,
            y_res,
            X_test,
            y_test,
            f"{model_name} ({sampler_name})",
        )
        comparison_rows.append(scores)

comparison_df = pd.DataFrame(comparison_rows).sort_values("auc", ascending=False)
comparison_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
comparison_df.head(10)
```

Accuracy was highest for models that predicted very few defaults. Logistic Regression with oversampling or undersampling provided a better operating point for detecting default risk.

## 5. Results

### 5.1 Final Logistic Regression Model

```python
param_grid = {
    "C": [0.01, 0.1, 1, 10],
    "penalty": ["l1", "l2"],
    "solver": ["liblinear", "saga"],
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
thresholds = np.linspace(0.05, 0.50, 100)

search_rows = []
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
                X_fold_train = X_train.iloc[train_idx]
                y_fold_train = y_train.iloc[train_idx]
                X_fold_val = X_train.iloc[val_idx]

                pipeline.fit(X_fold_train, y_fold_train)
                oof_prob[val_idx] = pipeline.predict_proba(X_fold_val)[:, 1]

            f1_by_threshold = [
                f1_score(y_train, (oof_prob >= threshold).astype(int))
                for threshold in thresholds
            ]
            best_idx = int(np.argmax(f1_by_threshold))

            row = {
                "C": C,
                "penalty": penalty,
                "solver": solver,
                "best_threshold": thresholds[best_idx],
                "f1": f1_by_threshold[best_idx],
                "auc": roc_auc_score(y_train, oof_prob),
            }
            search_rows.append(row)

            if best_config is None or row["f1"] > best_config["f1"]:
                best_config = row

search_df = pd.DataFrame(search_rows).sort_values("f1", ascending=False)
search_df.to_csv(OUTPUT_DIR / "logistic_hyperparameter_results.csv", index=False)
best_config
```

```python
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
best_threshold = best_config["best_threshold"]


def score_split(name, X_split, y_split):
    y_prob = final_model.predict_proba(X_split)[:, 1]
    y_pred = (y_prob >= best_threshold).astype(int)
    scores = evaluate_predictions(y_split, y_pred, y_prob)
    scores["split"] = name
    return scores


final_metrics = pd.DataFrame(
    [
        score_split("train", X_train, y_train),
        score_split("validation", X_val, y_val),
        score_split("test", X_test, y_test),
    ]
)

final_metrics.to_csv(OUTPUT_DIR / "final_model_metrics.csv", index=False)
final_metrics
```

Final test metrics:

- Accuracy: 0.6487
- Recall: 0.6308
- Precision: 0.2509
- F1: 0.3590
- ROC-AUC: 0.6905

### 5.2 Interpretability

```python
logistic_model = final_model.named_steps["model"]

coefs = pd.DataFrame(
    {
        "feature": X_train.columns,
        "coefficient": logistic_model.coef_[0],
    }
)
coefs["abs_coefficient"] = coefs["coefficient"].abs()
coefs = coefs.sort_values("abs_coefficient", ascending=False)
coefs.to_csv(OUTPUT_DIR / "logistic_feature_importance.csv", index=False)
coefs.head(15)
```

```python
explainer = shap.LinearExplainer(logistic_model, X_train)
shap_values = explainer.shap_values(X_test)

shap.summary_plot(shap_values, X_test, show=False)
plt.title("SHAP Summary Plot - Logistic Regression")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "shap_summary_plot_logistic.png", dpi=300, bbox_inches="tight")
plt.show()
```

The final model is intentionally interpretable. Coefficients and SHAP values can be used to explain which borrower and credit characteristics increase or decrease predicted default risk.

### 5.3 Optional FinBERT + XGBoost Text Branch

```python
SAMPLE_SIZE = 25_000
BERT_MAX_LEN = 128
PCA_COMPONENTS = 80

bert_df = loan_df.drop(columns=["installment", "interest_burden", "grade"], errors="ignore")
bert_df, _ = train_test_split(
    bert_df,
    train_size=min(SAMPLE_SIZE, len(bert_df)),
    random_state=RANDOM_STATE,
    stratify=bert_df["loan_risk"],
)
bert_df = bert_df.reset_index(drop=True)

text_data = bert_df["desc"].tolist()
numeric_features = bert_df.drop(columns=["desc", "loan_risk"]).copy()

for col in numeric_features.select_dtypes(include=["object", "category"]).columns:
    numeric_features[col] = LabelEncoder().fit_transform(numeric_features[col].astype(str))

y_bert = bert_df["loan_risk"].map({"Paid": 0, "Defaulted": 1}).values
numeric_features = numeric_features.values
```

```python
tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
bert_model = AutoModel.from_pretrained("ProsusAI/finbert").to("cpu")
bert_model.eval()


def get_finbert_embeddings(texts, batch_size=32):
    embeddings = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        inputs = tokenizer(
            batch,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=BERT_MAX_LEN,
        ).to("cpu")

        with torch.no_grad():
            outputs = bert_model(**inputs)

        hidden = outputs.last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1).float()
        mean_pool = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        cls_pool = hidden[:, 0, :]
        embeddings.append(torch.cat([cls_pool, mean_pool], dim=1).cpu().numpy())

    return np.vstack(embeddings)
```

The text model is useful as an experiment, but it did not materially outperform the tabular model on the held-out test set.

| Model | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Tuned tabular Logistic Regression | 0.6487 | 0.2509 | 0.6308 | 0.3590 | 0.6905 |
| FinBERT + XGBoost | 0.6872 | 0.2636 | 0.5603 | 0.3585 | 0.6902 |

## 6. Conclusion

The final recommendation is the tuned Logistic Regression model with random undersampling. It produces stable validation and test performance, detects roughly 63 percent of defaults, and remains easy to explain with coefficients and SHAP values.

The project also shows why class imbalance handling matters in credit-risk modeling. A high-accuracy classifier can fail to detect defaults, so model selection should be guided by the business cost of false negatives and evaluated with recall, F1, ROC-AUC, and interpretability.
