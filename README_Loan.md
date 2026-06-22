# Loan Default Risk Modeling with Structured and Text Features

## Problem

Consumer lenders need to identify loans with elevated default risk before capital is committed. This project builds a supervised machine learning workflow that predicts whether a LendingClub loan will be **Paid** or **Defaulted** using only information available at application time.

The primary business objective is not just high accuracy. Because defaults are the minority class, the project prioritizes recall and F1 for the default class while monitoring ROC-AUC and precision.

## Data

The analysis uses a LendingClub loan dataset loaded from:

`C:\Users\Krafc\Downloads\MSBA Capstone\loan.csv`

- Original dataset: 2,260,668 rows and 145 columns
- Records with borrower descriptions: 125,813 rows
- Final binary modeling sample: 125,498 loans
- Target: `loan_risk`
  - `Paid`: Fully paid loans
  - `Defaulted`: Charged off or defaulted loans

Loan statuses such as `Current`, `Late`, and `In Grace Period` were excluded from final binary modeling because their final repayment outcome was not yet known.

Key feature groups include:

- Loan terms: amount, installment, term, interest rate
- Borrower profile: income, employment length, home ownership
- Credit profile: delinquency history, open accounts, revolving balance/utilization
- Engineered ratios: loan-size-to-income, interest burden, credit history length
- Optional text branch: borrower `desc` field embedded with FinBERT

## Methodology

The workflow is organized to avoid data leakage and keep transformations reproducible.

1. **Target engineering**
   - Mapped completed loan outcomes into `Paid` and `Defaulted`.
   - Removed in-progress statuses from supervised model training.

2. **Feature engineering**
   - Created `loan_size_per_income`.
   - Created `interest_burden`.
   - Calculated `credit_history_months` from issue date and earliest credit line.

3. **Data cleaning**
   - Converted percentage fields to numeric values.
   - Parsed `term` and `emp_length`.
   - Used median imputation for skewed numerical variables with missing values.

4. **Train/validation/test split**
   - 70 percent train
   - 15 percent validation
   - 15 percent test
   - Stratified by target class

5. **Preprocessing**
   - Ordinal encoded `grade` and `sub_grade`.
   - One-hot encoded nominal categorical variables.
   - Applied log transforms to selected skewed numeric features.
   - Scaled numerical features.
   - Removed redundant/highly collinear features after correlation and VIF checks.

6. **Modeling**
   - Compared Logistic Regression, Random Forest, Balanced Random Forest, Neural Network, and XGBoost.
   - Tested no sampling, SMOTE, random oversampling, and random undersampling.
   - Tuned Logistic Regression hyperparameters and decision threshold with stratified cross-validation.
   - Built an experimental FinBERT + XGBoost hybrid model using borrower descriptions.

7. **Interpretability**
   - Used logistic coefficients for directional feature effects.
   - Used SHAP values for global feature importance and grouped feature importance.

## Analysis

The baseline modeling showed why accuracy alone was misleading. Several models achieved about 84 percent accuracy by predicting very few defaults, but recall on the default class was extremely low. For example, untuned Logistic Regression achieved 0.8435 accuracy but only 0.0208 recall.

Sampling changed the model behavior substantially. Random oversampling and undersampling both improved default recall to roughly 0.63 for Logistic Regression, with F1 around 0.36 and ROC-AUC around 0.69. This made Logistic Regression the most practical final model: it was competitive, interpretable, stable across folds, and easier to explain than more complex models.

The FinBERT + XGBoost branch tested whether borrower text descriptions improved performance. It achieved similar test AUC and F1 to the tabular model, but with a larger train/test performance gap and much higher computational cost. For a production-minded portfolio recommendation, the tabular logistic model is the better default choice.

## Results

### Model Comparison Highlights

| Model | Sampling | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | None | 0.8435 | 0.4621 | 0.0208 | 0.0398 | 0.6912 |
| Logistic Regression | SMOTE | 0.6351 | 0.2422 | 0.6294 | 0.3498 | 0.6832 |
| Logistic Regression | Oversampling | 0.6486 | 0.2513 | 0.6332 | 0.3598 | 0.6913 |
| Logistic Regression | Undersampling | 0.6478 | 0.2509 | 0.6335 | 0.3594 | 0.6912 |
| Balanced Random Forest | None | 0.6266 | 0.2391 | 0.6390 | 0.3480 | 0.6789 |
| XGBoost | Undersampling | 0.6154 | 0.2306 | 0.6277 | 0.3373 | 0.6664 |

### Final Logistic Regression Model

Best cross-validated configuration:

- `C`: 0.01
- `penalty`: L2
- `solver`: saga
- sampler: random undersampling
- threshold: 0.50

| Split | Accuracy | Recall | Precision | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Train | 0.6543 | 0.6282 | 0.2540 | 0.3617 | 0.6966 |
| Validation | 0.6501 | 0.6400 | 0.2536 | 0.3633 | 0.6948 |
| Test | 0.6487 | 0.6308 | 0.2509 | 0.3590 | 0.6905 |

### Cross-Validation Stability

Five-fold cross-validation showed stable performance:

- Mean accuracy: 0.6526
- Mean recall: 0.6262
- Mean precision: 0.2525
- Mean F1: 0.3599
- Mean ROC-AUC: 0.6958

### FinBERT + XGBoost Text Experiment

| Split | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Train | 0.7130 | 0.2999 | 0.6298 | 0.4063 | 0.7456 |
| Validation | 0.6918 | 0.2684 | 0.5654 | 0.3640 | 0.6926 |
| Test | 0.6872 | 0.2636 | 0.5603 | 0.3585 | 0.6902 |

The hybrid model did not materially outperform the tuned tabular model on test data.

## Conclusion

The final recommendation is an undersampled Logistic Regression model because it provides the best balance of recall, F1, interpretability, and operational simplicity. It identifies about 63 percent of defaulted loans on the test set while maintaining consistent validation and test performance.

The project also demonstrates an important modeling lesson: for imbalanced credit-risk problems, high accuracy can hide poor default detection. Model selection should be aligned with the cost of missed defaults, using recall, F1, ROC-AUC, calibration, and interpretability rather than accuracy alone.

## Repository Files

- `README.md`: Portfolio-ready project summary
- `loan_default_risk_modeling_cleaned.md`: Cleaned notebook-style workflow with reusable code sections
- `loan_default_risk_modeling.py`: Reproducible script wired to the local source CSV path
- `requirements.txt`: Python dependencies

## How to Reproduce

Run the script directly. It will look for the CSV at `C:\Users\Krafc\Downloads\MSBA Capstone\loan.csv` first, then fall back to `data/loan.csv` or `loan.csv`.

```bash
pip install -r requirements.txt
python loan_default_risk_modeling.py
```

The FinBERT branch is optional and computationally expensive. It can be skipped without affecting the main tabular model results.
