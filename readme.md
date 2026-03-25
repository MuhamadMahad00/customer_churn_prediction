# Customer Churn Prediction using Machine Learning

Predicts telecom customer churn using classification models with class-imbalance handling and a reusable inference pipeline.

## Why This Project

Customer churn directly impacts recurring revenue. This project builds a practical ML workflow to identify high-risk customers early and support retention decisions.

## Project Highlights

- Built an end-to-end notebook pipeline from raw CSV to prediction.
- Handled class imbalance with `SMOTE` on training data.
- Compared `DecisionTree`, `RandomForest`, and `XGBoost` using 5-fold cross-validation.
- Selected `RandomForest` as the final model in this workflow.
- Saved model and encoders as artifacts for repeatable inference.

## Dataset

- File: `WA_Fn-UseC_-Telco-Customer-Churn.csv`
- Records: 7,043
- Target: `Churn` (`Yes/No`)
- Key feature groups: demographics, subscription/services, contract and billing, monthly/total charges.

## Tech Stack

- Python
- Pandas, NumPy
- Matplotlib, Seaborn
- scikit-learn
- imbalanced-learn (`SMOTE`)
- XGBoost
- Pickle

## Workflow

1. Load data and remove non-predictive ID column.
2. Clean `TotalCharges` blanks and cast to numeric.
3. Perform EDA on numeric and categorical features.
4. Encode categorical columns with `LabelEncoder`.
5. Split train/test (`test_size=0.2`, `random_state=42`).
6. Balance only training data using `SMOTE`.
7. Train and compare models with cross-validation.
8. Evaluate best model on untouched test data.
9. Save artifacts for deployment-style prediction.

## Evaluation

Evaluation in notebook includes:

- Accuracy
- Confusion Matrix
- Classification Report (Precision, Recall, F1-score)

Note: test data remains imbalanced to reflect real-world behavior.

## Model Artifacts

- `customer_churn_model.pkl`: trained model + feature names
- `encoders.pkl`: saved label encoders for categorical inputs

## How to Run

Install dependencies:

```bash
pip install pandas numpy scikit-learn xgboost imbalanced-learn matplotlib seaborn
```

Run notebook:

```bash
jupyter notebook Customer_Churn_Prediction_using_ML.ipynb
```

Then execute cells top-to-bottom.

## Inference Example

```python
import pickle
import pandas as pd

with open("customer_churn_model.pkl", "rb") as f:
    model_data = pickle.load(f)

with open("encoders.pkl", "rb") as f:
    encoders = pickle.load(f)

model = model_data["model"]
feature_names = model_data["features_names"]

# Build input_data_df with same feature schema, then apply encoders
# prediction = model.predict(input_data_df)
```

## Limitations

- Label encoding imposes ordinal mapping on nominal categories.
- Models are mostly used with default hyperparameters.
- No production API/UI layer in current version.

## Next Improvements

- Hyperparameter tuning (`GridSearchCV` / `RandomizedSearchCV`)
- Additional metrics (ROC-AUC, PR-AUC)
- Better interpretability (SHAP)
- Packaging as a small API for deployment

## License

For educational use. Refer to the original Telco dataset source for dataset licensing details.
