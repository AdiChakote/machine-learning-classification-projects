# German Credit Risk Prediction

A machine learning model that predicts whether a loan applicant is a credit
risk, based on the German Credit dataset. Built using Weight-of-Evidence
(WOE) encoding and an AdaBoost classifier, with an interactive Streamlit app
for live predictions.

## 🔗 Live App

**[Try the app here](https://machine-learning-classification-german-credit-risk.streamlit.app/)**

## Problem Statement

Given a set of applicant details (checking account status, credit history,
loan purpose, employment duration, existing savings, etc.), predict whether
the applicant is likely to be a credit risk. This is a binary classification
problem commonly used in credit scoring.

## Approach

- **Data preparation:** Stratified train/test split performed before any
  encoding, to avoid data leakage.
- **Feature encoding:** Weight-of-Evidence (WOE) binning fit only on the
  training set, then applied to both train and test sets.
- **Multicollinearity check:** VIF calculated for all WOE-encoded features;
  all values were below 5, so no features were dropped on that basis.
- **Model comparison:** Six classifiers were trained and evaluated —
  Logistic Regression, Decision Tree, Random Forest, AdaBoost, Gradient
  Boosting, and XGBoost.
- **Final model:** AdaBoost was selected based on test-set performance.

## Model Performance (Test Set)

| Metric    | Score  |
| --------- | ------ |
| Accuracy  | 0.8016 |
| Precision | 0.7278 |
| Recall    | 0.6475 |
| F1-Score  | 0.6853 |
| ROC-AUC   | 0.8616 |

AdaBoost achieved the highest accuracy, recall, and F1-score among all
evaluated models, with a ROC-AUC nearly identical to the best-performing
model (Logistic Regression, 0.8621). Recall and F1-score were prioritized
in model selection, since correctly identifying risky applicants matters
more than raw accuracy in a credit-risk context.

## Deployment

The final model, WOE binning rules, and feature list are serialized with
`joblib` and served through a Streamlit app (`app/app.py`), which takes
raw applicant details as form input and returns a risk prediction with
probability.

## Tech Stack

Python, Pandas, Scikit-learn, ScorecardPy (WOE binning), AdaBoost,
Streamlit

## Project Structure

```
01_German_Credit_Risk/
├── app/
│   ├── app.py                      # Streamlit app for live predictions
│   └── requirements.txt            # App dependencies
├── data/
│   └── german_credit_data.csv      # Raw dataset
├── notebooks/
│   └── german_credit.ipynb         # EDA, WOE binning, model training & comparison
├── output/
│   ├── final_adaboost_model.pkl    # Trained AdaBoost model
│   ├── woe_bins.pkl                # WOE binning rules
│   ├── model_features.pkl          # Final feature list used by the model
│   └── raw_features.pkl            # Raw feature list expected as input
└── README.md
```

## How to Run Locally

```bash
# Clone the repo
git clone https://github.com/AdiChakote/machine-learning-classification-projects.git
cd machine-learning-classification-projects/01_German_Credit_Risk/app

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

## Author

**Aditya Chakote**
GitHub: [@AdiChakote](https://github.com/AdiChakote)
