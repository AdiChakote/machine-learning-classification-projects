import os
import streamlit as st
import pandas as pd
import joblib
import scorecardpy as sc


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "..", "output")

@st.cache_resource
def load_artifacts():
    model = joblib.load(os.path.join(OUTPUT_DIR, "final_adaboost_model.pkl"))
    bins = joblib.load(os.path.join(OUTPUT_DIR, "woe_bins.pkl"))
    features = joblib.load(os.path.join(OUTPUT_DIR, "model_features.pkl"))
    return model, bins, features

model, bins, model_features = load_artifacts()


def predict_credit_risk(input_data):
    input_data = input_data.copy()

    if "CustomerID" in input_data.columns:
        input_data = input_data.drop(columns=["CustomerID"])

    input_woe = sc.woebin_ply(input_data, bins)
    input_woe = input_woe[model_features]

    prediction = model.predict(input_woe)[0]
    probability = model.predict_proba(input_woe)[0][1]

    return prediction, probability


st.set_page_config(page_title="German Credit Risk Predictor", page_icon="💳")
st.title("💳 German Credit Risk Predictor")
st.write("Enter customer details to predict credit risk.")

with st.form("credit_form"):
    col1, col2 = st.columns(2)

    with col1:
        checking_status = st.selectbox(
            "Checking Account Status",
            ["no_checking", "less_0", "0_to_200", "greater_200"]
        )
        loan_duration = st.number_input("Loan Duration (months)", min_value=1, max_value=100, value=12)
        credit_history = st.selectbox(
            "Credit History",
            ["no_credits", "all_credits_paid_back", "credits_paid_to_date",
             "prior_payments_delayed", "outstanding_credit"]
        )
        loan_purpose = st.selectbox(
            "Loan Purpose",
            ["car_new", "car_used", "furniture", "radio_tv", "appliances",
             "repairs", "education", "vacation", "retraining", "business", "other"]
        )
        loan_amount = st.number_input("Loan Amount", min_value=100, max_value=100000, value=2000)
        existing_savings = st.selectbox(
            "Existing Savings",
            ["unknown", "less_100", "100_to_500", "500_to_1000", "greater_1000"]
        )
        employment_duration = st.selectbox(
            "Employment Duration",
            ["unemployed", "less_1", "1_to_4", "4_to_7", "greater_7"]
        )
        installment_percent = st.number_input("Installment Percent (% of income)", min_value=1, max_value=10, value=3)
        sex = st.selectbox("Sex", ["male", "female"])
        others_on_loan = st.selectbox("Others on Loan", ["none", "co-applicant", "guarantor"])

    with col2:
        current_residence_duration = st.number_input("Current Residence Duration (years)", min_value=1, max_value=10, value=2)
        owns_property = st.selectbox(
            "Owns Property",
            ["real_estate", "savings_insurance", "unknown", "car_other"]
        )
        age = st.number_input("Age", min_value=18, max_value=100, value=30)
        installment_plans = st.selectbox("Installment Plans", ["none", "bank", "stores"])
        housing = st.selectbox("Housing", ["own", "rent", "free"])
        existing_credits_count = st.number_input("Existing Credits Count", min_value=1, max_value=10, value=1)
        job = st.selectbox("Job", ["unskilled", "skilled", "management_self-employed", "unemployed"])
        dependents = st.number_input("Dependents", min_value=1, max_value=5, value=1)
        telephone = st.selectbox("Telephone", ["none", "yes"])
        foreign_worker = st.selectbox("Foreign Worker", ["yes", "no"])

    submitted = st.form_submit_button("Predict Risk")

if submitted:
    input_df = pd.DataFrame([{
        "CheckingStatus": checking_status,
        "LoanDuration": loan_duration,
        "CreditHistory": credit_history,
        "LoanPurpose": loan_purpose,
        "LoanAmount": loan_amount,
        "ExistingSavings": existing_savings,
        "EmploymentDuration": employment_duration,
        "InstallmentPercent": installment_percent,
        "Sex": sex,
        "OthersOnLoan": others_on_loan,
        "CurrentResidenceDuration": current_residence_duration,
        "OwnsProperty": owns_property,
        "Age": age,
        "InstallmentPlans": installment_plans,
        "Housing": housing,
        "ExistingCreditsCount": existing_credits_count,
        "Job": job,
        "Dependents": dependents,
        "Telephone": telephone,
        "ForeignWorker": foreign_worker,
    }])

    prediction, probability = predict_credit_risk(input_df)

    st.subheader("Result")
    if prediction == 1:
        st.error(f"⚠️ Risk — Probability: {probability:.2%}")
    else:
        st.success(f"✅ No Risk — Probability of Risk: {probability:.2%}")