import streamlit as st
import joblib

# Load trained model
model = joblib.load("models/credit_model.pkl")

st.title("Credit Scoring Model")

st.write("Enter Customer Details")

age = st.number_input("Age", 18, 100, 30)

annual_income = st.number_input("Annual Income", value=50000.0)

monthly_income = st.number_input("Monthly Income", value=4000.0)

credit_score = st.number_input("Credit Score", 300, 900, 700)

loan_amount = st.number_input("Loan Amount", value=10000.0)

interest_rate = st.number_input("Interest Rate", value=10.0)

loan_term = st.number_input("Loan Term (Months)", value=36)

debt_ratio = st.number_input("Debt To Income Ratio", value=0.2)

if st.button("Predict"):

    # Dummy values for categorical columns
    gender = 1
    marital_status = 1
    education_level = 1
    employment_status = 1
    loan_purpose = 1
    grade_subgrade = 1

    num_open_accounts = 5
    total_credit_limit = 50000
    current_balance = 15000
    delinquency_history = 0
    public_records = 0
    num_of_delinquencies = 0

    data = [[
        age,
        gender,
        marital_status,
        education_level,
        annual_income,
        monthly_income,
        employment_status,
        debt_ratio,
        credit_score,
        loan_amount,
        loan_purpose,
        interest_rate,
        loan_term,
        loan_amount / loan_term,
        grade_subgrade,
        num_open_accounts,
        total_credit_limit,
        current_balance,
        delinquency_history,
        public_records,
        num_of_delinquencies
    ]]

    prediction = model.predict(data)

    if prediction[0] == 1:
        st.success("✅ Loan Will Be Paid Back")
    else:
        st.error("❌ Loan Will Not Be Paid Back")