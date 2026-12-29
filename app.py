from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from churn import score_customers


@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).resolve().parent / "models" / "churn_model.pkl")


artifact = load_model()
st.title("Customer Churn Prediction")
st.write("Estimate churn risk and see whether to flag a customer for retention review.")
st.caption("Use sample values. Leave any unknown fields blank.")

yes_no = ["Yes", "No"]
internet_add_on = ["Yes", "No", "No internet service"]

with st.form("customer"):
    st.subheader("Account and billing")
    tenure = st.number_input("Tenure (months)", min_value=0, value=None, placeholder="e.g. 5")
    monthly_charges = st.number_input("Monthly charges", min_value=0.0, value=None, placeholder="e.g. 70")
    total_charges = st.number_input("Total charges", min_value=0.0, value=None, placeholder="e.g. 350")
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"], index=None)
    paperless = st.selectbox("Paperless billing", yes_no, index=None)
    payment_method = st.selectbox(
        "Payment method",
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        index=None,
    )

    st.subheader("Services")
    phone = st.selectbox("Phone service", yes_no, index=None)
    multiple_lines = st.selectbox("Multiple lines", ["Yes", "No", "No phone service"], index=None)
    internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"], index=None)
    online_security = st.selectbox("Online security", internet_add_on, index=None)
    online_backup = st.selectbox("Online backup", internet_add_on, index=None)
    device_protection = st.selectbox("Device protection", internet_add_on, index=None)
    tech_support = st.selectbox("Tech support", internet_add_on, index=None)
    streaming_tv = st.selectbox("Streaming TV", internet_add_on, index=None)
    streaming_movies = st.selectbox("Streaming movies", internet_add_on, index=None)

    st.subheader("Customer details")
    gender = st.selectbox("Gender", ["Male", "Female"], index=None)
    senior = st.selectbox("Senior citizen", yes_no, index=None)
    partner = st.selectbox("Partner", yes_no, index=None)
    dependents = st.selectbox("Dependents", yes_no, index=None)
    submitted = st.form_submit_button("Score customer")

if submitted:
    customer = {
        "gender": gender,
        "SeniorCitizen": {"Yes": 1, "No": 0}.get(senior),
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple_lines,
        "InternetService": internet,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }
    missing_count = sum(value is None for value in customer.values())
    if missing_count == len(customer):
        st.warning("Enter at least one customer detail to score.")
        st.stop()

    # shortcut: this warning uses a field count, revisit with measured missing-data performance.
    if missing_count > 6:
        st.warning(f"{missing_count} fields are blank. Treat this score with caution.")

    score = score_customers(pd.DataFrame([customer]), artifact["preprocessor"], artifact["model"])[0]
    threshold = artifact["threshold"]
    flag = "Yes" if score >= threshold else "No"
    st.metric("Churn risk score", f"{score:.3f}")
    st.write(f"**Flag for retention review? {flag}**")
    st.caption(f"{artifact['model_name']} flags scores of {threshold:.3f} or higher. Scores are uncalibrated.")
