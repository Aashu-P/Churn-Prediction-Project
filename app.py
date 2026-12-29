from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from churn import explain_customers


SAMPLE_CUSTOMER = {
    "tenure": 5,
    "MonthlyCharges": 89.90,
    "TotalCharges": 449.50,
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "No",
    "gender": "Female",
    "SeniorCitizen": "No",
    "Partner": "Yes",
    "Dependents": "No",
}


@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).resolve().parent / "models" / "churn_model.pkl")


def load_sample():
    st.session_state.update(SAMPLE_CUSTOMER)


def feature_labels(names):
    labels = names.str.replace(r"(?<=[a-z])(?=[A-Z])", " ", regex=True)
    return labels.str.replace(r"^[a-z]", lambda match: match[0].upper(), regex=True)


st.set_page_config(page_title="Customer Churn Prediction", layout="wide")
artifact = load_model()
st.title("Customer Churn Prediction")
st.write("Score telecom churn risk and see which customer details influence the retention flag.")

yes_no = ["Yes", "No"]
internet_add_on = ["Yes", "No", "No internet service"]
inputs, results = st.columns([1, 1.2], gap="large")

with inputs:
    sample_clicked = st.button("Try a sample customer", on_click=load_sample)

    with st.form("customer"):
        st.subheader("Customer profile")
        st.caption("Enter sample details. Unknown fields can stay blank.")
        account, billing = st.columns(2)
        with account:
            st.number_input("Tenure (months)", min_value=0, value=None, key="tenure")
            st.number_input("Monthly charges", min_value=0.0, value=None, key="MonthlyCharges")
            st.number_input("Total charges", min_value=0.0, value=None, key="TotalCharges")
        with billing:
            st.selectbox("Contract", ["Month-to-month", "One year", "Two year"], index=None, key="Contract")
            st.selectbox("Paperless billing", yes_no, index=None, key="PaperlessBilling")
            st.selectbox(
                "Payment method",
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
                index=None, key="PaymentMethod",
            )

        with st.expander("Services"):
            st.selectbox("Phone service", yes_no, index=None, key="PhoneService")
            st.selectbox("Multiple lines", ["Yes", "No", "No phone service"], index=None, key="MultipleLines")
            st.selectbox("Internet service", ["DSL", "Fiber optic", "No"], index=None, key="InternetService")
            st.selectbox("Online security", internet_add_on, index=None, key="OnlineSecurity")
            st.selectbox("Online backup", internet_add_on, index=None, key="OnlineBackup")
            st.selectbox("Device protection", internet_add_on, index=None, key="DeviceProtection")
            st.selectbox("Tech support", internet_add_on, index=None, key="TechSupport")
            st.selectbox("Streaming TV", internet_add_on, index=None, key="StreamingTV")
            st.selectbox("Streaming movies", internet_add_on, index=None, key="StreamingMovies")

        with st.expander("Customer details"):
            st.selectbox("Gender", ["Male", "Female"], index=None, key="gender")
            st.selectbox("Senior citizen", yes_no, index=None, key="SeniorCitizen")
            st.selectbox("Partner", yes_no, index=None, key="Partner")
            st.selectbox("Dependents", yes_no, index=None, key="Dependents")

        submitted = st.form_submit_button("Score customer", type="primary", width="stretch")

with results:
    with st.container(border=True):
        st.subheader("Retention review")
        if submitted or sample_clicked:
            customer = {field: st.session_state[field] for field in SAMPLE_CUSTOMER}
            customer["SeniorCitizen"] = {"Yes": 1, "No": 0}.get(customer["SeniorCitizen"])
            missing_count = sum(value is None for value in customer.values())

            if missing_count == len(customer):
                st.warning("Enter at least one customer detail to score.")
            else:
                # shortcut: this warning uses a field count, revisit with measured missing-data performance.
                if missing_count > 6:
                    st.warning(f"{missing_count} fields are blank. Treat this score with caution.")

                scores, contributions, _ = explain_customers(
                    pd.DataFrame([customer]), artifact["preprocessor"], artifact["model"]
                )
                score = scores[0]
                threshold = artifact["threshold"]
                score_card, flag_card = st.columns(2)
                score_card.metric("Churn risk score", f"{score:.3f}")
                flag_card.metric("Flag for outreach", "Yes" if score >= threshold else "No")
                st.caption(
                    f"{artifact['model_name']} flags scores of {threshold:.3f} or higher. "
                    "Scores are uncalibrated."
                )

                st.subheader("Why this score?")
                effects = contributions.iloc[0].sort_values(key=lambda values: values.abs(), ascending=False).head(5)
                factors = effects.rename_axis("Feature").reset_index(name="Contribution")
                factors["Feature"] = feature_labels(factors["Feature"])
                factors["Color"] = factors["Contribution"].ge(0).map({True: "#A84031", False: "#087A70"})
                st.bar_chart(
                    factors, x="Feature", y="Contribution", color="Color", horizontal=True, sort=False,
                    x_label="", y_label="Contribution to churn log-odds", height=230,
                    alt="Five largest contributions to this customer's churn score.",
                )
                st.caption("Positive values raise the score. Negative values lower it. Blank fields are filled in.")
        else:
            st.write("Try the sample or score a customer to see the churn risk, outreach flag, and top factors.")

    with st.expander("What matters across customers"):
        importance = artifact["permutation_importance"].head(10).reset_index()
        importance["Feature"] = feature_labels(importance["Feature"])
        st.bar_chart(
            importance, x="Feature", y="Mean drop", horizontal=True, sort=False,
            x_label="", y_label="Mean drop in average precision", color="#087A70", height=310,
            alt="Top ten model inputs by average precision lost when shuffled.",
        )
        st.caption(
            "Larger drops mean the model relied more on that input on the test set. "
            "Related inputs can share predictive information."
        )
