"""Streamlit app: score one customer or a whole CSV for churn risk.

Run locally:  streamlit run app/app.py
"""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "churn_model.joblib"

st.set_page_config(page_title="Churn Risk Scorer", page_icon="📉", layout="centered")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def risk_label(p: float, thr: float) -> str:
    if p >= max(thr, 0.7):
        return "🔴 High"
    if p >= thr:
        return "🟠 Medium"
    return "🟢 Low"


bundle = load_model()
pipe, thr = bundle["pipeline"], bundle["threshold"]

st.title("📉 Customer Churn Risk Scorer")
st.caption(f"Model: {bundle['model_name']} · decision threshold: {thr}")

tab_one, tab_batch = st.tabs(["Single customer", "Batch (CSV)"])

with tab_one:
    c1, c2 = st.columns(2)
    with c1:
        tenure = st.slider("Tenure (months)", 0, 72, 12)
        monthly = st.number_input("Monthly charges", 15.0, 150.0, 70.0, step=1.0)
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
        payment = st.selectbox("Payment method", ["Electronic check", "Mailed check",
                                                  "Bank transfer (automatic)", "Credit card (automatic)"])
    with c2:
        security = st.selectbox("Online security", ["No", "Yes", "No internet service"])
        support = st.selectbox("Tech support", ["No", "Yes", "No internet service"])
        paperless = st.selectbox("Paperless billing", ["Yes", "No"])
        senior = st.selectbox("Senior citizen", ["No", "Yes"])
        partner = st.selectbox("Partner", ["No", "Yes"])

    customer = pd.DataFrame([{
        "gender": "Female", "SeniorCitizen": senior, "Partner": partner, "Dependents": "No",
        "tenure": tenure, "PhoneService": "Yes", "MultipleLines": "No", "InternetService": internet,
        "OnlineSecurity": security, "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": support,
        "StreamingTV": "No", "StreamingMovies": "No", "Contract": contract, "PaperlessBilling": paperless,
        "PaymentMethod": payment, "MonthlyCharges": monthly, "TotalCharges": monthly * tenure,
    }])

    p = float(pipe.predict_proba(customer)[:, 1][0])
    st.metric("Churn probability", f"{p:.0%}", help="Probability that this customer leaves")
    st.subheader(f"Risk: {risk_label(p, thr)}")
    if p >= thr:
        st.info("Suggested action: offer a contract upgrade (1–2 years) or a tech-support bundle.")

with tab_batch:
    st.write("Upload a CSV with the same columns as the Telco dataset (without `Churn`).")
    file = st.file_uploader("CSV file", type="csv")
    if file:
        df = pd.read_csv(file)
        if "TotalCharges" in df:
            df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
        if "SeniorCitizen" in df and df["SeniorCitizen"].dtype != object:
            df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
        df["churn_probability"] = pipe.predict_proba(df)[:, 1].round(3)
        df["risk"] = df["churn_probability"].apply(lambda v: risk_label(v, thr))
        st.dataframe(df.sort_values("churn_probability", ascending=False), use_container_width=True)
        st.download_button("Download scored CSV", df.to_csv(index=False), "scored_customers.csv")
