import io
import os
import pandas as pd
import streamlit as st
from predict import score_loans, score_single_applicant

st.set_page_config(page_title="SACCO Loan Default Risk Scorer", layout="wide")

st.title("Kenyan SACCO Credit Risk & Loan Approval Tool")
st.markdown(
    "Evaluate **single walk-in applicants** or **batch-score Excel spreadsheets** with automated **Reason Codes** for Credit Committee review."
)

MODEL_PATH = "sacco_default_model_v1.pkl"

if not os.path.exists(MODEL_PATH):
    st.error(
        f"Model file `{MODEL_PATH}` not found in the current directory. "
        "Please run `01_sacco_credit_risk_pipeline.ipynb` first to generate it."
    )
    st.stop()

tab1, tab2 = st.tabs(["Single Applicant Assessment", "Batch Excel Scoring"])

# ==========================================
# TAB 1: SINGLE APPLICANT FORM
# ==========================================
with tab1:
    st.subheader("Walk-In Member Application")

    with st.form("single_applicant_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**Borrower Profile**")
            age = st.number_input("Age", min_value=18, max_value=90, value=36)
            education = st.selectbox(
                "Education Level", ["Primary", "Secondary", "Tertiary", "None/Informal"], index=1
            )
            marital = st.selectbox("Marital Status", ["Married", "Single", "Widowed", "Divorced"])
            household_size = st.number_input("Household Size", min_value=1, max_value=20, value=4)
            gender = st.selectbox("Household Head Gender", ["Female", "Male"])
            county = st.selectbox(
                "County",
                [
                    "Machakos", "Nairobi", "Mombasa", "Kiambu", "Nakuru",
                    "Kisumu", "Uasin Gishu", "Murang'a", "Nyeri", "Embu"
                ],
            )
            location_type = st.selectbox("Location Type", ["Rural", "Urban"])

        with col2:
            st.markdown("**Business & Financial Details**")
            sector = st.selectbox(
                "Business Sector", ["Retail", "Agriculture", "Manufacturing", "Services"]
            )
            registration = st.selectbox("Business Registration", ["Formal", "Informal"])
            biz_age = st.number_input("Business Age (Years)", min_value=0, max_value=50, value=5)
            biz_exp = st.number_input("Business Experience (Years)", min_value=0, max_value=50, value=8)
            monthly_rev = st.number_input(
                "Monthly Revenue (KES)", min_value=1000.0, max_value=2000000.0, value=75000.0, step=1000.0
            )
            savings_bal = st.number_input(
                "Savings Balance (KES)", min_value=0.0, max_value=2000000.0, value=95000.0, step=1000.0
            )
            savings_rate = st.number_input(
                "Monthly Savings Rate (KES)", min_value=0.0, max_value=500000.0, value=8500.0, step=500.0
            )
            credit_history = st.selectbox("Credit History", ["Good", "Average", "Poor"])

        with col3:
            st.markdown("**Loan & Group Terms**")
            loan_amount = st.number_input(
                "Requested Loan Amount (KES)", min_value=5000.0, max_value=2000000.0, value=120000.0, step=5000.0
            )
            loan_term = st.selectbox("Loan Term (Months)", [6, 12, 18, 24, 36], index=1)
            interest_rate = st.number_input("Interest Rate (%)", min_value=5.0, max_value=35.0, value=14.5, step=0.1)
            lending_rate = st.number_input("SACCO Base Lending Rate (%)", min_value=5.0, max_value=35.0, value=15.0, step=0.1)
            loan_purpose = st.selectbox(
                "Loan Purpose", ["Business Expansion", "Working Capital", "Asset Purchase"]
            )
            collateral = st.selectbox(
                "Collateral Type", ["Group Guarantee", "Guarantor", "Land", "Unsecured"]
            )
            prev_loans = st.number_input("Previous Loans Count", min_value=0, max_value=30, value=2)
            appraisal = st.selectbox("Loan Appraisal Procedure", ["Strict", "Moderate", "Lenient"])
            recovery = st.selectbox("Loan Recovery Procedure", ["Strict", "Moderate", "Lenient"])

        with st.expander("Solidarity Group Details (Optional / Defaults Provided)"):
            g_col1, g_col2, g_col3 = st.columns(3)
            with g_col1:
                group_size = st.number_input("Group Size", min_value=3, max_value=50, value=18)
                group_meetings = st.number_input("Group Meetings / Month", min_value=1, max_value=12, value=4)
            with g_col2:
                training_sessions = st.number_input("Training Sessions Attended", min_value=0, max_value=20, value=6)
                group_age = st.number_input("Group Age (Years)", min_value=0, max_value=30, value=4)
            with g_col3:
                group_comp = st.selectbox("Group Composition", ["All Women", "Mixed"])
                sanction = st.selectbox("Sanction Strength", ["Strong", "Moderate", "Weak"])

        submitted = st.form_submit_button("Evaluate Application", type="primary")

    if submitted:
        applicant_data = {
            "Age": age,
            "Education_Level": education,
            "Marital_Status": marital,
            "Household_Size": household_size,
            "Business_Experience_Years": biz_exp,
            "Household_Head_Gender": gender,
            "Business_Sector": sector,
            "Business_Age_Years": biz_age,
            "Monthly_Revenue_KES": monthly_rev,
            "Location_Type": location_type,
            "County": county,
            "Business_Registration": registration,
            "Loan_Amount_KES": loan_amount,
            "Loan_Term_Months": loan_term,
            "Interest_Rate": interest_rate,
            "Loan_Purpose": loan_purpose,
            "Previous_Loans_Count": prev_loans,
            "Collateral_Type": collateral,
            "Group_Size": group_size,
            "Group_Meetings_Per_Month": group_meetings,
            "Training_Sessions_Attended": training_sessions,
            "Group_Age_Years": group_age,
            "Group_Composition": group_comp,
            "Sanction_Strength": sanction,
            "Savings_Rate_KES": savings_rate,
            "Savings_Balance_KES": savings_bal,
            "Credit_History": credit_history,
            "Lending_Rate": lending_rate,
            "Loan_Appraisal_Procedure": appraisal,
            "Loan_Recovery_Procedure": recovery,
        }

        result = score_single_applicant(applicant_data, model_path=MODEL_PATH)
        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric("Default Risk Score", f"{result['Default_Risk_Score']:.1%}")
        m2.metric("Risk Tier", result["Risk_Tier"])
        m3.metric("Decision", result["Recommended_Decision"])

        r_col1, r_col2 = st.columns(2)
        with r_col1:
            st.error(f"**Key Risk Drivers:** {result['Key_Risk_Drivers']}")
        with r_col2:
            st.info(f"**Key Protective Factors:** {result['Key_Protective_Factors']}")

        if result["Recommended_Decision"] == "APPROVE":
            st.success("Application meets SACCO risk criteria for approval.")
        else:
            st.warning("High default risk detected. Route to Credit Committee or require stronger collateral.")

# ==========================================
# TAB 2: BATCH EXCEL SCORING
# ==========================================
with tab2:
    st.subheader("Upload Excel File of Loan Applications")
    uploaded_file = st.file_uploader("Choose an `.xlsx` file", type=["xlsx"])

    if uploaded_file is not None:
        df_upload = pd.read_excel(uploaded_file)
        st.write(f"Loaded **{len(df_upload)}** application(s). Preview:")
        st.dataframe(df_upload.head())

        if st.button("Score All Applications", type="primary"):
            scored_df = score_loans(df_upload, model_path=MODEL_PATH)
            st.success(f"Completed scoring {len(scored_df)} application(s)!")

            summary_counts = scored_df["Recommended_Decision"].value_counts()
            c1, c2 = st.columns(2)
            c1.metric("Approved", int(summary_counts.get("APPROVE", 0)))
            c2.metric("Decline / Committee Review", int(summary_counts.get("DECLINE / COMMITTEE REVIEW", 0)))

            st.dataframe(scored_df)

            output = io.BytesIO()
            with pd.ExcelWriter(output, engine="openpyxl") as writer:
                scored_df.to_excel(writer, index=False, sheet_name="Scored_Loans")
            excel_bytes = output.getvalue()

            st.download_button(
                label="Download Scored Excel File",
                data=excel_bytes,
                file_name="scored_applicants.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
