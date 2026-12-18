import os
import joblib
import numpy as np
import pandas as pd

# Human-readable labels for top SACCO risk and protective drivers
REASON_LABELS = {
    "Loan_Amount_KES": ("High requested loan amount", "Modest loan amount"),
    "Loan_Term_Months": ("Extended repayment term", "Short repayment term"),
    "Monthly_Revenue_KES": ("Low monthly business revenue", "Strong monthly business revenue"),
    "Loan_to_Monthly_Revenue": ("High loan-to-revenue burden", "Healthy loan-to-revenue ratio"),
    "Savings_to_Loan_Ratio": ("Low savings buffer relative to loan", "Strong savings-to-loan coverage"),
    "Savings_Balance_KES": ("Low existing SACCO savings", "Substantial SACCO savings balance"),
    "Training_Sessions_Attended": ("Few financial training sessions", "Strong training attendance"),
    "Previous_Loans_Count": ("Limited prior SACCO loan history", "Established repeat borrower"),
    "Interest_Rate": ("High loan interest rate", "Favorable interest rate"),
    "Interest_Spread": ("Wide interest rate spread", "Narrow interest rate spread"),
    "Household_Size": ("Large household dependency", "Small household size"),
    "Loan_Appraisal_Procedure_Moderate": ("Moderate (non-strict) loan appraisal", "Strict loan appraisal applied"),
    "Loan_Appraisal_Procedure_Lenient": ("Lenient loan appraisal", "Strict loan appraisal applied"),
    "Loan_Purpose_Working Capital": ("Working capital loan purpose", "Asset purchase loan purpose"),
    "Credit_History_Good": ("Non-optimal credit history", "Good credit history"),
    "Credit_History_Poor": ("Poor credit history", "Satisfactory credit history"),
    "Location_Type_Urban": ("Rural operating location", "Urban operating location"),
    "County_Nyeri": ("Higher regional default trend (Nyeri)", "Lower regional risk profile"),
    "County_Mombasa": ("Higher regional default trend (Mombasa)", "Lower regional risk profile"),
    "County_Machakos": ("Higher regional default trend (Machakos)", "Lower regional risk profile"),
    "County_Kiambu": ("Higher regional default trend (Kiambu)", "Lower regional risk profile"),
    "County_Nairobi": ("Non-Nairobi operating county", "Stronger repayment trend (Nairobi)"),
}


def _format_feature_label(raw_name, is_risk_increasing):
    """Maps raw model feature names into clear credit officer reason text."""
    if raw_name in REASON_LABELS:
        return REASON_LABELS[raw_name][0 if is_risk_increasing else 1]

    clean_name = raw_name.replace("_", " ")
    return (
        f"Risk factor: {clean_name}"
        if is_risk_increasing
        else f"Protective factor: {clean_name}"
    )


def _compute_reason_codes(model, df_proc, top_n=2):
    """Calculates per-applicant feature contributions (transformed_x * coef)."""
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    num_features = preprocessor.transformers_[0][2]
    cat_features = preprocessor.transformers_[1][2]
    ohe = preprocessor.named_transformers_["cat"].named_steps["encoder"]
    ohe_cols = list(ohe.get_feature_names_out(cat_features))
    feature_names = list(num_features) + ohe_cols

    X_trans = preprocessor.transform(df_proc)
    if hasattr(X_trans, "toarray"):
        X_trans = X_trans.toarray()

    coefs = classifier.coef_[0]
    contributions = X_trans * coefs  # shape: (n_samples, n_features)

    risk_reasons_list = []
    protective_reasons_list = []

    for row_contrib in contributions:
        # Top positive contributions (pushing toward default)
        pos_idx = np.argsort(row_contrib)[::-1]
        top_risk = [
            _format_feature_label(feature_names[i], is_risk_increasing=True)
            for i in pos_idx
            if row_contrib[i] > 0.02
        ][:top_n]

        # Top negative contributions (pushing toward approval)
        neg_idx = np.argsort(row_contrib)
        top_prot = [
            _format_feature_label(feature_names[i], is_risk_increasing=False)
            for i in neg_idx
            if row_contrib[i] < -0.02
        ][:top_n]

        risk_reasons_list.append("; ".join(top_risk) if top_risk else "No major red flags")
        protective_reasons_list.append("; ".join(top_prot) if top_prot else "Baseline profile")

    return risk_reasons_list, protective_reasons_list


def score_loans(df_input, model_path="sacco_default_model_v1.pkl"):
    """Core scoring engine: handles 1 applicant row or thousands of rows with Reason Codes."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file '{model_path}' not found. Run the notebook first to generate it."
        )

    artifact = joblib.load(model_path)
    model = artifact["pipeline"]
    threshold = artifact["threshold"]

    df_proc = df_input.copy()

    # 1. Domain imputation & string cleanup
    if "Education_Level" in df_proc.columns:
        df_proc["Education_Level"] = df_proc["Education_Level"].fillna("None/Informal")
    if "Collateral_Type" in df_proc.columns:
        df_proc["Collateral_Type"] = df_proc["Collateral_Type"].fillna("Unsecured")

    cat_cols = df_proc.select_dtypes(include=["object", "str", "category"]).columns
    for col in cat_cols:
        df_proc[col] = df_proc[col].str.strip()

    # 2. Compute engineered financial ratios
    df_proc["Loan_to_Monthly_Revenue"] = (
        df_proc["Loan_Amount_KES"] / df_proc["Monthly_Revenue_KES"]
    ).round(2)
    df_proc["Savings_to_Loan_Ratio"] = (
        df_proc["Savings_Balance_KES"] / df_proc["Loan_Amount_KES"]
    ).round(2)
    df_proc["Interest_Spread"] = (
        df_proc["Interest_Rate"] - df_proc["Lending_Rate"]
    ).round(2)

    # 3. Predict default probabilities & assign risk tiers
    risk_scores = model.predict_proba(df_proc)[:, 1]
    risk_reasons, protective_reasons = _compute_reason_codes(model, df_proc, top_n=2)

    results = df_input.copy()
    results["Default_Risk_Score"] = risk_scores.round(4)
    results["Risk_Tier"] = pd.cut(
        risk_scores,
        bins=[0.0, 0.35, threshold, 1.0],
        labels=["Low Risk", "Moderate Risk", "High Risk"],
        include_lowest=True,
    )
    results["Recommended_Decision"] = np.where(
        risk_scores >= threshold, "DECLINE / COMMITTEE REVIEW", "APPROVE"
    )
    results["Key_Risk_Drivers"] = risk_reasons
    results["Key_Protective_Factors"] = protective_reasons
    return results


def score_single_applicant(applicant_dict, model_path="sacco_default_model_v1.pkl"):
    """Scores a single walk-in SACCO applicant dictionary with Reason Codes."""
    df_single = pd.DataFrame([applicant_dict])
    scored = score_loans(df_single, model_path=model_path)
    return scored.iloc[0][
        [
            "Default_Risk_Score",
            "Risk_Tier",
            "Recommended_Decision",
            "Key_Risk_Drivers",
            "Key_Protective_Factors",
        ]
    ].to_dict()


def batch_score_excel(
    input_excel="new_applicants.xlsx",
    output_excel="scored_applicants.xlsx",
    model_path="sacco_default_model_v1.pkl",
):
    """Batch-scores 1 or more applicants from an Excel spreadsheet with Reason Codes."""
    df_new = pd.read_excel(input_excel)
    scored_df = score_loans(df_new, model_path=model_path)
    scored_df.to_excel(output_excel, index=False)
    print(f"Scored {len(scored_df)} application(s) -> saved to '{output_excel}'")
    return scored_df


if __name__ == "__main__":
    if os.path.exists("sacco_default_model_v1.pkl") and os.path.exists("new_applicants.xlsx"):
        df_res = batch_score_excel()
        print(df_res[["County", "Loan_Amount_KES", "Default_Risk_Score", "Recommended_Decision", "Key_Risk_Drivers"]])
