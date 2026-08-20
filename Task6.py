import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("Telco_Customer_Churn_Dataset  (3) (5).csv")

print("Dataset Shape:")
print(df.shape)

print("\nFirst 5 Rows:")
print(df.head())
# ==========================================
# TASK 6 - BUSINESS RECOMMENDATIONS
# ==========================================

# ------------------------------------------
# STEP 2: DATA PREPARATION
# ------------------------------------------

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

df["TotalCharges"] = df["TotalCharges"].fillna(
    df["TotalCharges"].median()
)

# Convert Churn into numerical form
df["ChurnBinary"] = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

print("\nOverall Churn Rate:")
overall_churn_rate = df["ChurnBinary"].mean() * 100
print(f"{overall_churn_rate:.2f}%")


# ------------------------------------------
# STEP 3: CUSTOMER SEGMENTATION
# ------------------------------------------

# Tenure segments
df["TenureSegment"] = pd.cut(
    df["tenure"],
    bins=[-1, 12, 36, np.inf],
    labels=["New", "Medium", "Long-term"]
)

# Monthly charge segments
df["ChargesSegment"] = pd.qcut(
    df["MonthlyCharges"],
    q=3,
    labels=["Low", "Medium", "High"]
)


# ------------------------------------------
# STEP 4: CHURN ANALYSIS BY SEGMENT
# ------------------------------------------

tenure_churn = (
    df.groupby("TenureSegment", observed=False)["ChurnBinary"]
    .mean() * 100
)

charges_churn = (
    df.groupby("ChargesSegment", observed=False)["ChurnBinary"]
    .mean() * 100
)

contract_churn = (
    df.groupby("Contract")["ChurnBinary"]
    .mean() * 100
)

print("\n========================================")
print("CHURN RATE BY TENURE")
print("========================================")
print(tenure_churn)


print("\n========================================")
print("CHURN RATE BY MONTHLY CHARGES")
print("========================================")
print(charges_churn)


print("\n========================================")
print("CHURN RATE BY CONTRACT")
print("========================================")
print(contract_churn)


# ------------------------------------------
# STEP 5: HIGH-RISK CUSTOMERS
# ------------------------------------------

# High-value = monthly charges above 75th percentile
high_value_threshold = df["MonthlyCharges"].quantile(0.75)

high_value_customers = df[
    (df["MonthlyCharges"] >= high_value_threshold) &
    (df["Churn"] == "Yes")
].copy()

print("\n========================================")
print("HIGH-VALUE CUSTOMERS AT RISK")
print("========================================")

print(
    high_value_customers[
        [
            "customerID",
            "tenure",
            "MonthlyCharges",
            "Contract",
            "Churn"
        ]
    ].head(20)
)

print(
    "\nTotal High-Value Customers at Risk:",
    len(high_value_customers)
)


# ------------------------------------------
# STEP 6: ESTIMATE CURRENT REVENUE AT RISK
# ------------------------------------------

monthly_revenue_at_risk = (
    high_value_customers["MonthlyCharges"].sum()
)

annual_revenue_at_risk = (
    monthly_revenue_at_risk * 12
)

print("\n========================================")
print("REVENUE AT RISK")
print("========================================")

print(
    f"Monthly Revenue at Risk: "
    f"${monthly_revenue_at_risk:,.2f}"
)

print(
    f"Annual Revenue at Risk: "
    f"${annual_revenue_at_risk:,.2f}"
)


# ------------------------------------------
# STEP 7: RETENTION SCENARIO
# ------------------------------------------

# Assume retention campaign successfully
# saves 20% of high-value customers at risk

retention_success_rate = 0.20

customers_saved = round(
    len(high_value_customers) *
    retention_success_rate
)

monthly_revenue_saved = (
    monthly_revenue_at_risk *
    retention_success_rate
)

annual_revenue_saved = (
    annual_revenue_at_risk *
    retention_success_rate
)

print("\n========================================")
print("RETENTION IMPACT ESTIMATION")
print("========================================")

print(
    f"Assumed Retention Success Rate: "
    f"{retention_success_rate * 100:.0f}%"
)

print(
    f"Estimated Customers Saved: "
    f"{customers_saved}"
)

print(
    f"Estimated Monthly Revenue Saved: "
    f"${monthly_revenue_saved:,.2f}"
)

print(
    f"Estimated Annual Revenue Saved: "
    f"${annual_revenue_saved:,.2f}"
)


# ------------------------------------------
# STEP 8: ESTIMATE CHURN RATE IMPROVEMENT
# ------------------------------------------

total_customers = len(df)

current_churned_customers = (
    df["ChurnBinary"].sum()
)

current_churn_rate = (
    current_churned_customers /
    total_customers
) * 100

estimated_churned_after_campaign = (
    current_churned_customers -
    customers_saved
)

estimated_churn_rate = (
    estimated_churned_after_campaign /
    total_customers
) * 100

churn_rate_reduction = (
    current_churn_rate -
    estimated_churn_rate
)

print("\n========================================")
print("CHURN RATE IMPACT")
print("========================================")

print(
    f"Current Churn Rate: "
    f"{current_churn_rate:.2f}%"
)

print(
    f"Estimated Churn Rate After Campaign: "
    f"{estimated_churn_rate:.2f}%"
)

print(
    f"Estimated Churn Rate Reduction: "
    f"{churn_rate_reduction:.2f} percentage points"
)


# ------------------------------------------
# STEP 9: RECOMMENDATION 1
# ------------------------------------------

print("\n========================================")
print("RECOMMENDATION 1")
print("========================================")

print(
    "Target month-to-month customers with "
    "personalized retention offers."
)

print(
    "Offer discounts, loyalty benefits, or "
    "contract upgrade incentives."
)


# ------------------------------------------
# STEP 10: RECOMMENDATION 2
# ------------------------------------------

print("\n========================================")
print("RECOMMENDATION 2")
print("========================================")

print(
    "Focus on high-value customers with "
    "high monthly charges who are at risk."
)

print(
    "Provide premium support, loyalty rewards, "
    "and personalized offers."
)


# ------------------------------------------
# STEP 11: RECOMMENDATION 3
# ------------------------------------------

print("\n========================================")
print("RECOMMENDATION 3")
print("========================================")

print(
    "New customers have higher churn risk."
)

print(
    "Introduce a 3-6 month onboarding and "
    "engagement program."
)


# ------------------------------------------
# STEP 12: RECOMMENDATION 4
# ------------------------------------------

print("\n========================================")
print("RECOMMENDATION 4")
print("========================================")

print(
    "Customers with high monthly charges "
    "should receive targeted service bundles."
)

print(
    "Bundle internet, technical support, and "
    "additional services at a competitive price."
)


# ------------------------------------------
# STEP 13: TENURE CHURN GRAPH
# ------------------------------------------

plt.figure(figsize=(8, 5))

tenure_churn.plot(
    kind="bar"
)

plt.title(
    "Churn Rate by Customer Tenure"
)

plt.xlabel("Tenure Segment")

plt.ylabel("Churn Rate (%)")

plt.xticks(rotation=0)

plt.tight_layout()

plt.show()


# ------------------------------------------
# STEP 14: MONTHLY CHARGE CHURN GRAPH
# ------------------------------------------

plt.figure(figsize=(8, 5))

charges_churn.plot(
    kind="bar"
)

plt.title(
    "Churn Rate by Monthly Charges"
)

plt.xlabel("Monthly Charges Segment")

plt.ylabel("Churn Rate (%)")

plt.xticks(rotation=0)

plt.tight_layout()

plt.show()


# ------------------------------------------
# STEP 15: CONTRACT CHURN GRAPH
# ------------------------------------------

plt.figure(figsize=(8, 5))

contract_churn.plot(
    kind="bar"
)

plt.title(
    "Churn Rate by Contract Type"
)

plt.xlabel("Contract Type")

plt.ylabel("Churn Rate (%)")

plt.xticks(rotation=0)

plt.tight_layout()

plt.show()


# ------------------------------------------
# STEP 16: REVENUE IMPACT GRAPH
# ------------------------------------------

revenue_data = pd.Series({
    "Revenue at Risk": annual_revenue_at_risk,
    "Revenue Saved": annual_revenue_saved
})

plt.figure(figsize=(8, 5))

revenue_data.plot(
    kind="bar"
)

plt.title(
    "Estimated Annual Revenue Impact"
)

plt.ylabel("Revenue ($)")

plt.xticks(rotation=0)

plt.tight_layout()

plt.show()


# ------------------------------------------
# STEP 17: FINAL SUMMARY
# ------------------------------------------

print("\n========================================")
print("FINAL BUSINESS SUMMARY")
print("========================================")

print(
    f"Overall Churn Rate: "
    f"{overall_churn_rate:.2f}%"
)

print(
    f"High-Value Customers at Risk: "
    f"{len(high_value_customers)}"
)

print(
    f"Annual Revenue at Risk: "
    f"${annual_revenue_at_risk:,.2f}"
)

print(
    f"Potential Annual Revenue Saved: "
    f"${annual_revenue_saved:,.2f}"
)

print(
    f"Potential Churn Rate Reduction: "
    f"{churn_rate_reduction:.2f} percentage points"
)

print("\nTask 6 Completed Successfully!")