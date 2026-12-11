"""Stateless, leak-free domain feature engineering for Fleet Finance records."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from .config import COMPANY_CONTRACT_OWNERSHIP, NOMINAL_BUYOUT_AMOUNTS, SNAPSHOT_DATE_STR

SNAPSHOT_TS = pd.Timestamp(SNAPSHOT_DATE_STR)


FEATURE_METADATA: List[Dict[str, str]] = [
    {"feature": "truck_age_years", "role": "ML_Both_Regimes", "description": "Reference year (2025) minus cleaned truck model year."},
    {"feature": "purchase_amount", "role": "ML_Company_Regime", "description": "Recorded truck purchase / financed principal amount ($)."},
    {"feature": "monthly_payment", "role": "ML_Company_Regime", "description": "Recorded monthly lease or loan installment ($)."},
    {"feature": "down_payment", "role": "ML_Company_Regime", "description": "Recorded upfront down payment ($)."},
    {"feature": "interest_rate", "role": "ML_Company_Regime", "description": "Recorded annual interest rate (% APR convention verified via PV math)."},
    {"feature": "balloon_payment", "role": "ML_Company_Regime", "description": "Recorded end-of-term buyout or residual balloon payment ($)."},
    {"feature": "contract_term_months", "role": "ML_Company_Regime", "description": "Scheduled payment duration in months (payment_end_date - payment_start_date)."},
    {"feature": "monthly_payment_to_purchase_ratio", "role": "ML_Company_Regime", "description": "Ratio of monthly_payment to purchase_amount (0 if purchase_amount==0)."},
    {"feature": "down_payment_pct", "role": "ML_Company_Regime", "description": "Down payment divided by purchase_amount."},
    {"feature": "balloon_pct", "role": "ML_Company_Regime", "description": "Balloon payment divided by purchase_amount."},
    {"feature": "total_to_purchase_ratio", "role": "ML_Company_Regime", "description": "Total scheduled cash outlay divided by purchase_amount."},
    {"feature": "amortization_rel_error", "role": "ML_Company_Regime", "description": "Signed relative error between recorded monthly_payment and exact PV amortized payment."},
    {"feature": "amortization_abs_rel_error", "role": "Audit_and_Reporting_Only", "description": "Absolute relative error against exact PV amortization formula."},
    {"feature": "acquisition_to_payment_lag_days", "role": "ML_Both_Regimes", "description": "Days between date_acquired and payment_start_date."},
    {"feature": "odometer", "role": "ML_Both_Regimes", "description": "Current recorded telematics/profile odometer reading (miles)."},
    {"feature": "purchase_odometer", "role": "ML_Both_Regimes", "description": "Recorded odometer reading at purchase/acquisition (miles)."},
    {"feature": "odometer_delta", "role": "ML_Both_Regimes", "description": "Current odometer minus purchase_odometer (negative values indicate rollback)."},
    {"feature": "est_miles_per_year", "role": "ML_Both_Regimes", "description": "Current odometer divided by max(1, truck_age_years)."},
    {"feature": "remaining_term_months", "role": "Audit_and_Reporting_Only", "description": "Remaining months from 2025-05-12 snapshot until payment_end_date."},
    {"feature": "remaining_contract_commitment", "role": "Audit_and_Reporting_Only", "description": "Estimated remaining scheduled monthly payments past 2025-05-12 snapshot ($)."},
    {"feature": "fair_market_value", "role": "Audit_and_Reporting_Only", "description": "Recorded fair market value estimate ($); ~48% batch-missing so excluded from core ML distance."},
    {"feature": "fmv_to_purchase_ratio", "role": "Audit_and_Reporting_Only", "description": "Fair market value divided by purchase_amount when both > 0."},
    {"feature": "raw_completeness_pct", "role": "Audit_and_Reporting_Only", "description": "Percentage of original 22 columns populated (non-null/non-empty)."},
    {"feature": "expected_completeness_pct", "role": "ML_Both_Regimes", "description": "Regime-aware completeness of core expected fields for the row's ownership_type."},
]


def _compute_amortization_row(row: pd.Series) -> float:
    """Compute exact compound PV monthly payment for Financed / Lease Purchase contracts."""
    if row["ownership_type"] not in {"Financed", "Lease Purchase"}:
        return np.nan
    pa = row["purchase_amount"]
    ir = row["interest_rate"]
    n = row["contract_term_months"]
    if pd.isna(pa) or pd.isna(ir) or pd.isna(n) or pa <= 0 or ir <= 0 or n <= 0:
        return np.nan
    dp = 0.0 if pd.isna(row["down_payment"]) else float(row["down_payment"])
    bp = 0.0 if pd.isna(row["balloon_payment"]) else float(row["balloon_payment"])
    rm = (float(ir) / 100.0) / 12.0
    principal = float(pa) - dp
    if principal <= 0:
        return np.nan
    pv_balloon = bp / ((1.0 + rm) ** float(n))
    denom = 1.0 - ((1.0 + rm) ** (-float(n)))
    if denom <= 0:
        return np.nan
    return float((principal - pv_balloon) * rm / denom)


def _classify_balloon(val: float) -> str:
    if pd.isna(val):
        return "Not Recorded (NULL)"
    if val == 0:
        return "None ($0)"
    if val in NOMINAL_BUYOUT_AMOUNTS:
        return "Nominal Buyout ($1-$101)"
    return "Substantial Residual (>$101)"


def engineer_financial_features(df_clean: pd.DataFrame) -> pd.DataFrame:
    """Compute leak-free, row-wise domain features while preserving all cleaned columns."""
    df = df_clean.copy()

    # 1. Vehicle age & asset lifecycle
    ref_year = SNAPSHOT_TS.year
    year_num = pd.to_numeric(df["year_clean"], errors="coerce")
    df["truck_age_years"] = np.where(year_num.notna(), ref_year - year_num, np.nan)

    # 2. Contract term & remaining exposure relative to 2025-05-12 snapshot
    has_dates = df["payment_start_date"].notna() & df["payment_end_date"].notna()
    raw_months = np.where(
        has_dates,
        (df["payment_end_date"].dt.year - df["payment_start_date"].dt.year) * 12.0
        + (df["payment_end_date"].dt.month - df["payment_start_date"].dt.month)
        + (df["payment_end_date"].dt.day - df["payment_start_date"].dt.day) / 30.4375,
        np.nan,
    )
    df["contract_term_months"] = np.round(raw_months, 1)

    rem_months = np.where(
        df["payment_end_date"].notna(),
        (df["payment_end_date"].dt.year - SNAPSHOT_TS.year) * 12.0
        + (df["payment_end_date"].dt.month - SNAPSHOT_TS.month)
        + (df["payment_end_date"].dt.day - SNAPSHOT_TS.day) / 30.4375,
        np.nan,
    )
    df["remaining_term_months"] = np.round(rem_months, 1)

    # Scheduled remaining obligation if contract end date is after snapshot
    mp_pos = df["monthly_payment"].fillna(0.0).clip(lower=0.0)
    rem_pos = np.where(pd.notna(df["remaining_term_months"]) & (df["remaining_term_months"] > 0), df["remaining_term_months"], 0.0)
    df["remaining_contract_commitment"] = np.round(rem_pos * mp_pos, 2)

    # 3. Payment, principal, down-payment, and balloon ratios
    pa_pos = df["purchase_amount"].notna() & (df["purchase_amount"] > 0)
    dp_val = df["down_payment"].fillna(0.0)
    bp_val = df["balloon_payment"].fillna(0.0)

    df["net_financed_principal"] = np.where(pa_pos, df["purchase_amount"] - dp_val, np.nan)
    df["down_payment_pct"] = np.where(
        pa_pos & df["down_payment"].notna(),
        df["down_payment"] / df["purchase_amount"],
        np.nan,
    )
    df["balloon_pct"] = np.where(
        pa_pos & df["balloon_payment"].notna(),
        df["balloon_payment"] / df["purchase_amount"],
        np.nan,
    )
    df["balloon_structure"] = df["balloon_payment"].apply(_classify_balloon)

    df["monthly_payment_to_purchase_ratio"] = np.where(
        pa_pos & df["monthly_payment"].notna(),
        df["monthly_payment"] / df["purchase_amount"],
        np.nan,
    )

    df["total_scheduled_payments"] = np.where(
        df["monthly_payment"].notna() & df["contract_term_months"].notna() & (df["contract_term_months"] > 0),
        dp_val + df["monthly_payment"] * df["contract_term_months"] + bp_val,
        np.nan,
    )
    df["total_to_purchase_ratio"] = np.where(
        pa_pos & df["total_scheduled_payments"].notna(),
        df["total_scheduled_payments"] / df["purchase_amount"],
        np.nan,
    )

    # 4. Exact loan / lease-purchase PV amortization verification
    df["theoretical_monthly_payment"] = np.round(df.apply(_compute_amortization_row, axis=1), 2)
    valid_theo = df["theoretical_monthly_payment"].notna() & (df["theoretical_monthly_payment"] > 0) & df["monthly_payment"].notna()
    df["amortization_diff_dollars"] = np.where(
        valid_theo,
        np.round(df["monthly_payment"] - df["theoretical_monthly_payment"], 2),
        np.nan,
    )
    df["amortization_rel_error"] = np.where(
        valid_theo,
        (df["monthly_payment"] - df["theoretical_monthly_payment"]) / df["theoretical_monthly_payment"],
        np.nan,
    )
    df["amortization_abs_rel_error"] = np.abs(df["amortization_rel_error"])

    # 5. Fair Market Value ratio
    df["fmv_to_purchase_ratio"] = np.where(
        pa_pos & df["fair_market_value"].notna() & (df["fair_market_value"] > 0),
        df["fair_market_value"] / df["purchase_amount"],
        np.nan,
    )

    # 6. Chronology & odometer usage metrics
    df["acquisition_to_payment_lag_days"] = np.where(
        df["date_acquired"].notna() & df["payment_start_date"].notna(),
        (df["payment_start_date"] - df["date_acquired"]).dt.days,
        np.nan,
    )
    df["odometer_delta"] = np.where(
        df["odometer"].notna() & df["purchase_odometer"].notna() & (df["purchase_odometer"] > 0),
        df["odometer"] - df["purchase_odometer"],
        np.nan,
    )
    age_safe = np.where(pd.notna(df["truck_age_years"]) & (df["truck_age_years"] >= 1), df["truck_age_years"], 1.0)
    df["est_miles_per_year"] = np.where(
        df["odometer"].notna() & pd.notna(df["truck_age_years"]),
        np.round(df["odometer"] / age_safe, 1),
        np.nan,
    )

    # 7. Completeness indices (global raw vs regime-expected)
    core_raw_cols = [
        "id", "unit_id_clean", "status", "ownership_type", "date_acquired",
        "purchase_amount", "monthly_payment", "payment_start_date", "payment_end_date",
        "lender", "make", "model", "year_clean", "purchase_odometer",
        "purchase_odometer_update", "odometer", "odometer_update",
        "fair_market_value", "fair_market_value_date", "down_payment",
        "interest_rate", "balloon_payment",
    ]
    non_null_matrix = df[core_raw_cols].notna()
    # Adjust for standardized "Missing"/"Unknown" strings in make/model/ownership_type
    non_null_matrix["ownership_type"] = df["ownership_type"] != "Unknown"
    non_null_matrix["make"] = ~df["make"].isin(["Missing", "Invalid (test)"])
    non_null_matrix["model"] = (df["model"] != "Missing") & (df["model_specificity"] != "Invalid")
    df["raw_completeness_pct"] = np.round(non_null_matrix.mean(axis=1) * 100.0, 1)

    exp_pcts = []
    for row in df.itertuples(index=False):
        if row.ownership_type in {"Financed", "Lease Purchase", "Operating Lease", "FMV Lease"}:
            checks = [
                row.status in ("ACTIVE", "INACTIVE"),
                pd.notna(row.date_acquired),
                pd.notna(row.purchase_amount) and row.purchase_amount > 0,
                pd.notna(row.monthly_payment) and row.monthly_payment > 0,
                pd.notna(row.payment_start_date),
                pd.notna(row.payment_end_date),
                pd.notna(row.lender),
                row.make not in ("Missing", "Invalid (test)"),
                row.model_specificity != "Invalid",
                pd.notna(row.year_clean),
            ]
        elif row.ownership_type == "Rental":
            checks = [
                row.status in ("ACTIVE", "INACTIVE"),
                pd.notna(row.date_acquired),
                pd.notna(row.monthly_payment) and row.monthly_payment > 0,
                pd.notna(row.payment_start_date),
                pd.notna(row.lender),
                row.make not in ("Missing", "Invalid (test)"),
                pd.notna(row.year_clean),
            ]
        else:  # Owner Operator Owned or Unknown
            checks = [
                row.status in ("ACTIVE", "INACTIVE"),
                row.ownership_type != "Unknown",
                pd.notna(row.lender),
                row.make not in ("Missing", "Invalid (test)"),
                row.model_specificity != "Invalid",
                pd.notna(row.year_clean),
            ]
        exp_pcts.append(round(sum(checks) / len(checks) * 100.0, 1))
    df["expected_completeness_pct"] = exp_pcts

    # 8. Binary indicator for whether record carries nonzero company obligation
    df["has_nonzero_company_obligation"] = (
        (df["purchase_amount"].fillna(0.0) > 0) | (df["monthly_payment"].fillna(0.0) > 0)
    )

    return df
