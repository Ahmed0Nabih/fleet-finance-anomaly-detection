"""Power BI exporters, data dictionary builder, model summary writer, and QA checks."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from .config import MODELS_DIR, REPORTS_DIR, SNAPSHOT_DATE_STR, POWERBI_OUTPUT_DIR


def _recommended_action(row: pd.Series) -> str:
    cat = str(row["verification_category"])
    mapping = {
        "Duplicate / Collision Resolution": "Confirm active physical asset & VIN; archive redundant duplicate row or reassign colliding unit_id.",
        "Status vs Contract Obligation Conflict": "Verify with Fleet Operations & Accounting whether lease/loan was terminated early, transferred, or status is stale.",
        "Chronology / Odometer Integrity": "Audit the telematics feed and bill-of-sale dates for odometer rollback or date-entry typo.",
        "Incomplete Mandatory Contract Fields": "Retrieve original lease/loan schedule from lender to populate missing purchase_amount, monthly_payment, or contract dates.",
        "Amortization / Payment Formula Discrepancy": "Reconcile principal, unrecorded balloon residual, dealer fees, or gross-vs-net purchase_amount against lender statement.",
        "Unusual Financial Combination / Terms": "Review contract classification (Operating vs Capital/Finance Lease) and verify unusually high payment-to-purchase ratio.",
        "Corrupt Metadata / High-Severity DQ": "Remove or quarantine synthetic test row and correct impossible model year values (`0` or `202`).",
        "Statistical Multivariate Outlier": "Review unusual multi-feature combination (age, mileage, interest rate, or terms) with Fleet Finance manager.",
    }
    return mapping.get(
        cat,
        "Verify underlying source record and update master fleet profile where incomplete or inconsistent.",
    )


def build_truck_finance_summary(scored_df: pd.DataFrame) -> pd.DataFrame:
    """Build conflict-aware Power BI summary without double-counting redundant duplicate rows."""
    df = scored_df.copy()
    df["total_scope_group"] = np.where(
        df["include_in_clean_totals"],
        "Clean Deduplicated Scope",
        "Excluded Redundant Duplicate Rows",
    )
    group_cols = ["total_scope_group", "financial_regime", "ownership_type", "status"]

    def _agg(g: pd.DataFrame) -> pd.Series:
        pa_pos = g.loc[g["purchase_amount"].fillna(0) > 0, "purchase_amount"]
        mp_pos = g.loc[g["monthly_payment"].fillna(0) > 0, "monthly_payment"]
        ir_pos = g.loc[g["interest_rate"].fillna(0) > 0, "interest_rate"]
        return pd.Series(
            {
                "record_count": int(len(g)),
                "unique_unit_count": int(g["unit_id_clean"].nunique()),
                "total_purchase_amount": round(float(g["purchase_amount"].fillna(0).sum()), 2),
                "positive_purchase_count": int(len(pa_pos)),
                "avg_positive_purchase_amount": round(float(pa_pos.mean()), 2) if len(pa_pos) else 0.0,
                "median_positive_purchase_amount": round(float(pa_pos.median()), 2) if len(pa_pos) else 0.0,
                "total_monthly_payment": round(float(g["monthly_payment"].fillna(0).sum()), 2),
                "positive_monthly_count": int(len(mp_pos)),
                "avg_positive_monthly_payment": round(float(mp_pos.mean()), 2) if len(mp_pos) else 0.0,
                "total_remaining_commitment": round(float(g["remaining_contract_commitment"].fillna(0).sum()), 2),
                "total_down_payment": round(float(g["down_payment"].fillna(0).sum()), 2),
                "total_fair_market_value": round(float(g["fair_market_value"].fillna(0).sum()), 2),
                "avg_positive_interest_rate_pct": round(float(ir_pos.mean()), 3) if len(ir_pos) else 0.0,
                "avg_expected_completeness_pct": round(float(g["expected_completeness_pct"].mean()), 1),
                "flagged_verification_count": int(g["requires_verification"].sum()),
                "high_priority_count": int((g["priority_level"] == "High Priority").sum()),
                "ml_anomaly_count": int(g["ml_anomaly_flag"].sum()),
            }
        )

    summary_rows = []
    for keys, g in df.groupby(group_cols, dropna=False):
        row_dict = dict(zip(group_cols, keys))
        row_dict.update(_agg(g).to_dict())
        summary_rows.append(row_dict)
    summary = pd.DataFrame(summary_rows)
    summary = summary.sort_values(
        ["total_scope_group", "financial_regime", "record_count"],
        ascending=[True, True, False],
    ).reset_index(drop=True)
    return summary


def build_dim_unique_trucks(scored_df: pd.DataFrame) -> pd.DataFrame:
    """Build 955-row unique truck bridge dimension for safe 1-to-many Power BI joins."""
    rows: List[Dict[str, Any]] = []
    for uid, grp in scored_df.groupby("unit_id_clean", sort=True):
        primary = grp.sort_values(
            by=["include_in_clean_totals", "status", "odometer", "excel_row_num"],
            ascending=[False, True, False, True],
            na_position="last",
        ).iloc[0]
        rows.append(
            {
                "unit_id_clean": uid,
                "unit_prefix": primary["unit_prefix"],
                "record_count_in_finance": int(len(grp)),
                "has_duplicate_conflict": bool(len(grp) > 1),
                "duplicate_subtype": primary["duplicate_subtype"],
                "primary_record_uid": primary["record_uid"],
                "primary_id": primary["id"],
                "primary_status": primary["status"],
                "primary_ownership_type": primary["ownership_type"],
                "primary_financial_regime": primary["financial_regime"],
                "primary_make": primary["make"],
                "primary_model": primary["model"],
                "primary_year": primary["year"],
                "any_requires_verification": bool(grp["requires_verification"].any()),
                "max_ml_anomaly_score": round(float(grp["ml_anomaly_score"].max()), 2),
                "highest_priority": (
                    "High Priority"
                    if (grp["priority_level"] == "High Priority").any()
                    else (
                        "Medium Priority"
                        if (grp["priority_level"] == "Medium Priority").any()
                        else (
                            "Low Priority"
                            if (grp["priority_level"] == "Low Priority").any()
                            else "None"
                        )
                    )
                ),
            }
        )
    return pd.DataFrame(rows)


def build_data_dictionary() -> pd.DataFrame:
    """Comprehensive column-level data dictionary for all Power BI deliverables."""
    entries = [
        ("cleaned_truck_finance.csv", "record_uid", "string", "Surrogate 1:1 primary key (`TF_0001`..`TF_0968`) resolving non-unique `id`.", "Generated deterministically from Excel row order."),
        ("cleaned_truck_finance.csv", "excel_row_num", "integer", "Exact row number (2-969) in source `truck_finance` worksheet.", "Traceability link back to raw workbook."),
        ("cleaned_truck_finance.csv", "id", "integer", "Original record ID from `truck_finance` (966 unique across 968 rows; 1536 & 1537 duplicated).", "Cast float to nullable Int64; original preserved in `raw_id`."),
        ("cleaned_truck_finance.csv", "unit_id", "string", "Original truck unit identifier (`Truck NNNN` or `SPOT-Truck NNNN`).", "Preserved verbatim."),
        ("cleaned_truck_finance.csv", "unit_id_clean", "string", "Whitespace-normalized truck identifier (955 unique values); join key to `dim_unique_trucks_powerbi.csv`.", "Trimmed & single-spaced."),
        ("cleaned_truck_finance.csv", "unit_prefix", "string", "Fleet prefix (`SPOT-Truck` vs `Truck`).", "Extracted from `unit_id_clean`."),
        ("cleaned_truck_finance.csv", "status", "string", "Standardized operational status (`ACTIVE` or `INACTIVE`).", "Uppercased mixed-case `active`/`inactive`."),
        ("cleaned_truck_finance.csv", "ownership_type", "string", "Standardized contract/ownership arrangement (7 clean categories incl. `Unknown`).", "Unified casing (`Owner operator owned` -> `Owner Operator Owned`, `FMV lease` -> `FMV Lease`)."),
        ("cleaned_truck_finance.csv", "financial_regime", "string", "Structural regime (`Company_Contract` n=288 vs `Owner_Operator_or_Unclassified` n=680).", "Derived from `ownership_type`."),
        ("cleaned_truck_finance.csv", "date_acquired", "date (YYYY-MM-DD)", "Parsed acquisition date.", "Unified ISO `YYYY-MM-DD`, US `MM/DD/YYYY`, and empty strings (`NaT`)."),
        ("cleaned_truck_finance.csv", "purchase_amount", "float", "Recorded purchase/financed value ($). $0 for Owner-Operator is structurally N/A.", "Preserved untouched; no synthetic imputation."),
        ("cleaned_truck_finance.csv", "monthly_payment", "float", "Recorded monthly lease/loan installment ($).", "Preserved untouched."),
        ("cleaned_truck_finance.csv", "payment_start_date", "date (YYYY-MM-DD)", "Parsed payment schedule start date.", "Parsed mixed text formats; `\"\"` converted to NULL."),
        ("cleaned_truck_finance.csv", "payment_end_date", "date (YYYY-MM-DD)", "Parsed payment schedule end date.", "Parsed mixed text formats; `\"\"` converted to NULL."),
        ("cleaned_truck_finance.csv", "lender", "string", "Commercial lessor/lender (Company Contracts) or carrier/vendor (Owner-Operators).", "Trimmed; empty strings converted to NULL."),
        ("cleaned_truck_finance.csv", "lender_category", "string", "Grouped entity type (`Commercial Lender / Lessor`, `Carrier / Owner-Operator Entity`, `Temp Vendor Placeholder`, `Missing`).", "Derived from `lender` & `ownership_type`."),
        ("cleaned_truck_finance.csv", "make", "string", "Canonical OEM manufacturer name (7 makes + `Invalid (test)` + `Missing`).", "Fixed 26 raw variants/typos (`VOVLO`, `NHFRHT`, `NHVOLV`, `FRHT`, `PTRB`, `KW`, `WSTR`)."),
        ("cleaned_truck_finance.csv", "model", "string", "Normalized truck model or body type code.", "Standardized casing (`CASCADIA` -> `Cascadia`, `T-680` -> `T680`) & tagged invalid strings."),
        ("cleaned_truck_finance.csv", "model_specificity", "string", "Whether `model` is `OEM_Model`, `Generic_Type` (`TT`/`TR`), `Invalid`, or `Missing`.", "Derived classification."),
        ("cleaned_truck_finance.csv", "year", "integer", "Validated truck model year (`1990`–`2026`); invalid `0` and `202` converted to NULL (`raw_year` preserved).", "Filtered `<1980` to NULL."),
        ("cleaned_truck_finance.csv", "purchase_odometer", "float", "Odometer recorded at acquisition (miles); 47.9% missing due to ingestion batch schema.", "Preserved untouched."),
        ("cleaned_truck_finance.csv", "odometer", "float", "Current telematics/profile odometer reading (miles).", "Preserved untouched."),
        ("cleaned_truck_finance.csv", "fair_market_value", "float", "Recorded fair market value estimate ($); 48.1% missing due to batch schema.", "Preserved untouched."),
        ("cleaned_truck_finance.csv", "down_payment", "float", "Recorded upfront down payment ($).", "Preserved untouched."),
        ("cleaned_truck_finance.csv", "interest_rate", "float", "Annual percentage interest rate (% APR, e.g. 11.83 = 11.83% p.a.).", "Verified against loan amortization math."),
        ("cleaned_truck_finance.csv", "balloon_payment", "float", "End-of-term buyout/residual balloon ($); `$1` and `$101` denote nominal buyouts.", "Preserved untouched."),
        ("cleaned_truck_finance.csv", "balloon_structure", "string", "Domain grouping: `None ($0)`, `Nominal Buyout ($1-$101)`, `Substantial Residual (>$101)`, `Not Recorded (NULL)`.", "Derived classification."),
        ("cleaned_truck_finance.csv", "contract_term_months", "float", "Scheduled duration in months between `payment_start_date` and `payment_end_date`.", "Derived date difference."),
        ("cleaned_truck_finance.csv", "remaining_contract_commitment", "float", "Estimated future monthly payments remaining after 2025-05-12 snapshot ($).", "max(0, remaining_months) * monthly_payment."),
        ("cleaned_truck_finance.csv", "theoretical_monthly_payment", "float", "Exact compound-interest PV amortized monthly payment for Financed & Lease Purchase contracts ($).", "Compound PV formula with balloon adjustment."),
        ("cleaned_truck_finance.csv", "amortization_rel_error", "float", "Signed relative discrepancy `(recorded - theoretical) / theoretical`.", "Diagnostic forensic feature."),
        ("cleaned_truck_finance.csv", "include_in_clean_totals", "boolean", "True unless row is a redundant twin of an identical duplicate contract (`System_Double_Entry` / `Near_Exact_Truck_Reentry`).", "Filter `True` in Power BI sum measures to prevent double-counting."),
        ("cleaned_truck_finance.csv", "dq_issue_flag", "boolean", "True if any deterministic data-quality, duplicate, chronology, or completeness rule triggered.", "Deterministic audit flag."),
        ("financial_anomaly_results.csv", "ml_anomaly_score", "float", "Consensus ML anomaly score (0-100): `0.40*IForest + 0.35*LOF + 0.25*RobustStat` calibrated within regime.", "Regime-stratified ensemble output."),
        ("financial_anomaly_results.csv", "iforest_score", "float", "Calibrated Isolation Forest anomaly score (0-100).", "300-tree IsolationForest within regime."),
        ("financial_anomaly_results.csv", "lof_score", "float", "Calibrated Local Outlier Factor novelty score (0-100).", "Density-based LOF(novelty=True) within regime."),
        ("financial_anomaly_results.csv", "stat_score", "float", "Calibrated peer-aware Robust Multivariate Tail score (0-100).", "Within-ownership MAD/IQR tail scorer."),
        ("financial_anomaly_results.csv", "ml_anomaly_flag", "boolean", "True when `ml_anomaly_score >= ml_threshold_used` (90.0 Company / 95.0 Owner-Op).", "Knee & sensitivity-validated cutoff."),
        ("financial_anomaly_results.csv", "requires_verification", "boolean", "True when flagged by ML ensemble OR non-trivial deterministic DQ rule.", "Master Power BI investigation queue filter."),
        ("financial_anomaly_results.csv", "anomaly_status", "string", "Mutually exclusive classification: `Normal / Consistent Record`, `Statistical Financial Anomaly`, `Data Quality / Completeness Issue`, or `Both Financial Anomaly & Data Quality Issue`.", "Separates ML outliers from DQ defects."),
        ("financial_anomaly_results.csv", "verification_category", "string", "Specific business reason category for investigation.", "Rule + ML attribution mapping."),
        ("financial_anomaly_results.csv", "priority_level", "string", "`High Priority`, `Medium Priority`, `Low Priority`, or `None`.", "Based on severity, dollar exposure, and score consensus."),
        ("financial_anomaly_results.csv", "top_contributing_features", "string", "Top standardized peer deviations (`rz`) driving the statistical/ML score.", "Extracted from `RobustMultivariateTailScorer`."),
        ("financial_anomaly_results.csv", "flag_explanation", "string", "Human-readable audit explanation citing exact record values (never asserts fraud).", "Combined DQ + ML attribution text."),
        ("records_requiring_verification.csv", "recommended_action", "string", "Concrete next step for Fleet Finance / Operations / Accounting verification.", "Mapped per verification_category."),
        ("data_quality_report.csv", "issue_id", "string", "Unique catalog ID (`DQ-001`..`DQ-026`) for each systemic or rule-level DQ finding.", "Audited across all 968 records."),
        ("truck_finance_summary.csv", "total_scope_group", "string", "Separates `Clean Deduplicated Scope` from `Excluded Redundant Duplicate Rows`.", "Prevents accidental double-counting in Power BI."),
        ("dim_unique_trucks_powerbi.csv", "unit_id_clean", "string", "Unique standardized truck identifier (955 rows) acting as Power BI 1-to-Many hub.", "Connects Finance to Repairs, Distance, Odometer, and Stub tables."),
    ]
    return pd.DataFrame(
        entries,
        columns=["table_name", "column_name", "data_type", "business_meaning", "transformation_or_notes"],
    )


def build_model_summary_text(
    scored_df: pd.DataFrame,
    val_metrics: Dict[str, Any],
    company_threshold: float,
    owner_op_threshold: float,
) -> str:
    """Build detailed `model_summary.txt` documentation."""
    n = len(scored_df)
    n_comp = int((scored_df["financial_regime"] == "Company_Contract").sum())
    n_oo = int((scored_df["financial_regime"] != "Company_Contract").sum())
    n_ml = int(scored_df["ml_anomaly_flag"].sum())
    n_ver = int(scored_df["requires_verification"].sum())
    status_counts = scored_df["anomaly_status"].value_counts().to_dict()
    prio_counts = scored_df["priority_level"].value_counts().to_dict()
    cat_counts = scored_df[scored_df["requires_verification"]]["verification_category"].value_counts().to_dict()

    lines = [
        "================================================================================",
        "FLEET FINANCE & FINANCIAL RECORD ANOMALIES: MODEL SUMMARY",
        "================================================================================",
        f"Dataset Snapshot Reference Date : {SNAPSHOT_DATE_STR}",
        f"Total Records Analyzed          : {n} (Unique unit_ids: {scored_df['unit_id_clean'].nunique()})",
        f"  - Company_Contract Regime     : {n_comp} (Operating Lease, Financed, Lease Purchase, Rental, FMV Lease)",
        f"  - Owner_Operator / Unknown    : {n_oo} (Owner Operator Owned + 3 Unknown)",
        "",
        "1. SELECTED ML APPROACH & RATIONALE",
        "--------------------------------------------------------------------------------",
        "Problem Type   : Unsupervised Multivariate Anomaly Detection (no ground-truth labels exist).",
        "Architecture   : Regime-Stratified Three-Paradigm Consensus Ensemble:",
        "                 1) IsolationForest (n_estimators=300, max_samples='auto', seed=42)",
        "                 2) LocalOutlierFactor (novelty=True; k=20 Company / k=20 Owner-Op)",
        "                 3) RobustMultivariateTailScorer (within-ownership MAD/IQR + top-3 tail excess)",
        "Consensus Score: ml_anomaly_score = 0.40 * IForest + 0.35 * LOF + 0.25 * RobustStat (0-100 scale).",
        "Why Stratified : 70% of rows (Owner-Operators) carry $0 company obligations by design.",
        "                 A naive unstratified model is dominated by the $0 cluster, flagging",
        f"                 {val_metrics['naive_baseline']['naive_top10_company_pct']}% of Company Contracts indiscriminately while catching only",
        f"                 {val_metrics['naive_baseline']['naive_zero_op_lease_caught_of_6']}/6 zero-payment Operating Leases.",
        "",
        "2. PREPROCESSING & LEAKAGE ISOLATION",
        "--------------------------------------------------------------------------------",
        "- Original financial numbers, zeros, and ~48% batch-missing fields preserved in cleaned CSV.",
        "- Median imputation (`SimpleImputer`) and `RobustScaler` are fit strictly inside each",
        "  regime pipeline only on training features, preventing test/future data leakage.",
        "- `fair_market_value` (~48.1% batch missing) excluded from ML distance vector and",
        "  kept for valuation reporting & DQ auditing so batch formatting does not trigger false flags.",
        "",
        "3. THRESHOLD SELECTION & JUSTIFICATION",
        "--------------------------------------------------------------------------------",
        f"- Company_Contract ML Threshold     : >= {company_threshold:.1f} / 100 (captures ~10% structural/economic tail)",
        f"- Owner_Operator_or_Unclassified    : >= {owner_op_threshold:.1f} / 100 (captures ~5% severe metadata/odometer outliers)",
        "- Rationale: Company Contracts carry dense financial terms and verified amortization",
        "  discrepancies (~10-12% prevalence), whereas Owner-Operator profiles are homogeneous",
        "  zero-obligation rows where only extreme mileage/year/metadata corruptions warrant ML flags.",
        "",
        "4. VALIDATION METRICS (30 BOOTSTRAP RESAMPLES + CROSS-PARADIGM CONCORDANCE)",
        "--------------------------------------------------------------------------------",
        f"Company_Contract Concordance        : {val_metrics['concordance']['Company_Contract']}",
        f"Owner_Operator Concordance          : {val_metrics['concordance']['Owner_Operator_or_Unclassified']}",
        f"Company_Contract Bootstrap Stability: {val_metrics['stability']['Company_Contract']}",
        f"Owner_Operator Bootstrap Stability  : {val_metrics['stability']['Owner_Operator_or_Unclassified']}",
        "",
        "5. DETECTION RESULTS SUMMARY",
        "--------------------------------------------------------------------------------",
        f"ML Ensemble Flagged Records         : {n_ml} ({n_ml / n * 100:.2f}%)",
        f"Total Records Requiring Verification: {n_ver} ({n_ver / n * 100:.2f}%) [ML OR non-trivial DQ]",
        f"Anomaly Status Breakdown            : {status_counts}",
        f"Priority Level Breakdown            : {prio_counts}",
        f"Verification Categories             : {cat_counts}",
        "",
        "6. LIMITATIONS & INTERPRETATION GUARDRAILS",
        "--------------------------------------------------------------------------------",
        "- Unsupervised scores reflect statistical rarity or structural/formula inconsistency;",
        "  they do NOT prove fraud, misconduct, or accounting error without contract inspection.",
        "- Operating Leases lack interest_rate by convention, so amortization math validation",
        "  applies specifically to the 121 Financed and Lease Purchase contracts with full terms.",
        "- ~48% batch missingness limits fair market value benchmarking to 55 recorded vehicles.",
        "================================================================================",
    ]
    return "\n".join(lines)


def build_powerbi_guide_markdown() -> str:
    """Generate Power BI star-schema architecture and DAX measure documentation."""
    return """# Power BI Data Model & Integration Guide

## 1. Table Grains & Relationships (Star Schema)

| Table | File | Grain | Primary Key | Relationship |
| :--- | :--- | :--- | :--- | :--- |
| **Dim Unique Trucks** | `dim_unique_trucks_powerbi.csv` | 1 row per unique standardized truck (`unit_id_clean`, 955 rows) | `unit_id_clean` | **1 → Many** to `cleaned_truck_finance.csv[unit_id_clean]` |
| **Cleaned Finance Records** | `cleaned_truck_finance.csv` | 1 row per raw finance record (968 rows) | `record_uid` | **1 ↔ 1** with `financial_anomaly_results.csv[record_uid]` |
| **Anomaly Detection Results** | `financial_anomaly_results.csv` | 1 row per finance record (968 rows) | `record_uid` | **1 ↔ 1** with `cleaned_truck_finance.csv[record_uid]` |
| **Verification Queue** | `records_requiring_verification.csv` | 1 row per flagged record (`requires_verification = True`) | `record_uid` | Optional drill-through detail table |
| **Data Quality Report** | `data_quality_report.csv` | 1 row per DQ rule/issue (`DQ-001`..`DQ-026`) | `issue_id` | Standalone DQ governance scorecard table |
| **Conflict-Aware Summary** | `truck_finance_summary.csv` | Aggregated by scope, regime, ownership_type, status | Composite | Standalone KPI summary table |

## 2. Critical Power BI Modeling Rules
1. **Prevent Double-Counting Duplicates**: Always filter financial sum measures on `cleaned_truck_finance[include_in_clean_totals] = TRUE()`. This excludes redundant twin rows (inactive duplicate twins and near-exact re-entries) from dollar totals while keeping every record visible in audit drill-throughs.
2. **Avoid Cross-Regime Aggregation Blindness**: Slice financial KPIs by `financial_regime` (`Company_Contract` vs `Owner_Operator_or_Unclassified`) because Owner-Operators carry `$0` company debt by design.
3. **Recommended DAX Measures**:
```dax
Total Clean Purchase Exposure =
CALCULATE(
    SUM(cleaned_truck_finance[purchase_amount]),
    cleaned_truck_finance[include_in_clean_totals] = TRUE()
)

Total Active Monthly Commitment =
CALCULATE(
    SUM(cleaned_truck_finance[monthly_payment]),
    cleaned_truck_finance[include_in_clean_totals] = TRUE(),
    cleaned_truck_finance[status] = "ACTIVE"
)

Records Requiring Verification =
CALCULATE(
    COUNTROWS(financial_anomaly_results),
    financial_anomaly_results[requires_verification] = TRUE()
)

High Priority Verification Share % =
DIVIDE(
    CALCULATE(COUNTROWS(financial_anomaly_results), financial_anomaly_results[priority_level] = "High Priority"),
    COUNTROWS(financial_anomaly_results)
)
```
"""


def export_all_outputs(
    scored_df: pd.DataFrame,
    dq_report_df: pd.DataFrame,
    workflow: Any,
    val_metrics: Dict[str, Any],
    output_dir: Path = POWERBI_OUTPUT_DIR,
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> Dict[str, Path]:
    """Export all required Power BI CSVs, data dictionary, model summary, and joblib model."""
    output_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. cleaned_truck_finance.csv
    cleaned_cols = [
        "record_uid", "excel_row_num", "id", "unit_id", "unit_id_clean", "unit_prefix",
        "status", "ownership_type", "financial_regime",
        "date_acquired", "purchase_amount", "monthly_payment",
        "payment_start_date", "payment_end_date", "lender", "lender_category",
        "make", "model", "model_specificity", "year",
        "purchase_odometer", "purchase_odometer_update", "odometer", "odometer_update",
        "fair_market_value", "fair_market_value_date",
        "down_payment", "interest_rate", "balloon_payment", "balloon_structure",
        "truck_age_years", "contract_term_months", "remaining_term_months",
        "remaining_contract_commitment", "net_financed_principal",
        "down_payment_pct", "balloon_pct", "monthly_payment_to_purchase_ratio",
        "total_scheduled_payments", "total_to_purchase_ratio",
        "theoretical_monthly_payment", "amortization_diff_dollars",
        "amortization_rel_error", "amortization_abs_rel_error",
        "fmv_to_purchase_ratio", "acquisition_to_payment_lag_days",
        "odometer_delta", "est_miles_per_year",
        "raw_completeness_pct", "expected_completeness_pct",
        "has_nonzero_company_obligation", "ingestion_batch_pattern",
        "is_duplicate_id", "is_duplicate_unit_id", "duplicate_subtype",
        "is_redundant_duplicate_row", "include_in_clean_totals",
        "dq_issue_flag", "dq_severity", "dq_primary_category", "dq_flags",
        "raw_id", "raw_unit_id", "raw_status", "raw_ownership_type",
        "raw_make", "raw_model", "raw_year",
        "raw_date_acquired", "raw_payment_start_date", "raw_payment_end_date",
    ]
    df_cleaned_out = scored_df[[c for c in cleaned_cols if c in scored_df.columns]].copy()
    for dcol in ["date_acquired", "payment_start_date", "payment_end_date", "fair_market_value_date"]:
        df_cleaned_out[dcol] = df_cleaned_out[dcol].dt.strftime("%Y-%m-%d")
    for dtcol in ["purchase_odometer_update", "odometer_update"]:
        df_cleaned_out[dtcol] = df_cleaned_out[dtcol].dt.strftime("%Y-%m-%d %H:%M:%S")
    cleaned_path = output_dir / "cleaned_truck_finance.csv"
    df_cleaned_out.to_csv(cleaned_path, index=False)

    # 2. financial_anomaly_results.csv
    anom_cols = [
        "record_uid", "id", "unit_id", "unit_id_clean", "status", "ownership_type",
        "financial_regime", "make", "model", "year", "lender",
        "purchase_amount", "monthly_payment", "down_payment", "interest_rate",
        "balloon_payment", "fair_market_value", "contract_term_months",
        "remaining_contract_commitment", "theoretical_monthly_payment",
        "amortization_rel_error", "amortization_abs_rel_error",
        "odometer", "purchase_odometer",
        "iforest_score", "lof_score", "stat_score", "ml_anomaly_score",
        "ml_threshold_used", "ml_anomaly_flag",
        "dq_issue_flag", "dq_severity", "dq_flags",
        "requires_verification", "anomaly_status", "verification_category",
        "priority_level", "top_contributing_features", "flag_explanation",
        "include_in_clean_totals",
    ]
    df_anom_out = scored_df[anom_cols].copy()
    anom_path = output_dir / "financial_anomaly_results.csv"
    df_anom_out.to_csv(anom_path, index=False)

    # 3. records_requiring_verification.csv
    ver_df = scored_df[scored_df["requires_verification"]].copy()
    prio_rank = {"High Priority": 1, "Medium Priority": 2, "Low Priority": 3, "None": 4}
    ver_df["_prio_rank"] = ver_df["priority_level"].map(prio_rank).fillna(9)
    ver_df["recommended_action"] = ver_df.apply(_recommended_action, axis=1)
    ver_df = ver_df.sort_values(
        ["_prio_rank", "ml_anomaly_score", "dq_flag_count"],
        ascending=[True, False, False],
    )
    ver_cols = [
        "record_uid", "id", "unit_id", "unit_id_clean", "status", "ownership_type",
        "financial_regime", "priority_level", "anomaly_status", "verification_category",
        "ml_anomaly_score", "dq_severity", "dq_flags",
        "purchase_amount", "monthly_payment", "theoretical_monthly_payment",
        "amortization_rel_error", "remaining_contract_commitment",
        "down_payment", "interest_rate", "balloon_payment",
        "odometer", "purchase_odometer",
        "date_acquired", "payment_start_date", "payment_end_date",
        "lender", "make", "model", "year",
        "top_contributing_features", "flag_explanation", "recommended_action",
        "include_in_clean_totals",
    ]
    ver_out = ver_df[ver_cols].copy()
    for dcol in ["date_acquired", "payment_start_date", "payment_end_date"]:
        ver_out[dcol] = ver_out[dcol].dt.strftime("%Y-%m-%d")
    ver_path = output_dir / "records_requiring_verification.csv"
    ver_out.to_csv(ver_path, index=False)

    # 4. data_quality_report.csv
    dq_path = output_dir / "data_quality_report.csv"
    dq_report_df.to_csv(dq_path, index=False)

    # 5. truck_finance_summary.csv
    summary_df = build_truck_finance_summary(scored_df)
    summary_path = output_dir / "truck_finance_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    # 6. dim_unique_trucks_powerbi.csv
    dim_trucks_df = build_dim_unique_trucks(scored_df)
    dim_path = output_dir / "dim_unique_trucks_powerbi.csv"
    dim_trucks_df.to_csv(dim_path, index=False)

    # 7. data_dictionary.csv
    dict_df = build_data_dictionary()
    dict_path = output_dir / "data_dictionary.csv"
    dict_df.to_csv(dict_path, index=False)

    # 8. model_summary.txt
    summary_txt = build_model_summary_text(
        scored_df,
        val_metrics,
        workflow.company_threshold,
        workflow.owner_op_threshold,
    )
    model_summary_path = output_dir / "model_summary.txt"
    model_summary_path.write_text(summary_txt, encoding="utf-8")

    # 9. powerbi_data_model_guide.md
    pbi_guide_path = output_dir / "powerbi_data_model_guide.md"
    pbi_guide_path.write_text(build_powerbi_guide_markdown(), encoding="utf-8")

    # 10. Saved reusable model (.joblib)
    model_path = models_dir / "fleet_finance_anomaly_workflow.joblib"
    model_copy_path = output_dir / "fleet_finance_anomaly_workflow.joblib"
    workflow.save(str(model_path))
    workflow.save(str(model_copy_path))

    return {
        "cleaned_truck_finance": cleaned_path,
        "financial_anomaly_results": anom_path,
        "records_requiring_verification": ver_path,
        "data_quality_report": dq_path,
        "truck_finance_summary": summary_path,
        "dim_unique_trucks_powerbi": dim_path,
        "data_dictionary": dict_path,
        "model_summary": model_summary_path,
        "powerbi_data_model_guide": pbi_guide_path,
        "saved_model_models_dir": model_path,
        "saved_model_output": model_copy_path,
    }
