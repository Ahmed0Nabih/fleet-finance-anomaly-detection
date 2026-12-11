# Power BI Data Model & Integration Guide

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
