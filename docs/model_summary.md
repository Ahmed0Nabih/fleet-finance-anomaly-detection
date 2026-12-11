# Model summary

```
================================================================================
FLEET FINANCE & FINANCIAL RECORD ANOMALIES: MODEL SUMMARY
================================================================================
Dataset Snapshot Reference Date : 2025-05-12
Total Records Analyzed          : 968 (Unique unit_ids: 955)
  - Company_Contract Regime     : 288 (Operating Lease, Financed, Lease Purchase, Rental, FMV Lease)
  - Owner_Operator / Unknown    : 680 (Owner Operator Owned + 3 Unknown)

1. SELECTED ML APPROACH & RATIONALE
--------------------------------------------------------------------------------
Problem Type   : Unsupervised Multivariate Anomaly Detection (no ground-truth labels exist).
Architecture   : Regime-Stratified Three-Paradigm Consensus Ensemble:
                 1) IsolationForest (n_estimators=300, max_samples='auto', seed=42)
                 2) LocalOutlierFactor (novelty=True; k=20 Company / k=20 Owner-Op)
                 3) RobustMultivariateTailScorer (within-ownership MAD/IQR + top-3 tail excess)
Consensus Score: ml_anomaly_score = 0.40 * IForest + 0.35 * LOF + 0.25 * RobustStat (0-100 scale).
Why Stratified : 70% of rows (Owner-Operators) carry $0 company obligations by design.
                 A naive unstratified model is dominated by the $0 cluster, flagging
                 28.82% of Company Contracts indiscriminately while catching only
                 0/6 zero-payment Operating Leases.

2. PREPROCESSING & LEAKAGE ISOLATION
--------------------------------------------------------------------------------
- Original financial numbers, zeros, and ~48% batch-missing fields preserved in cleaned CSV.
- Median imputation (`SimpleImputer`) and `RobustScaler` are fit strictly inside each
  regime pipeline only on training features, preventing test/future data leakage.
- `fair_market_value` (~48.1% batch missing) excluded from ML distance vector and
  kept for valuation reporting & DQ auditing so batch formatting does not trigger false flags.

3. THRESHOLD SELECTION & JUSTIFICATION
--------------------------------------------------------------------------------
- Company_Contract ML Threshold     : >= 85.0 / 100 (captures ~10% structural/economic tail)
- Owner_Operator_or_Unclassified    : >= 95.0 / 100 (captures ~5% severe metadata/odometer outliers)
- Rationale: Company Contracts carry dense financial terms and verified amortization
  discrepancies (~10-12% prevalence), whereas Owner-Operator profiles are homogeneous
  zero-obligation rows where only extreme mileage/year/metadata corruptions warrant ML flags.

4. VALIDATION METRICS (30 BOOTSTRAP RESAMPLES + CROSS-PARADIGM CONCORDANCE)
--------------------------------------------------------------------------------
Company_Contract Concordance        : {'n': 288, 'spearman_if_vs_lof': 0.2903, 'spearman_if_vs_stat': 0.7188, 'spearman_lof_vs_stat': 0.3213}
Owner_Operator Concordance          : {'n': 680, 'spearman_if_vs_lof': 0.3657, 'spearman_if_vs_stat': 0.9557, 'spearman_lof_vs_stat': 0.2889}
Company_Contract Bootstrap Stability: {'n_bootstrap': 30, 'mean_spearman_rho': 0.9141, 'std_spearman_rho': 0.0315, 'mean_topk_jaccard': 0.5982}
Owner_Operator Bootstrap Stability  : {'n_bootstrap': 30, 'mean_spearman_rho': 0.9445, 'std_spearman_rho': 0.0164, 'mean_topk_jaccard': 0.576}

5. DETECTION RESULTS SUMMARY
--------------------------------------------------------------------------------
ML Ensemble Flagged Records         : 39 (4.03%)
Total Records Requiring Verification: 131 (13.53%) [ML OR non-trivial DQ]
Anomaly Status Breakdown            : {'Normal / Consistent Record': 837, 'Data Quality / Completeness Issue': 74, 'Both Financial Anomaly & Data Quality Issue': 32, 'Statistical Financial Anomaly': 25}
Priority Level Breakdown            : {'None': 837, 'Medium Priority': 53, 'High Priority': 51, 'Low Priority': 27}
Verification Categories             : {'Incomplete Mandatory Contract Fields': 18, 'Amortization / Payment Formula Discrepancy': 18, 'Operational Telemetry vs Status Conflict': 16, 'Duplicate / Collision Resolution': 16, 'Owner-Operator Metadata Exception': 15, 'Historical Unit ID Reuse': 10, 'Unusual Financial Combination / Terms': 10, 'Status vs Contract Obligation Conflict': 7, 'Chronology / Odometer Integrity': 5, 'Asset Metadata / Classification Issue': 5, 'Statistical Multivariate Outlier': 4, 'Corrupt Metadata / High-Severity DQ': 3, 'Contract Completeness / Structural Note': 2, 'Unit Naming Prefix Exception': 2}

6. LIMITATIONS & INTERPRETATION GUARDRAILS
--------------------------------------------------------------------------------
- Unsupervised scores reflect statistical rarity or structural/formula inconsistency;
  they do NOT prove fraud, misconduct, or accounting error without contract inspection.
- Operating Leases lack interest_rate by convention, so amortization math validation
  applies specifically to the Financed and Lease Purchase contracts that carry complete terms.
- ~48% batch missingness limits fair market value benchmarking to 55 recorded vehicles.
================================================================================
```
