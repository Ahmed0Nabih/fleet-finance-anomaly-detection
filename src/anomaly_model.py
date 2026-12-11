"""Regime-stratified, leak-free unsupervised anomaly detection workflow for the fleet finance project."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import BaseEstimator
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from .config import COMPANY_CONTRACT_OWNERSHIP, RANDOM_SEED
from .data_loader import standardize_external_records
from .feature_engineering import engineer_financial_features
from .preprocessing import clean_and_audit_truck_finance

COMPANY_NUM_FEATURES = [
    "purchase_amount",
    "monthly_payment",
    "down_payment",
    "interest_rate",
    "balloon_payment",
    "contract_term_months",
    "monthly_payment_to_purchase_ratio",
    "total_to_purchase_ratio",
    "amortization_rel_error",
    "truck_age_years",
    "odometer",
    "odometer_delta",
    "acquisition_to_payment_lag_days",
    "expected_completeness_pct",
]

COMPANY_CAT_FEATURES = ["ownership_type"]

OWNER_OP_FEATURES = [
    "truck_age_years",
    "odometer",
    "purchase_odometer",
    "est_miles_per_year",
    "acquisition_to_payment_lag_days",
    "expected_completeness_pct",
    "raw_completeness_pct",
]


class RobustMultivariateTailScorer(BaseEstimator):
    """Deterministic, group-aware Modified-Z + empirical tail anomaly scorer.

    Computes within-peer robust medians and scales (MAD / IQR / domain floor fallback)
    plus top-k subspace tail extremity, producing both overall scores and exact
    per-feature attribution matrices for transparent explanations.
    """

    def __init__(
        self,
        top_k_features: int = 3,
        min_group_size: int = 8,
        feature_scale_floors: Optional[Dict[str, float]] = None,
    ) -> None:
        self.top_k_features = top_k_features
        self.min_group_size = min_group_size
        self.feature_scale_floors = feature_scale_floors or {}

    def _fit_stats_for_slice(
        self, X: np.ndarray, feature_names: Optional[List[str]] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        med = np.nanmedian(X, axis=0)
        mad = np.nanmedian(np.abs(X - med), axis=0)
        q75 = np.nanpercentile(X, 75, axis=0)
        q25 = np.nanpercentile(X, 25, axis=0)
        iqr_scale = (q75 - q25) / 1.34898
        std_scale = np.nanstd(X, axis=0)
        scale = np.where(
            mad > 1e-6,
            1.4826 * mad,
            np.where(iqr_scale > 1e-6, iqr_scale, np.where(std_scale > 1e-6, std_scale, 1.0)),
        )
        if feature_names is not None:
            for j, fname in enumerate(feature_names):
                floor = self.feature_scale_floors.get(fname, 0.0)
                if floor > 0:
                    scale[j] = max(scale[j], floor)
        return med, scale

    def fit(
        self,
        X: np.ndarray,
        groups: Optional[np.ndarray] = None,
        feature_names: Optional[List[str]] = None,
    ) -> "RobustMultivariateTailScorer":
        X = np.asarray(X, dtype=float)
        self.feature_names_ = list(feature_names) if feature_names is not None else None
        self.global_med_, self.global_scale_ = self._fit_stats_for_slice(X, self.feature_names_)
        self.group_stats_: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        if groups is not None:
            groups_arr = np.asarray(groups, dtype=str)
            for g in np.unique(groups_arr):
                mask = groups_arr == g
                if mask.sum() >= self.min_group_size:
                    g_med, g_scale = self._fit_stats_for_slice(X[mask], self.feature_names_)
                    # Prevent near-constant within-group noise (e.g. 0.3% rounding) from dominating
                    g_scale = np.maximum(g_scale, 0.35 * self.global_scale_)
                    if self.feature_names_ is not None:
                        for j, fname in enumerate(self.feature_names_):
                            floor = self.feature_scale_floors.get(fname, 0.0)
                            if floor > 0:
                                g_scale[j] = max(g_scale[j], floor)
                    self.group_stats_[str(g)] = (g_med, g_scale)
        return self

    def feature_deviations(self, X: np.ndarray, groups: Optional[np.ndarray] = None) -> np.ndarray:
        """Return signed robust z-deviations per feature `(n_samples, n_features)`."""
        X = np.asarray(X, dtype=float)
        Z = np.zeros_like(X, dtype=float)
        if groups is None:
            Z = (X - self.global_med_) / self.global_scale_
            return np.clip(Z, -15.0, 15.0)

        groups_arr = np.asarray(groups, dtype=str)
        for i, g in enumerate(groups_arr):
            med, scale = self.group_stats_.get(str(g), (self.global_med_, self.global_scale_))
            Z[i] = (X[i] - med) / scale
        return np.clip(Z, -15.0, 15.0)

    def score_samples(self, X: np.ndarray, groups: Optional[np.ndarray] = None) -> np.ndarray:
        Z = np.abs(self.feature_deviations(X, groups=groups))
        # Combine max-k subspace extremity (catches single/bi-variate anomalies) + overall RMS
        sorted_z = np.sort(Z, axis=1)[:, ::-1]
        k = min(self.top_k_features, Z.shape[1])
        top_mean = np.mean(sorted_z[:, :k], axis=1)
        rms_all = np.sqrt(np.mean(Z ** 2, axis=1))
        return 0.65 * top_mean + 0.35 * rms_all


class EmpiricalScoreCalibrator:
    """Monotonic score calibrator mapping raw detector scores to [0, 100] risk scale."""

    def __init__(self) -> None:
        self.grid_raw_: Optional[np.ndarray] = None
        self.grid_pct_: Optional[np.ndarray] = None
        self.med_: float = 0.0
        self.iqr_: float = 1.0

    def fit(self, raw_scores: np.ndarray) -> "EmpiricalScoreCalibrator":
        s = np.sort(np.asarray(raw_scores, dtype=float))
        self.med_ = float(np.median(s))
        q75, q25 = np.percentile(s, [75, 25])
        self.iqr_ = float(max(q75 - q25, 1e-6))
        probs = np.linspace(0.0, 100.0, len(s))
        self.grid_raw_ = s
        self.grid_pct_ = probs
        return self

    def transform(self, raw_scores: np.ndarray) -> np.ndarray:
        s = np.asarray(raw_scores, dtype=float)
        ecdf_score = np.interp(s, self.grid_raw_, self.grid_pct_, left=0.0, right=100.0)
        return np.round(np.clip(ecdf_score, 0.0, 100.0), 2)


class _RegimeDetectorSuite:
    """Internal fitted pipeline for one financial regime (Company_Contract or Owner_Operator)."""

    def __init__(
        self,
        regime_name: str,
        num_features: List[str],
        cat_features: List[str],
        lof_neighbors: int,
        random_state: int = RANDOM_SEED,
    ) -> None:
        self.regime_name = regime_name
        self.num_features = num_features
        self.cat_features = cat_features
        self.lof_neighbors = lof_neighbors
        self.random_state = random_state

        self.imputer_: Optional[SimpleImputer] = None
        self.encoder_: Optional[OneHotEncoder] = None
        self.scale_med_: Optional[np.ndarray] = None
        self.scale_div_: Optional[np.ndarray] = None
        self.feature_names_: List[str] = []

        self.iforest_: Optional[IsolationForest] = None
        self.lof_: Optional[LocalOutlierFactor] = None
        self.stat_scorer_: Optional[RobustMultivariateTailScorer] = None

        self.cal_if_: Optional[EmpiricalScoreCalibrator] = None
        self.cal_lof_: Optional[EmpiricalScoreCalibrator] = None
        self.cal_stat_: Optional[EmpiricalScoreCalibrator] = None
        self.threshold_score_: float = 85.0

    def _build_design_matrix(self, df_feat: pd.DataFrame, fit: bool = False) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        work = df_feat.copy()

        # Domain-aware zero fill ONLY on structurally optional/indicator columns inside ML matrix
        if self.regime_name == "Company_Contract":
            for col in ["down_payment", "interest_rate", "balloon_payment", "amortization_rel_error", "odometer_delta"]:
                work[col] = work[col].fillna(0.0)
            for col in ["monthly_payment_to_purchase_ratio", "total_to_purchase_ratio"]:
                work[col] = work[col].fillna(0.0)
            work["missing_odometer_ind"] = work["odometer"].isna().astype(float)
            work["missing_acq_lag_ind"] = work["acquisition_to_payment_lag_days"].isna().astype(float)
            work["missing_term_ind"] = work["contract_term_months"].isna().astype(float)
            work["zero_payment_ind"] = (work["monthly_payment"].fillna(0.0) <= 0).astype(float)
            extra_ind = ["missing_odometer_ind", "missing_acq_lag_ind", "missing_term_ind", "zero_payment_ind"]
        else:
            work["purchase_odometer"] = work["purchase_odometer"].fillna(0.0)
            work["invalid_year_ind"] = work["year_clean"].isna().astype(float)
            work["unknown_ownership_ind"] = (work["ownership_type"] == "Unknown").astype(float)
            work["invalid_make_model_ind"] = (
                (work["make"].isin(["Missing", "Invalid (test)"])) | (work["model_specificity"] == "Invalid")
            ).astype(float)
            work["has_payment_end_ind"] = work["payment_end_date"].notna().astype(float)
            work["has_odometer_ind"] = work["odometer"].notna().astype(float)
            work["inactive_with_odo_ind"] = ((work["status"] == "INACTIVE") & work["odometer"].notna()).astype(float)
            work["active_missing_odo_ind"] = (
                (work["status"] == "ACTIVE") & work["odometer"].isna()
            ).astype(float)
            extra_ind = [
                "invalid_year_ind",
                "unknown_ownership_ind",
                "invalid_make_model_ind",
                "has_payment_end_ind",
                "has_odometer_ind",
                "inactive_with_odo_ind",
                "active_missing_odo_ind",
            ]

        num_cols_all = self.num_features + extra_ind
        X_num_raw = work[num_cols_all].astype(float).values

        if fit:
            self.imputer_ = SimpleImputer(strategy="median")
            X_num_imp = self.imputer_.fit_transform(X_num_raw)

            # Robust scaling with safe std fallback when IQR == 0 (avoids unscaled zero-inflated ratios!)
            med = np.median(X_num_imp, axis=0)
            q75 = np.percentile(X_num_imp, 75, axis=0)
            q25 = np.percentile(X_num_imp, 25, axis=0)
            iqr = q75 - q25
            std = np.std(X_num_imp, axis=0)
            div = np.where(iqr > 1e-6, iqr, np.where(std > 1e-6, std, 1.0))
            self.scale_med_ = med
            self.scale_div_ = div
            X_num_scaled = np.clip((X_num_imp - self.scale_med_) / self.scale_div_, -15.0, 15.0)

            if self.cat_features:
                self.encoder_ = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
                X_cat = self.encoder_.fit_transform(work[self.cat_features].astype(str))
                cat_names = list(self.encoder_.get_feature_names_out(self.cat_features))
            else:
                X_cat = np.empty((len(work), 0))
                cat_names = []
            self.feature_names_ = num_cols_all + cat_names
        else:
            X_num_imp = self.imputer_.transform(X_num_raw)
            X_num_scaled = np.clip((X_num_imp - self.scale_med_) / self.scale_div_, -15.0, 15.0)
            if self.cat_features and self.encoder_ is not None:
                X_cat = self.encoder_.transform(work[self.cat_features].astype(str))
            else:
                X_cat = np.empty((len(work), 0))

        X_scaled = np.hstack([X_num_scaled, X_cat])
        return X_scaled, X_num_imp, num_cols_all

    def fit(self, df_feat: pd.DataFrame) -> "_RegimeDetectorSuite":
        X_scaled, X_num_imp, num_cols_all = self._build_design_matrix(df_feat, fit=True)
        groups = df_feat["ownership_type"].astype(str).values

        n_neighbors = min(self.lof_neighbors, max(5, len(df_feat) - 1))
        self.iforest_ = IsolationForest(
            n_estimators=300,
            max_samples="auto",
            contamination="auto",
            random_state=self.random_state,
        ).fit(X_scaled)

        self.lof_ = LocalOutlierFactor(
            n_neighbors=n_neighbors,
            novelty=True,
        ).fit(X_scaled)

        floors = {
            "amortization_rel_error": 0.025,
            "balloon_payment": 10000.0,
            "odometer_delta": 50000.0,
            "acquisition_to_payment_lag_days": 30.0,
            "expected_completeness_pct": 5.0,
        }
        self.stat_scorer_ = RobustMultivariateTailScorer(
            top_k_features=3,
            min_group_size=8,
            feature_scale_floors=floors,
        ).fit(X_num_imp, groups=groups, feature_names=num_cols_all)

        raw_if = -self.iforest_.score_samples(X_scaled)
        raw_lof = -self.lof_.score_samples(X_scaled)
        raw_stat = self.stat_scorer_.score_samples(X_num_imp, groups=groups)

        self.cal_if_ = EmpiricalScoreCalibrator().fit(raw_if)
        self.cal_lof_ = EmpiricalScoreCalibrator().fit(raw_lof)
        self.cal_stat_ = EmpiricalScoreCalibrator().fit(raw_stat)
        return self

    def score(self, df_feat: pd.DataFrame) -> Dict[str, Any]:
        if len(df_feat) == 0:
            return {}
        X_scaled, X_num_imp, num_cols_all = self._build_design_matrix(df_feat, fit=False)
        groups = df_feat["ownership_type"].astype(str).values

        raw_if = -self.iforest_.score_samples(X_scaled)
        raw_lof = -self.lof_.score_samples(X_scaled)
        raw_stat = self.stat_scorer_.score_samples(X_num_imp, groups=groups)

        p_if = self.cal_if_.transform(raw_if)
        p_lof = self.cal_lof_.transform(raw_lof)
        p_stat = self.cal_stat_.transform(raw_stat)

        consensus = np.round(0.40 * p_if + 0.35 * p_lof + 0.25 * p_stat, 2)

        # Feature-level attribution from RobustMultivariateTailScorer
        z_mat = self.stat_scorer_.feature_deviations(X_num_imp, groups=groups)
        top_feats: List[str] = []
        for i in range(len(df_feat)):
            order = np.argsort(np.abs(z_mat[i]))[::-1]
            parts = []
            for j in order[:3]:
                if abs(z_mat[i, j]) >= 1.5:
                    parts.append(f"{num_cols_all[j]} (rz={z_mat[i, j]:+.2f})")
            if not parts:
                j0 = order[0]
                parts.append(f"{num_cols_all[j0]} (rz={z_mat[i, j0]:+.2f})")
            top_feats.append("; ".join(parts))

        return {
            "raw_iforest_score": raw_if,
            "raw_lof_score": raw_lof,
            "raw_stat_score": raw_stat,
            "iforest_score": p_if,
            "lof_score": p_lof,
            "stat_score": p_stat,
            "ml_anomaly_score": consensus,
            "top_contributing_features": top_feats,
        }


def _build_record_explanation(row: pd.Series) -> Tuple[str, str, str, str]:
    """Build mutually exclusive anomaly_status, verification_category, priority_level, and explanation."""
    ml_flag = bool(row["ml_anomaly_flag"])
    amort_flag = bool(row.get("amortization_audit_flag", False))
    fin_flag = ml_flag or amort_flag
    dq_flags_list = [f for f in str(row["dq_flags"]).split("; ") if f]
    non_trivial_dq = bool(row["dq_issue_flag"]) and not (
        len(dq_flags_list) == 1 and dq_flags_list[0] == "MISSING_MODEL_LABEL"
    )
    dq_sev = str(row["dq_severity"])

    # Determine mutually exclusive status aligned 1:1 with requires_verification
    if fin_flag and non_trivial_dq:
        status_label = "Both Financial Anomaly & Data Quality Issue"
    elif fin_flag:
        status_label = "Statistical Financial Anomaly"
    elif non_trivial_dq:
        status_label = "Data Quality / Completeness Issue"
    else:
        status_label = "Normal / Consistent Record"

    if not fin_flag and not non_trivial_dq:
        note = "Record matches peer contract economics and data integrity rules."
        if dq_flags_list == ["MISSING_MODEL_LABEL"]:
            note += " (Informational: inactive Owner-Operator missing generic model label `-`)."
        return status_label, "No Action Required", "None", note

    reasons: List[str] = []
    if non_trivial_dq:
        if "DUP_PRIMARY_ID" in dq_flags_list:
            reasons.append(f"Duplicate primary ID ({row['id']}) sharing identical terms with opposite status")
        if "DUP_UNIT_ID_ACTIVE_COLLISION" in dq_flags_list:
            reasons.append(f"Simultaneous ACTIVE unit_id collision on {row['unit_id_clean']} ({row['year']} {row['make']})")
        elif "DUP_UNIT_ID_REENTRY" in dq_flags_list:
            reasons.append(f"Near-exact unit re-entry on {row['unit_id_clean']}")
        elif "DUP_UNIT_ID_HISTORICAL_REUSE" in dq_flags_list:
            reasons.append(f"Historical unit_id reuse on {row['unit_id_clean']}")
        if "INVALID_TEST_RECORD" in dq_flags_list:
            reasons.append("Placeholder test record (`make='test'`, `model='test'`)")
        if "INVALID_YEAR" in dq_flags_list:
            reasons.append(f"Invalid model year (raw_year={row['raw_year']})")
        if "MISSING_OWNERSHIP_TYPE" in dq_flags_list:
            reasons.append("Missing `ownership_type`")
        if "INVALID_OR_MISSING_MAKE_MODEL" in dq_flags_list:
            reasons.append(f"Invalid/missing make or model (`{row['raw_make']}` / `{row['raw_model']}`)")
        if "MAKE_MODEL_CONTRADICTION" in dq_flags_list:
            reasons.append(f"Make/model contradiction (`{row['make']}` + `{row['model']}`)")
        if "FUTURE_ACQUISITION_DATE" in dq_flags_list:
            reasons.append(f"Acquisition date ({str(row['date_acquired'])[:10]}) is after snapshot 2025-05-12")
        if "CHRONOLOGICAL_PAYMENT_BEFORE_ACQ" in dq_flags_list:
            reasons.append(f"Payment start ({str(row['payment_start_date'])[:10]}) precedes acquisition ({str(row['date_acquired'])[:10]})")
        if "ODOMETER_ROLLBACK" in dq_flags_list:
            reasons.append(f"Odometer rollback (current {row['odometer']:,.0f} mi < purchase {row['purchase_odometer']:,.0f} mi)")
        if "STATUS_CONFLICT_INACTIVE_ONGOING_OBLIGATION" in dq_flags_list:
            reasons.append(
                f"INACTIVE status while contract runs until {str(row['payment_end_date'])[:10]} at ${row['monthly_payment']:,.2f}/mo"
            )
        if "STATUS_CONFLICT_ACTIVE_EXPIRED_PAYMENT" in dq_flags_list:
            reasons.append(f"ACTIVE contract with expired payment_end_date ({str(row['payment_end_date'])[:10]})")
        if "STATUS_CONFLICT_INACTIVE_LIVE_ODOMETER" in dq_flags_list:
            reasons.append(f"INACTIVE truck with recorded odometer ({row['odometer']:,.0f} mi)")
        if "STATUS_CONFLICT_ACTIVE_MISSING_ODOMETER" in dq_flags_list:
            reasons.append("ACTIVE truck (>30 days) missing odometer telemetry")
        if "COMPANY_CONTRACT_ZERO_OR_NULL_PAYMENT" in dq_flags_list:
            reasons.append(f"{row['ownership_type']} has $0/NULL monthly_payment")
        if "COMPANY_CONTRACT_ZERO_OR_NULL_PURCHASE" in dq_flags_list:
            reasons.append(f"{row['ownership_type']} has $0/NULL purchase_amount")
        if "COMPANY_CONTRACT_MISSING_DATES" in dq_flags_list:
            reasons.append("Company contract missing payment start/end dates")
        if "OP_LEASE_WITH_DOWN_OR_INTEREST" in dq_flags_list:
            reasons.append(
                f"Operating Lease records down_payment=${row['down_payment'] or 0:,.0f} & interest_rate={row['interest_rate'] or 0:.2f}%"
            )
        if "FINANCED_WITH_BALLOON" in dq_flags_list:
            reasons.append(f"Financed loan records balloon_payment=${row['balloon_payment']:,.2f}")
        if "FMV_DATE_WITHOUT_FMV_VALUE" in dq_flags_list:
            reasons.append("fair_market_value_date populated while fair_market_value=$0")
        if "NON_SPOT_UNIT_IN_COMPANY_CONTRACT" in dq_flags_list:
            reasons.append(f"Company contract uses non-SPOT unit ID ({row['unit_id_clean']})")
        if "OO_UNEXPECTED_OBLIGATION_OR_PURCHASE_ODO" in dq_flags_list:
            reasons.append("Owner-Operator row contains payment_end_date or purchase_odometer")

    if amort_flag:
        reasons.append(
            f"Amortization Formula Audit: recorded ${row['monthly_payment']:,.2f}/mo vs PV theoretical ${row['theoretical_monthly_payment']:,.2f}/mo ({row['amortization_rel_error']*100:+.1f}%, diff ${row['amortization_diff_dollars']:+,.2f}/mo)"
        )
    if ml_flag:
        if pd.notna(row["total_to_purchase_ratio"]) and row["total_to_purchase_ratio"] >= 1.60:
            reasons.append(f"High total-payments-to-purchase ratio ({row['total_to_purchase_ratio']:.2f}x)")
        reasons.append(
            f"ML consensus anomaly score {row['ml_anomaly_score']:.1f}/100 (driven by: {row['top_contributing_features']})"
        )

    # Verification category assignment
    if "DUP_PRIMARY_ID" in dq_flags_list or "DUP_UNIT_ID_ACTIVE_COLLISION" in dq_flags_list or "DUP_UNIT_ID_REENTRY" in dq_flags_list:
        ver_cat = "Duplicate / Collision Resolution"
    elif "STATUS_CONFLICT_INACTIVE_ONGOING_OBLIGATION" in dq_flags_list or "STATUS_CONFLICT_ACTIVE_EXPIRED_PAYMENT" in dq_flags_list:
        ver_cat = "Status vs Contract Obligation Conflict"
    elif "ODOMETER_ROLLBACK" in dq_flags_list or "FUTURE_ACQUISITION_DATE" in dq_flags_list or "CHRONOLOGICAL_PAYMENT_BEFORE_ACQ" in dq_flags_list:
        ver_cat = "Chronology / Odometer Integrity"
    elif "COMPANY_CONTRACT_ZERO_OR_NULL_PAYMENT" in dq_flags_list or "COMPANY_CONTRACT_ZERO_OR_NULL_PURCHASE" in dq_flags_list or "MISSING_OWNERSHIP_TYPE" in dq_flags_list:
        ver_cat = "Incomplete Mandatory Contract Fields"
    elif amort_flag:
        ver_cat = "Amortization / Payment Formula Discrepancy"
    elif "OP_LEASE_WITH_DOWN_OR_INTEREST" in dq_flags_list or (ml_flag and row["financial_regime"] == "Company_Contract"):
        ver_cat = "Unusual Financial Combination / Terms"
    elif non_trivial_dq and dq_sev == "High":
        ver_cat = "Corrupt Metadata / High-Severity DQ"
    elif non_trivial_dq and dq_sev == "Medium":
        ver_cat = str(row["dq_primary_category"])
    elif ml_flag:
        ver_cat = "Statistical Multivariate Outlier"
    else:
        ver_cat = str(row["dq_primary_category"])

    # Priority level assignment
    high_ver_triggers = (
        dq_sev == "High"
        or (amort_flag and row["amortization_abs_rel_error"] >= 0.15)
        or (ml_flag and row["ml_anomaly_score"] >= 93.0 and row["financial_regime"] == "Company_Contract")
    )
    med_ver_triggers = (
        dq_sev == "Medium"
        or fin_flag
    )
    if high_ver_triggers:
        priority = "High Priority"
    elif med_ver_triggers:
        priority = "Medium Priority"
    else:
        priority = "Low Priority"

    return status_label, ver_cat, priority, " | ".join(reasons)


class FleetFinanceAnomalyWorkflow:
    """Complete, serializable end-to-end preprocessing, feature, and anomaly scoring workflow."""

    def __init__(
        self,
        company_threshold: float = 85.0,
        owner_op_threshold: float = 95.0,
        random_state: int = RANDOM_SEED,
    ) -> None:
        self.company_threshold = company_threshold
        self.owner_op_threshold = owner_op_threshold
        self.random_state = random_state

        self.company_suite_ = _RegimeDetectorSuite(
            regime_name="Company_Contract",
            num_features=COMPANY_NUM_FEATURES,
            cat_features=COMPANY_CAT_FEATURES,
            lof_neighbors=20,
            random_state=random_state,
        )
        self.owner_op_suite_ = _RegimeDetectorSuite(
            regime_name="Owner_Operator_or_Unclassified",
            num_features=OWNER_OP_FEATURES,
            cat_features=[],
            lof_neighbors=20,
            random_state=random_state,
        )
        self.is_fitted_: bool = False
        self.validation_metrics_: Dict[str, Any] = {}

    def fit(self, df_feat: pd.DataFrame) -> "FleetFinanceAnomalyWorkflow":
        mask_comp = df_feat["financial_regime"] == "Company_Contract"
        self.company_suite_.fit(df_feat[mask_comp])
        self.owner_op_suite_.fit(df_feat[~mask_comp])
        self.is_fitted_ = True
        return self

    def score_engineered(self, df_feat: pd.DataFrame) -> pd.DataFrame:
        if not self.is_fitted_:
            raise RuntimeError("Workflow must be fitted before scoring.")
        out = df_feat.copy()

        score_cols = [
            "raw_iforest_score",
            "raw_lof_score",
            "raw_stat_score",
            "iforest_score",
            "lof_score",
            "stat_score",
            "ml_anomaly_score",
        ]
        for c in score_cols:
            out[c] = np.nan
        out["top_contributing_features"] = ""

        mask_comp = out["financial_regime"] == "Company_Contract"
        if mask_comp.any():
            res_comp = self.company_suite_.score(out[mask_comp])
            for k, v in res_comp.items():
                out.loc[mask_comp, k] = v

        if (~mask_comp).any():
            res_oo = self.owner_op_suite_.score(out[~mask_comp])
            for k, v in res_oo.items():
                out.loc[~mask_comp, k] = v

        out["ml_threshold_used"] = np.where(
            mask_comp, self.company_threshold, self.owner_op_threshold
        )
        out["ml_anomaly_flag"] = out["ml_anomaly_score"] >= out["ml_threshold_used"]
        out["amortization_audit_flag"] = (
            out["amortization_abs_rel_error"].notna() & (out["amortization_abs_rel_error"] >= 0.10)
        )

        non_trivial_dq = out["dq_issue_flag"] & ~(
            (out["dq_flag_count"] == 1) & (out["dq_flags"] == "MISSING_MODEL_LABEL")
        )
        out["requires_verification"] = (
            out["ml_anomaly_flag"] | out["amortization_audit_flag"] | non_trivial_dq
        )

        explanations = out.apply(_build_record_explanation, axis=1)
        out["anomaly_status"] = [e[0] for e in explanations]
        out["verification_category"] = [e[1] for e in explanations]
        out["priority_level"] = [e[2] for e in explanations]
        out["flag_explanation"] = [e[3] for e in explanations]
        return out

    def predict(self, df_raw_external: pd.DataFrame) -> pd.DataFrame:
        """Score unseen raw financial records end-to-end using the fitted workflow."""
        df_std = standardize_external_records(df_raw_external)
        df_clean, _, _ = clean_and_audit_truck_finance(df_std, is_reference_batch=False)
        df_feat = engineer_financial_features(df_clean)
        return self.score_engineered(df_feat)

    def save(self, path: str) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str) -> "FleetFinanceAnomalyWorkflow":
        return joblib.load(path)


def run_model_validation(
    df_feat: pd.DataFrame,
    workflow: FleetFinanceAnomalyWorkflow,
    n_bootstrap: int = 30,
) -> Dict[str, Any]:
    """Run bootstrap stability, concordance, naive-vs-stratified, and threshold sensitivity validation."""
    scored = workflow.score_engineered(df_feat)
    rng = np.random.default_rng(RANDOM_SEED)

    # 1. Cross-paradigm Spearman concordance per regime
    concordance = {}
    for reg_name in ["Company_Contract", "Owner_Operator_or_Unclassified"]:
        sub = scored[scored["financial_regime"] == reg_name]
        r_if_lof = float(spearmanr(sub["iforest_score"], sub["lof_score"]).statistic)
        r_if_stat = float(spearmanr(sub["iforest_score"], sub["stat_score"]).statistic)
        r_lof_stat = float(spearmanr(sub["lof_score"], sub["stat_score"]).statistic)
        concordance[reg_name] = {
            "n": int(len(sub)),
            "spearman_if_vs_lof": round(r_if_lof, 4),
            "spearman_if_vs_stat": round(r_if_stat, 4),
            "spearman_lof_vs_stat": round(r_lof_stat, 4),
        }

    # 2. Bootstrap stability on Company_Contract & Owner_Operator
    stability = {}
    for reg_name, thresh in [
        ("Company_Contract", workflow.company_threshold),
        ("Owner_Operator_or_Unclassified", workflow.owner_op_threshold),
    ]:
        sub_df = df_feat[df_feat["financial_regime"] == reg_name].reset_index(drop=True)
        base_scores = scored.loc[scored["financial_regime"] == reg_name, "ml_anomaly_score"].values
        base_top = set(np.where(base_scores >= thresh)[0])

        spearman_vals = []
        jaccard_vals = []
        suite_proto = (
            workflow.company_suite_ if reg_name == "Company_Contract" else workflow.owner_op_suite_
        )

        for b in range(n_bootstrap):
            boot_idx = rng.integers(0, len(sub_df), size=len(sub_df))
            boot_df = sub_df.iloc[boot_idx].reset_index(drop=True)
            suite_b = _RegimeDetectorSuite(
                regime_name=suite_proto.regime_name,
                num_features=suite_proto.num_features,
                cat_features=suite_proto.cat_features,
                lof_neighbors=suite_proto.lof_neighbors,
                random_state=RANDOM_SEED + b + 1,
            ).fit(boot_df)
            res_b = suite_b.score(sub_df)
            s_b = res_b["ml_anomaly_score"]
            spearman_vals.append(float(spearmanr(base_scores, s_b).statistic))
            top_b = set(np.where(s_b >= thresh)[0])
            union = len(base_top | top_b)
            jaccard_vals.append(len(base_top & top_b) / union if union > 0 else 1.0)

        stability[reg_name] = {
            "n_bootstrap": n_bootstrap,
            "mean_spearman_rho": round(float(np.mean(spearman_vals)), 4),
            "std_spearman_rho": round(float(np.std(spearman_vals)), 4),
            "mean_topk_jaccard": round(float(np.mean(jaccard_vals)), 4),
        }

    # 3. Naive unstratified global baseline comparison
    naive_cols = ["purchase_amount", "monthly_payment", "down_payment", "interest_rate", "balloon_payment", "truck_age_years", "odometer"]
    X_naive = SimpleImputer(strategy="median").fit_transform(df_feat[naive_cols].astype(float))
    X_naive_s = RobustScaler().fit_transform(X_naive)
    naive_if = IsolationForest(n_estimators=300, contamination="auto", random_state=RANDOM_SEED).fit(X_naive_s)
    naive_raw = -naive_if.score_samples(X_naive_s)
    naive_top10_mask = naive_raw >= np.percentile(naive_raw, 90)
    naive_comp_rate = float(naive_top10_mask[df_feat["financial_regime"] == "Company_Contract"].mean() * 100)
    naive_zero_lease_caught = int(
        naive_top10_mask[(df_feat["ownership_type"] == "Operating Lease") & (df_feat["monthly_payment"].fillna(0) == 0)].sum()
    )

    # 4. Threshold sensitivity sweep
    sweep_rows = []
    for cand_comp in [80.0, 85.0, 87.5, 90.0, 92.5, 95.0]:
        for cand_oo in [90.0, 95.0, 97.5]:
            m_comp = (scored["financial_regime"] == "Company_Contract") & (scored["ml_anomaly_score"] >= cand_comp)
            m_oo = (scored["financial_regime"] == "Owner_Operator_or_Unclassified") & (scored["ml_anomaly_score"] >= cand_oo)
            ml_any = m_comp | m_oo
            amort_hit = int((ml_any & (scored["amortization_abs_rel_error"].fillna(0) >= 0.15)).sum())
            amort_total = int((scored["amortization_abs_rel_error"].fillna(0) >= 0.15).sum())
            sweep_rows.append(
                {
                    "company_threshold": cand_comp,
                    "owner_op_threshold": cand_oo,
                    "flagged_company": int(m_comp.sum()),
                    "flagged_owner_op": int(m_oo.sum()),
                    "total_ml_flagged": int(ml_any.sum()),
                    "total_ml_pct": round(float(ml_any.mean() * 100), 2),
                    "severe_amort_recall_pct": round(amort_hit / max(1, amort_total) * 100, 1),
                }
            )

    return {
        "concordance": concordance,
        "stability": stability,
        "naive_baseline": {
            "naive_top10_company_pct": round(naive_comp_rate, 2),
            "naive_zero_op_lease_caught_of_6": naive_zero_lease_caught,
        },
        "threshold_sweep": sweep_rows,
    }
