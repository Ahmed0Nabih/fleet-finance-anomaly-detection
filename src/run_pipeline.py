"""End-to-end reproducible runner and QA verifier for the fleet finance project."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from .anomaly_model import FleetFinanceAnomalyWorkflow, run_model_validation
from .config import (
    DATA_PROCESSED_DIR,
    MODELS_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
    POWERBI_OUTPUT_DIR,
    VIS_DIR,
)
from .data_loader import inspect_workbook, load_raw_truck_finance
from .exporters import export_all_outputs
from .feature_engineering import engineer_financial_features
from .preprocessing import clean_and_audit_truck_finance
from .visualizations import generate_all_visualizations


def run_qa_verification(
    scored_df: pd.DataFrame,
    df_feat: pd.DataFrame,
    exported_paths: Dict[str, Path],
) -> Dict[str, Any]:
    """Run rigorous QA checks: model reload parity, future record inference, and CSV schema/row integrity."""
    qa: Dict[str, Any] = {}

    # 1. Reload serialized workflow from disk and verify exact parity
    model_path = exported_paths["saved_model_models_dir"]
    reloaded = FleetFinanceAnomalyWorkflow.load(str(model_path))
    res_reloaded = reloaded.score_engineered(df_feat)

    max_diff = float(np.max(np.abs(scored_df["ml_anomaly_score"].values - res_reloaded["ml_anomaly_score"].values)))
    flags_match = bool((scored_df["ml_anomaly_flag"].values == res_reloaded["ml_anomaly_flag"].values).all())
    assert max_diff < 1e-9, f"Reloaded model score mismatch: {max_diff}"
    assert flags_match, "Reloaded model anomaly flags do not match training run!"
    qa["model_reload_max_score_diff"] = max_diff
    qa["model_reload_flags_exact_match"] = flags_match

    # 2. End-to-end inference test on 5 unseen sample future truck records
    future_samples = pd.DataFrame(
        [
            {
                "id": 9001,
                "unit_id": "SPOT-Truck 9001",
                "status": "ACTIVE",
                "ownership_type": "Financed",
                "date_acquired": "2025-05-01",
                "purchase_amount": 160000.0,
                "monthly_payment": 3180.0,
                "payment_start_date": "2025-05-01",
                "payment_end_date": "2030-05-01",
                "lender": "Crossroads Equipment Lease",
                "make": "Freightliner",
                "model": "Cascadia",
                "year": 2025,
                "purchase_odometer": 100.0,
                "odometer": 4500.0,
                "fair_market_value": 0.0,
                "down_payment": 16000.0,
                "interest_rate": 11.5,
                "balloon_payment": 0.0,
            },
            {
                "id": 9002,
                "unit_id": "SPOT-Truck 9002",
                "status": "ACTIVE",
                "ownership_type": "Financed",
                "date_acquired": "2025-05-01",
                "purchase_amount": 110000.0,
                "monthly_payment": 3200.0,  # Severely inflated payment vs ~2060 theoretical
                "payment_start_date": "2025-05-01",
                "payment_end_date": "2030-05-01",
                "lender": "Test Finance Co",
                "make": "Peterbilt",
                "model": "579",
                "year": 2024,
                "purchase_odometer": 50000.0,
                "odometer": 52000.0,
                "fair_market_value": 0.0,
                "down_payment": 10000.0,
                "interest_rate": 10.0,
                "balloon_payment": 0.0,
            },
            {
                "id": 9003,
                "unit_id": "SPOT-Truck 9003",
                "status": "INACTIVE",
                "ownership_type": "Operating lease",
                "date_acquired": "2025-04-01",
                "purchase_amount": 0.0,
                "monthly_payment": 0.0,
                "payment_start_date": None,
                "payment_end_date": None,
                "lender": "Example Carrier",
                "make": "Kenworth",
                "model": "T680",
                "year": 2026,
                "purchase_odometer": 12.0,
                "odometer": None,
                "fair_market_value": 0.0,
                "down_payment": 0.0,
                "interest_rate": 0.0,
                "balloon_payment": 0.0,
            },
            {
                "id": 9004,
                "unit_id": "Truck 9004",
                "status": "ACTIVE",
                "ownership_type": "Owner operator owned",
                "date_acquired": "2024-06-01",
                "purchase_amount": 0.0,
                "monthly_payment": 0.0,
                "payment_start_date": None,
                "payment_end_date": None,
                "lender": "Independent Hauling LLC",
                "make": "Volvo",
                "model": "VNL760",
                "year": 2020,
                "purchase_odometer": 0.0,
                "odometer": 420000.0,
                "fair_market_value": 0.0,
                "down_payment": 0.0,
                "interest_rate": 0.0,
                "balloon_payment": 0.0,
            },
            {
                "id": 9005,
                "unit_id": "Truck 9005",
                "status": "INACTIVE",
                "ownership_type": "Owner Operator Owned",
                "date_acquired": "2025-01-01",
                "purchase_amount": 0.0,
                "monthly_payment": 0.0,
                "payment_start_date": None,
                "payment_end_date": None,
                "lender": None,
                "make": "test",
                "model": "test",
                "year": 0,
                "purchase_odometer": 0.0,
                "odometer": 1350000.0,
                "fair_market_value": 0.0,
                "down_payment": 0.0,
                "interest_rate": 0.0,
                "balloon_payment": 0.0,
            },
        ]
    )
    future_pred = reloaded.predict(future_samples)
    assert len(future_pred) == 5
    # Normal financed (9001) and normal OO (9004) should NOT require verification, while 9002, 9003, 9005 MUST
    assert bool(future_pred.iloc[0]["requires_verification"]) is False, "Normal future loan falsely flagged!"
    assert bool(future_pred.iloc[1]["requires_verification"]) is True, "Mis-amortized future loan missed!"
    assert bool(future_pred.iloc[2]["requires_verification"]) is True, "Zero-payment future Op Lease missed!"
    assert bool(future_pred.iloc[3]["requires_verification"]) is False, "Normal future OO falsely flagged!"
    assert bool(future_pred.iloc[4]["requires_verification"]) is True, "Corrupt test future OO missed!"
    qa["future_inference_test_passed"] = True
    qa["future_sample_scores"] = future_pred[
        ["id", "unit_id_clean", "ml_anomaly_score", "requires_verification", "verification_category"]
    ].to_dict(orient="records")

    # 3. Verify all exported CSVs physically exist, are non-empty, and satisfy exact grain invariants
    df_c = pd.read_csv(exported_paths["cleaned_truck_finance"])
    df_a = pd.read_csv(exported_paths["financial_anomaly_results"])
    df_v = pd.read_csv(exported_paths["records_requiring_verification"])
    df_dq = pd.read_csv(exported_paths["data_quality_report"])
    df_s = pd.read_csv(exported_paths["truck_finance_summary"])
    df_d = pd.read_csv(exported_paths["dim_unique_trucks_powerbi"])
    df_dict = pd.read_csv(exported_paths["data_dictionary"])

    assert len(df_c) == 968, f"Expected 968 rows in cleaned_truck_finance.csv, got {len(df_c)}"
    assert len(df_a) == 968, f"Expected 968 rows in financial_anomaly_results.csv, got {len(df_a)}"
    assert df_c["record_uid"].nunique() == 968
    assert df_a["record_uid"].nunique() == 968
    assert len(df_d) == 955, f"Expected 955 unique trucks in dim_unique_trucks_powerbi.csv, got {len(df_d)}"
    assert len(df_v) == int(df_a["requires_verification"].sum())
    assert len(df_dq) >= 20
    assert len(df_s) >= 8
    assert len(df_dict) >= 40
    for key, p in exported_paths.items():
        assert Path(p).exists() and Path(p).stat().st_size > 0, f"Missing or empty output: {p}"

    qa["csv_row_counts"] = {
        "cleaned_truck_finance": len(df_c),
        "financial_anomaly_results": len(df_a),
        "records_requiring_verification": len(df_v),
        "data_quality_report": len(df_dq),
        "truck_finance_summary": len(df_s),
        "dim_unique_trucks_powerbi": len(df_d),
        "data_dictionary": len(df_dict),
    }
    return qa


def main(company_threshold: float = 85.0, owner_op_threshold: float = 95.0) -> Dict[str, Any]:
    np.random.seed(RANDOM_SEED)
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    wb_info = inspect_workbook()
    df_raw, load_meta = load_raw_truck_finance()
    df_clean, dq_report_df, cleaning_audit_df = clean_and_audit_truck_finance(df_raw, is_reference_batch=True)
    df_feat = engineer_financial_features(df_clean)

    # Save processed intermediate datasets for reproducibility
    df_clean.to_csv(DATA_PROCESSED_DIR / "cleaned_intermediate.csv", index=False)
    df_feat.to_csv(DATA_PROCESSED_DIR / "engineered_features.csv", index=False)
    cleaning_audit_df.to_csv(REPORTS_DIR / "column_cleaning_audit.csv", index=False)

    workflow = FleetFinanceAnomalyWorkflow(
        company_threshold=company_threshold,
        owner_op_threshold=owner_op_threshold,
        random_state=RANDOM_SEED,
    ).fit(df_feat)

    scored_df = workflow.score_engineered(df_feat)
    val_metrics = run_model_validation(df_feat, workflow, n_bootstrap=30)
    workflow.validation_metrics_ = val_metrics

    vis_paths = generate_all_visualizations(scored_df, val_metrics, vis_dir=VIS_DIR)
    exported_paths = export_all_outputs(scored_df, dq_report_df, workflow, val_metrics)
    qa_report = run_qa_verification(scored_df, df_feat, exported_paths)

    summary_payload = {
        "workbook_info": {k: v for k, v in wb_info.items() if k != "about_text"},
        "load_meta": load_meta,
        "company_threshold": company_threshold,
        "owner_op_threshold": owner_op_threshold,
        "validation_metrics": val_metrics,
        "qa_verification": qa_report,
        "visualizations_generated": [str(p) for p in vis_paths],
        "exported_files": {k: str(v) for k, v in exported_paths.items()},
    }
    (REPORTS_DIR / "pipeline_execution_summary.json").write_text(
        json.dumps(summary_payload, indent=2, default=str),
        encoding="utf-8",
    )
    print("Pipeline completed successfully! Flagged verification records:", qa_report["csv_row_counts"]["records_requiring_verification"])
    return summary_payload


if __name__ == "__main__":
    main()
