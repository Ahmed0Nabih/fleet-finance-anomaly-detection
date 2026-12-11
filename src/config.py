"""Configuration, constants, canonical mappings, and path definitions for the fleet finance project."""

import os
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FLEET_PROJECT_ROOT", str(Path(__file__).resolve().parent.parent))
)
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
VIS_DIR = OUTPUTS_DIR / "visualizations"
REPORTS_DIR = OUTPUTS_DIR / "reports"
MODELS_DIR = PROJECT_ROOT / "models"
POWERBI_OUTPUT_DIR = PROJECT_ROOT / "PowerBI_Output"

RAW_EXCEL_PATH = DATA_RAW_DIR / "truck-finance.xlsx"
RAW_SHEET_NAME = "truck_finance"

# Empirically established from latest telematics odometer_update (2025-05-12 09:26:28)
# and latest normal contract start date (2025-05-01).
SNAPSHOT_DATE_STR = "2025-05-12"
RANDOM_SEED = 42

STATUS_MAP = {
    "ACTIVE": "ACTIVE",
    "active": "ACTIVE",
    "INACTIVE": "INACTIVE",
    "inactive": "INACTIVE",
}

OWNERSHIP_MAP = {
    "Owner Operator Owned": "Owner Operator Owned",
    "Owner operator owned": "Owner Operator Owned",
    "Operating lease": "Operating Lease",
    "Financed": "Financed",
    "Lease Purchase": "Lease Purchase",
    "Rental": "Rental",
    "FMV lease": "FMV Lease",
}

COMPANY_CONTRACT_OWNERSHIP = {
    "Operating Lease",
    "Financed",
    "Lease Purchase",
    "Rental",
    "FMV Lease",
}

MAKE_MAP = {
    "freightliner": "Freightliner",
    "frht": "Freightliner",
    "frt": "Freightliner",
    "nhfrht": "Freightliner",
    "volvo": "Volvo",
    "vovlo": "Volvo",
    "nhvolv": "Volvo",
    "peterbilt": "Peterbilt",
    "ptrb": "Peterbilt",
    "kenworth": "Kenworth",
    "kw": "Kenworth",
    "kenw": "Kenworth",
    "international": "International",
    "mack": "Mack",
    "western star": "Western Star",
    "wstr": "Western Star",
    "test": "Invalid (test)",
    "-": "Missing",
    "": "Missing",
}

# Expected make for known OEM-specific model families (used for cross-field validation)
MODEL_OEM_EXPECTED_MAKE = {
    "CASCADIA": "Freightliner",
    "CORONADO": "Freightliner",
    "579": "Peterbilt",
    "567": "Peterbilt",
    "T680": "Kenworth",
    "T-680": "Kenworth",
    "VNL": "Volvo",
    "VNL760": "Volvo",
    "VNL860": "Volvo",
    "LT625": "International",
    "PROSTAR": "International",
    "ANTHEM": "Mack",
}

# Nominal buyout amounts standard in Lease Purchase / Financed equipment contracts
NOMINAL_BUYOUT_AMOUNTS = {1.0, 100.0, 101.0}

RAW_COLUMNS_ORDER = [
    "id",
    "unit_id",
    "status",
    "ownership_type",
    "date_acquired",
    "purchase_amount",
    "monthly_payment",
    "payment_start_date",
    "payment_end_date",
    "lender",
    "make",
    "model",
    "year",
    "purchase_odometer",
    "purchase_odometer_update",
    "odometer",
    "odometer_update",
    "fair_market_value",
    "fair_market_value_date",
    "down_payment",
    "interest_rate",
    "balloon_payment",
]

DATE_COLUMNS = [
    "date_acquired",
    "payment_start_date",
    "payment_end_date",
    "purchase_odometer_update",
    "odometer_update",
    "fair_market_value_date",
]

NUMERIC_COLUMNS = [
    "id",
    "purchase_amount",
    "monthly_payment",
    "year",
    "purchase_odometer",
    "odometer",
    "fair_market_value",
    "down_payment",
    "interest_rate",
    "balloon_payment",
]
