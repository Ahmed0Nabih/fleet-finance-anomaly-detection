# Fleet Finance Record Anomaly Detection

Course project for **AI for Business**. A pipeline that audits truck-fleet finance records, flags the ones that look unusual, incomplete or internally inconsistent, and turns those flags into a prioritized verification queue for finance, operations and accounting.

This repository is a **code walkthrough**. The dataset is course material and is not included, so nothing here runs end to end out of the box. See [Running it](#running-it).

---

## The question

> Which financial records appear unusual, incomplete, or in need of verification?

The brief came with the fleet's own context: 13 duplicate unit IDs, status values written with inconsistent capitalization, dates stored as text, and roughly 48% of financial fields blank. Management wanted a reliable read on its financial commitments, not a list of odd numbers.

Four angles of work came out of that question:

| Angle | What it looks for |
|---|---|
| Unusual terms | Financial values or combinations of terms that sit far from the fleet's normal pattern |
| Incomplete obligations | Missing or incomplete payment and contract fields |
| Conflicting records | Duplicate IDs, unit collisions, conflicting entries for one asset |
| Inconsistencies | Dates, odometer readings and status that disagree with the contract |

## The guardrail

An anomaly flag is an **investigation lead**. It does not prove fraud, misconduct or an accounting error. There is no labelled fraud data for this fleet, so the approach is unsupervised throughout, and the output is a ranking for human review, not a verdict.

---

## Pipeline

Eleven stages across three phases, implemented as a Python package under `src/` plus a notebook that narrates them.

**Phase A — prepare and understand**

1. Raw data: `truck_finance` sheet, 968 populated records across 22 columns.
2. Loading and validation: select the right sheet, strip the 1,066 blank formatted rows below the data, inspect the workbook before touching anything.
3. Cleaning and quality assessment: standardize text, resolve dates across formats, classify duplicates without deleting rows, derive the batch-provenance column, emit a data quality report and a cleaning audit.
4. Exploratory analysis: missingness, the two ownership regimes, payment patterns.

**Phase B — engineer, analyze, detect**

5. Feature engineering: amortization table, balloon classification, payment-to-value ratio, total obligation, completeness expectation. Stateless and leak-free: every median and scale is fitted inside a regime pipeline on training features only.
6. Financial analysis: cost structure and amortization consistency.
7. Multicollinearity check across the contract predictors.
8. Anomaly detection: regime-stratified unsupervised scoring.

**Phase C — classify and deliver**

9. Anomaly classification: status, category, priority and a written reason per record.
10. Results and business insights.
11. Final outputs: Power BI tables, saved workflow, action plan.

### Modules

| File | Role |
|---|---|
| `config.py` | Constants only: paths, column order, canonical mappings, snapshot date, seed |
| `data_loader.py` | Reads the workbook, strips blank rows, inspects the sheet, standardizes external records to the expected schema |
| `preprocessing.py` | Text normalization, make/model variants, dual date parsing with per-row format logging, duplicate classification, batch-pattern derivation, data quality report, cleaning audit |
| `feature_engineering.py` | Financial features: amortization, balloon treatment, ratios, obligation, completeness |
| `anomaly_model.py` | Regime-stratified detector suite, score calibration, per-record explanation, validation harness |
| `visualizations.py` | Analysis and validation figures |
| `exporters.py` | Power BI exporters, data dictionary, model summary, QA checks |
| `run_pipeline.py` | End-to-end orchestration plus a synthetic future-record inference test |

---

## Two decisions that shaped the project

### The data arrived in two export batches

464 of 968 rows are NULL in the same four columns (`purchase_odometer`, `fair_market_value`, `down_payment`, `balloon_payment`). The other half carry `0.0` in those same fields. The rows interleave by ID, and the date formats split the same way: 393 rows carry `MM/DD/YYYY`, the rest ISO.

Three checks confirmed a batch artifact rather than random missingness: the four columns had near-identical missing counts, the same rows were missing across all four, and every slash-formatted date fell inside that block.

So it was documented rather than imputed. Dropping the rows would discard half the fleet; filling `0.0` would invent a fair market value for trucks that have none. The missingness was kept, an `ingestion_batch_pattern` column records which export each row came from, and the model stratifies on it. `fair_market_value` is excluded from the model's distance vector and kept for valuation reporting, so batch formatting cannot trigger false flags.

### Duplicates are evidence, not noise to delete

26 unit-level duplicate rows and 4 record-level duplicates were classified, not dropped: system double entries, a simultaneous active collision, near-exact re-entries, and historical unit-number reuse. 7 rows were marked redundant and excluded from totals; the rest stayed in the calculation because they represent genuinely different assets or a case that needs a human decision.

Nothing is deleted from the file. Every normalized value sits next to its raw value, so a data quality finding can point at the original cell and any normalization can be rolled back without reopening the source workbook. That is also how a real zero is told apart from a placeholder zero written by one of the export batches.

---

## Two financing regimes, not one

The fleet is not a single population. Company contracts are financed and leased; owner-operator units are owned outright, and their purchase and payment fields are structurally empty: all 677 owner-operator records carry `$0` or NULL across purchase amount, monthly payment, down payment, interest rate, balloon and fair market value.

Pooling them would make every owner-operator look like an outlier. So the pipeline splits into `Company_Contract` (288 records) and `Owner_Operator_or_Unclassified` (680), and each regime gets its own feature preparation, its own detectors and its own threshold (85 and 95 on the 0-100 score).

The cost of skipping that split is measured, not assumed: a naive unstratified Isolation Forest flags 28.82% of company contracts indiscriminately and catches none of the 6 zero-payment operating leases.

## Three detectors, one score

All unsupervised, all fitted per regime:

| Detector | Configuration |
|---|---|
| Isolation Forest | `sklearn.ensemble`, 300 trees |
| Local Outlier Factor | `sklearn.neighbors`, `novelty=True`, 20 neighbors |
| Robust multivariate tail scorer | Written for this project: modified z-score using median and MAD/IQR within each ownership group, over the strongest tail features |

Each detector's output is calibrated to a 0-100 scale, then combined: **0.40 × Isolation Forest + 0.35 × LOF + 0.25 × robust statistic**. The consensus score is what gets thresholded, and each flagged record carries the category and reason it was flagged.

## How the result was validated

With no labels, accuracy is not available. What was measured instead:

1. **Cross-paradigm concordance** — rank agreement between the three detectors within each regime (Spearman 0.29-0.96 depending on the pair).
2. **Bootstrap stability** — 30 resamples; mean rank correlation 0.91 for company contracts and 0.94 for owner-operators, top-k overlap around 0.58-0.60.
3. **A naive baseline** — a single unstratified Isolation Forest, to show what the regime split buys.
4. **Threshold sensitivity** — how the queue moves across 18 threshold combinations, from 81 ML flags down to 1.

---

## Outputs

The pipeline writes Power BI-ready tables and a written report:

- `financial_anomaly_results.csv` — every record with its scores, flags and category
- `records_requiring_verification.csv` — the prioritized queue, with a recommended action per record
- `truck_finance_summary.csv`, `dim_unique_trucks_powerbi.csv`, `data_dictionary.csv`
- A star-schema model guide (fact = anomaly results, dim = unique trucks, joined on the cleaned unit ID)
- A business conclusions report

Every financial measure filters on the clean-totals flag so redundant duplicate rows do not inflate commitments, and every KPI is split by financing regime so the structural zeros of owner-operator units do not swamp the average. The model itself is saved with joblib and reloads to identical scores, which is what makes the same workflow reusable on a new batch.

---

## Results on the course dataset

These come from the analysis run this repository documents. They are not reproducible here without the data.

| Measure | Value |
|---|---|
| Records analyzed | 968 (955 unique units) |
| Duplicate rows excluded from totals | 7 (2 company, 5 owner-operator) |
| Share of purchase amount kept out of totals by that exclusion | 0.8% of gross purchase spend |
| Clean purchase exposure | 99.2% of gross purchase spend |
| Records in the verification queue | 131 (13.53%) |
| Priority split | 51 high / 53 medium / 27 low |
| Of those, flagged by the model | 39 (4.03%) |
| Distinct data quality issue types | 26 |

The two counts are worth keeping separate: 131 is the queue, 39 is the model's contribution to it. A queue built only from the model would miss the rule-based findings, which are the ones with a named cause.

---

## Running it

The dataset is not distributed with this repository. `data/raw/` is gitignored, and the loader expects the course workbook with a `truck_finance` sheet and the original column names.

With separately authorized access to the data, placed at the path set in `config.py`:

```bash
pip install -r requirements.txt
python -m src.run_pipeline
```

The Colab notebook bootstraps `src/` from an embedded copy, so it can run as a single file once the workbook is uploaded.

Without the data, `src/` and the notebooks are readable as a walkthrough of the method: how the batch split was found, how duplicates were classified, how the two regimes were separated, and how the three detectors were combined.

---

## What is not in this repository

- The source workbook and any cleaned or engineered data
- The serialized model and the row-level output tables
- Notebook outputs and the analysis figures
- The management report, which quotes individual records, carriers and lenders

They are not needed to follow the code.

---

Course work. Not affiliated with or endorsed by the fleet operator whose records were used.
