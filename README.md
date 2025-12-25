
# SaaS Customer Churn Prediction — Synthetic Event Logs

This project builds an end-to-end **SaaS churn prediction pipeline** using **production-like synthetic data**.
The goal is to demonstrate realistic data generation, ingestion, validation, and sanity checking before moving into EDA, feature engineering, modeling, explainability, and deployment.

This repository intentionally avoids toy CSV datasets and instead simulates a real-world data ecosystem including:

- **User Lifecycles:** Signups, plan types, and organizational metadata.
- **Product Telemetry:** High-volume event logs (clicks, feature usage, sessions).
- **Financial Logs:** Subscription billing cycles and payment failures.
- **Business Logic:** Deterministic and behavior-driven churn labeling.

---

## Project Structure

```text
saas-churn-project/
├── data/
│   ├── raw/                # Generated raw data
│   └── processed/          # Validated canonical datasets
├── src/
│   ├── generate_synthetic_saas.py
│   └── ingest_and_validate.py
├── notebooks/
│   └── 00_sanity_check.ipynb
├── requirements.txt
└── README.md
```


### 1. Create and activate virtual environment

**Windows:**

```
python -m venv .venv
.venv\Scripts\activate
```


**Linux / macOS:**

```
python -m venv .venv
source .venv/bin/activate
```


### 2. Install dependencies

```
pip install -r requirements.txt
```


## Step 1 — Synthetic Data Generation

Synthetic data is generated to mimic a real SaaS product with multiple subscription plans, event-based telemetry, session behavior, feature adoption, and billing cycles.

### Run data generation

```
python src/generate_synthetic_saas.py --out data/raw --n_users 5000
```

### Files generated in `data/raw/`:

* `users.csv`: User metadata (plan, country, org size, signup date).
* `events.parquet`: Event-level product telemetry (high volume).
* `payments.parquet`: Billing history and payment success/failure logs.
* `labels.csv`: Churn labels tied to specific observation dates.

---

## Step 2 — Data Ingestion & Validation

Raw data is validated and converted into canonical Parquet datasets to ensure schema enforcement and referential integrity.

### Run ingestion

```
python src/ingest_and_validate.py --in data/raw --out data/processed
```

### Validation Checks:

* **Schema Enforcement:** Ensures columns match expected types.
* **Datetime Parsing:** Standardizes all timestamps to UTC.
* **Referential Integrity:** Ensures every event and payment belongs to a valid user in `users.parquet`.
* **Early Failure:** The pipeline stops if inconsistent data is detected.

### Processed datasets in `data/processed/`:

* `users.parquet`
* `events.parquet`
* `payments.parquet`
* `labels.parquet`

---

## Step 3 — Sanity Checking

After processing, open `notebooks/00_sanity_check.ipynb` to verify:

* Class balance (churn rate %).
* Event distribution per user.
* Missing value analysis.
