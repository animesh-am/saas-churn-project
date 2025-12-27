# SaaS Customer Churn Prediction (End-to-End)

This project builds an end-to-end churn prediction system for a SaaS product,
using synthetic but production-like event telemetry.

The focus is not just prediction accuracy, but:

- interpretable signals
- business actionability
- deployable architecture

---

## Problem Statement

Predict whether a customer will churn in the next 30 days based on
usage behavior, feature adoption, and payment signals.

---

## Data

Synthetic SaaS data was generated to mimic real production telemetry:

- user metadata
- event-level usage logs
- payment history
- churn labels based on inactivity and payment failures

---

## Approach

1. Exploratory Data Analysis (EDA)
2. Feature Engineering (recency, frequency, adoption, payment risk)
3. Baseline Model (Logistic Regression)
4. Tree Model (LightGBM)
5. Explainability (SHAP)
6. Business Impact & ROI Estimation
7. Deployment (FastAPI + Streamlit)

---

## Results

- LightGBM outperformed baseline models on ROC-AUC and Average Precision
- Key churn drivers aligned with behavioral decay and payment friction
- Targeted intervention showed positive expected ROI under conservative assumptions

---

## Project Structure

```text
saas-churn-project/
├── data/
│   ├── raw/                # Generated raw data
│   └── processed/          # Validated canonical datasets
├── src/
│   ├── __init__.py
│   ├── api.py
│   ├── schema.py
│   ├── train.py
│   ├── generate_synthetic_saas.py
│   └── ingest_and_validate.py
├── notebooks/
│   └── 00_sanity_check.ipynb
|   ├── 01_EDA.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_modeling.ipynb
│   └── sample_payload.ipynb
├── demo/
│   └── app.py
├── models/
│   └── churn_model.pkl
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

## Feature Engineering Summary

Features were constructed from pre-cutoff telemetry to avoid leakage.

Categories:

- Engagement: recency, frequency, intensity
- Product adoption: binary feature usage
- Revenue risk: payment failures and delays
- Static context: plan, org size, pricing

These features are designed to be both predictive and actionable.

## Demo

1. Train model:

   ```
   python src/train.py
   ```
2. Start API:

   ```
   uvicorn src.api:app --reload
   ```
3. Launch UI:

   ```
   streamlit run demo/app.py
   ```

The demo allows interactive churn prediction for a single customer profile.
