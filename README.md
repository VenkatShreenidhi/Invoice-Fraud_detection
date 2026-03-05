# Invoice Fraud & Anomaly Detection

Unsupervised anomaly detection on procurement invoices using Isolation Forest. No labelled fraud data required.

---

## Background

This started from a practical problem — most invoice fraud detection tutorials either use fake datasets or assume you already have labelled fraud examples. In reality, finance teams rarely have clean labels. They just have a pile of invoices and a gut feeling that something's off.

The approach here is fully unsupervised. The model learns what "normal" looks like for each vendor and flags invoices that deviate from that pattern — whether it's an unusual amount, an erratic submission cadence, or something subtler like round-number anchoring.

The dataset is UCI Online Retail II (~500k transactions, 2 years), reframed as a B2B procurement context. Customers become vendors, invoices become supplier invoices.

---

## Features engineered

The features are grouped into four families. The short version of why each one matters:

**Amount signals**
- `amount_zscore` — rolling z-score vs vendor's own history (lagged to avoid leakage)
- `amount_to_90d_median_ratio` — z-score adapts to drift over time; a fixed median ratio doesn't. Catches slow-burn inflation attacks that z-score misses

**Temporal signals**
- `inter_arrival_days` — days since this vendor's last invoice
- `inter_arrival_cv` — coefficient of variation of those gaps. An irregular submission cadence is more suspicious than just a high frequency
- `is_weekend` — B2B procurement invoices almost never land on weekends legitimately
- `velocity_burst_score` — invoices in the last 7 days vs vendor's historical daily rate. Catches invoice stuffing before a period close

**Structural signals**
- `round_number_bias` — fabricated amounts tend to anchor to round numbers (1000, 5000, 10000). Based on behavioural economics research, not just intuition
- `line_item_sparsity` — a single-line invoice for a very large amount is structurally suspicious

**Drift signals**
- `country_switch_flag` — vendor invoicing from a new country mid-relationship. Can indicate account takeover
- `benford_deviation` — naturally occurring financial data follows Benford's Law in its first-digit distribution. Fabricated data tends not to. Per-vendor deviation from expected distribution

---

## Why Isolation Forest

Two alternatives I considered and ruled out:

**DBSCAN** — needs a meaningful distance metric across mixed feature types (z-scores, binary flags, ratios). Also doesn't scale cleanly past ~100k rows without approximation. Ruled out.

**Autoencoder** — reconstruction error is powerful but you're tuning a neural architecture for a 10-feature tabular problem. The threshold for "anomalous reconstruction error" is also harder to explain to a non-technical stakeholder. Ruled out for this use case.

IF is O(n log n), handles mixed-scale features well after RobustScaling, and the path-length score is intuitive to explain. The main decision was not using the sklearn default contamination of 0.1 — that's almost always wrong. The training script sweeps a range and picks the value that maximises the separation between the anomaly tail and the normal cluster.

---

## Project structure

```
invoice_fraud_detection/
├── data/                        # raw dataset goes here (gitignored)
├── utils/
│   └── preprocessing.py         # load, clean, collapse to per-invoice rows
├── features/
│   └── engineer.py              # all 10 features, grouped by family
├── model/
│   ├── train.py                 # contamination tuning, training, evaluation
│   └── artifacts/               # saved model files (gitignored, go to S3)
├── api/
│   └── main.py                  # FastAPI scoring service
├── requirements.txt
└── .gitignore
```

---

## Setup

```bash
git clone <repo>
cd invoice_fraud_detection
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Download the dataset from https://archive.ics.uci.edu/dataset/502/online+retail+ii and place it at:

```
data/online_retail_II.xlsx
```

---

## Running it

**Train the model**

```bash
python -m model.train data/online_retail_II.xlsx
```

This will:
1. Clean and preprocess the raw data
2. Engineer all 10 features
3. Sweep contamination values and pick the best one
4. Run a stability check across contamination range
5. Print the top 20 most suspicious invoices
6. Save model artifacts to `model/artifacts/`

To override contamination manually:
```bash
python -m model.train data/online_retail_II.xlsx --contamination 0.03
```

**Start the API**

```bash
uvicorn api.main:app --reload
```

Interactive docs at `http://localhost:8000/docs`

**Score an invoice**

```bash
curl -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  -d '{
    "invoice_id": "INV-10045",
    "vendor_id": "VND-7823",
    "amount_zscore": 3.1,
    "amount_to_90d_median_ratio": 2.4,
    "inter_arrival_days": 1.0,
    "inter_arrival_cv": 0.9,
    "is_weekend": 1,
    "velocity_burst_score": 4.2,
    "round_number_bias": 1.0,
    "line_item_sparsity": 6.1,
    "country_switch_flag": 1,
    "benford_deviation": 0.18
  }'
```

Response:
```json
{
  "request_id": "a3f9...",
  "invoice_id": "INV-10045",
  "vendor_id": "VND-7823",
  "anomaly_score": 0.91,
  "risk_label": "High",
  "flagged": true,
  "scored_at": "2025-03-04T10:22:31+00:00"
}
```

**Retrieve audit logs**

```bash
# last 50 entries
curl http://localhost:8000/audit/logs

# only high-risk
curl http://localhost:8000/audit/logs?risk=High&limit=20
```

## Sample output

Input — suspicious invoice payload:
![Request payload](screenshots/request_payload.png)

Output — model flags it as Low risk:
![Low risk response](screenshots/low_risk_response.png)

Input — suspicious invoice payload:
![Request payload](screenshots/request_payload_2.png)

Output — model flags it as High risk:
![High risk response](screenshots/high_risk_response.png)
---

## Risk classification

| Score range | Label  | Action                        |
|-------------|--------|-------------------------------|
| 0.75 – 1.0  | High   | Flag for immediate review     |
| 0.45 – 0.74 | Medium | Queue for next audit cycle    |
| 0.00 – 0.44 | Low    | Pass through                  |

Thresholds were set based on the score distribution after training, not arbitrarily. The p75/p45 split corresponds roughly to the natural inflection points in the anomaly score histogram.

---

## What's not in here

- **AWS S3 integration** — `boto3` is in requirements. The model artifacts are designed to be uploaded to S3 after training and loaded from there in a production deployment. Not wired up here since it needs credentials.
- **Database-backed audit log** — currently writes to a local JSONL file. The structure is designed to be streamed into PostgreSQL or CloudWatch with minimal changes.
- **Feature computation at API time** — the API currently expects pre-computed features in the request payload. A production version would maintain a vendor stats store and compute features server-side.

---

## Dependencies

| Package      | Why                                                      |
|--------------|----------------------------------------------------------|
| scikit-learn | Isolation Forest, RobustScaler                           |
| pandas       | Feature engineering, rolling windows                     |
| numpy        | Score normalisation, Benford computation                 |
| fastapi      | Inference API                                            |
| joblib       | Model serialisation (faster than pickle for numpy arrays)|
| boto3        | S3 artifact storage                                      |
| openpyxl     | Read .xlsx without pandas silently failing               |