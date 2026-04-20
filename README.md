# 🔐 Real-Time Fraud Detection System

A production-ready fraud detection pipeline using **Logistic Regression** and **Random Forest**, served via a **FastAPI** backend — with interview-ready explanations at every step.

---

## 📁 Project Structure

```
fraud_detection/
├── train_model.py          # Data gen, preprocessing, training, evaluation
├── app/
│   └── main.py             # FastAPI backend with all endpoints
├── models/                 # Saved model artifacts (generated after training)
│   ├── fraud_model.pkl     # Best model (Random Forest)
│   ├── lr_model.pkl        # Logistic Regression
│   ├── rf_model.pkl        # Random Forest
│   ├── scaler.pkl          # StandardScaler for Amount & Time
│   └── feature_names.pkl   # Ordered feature list
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train models
python train_model.py

# 3. Start the API
uvicorn app.main:app --reload --port 8000

# 4. Open interactive docs
open http://localhost:8000/docs
```

---

## 📊 Evaluation Results (on held-out test set)

| Metric    | Logistic Regression | Random Forest |
| --------- | ------------------: | ------------: |
| Precision |                0.69 |      **0.79** |
| Recall    |                0.86 |      **0.86** |
| F1-Score  |                0.77 |      **0.82** |
| ROC-AUC   |                0.96 |      **0.97** |

✅ **Random Forest wins** — selected as default model.

---

## ⭐ Why Recall is the Star Metric in Fraud Detection

```
Precision = True Positives / (True Positives + False Positives)
           "Of all fraud alerts, how many were real fraud?"

Recall    = True Positives / (True Positives + False Negatives)
           "Of all real frauds, how many did we actually catch?"
```

**In fraud detection:**

* **Missing a fraud** (False Negative) = Customer loses money, bank loses trust → 💸 CATASTROPHIC
* **False alarm** (False Positive) = Customer call needed, slight annoyance → ✅ RECOVERABLE

So we **optimize for Recall** — catch as many real frauds as possible, even at the cost of some false alarms.

---

## 🎯 Risk Level Conversion

| Fraud Probability | Risk Level | Recommended Action     |
| :---------------: | :--------: | :--------------------- |
|       < 30%       |   🟢 LOW   | Allow transaction      |
|     30% – 70%     |  🟡 MEDIUM | Flag for manual review |
|       ≥ 70%       |   🔴 HIGH  | Block + alert customer |

---

## 🔌 API Endpoints

### `POST /predict` — Single transaction

```json
{
  "V1": -1.36, "V2": 0.27, "V3": 2.54,
  ... (V1-V28),
  "Amount": 149.62,
  "Time": 0.0,
  "model_choice": "rf"
}
```

**Response:**

```json
{
  "transaction_id": "TXN-1718123456789",
  "fraud_probability": 0.8423,
  "risk_level": "HIGH",
  "is_fraud": true,
  "model_used": "Random Forest",
  "response_time_ms": 12.4,
  "explanation": "ALERT: Transaction of $149.62 flagged as HIGH RISK (84.2% probability)."
}
```

### `POST /predict/batch` — Up to 1000 transactions

### `GET /health` — Service liveness check

### `GET /model/info` — Model metadata and thresholds

---

## 📦 Dataset

Uses simulated data matching the structure of:
**Kaggle Credit Card Fraud Detection dataset**

To use the real dataset:

```python
df = pd.read_csv("creditcard.csv")  # replace generate_credit_card_data() call
```

---

## 👤 Author

**Bhoomi Rane**
