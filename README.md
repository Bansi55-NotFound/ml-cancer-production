# 🏭 ML Cancer Production Pipeline

> End-to-end production-style machine learning pipeline for breast cancer prediction — covering model training, real-time API inference, and large-scale batch inference with Spark.

**Focus: System design, clean architecture, and production mindset — not just model accuracy.**

---

## 🚀 Overview

This project demonstrates how ML models are trained, versioned, and served in real-world systems. It goes beyond a typical notebook project by implementing multiple inference strategies and production-oriented patterns.

---

## ✅ Project Status

Core pipeline complete — model training, real-time API inference, and batch inference (Pandas + Spark) implemented.

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────┐
│                  TRAINING (Offline)                  │
│  Raw Data → Preprocessing → Model → joblib Artifact │
└─────────────────────┬───────────────────────────────┘
                      │  Shared Model Artifact
          ┌───────────┼──────────────┐
          ▼           ▼              ▼
   ┌─────────────┐ ┌──────────┐ ┌──────────────────┐
   │  FastAPI    │ │  Pandas  │ │  Spark + Pandas  │
   │  Real-Time  │ │  Batch   │ │  Scalable Batch  │
   │  Inference  │ │Inference │ │    Inference     │
   └─────────────┘ └──────────┘ └──────────────────┘
  Single records  CSV → CSV    Large datasets
  Low latency     Periodic     Distributed load
```

---

## ⚙️ Inference Strategies

### 1️⃣ Real-Time Inference (FastAPI)
**Use when:** Low-latency predictions are needed for single records or application integrations.

- FastAPI loads the model once at startup
- Pydantic validates all incoming data
- Feature name mapping ensures training/serving compatibility
- Returns prediction, label, and confidence score

### 2️⃣ Batch Inference (Pandas)
**Use when:** Periodic batch scoring (daily/weekly) on data that fits in memory.

- Reads input CSV, applies schema and null validation
- Reuses the same model artifact
- Writes predictions + probabilities to output CSV
- Structured logging for observability

### 3️⃣ Scalable Batch Inference (Spark + Pandas)
**Use when:** Large-scale datasets requiring distributed processing.

- Spark handles distributed data loading, validation, and scaling
- Data converted to Pandas for scikit-learn inference
- Shared model artifact across all inference paths

> **Key Design Principle:** Use Spark for distributed data processing. Use Pandas/scikit-learn for ML inference. This balances scalability with model flexibility.

---

## ✨ Key Features

- Reproducible model training with centralized config management
- Fail-fast validation to prevent silent data issues
- Separation of training and inference concerns
- Structured logging instead of print statements
- Same model artifact reused across all inference strategies
- Batch and real-time inference supported in parallel

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python |
| ML | scikit-learn, Joblib |
| API | FastAPI, Pydantic, Uvicorn |
| Batch (small) | Pandas |
| Batch (large) | Apache Spark (PySpark) |

---

## 📁 Project Structure

```
ml-cancer-production/
├── training/
│   ├── train.py              # Model training script
│   └── config.py             # Centralized configuration
├── inference/
│   ├── api/
│   │   └── main.py           # FastAPI real-time inference
│   ├── batch/
│   │   └── batch_inference.py  # Pandas batch scoring
│   └── spark/
│       └── spark_inference.py  # Spark scalable batch scoring
├── models/
│   └── model.pkl             # Serialized model artifact
├── requirements.txt
└── README.md
```

---

## 🧠 Problem Statement

Given 30 numeric features from breast mass images, predict:

| Label | Meaning |
|-------|---------|
| `0` | Malignant (Cancerous) |
| `1` | Benign (Non-cancerous) |

**Dataset:** Breast Cancer Wisconsin Dataset (sklearn) — 30 numerical features across mean, error, and worst measurements.
