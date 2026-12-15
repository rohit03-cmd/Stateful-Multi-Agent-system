# Stateful Multi-Agent ML Decision Engine

An end-to-end **Machine Learning + Stateful Multi-Agent Orchestration** system built with **scikit-learn**, **LangGraph**, **FastAPI**, **PostgreSQL (Neon)**, and **Docker**.

> **Zero-Key Public Demo Ready:** Runs out-of-the-box in Docker with the serialized `scikit-learn` pipeline (`0` external LLM API keys required), while supporting optional **PostgreSQL** checkpointing and **Groq / Open-Source GPU LLMs**.

---

## Business Problem & Decision Math

In cloud operations, incident alerting has **asymmetric business costs**:
* **False Negative (Missed Outage):** Unplanned downtime & SLA penalties cost **\$10,000 / incident**.
* **False Positive (Unnecessary Remediation):** Triggering an automated failover/scale-up on a healthy cluster costs **\$500 / action**.

Instead of using a naive `0.50` probability cutoff, this project:
1. Trains a leakage-free `scikit-learn` `ColumnTransformer` + `Pipeline` (`SimpleImputer` + `StandardScaler` + classifier comparison) on imbalanced telemetry.
2. Optimizes the classification threshold on validation data to minimize:
   $$\text{Expected Cost} = (\text{FN} \times \$10{,}000) + (\text{FP} \times \$500)$$
3. Routes high-risk predictions through a **LangGraph Human-in-the-Loop (HITL)** `interrupt()` gate so an operator inspects **Incident Probability, Top Risk Drivers, and Expected Net Savings (\$)** before approving a production mutation.

---

## Architecture & Workflow Flow

```text
User / Dashboard UI  ──▶  FastAPI (/api/run, /api/resume, /api/model-info, /docs)
                                      │
                                      ▼
                     ┌────────────────────────────────┐
                     │     LangGraph StateGraph       │
                     │                                │
                     │  Planner ──▶ Tool Executor     │
                     │     ▲         (ML Inference)   │
                     │     │              │           │
                     │     │        [High Risk?]      │
                     │     │         /        \       │
                     │     │      YES          NO     │
                     │     │       ▼            │     │
                     │     │  HITL Gate         │     │
                     │     │  interrupt()       │     │
                     │     │       │            │     │
                     │     │       ▼            ▼     │
                     │     └─── Verifier Node ◀─┘     │
                     └────────────────┬───────────────┘
                                      │
                                      ▼
                       PostgreSQL (Neon) / MemorySaver
```

---

## Tech Stack

* **Machine Learning & Data:** `scikit-learn`, `pandas`, `numpy`, `joblib` (`ml/train_pipeline.py`)
* **Agent Orchestration:** `LangGraph` (`StateGraph`, `interrupt()`, `Command(resume=...)`), `LangChain` (`core/graph.py`)
* **Validation & Resilience:** `Pydantic v2` (`core/schemas.py`), custom `@heuristic_fallback` decorators (`core/tools.py`)
* **Backend & UI:** `FastAPI`, `Uvicorn`, `Tailwind CSS` (`main.py`, `static/index.html`)
* **Persistence & Deployment:** `PostgreSQL` (`PostgresSaver` on Neon) with `MemorySaver` fallback, `Docker`, `Render` (`render.yaml`), `GitHub Actions`, `pytest`

---

## Quickstart (Run Locally in 3 Commands)

```bash
git clone https://github.com/rohit03-cmd/Stateful-Multi-Agent-system.git
cd Stateful-Multi-Agent-system
pip install -r requirements.txt
python -m ml.train_pipeline   # Trains & exports models/risk_pipeline.joblib + metrics
python main.py                # Starts FastAPI on http://localhost:8000 (Swagger at /docs)
```

### Run Automated Tests
```bash
pytest -v
```

---

## Public Deployment (No Exposed API Keys)

1. **Live Web Demo (Render Free Tier):**
   * Connect this GitHub repo in **Render → New → Blueprint** (uses `Dockerfile` + `render.yaml`).
   * Works immediately with **zero environment variables** (`MemorySaver` + local `scikit-learn` pipeline). Optionally add `DATABASE_URL` (Neon Postgres) in Render's private dashboard.
2. **Kaggle Notebook (Free GPU + Open-Source LLM):**
   * Upload [`notebooks/kaggle_end_to_end_ml_agent.ipynb`](notebooks/kaggle_end_to_end_ml_agent.ipynb) to Kaggle to showcase EDA, model comparison, cost-thresholding, and optional open-source GPU LLM (`Qwen/Qwen2.5-3B-Instruct`) with zero API keys.
