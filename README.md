---
title: Stateful Multi-Agent ML Decision Engine
emoji: ⚡
colorFrom: indigo
colorTo: green
sdk: docker
app_port: 8000
pinned: false
---

# Stateful Multi-Agent ML Decision Engine

An end-to-end **Machine Learning + Stateful Multi-Agent Orchestration** system built with **scikit-learn**, **LangGraph**, **FastAPI**, **PostgreSQL (Neon)**, and **Docker**.

> **Live Web Demo:** [stateful-multi-agent-system-0eac.onrender.com](https://stateful-multi-agent-system-0eac.onrender.com/) | **API Docs:** [/docs](https://stateful-multi-agent-system-0eac.onrender.com/docs)<br>
> **Zero-Key Architecture:** Runs out-of-the-box in Docker with the serialized `scikit-learn` pipeline (`0` external LLM API keys required), while supporting optional **PostgreSQL** checkpointing and **Groq / Open-Source GPU LLMs**.

---

## Business Problem & Decision Math

In cloud operations, incident alerting has **asymmetric business costs**:
* **False Negative (Missed Outage):** Unplanned downtime & SLA penalties cost **\$10,000 / incident**.
* **False Positive (Unnecessary Remediation):** Triggering an automated failover/scale-up on a healthy cluster costs **\$500 / action**.

Instead of using a naive `0.50` probability cutoff, this project:
1. Trains a leakage-free `scikit-learn` `ColumnTransformer` + `Pipeline` (`SimpleImputer` + `StandardScaler` + `OneHotEncoder`) comparing `LogisticRegression` vs. `HistGradientBoostingClassifier` on imbalanced telemetry (`3,000` samples, stratified `60/20/20` split).
2. Optimizes the classification threshold on validation data to minimize:
   $$\text{Expected Cost} = (\text{FN} \times \$10{,}000) + (\text{FP} \times \$500)$$
3. Routes high-risk predictions (`P >= 0.46`) through a **LangGraph Human-in-the-Loop (HITL)** `interrupt()` gate so an operator inspects **Incident Probability, Top Risk Drivers, and Expected Net Savings (\$)** before approving a production mutation.

### Verified Model & Business Benchmark (Held-Out Test Set)
* **Selected Model:** `logistic_regression_baseline`
* **Cost-Optimal Threshold:** `0.46` (`20:1` outage-to-remediation cost ratio)
* **Test ROC-AUC:** `0.7915` | **PR-AUC:** `0.2382`
* **Test Net Savings vs. No-ML:** **\$213,000.00** (**50.7%** operational cost reduction)

---

## Architecture & Workflow Flow

```text
User / Dark Observability UI  ──▶  FastAPI (/api/run, /api/resume, /api/model-info, /docs)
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

* **Machine Learning & Data:** `scikit-learn`, `pandas`, `numpy`, `joblib` ([ml/train_pipeline.py](ml/train_pipeline.py))
* **Agent Orchestration:** `LangGraph` (`StateGraph`, `interrupt()`, `Command(resume=...)`), `LangChain` ([core/graph.py](core/graph.py))
* **Validation & Resilience:** `Pydantic v2` ([core/schemas.py](core/schemas.py)), custom `@heuristic_fallback` decorators ([core/tools.py](core/tools.py))
* **Backend & Observability UI:** `FastAPI`, `Uvicorn`, `Tailwind CSS` ([main.py](main.py), [static/index.html](static/index.html))
* **Persistence, Testing & Deployment:** `PostgreSQL` (`PostgresSaver` on Neon) with `MemorySaver` fallback, `Docker`, **Hugging Face Spaces (Docker SDK)**, `pytest` ([tests/test_workflow.py](tests/test_workflow.py))

---

## Quickstart (Run Locally)

```bash
git clone https://github.com/rohit03-cmd/Stateful-Multi-Agent-system.git
cd Stateful-Multi-Agent-system
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Windows PowerShell
pip install -r requirements.txt
python -m ml.train_pipeline         # Trains & exports models/risk_pipeline.joblib + metadata
python main.py                      # Starts FastAPI on http://localhost:8000 (Swagger at /docs)
```

### Run Automated Tests
```bash
pytest -v
```

---

## Public Deployment Plan (Hugging Face Spaces + Kaggle)

1. **Live Web Demo on Hugging Face Spaces (Free, 16 GB RAM, 0 API Keys):**
   * Create a new Space at [huggingface.co/new-space](https://huggingface.co/new-space) with **SDK = Docker (Blank)** and **Public** visibility.
   * Push this repository to your Space remote (`git remote add hf https://huggingface.co/spaces/<your-username>/<your-space-name>` → `git push hf main`).
   * The YAML header at the top of this `README.md` configures `sdk: docker` and `app_port: 8000` automatically—no extra config or API keys needed.
2. **Kaggle Notebook (Free GPU + Open-Source LLM):**
   * Upload [`notebooks/kaggle_end_to_end_ml_agent.ipynb`](notebooks/kaggle_end_to_end_ml_agent.ipynb) to Kaggle to showcase EDA, model comparison, cost-thresholding, and optional open-source GPU LLM (`Qwen/Qwen2.5-3B-Instruct`) with zero API keys.
