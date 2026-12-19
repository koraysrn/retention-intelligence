# Enterprise Architecture (Target Architecture)

This document defines the **target enterprise architecture** of the platform.
The architecture runs the **Data → Feature → Model → Experiment → Agent →
Monitoring** loop as a closed circuit.

Status labels used throughout this document:

- **implemented**: runs in this repository's default pipeline.
- **prototype**: simplified in-repo implementation with documented limits.
- **planned**: target design only; not wired into the repository.
- **out-of-scope**: intentionally excluded from this repository and documented as such.

> **Target vs current:** section 1.1 is the target platform shape. Section 1.2
> shows the current implementation. The component status table in section 2.6
> is the source of truth for what the current code actually implements.
> Documentation changes follow [`docs/documentation_review.md`](documentation_review.md).

## 1. Architecture Diagrams

### 1.1 Target Architecture

```mermaid
flowchart TB
    subgraph SRC["1. Data Sources"]
        CSV["Order data (CSV)"]
        WEB["Web/App sessions"]
        CART["Cart abandonment"]
        SUP["Support requests"]
        CRM["CRM / CDP"]
    end
    subgraph DATA["2. Data Platform"]
        ING["Ingestion: Airbyte / Kafka / Kinesis"]
        DWH["Warehouse: Snowflake / BigQuery / DuckDB"]
        DBT["dbt: transformation + data quality"]
        FS["Feature Store: Feast"]
    end
    subgraph ML["3. ML / MLOps"]
        TRAIN["Training: LightGBM / XGBoost"]
        REG["Model Registry: MLflow"]
        VAL["Validation: stratified CV + SHAP"]
        SERVE["Serving: Batch + Online API"]
        MON["Monitoring: Evidently / whylogs"]
    end
    subgraph EXP["4. Experimentation"]
        AB["A/B Platform"]
        CUP["CUPED + Sequential Testing"]
    end
    subgraph AI["5. Agentic AI / RAG"]
        ORCH["Orchestrator Agent"]
        RAG["RAG: pgvector"]
        GEN["Personalization LLM"]
        GUARD["Guardrail / KVKK"]
        ESC["Escalation → CRM"]
    end
    SRC --> ING --> DWH --> DBT --> FS --> TRAIN --> REG --> SERVE
    SERVE -->|"risk score + segment"| AB
    AB -->|"high risk assigned to the experiment group"| ORCH
    ORCH --> RAG --> GEN --> GUARD --> ESC
    MON -->|"drift → retrain trigger"| TRAIN
    AB -->|"results → feature feedback"| FS
```

### 1.2 Current Implementation (repository status)

```mermaid
flowchart LR
    subgraph IMP["Implemented in this repository"]
        CSV["ecommerce_data.csv + orders fixture (implemented)"]
        ING["scripts.ingest -> DuckDB (implemented)"]
        DBT["dbt staging + as-of mart (implemented)"]
        FEAT["scripts.build_features (implemented)"]
        TRAIN["scripts.train_ensemble calibrated ensemble (implemented)"]
        ART["versioned artifacts + serving_config.json (implemented)"]
        SCORE["batch_score.py /predict /api/batch-score (implemented)"]
        AB["stratified assignment + CUPED + sequential A/B (implemented)"]
        DASH["React dashboard + FastAPI session auth (implemented)"]
        MON["structured logs, metrics, drift CLI + CronJob (implemented)"]
    end
    subgraph PROTO["Prototype in this repository"]
        STREAM["bounded in-memory event bus re-engagement (prototype)"]
        AGENTS["LangGraph/sequential orchestrator + keyword RAG (prototype)"]
        RAGV["embedding/vector retrieval abstraction + citations (prototype)"]
        GUARD["input/output/tool guardrails + PII masking (implemented in prototype path)"]
    end
    subgraph PLAN["Planned / out-of-scope"]
        EXT["Airbyte, Kafka/Kinesis, Feast, Snowflake/BigQuery, MLflow Registry (planned)"]
        OOS["SSO/VPC/Vault, uplift modeling, GrowthBook/Statsig (out-of-scope)"]
    end
    CSV --> ING --> DBT --> FEAT --> TRAIN --> ART --> SCORE
    SCORE --> AB
    SCORE --> DASH
    SCORE --> MON
    MON -->|"drift / retrain"| TRAIN
    CSV -.-> STREAM
    MON -.-> AGENTS
    AGENTS --> RAGV --> GUARD
    EXT -.-> PLAN
    OOS -.-> PLAN
```

## 2. Layer Responsibilities

### 2.1 Data Sources

| Source | Content | Counterpart in this repo |
|---|---|---|
| Orders (CSV) | `order_id`, `customer_id`, amount, quantity, category | [`data/raw/`](../data/raw/) |
| Web/App sessions | Session duration, page views | External source (CDP) — generated synthetically |
| Cart abandonment | Abandoned carts | External source — generated synthetically |
| Support requests | Ticket count and sentiment | External source (CRM) |
| CRM/CDP | Customer 360 profile, LTV | Salesforce / Segment |

### 2.2 Data Platform (target architecture)

- **Ingestion (planned):** Airbyte for batch, Kafka/Kinesis for real-time
  events. Current repo: CSV + DuckDB ingest via `scripts/ingest.py`
  (**implemented**).
- **Warehouse (implemented prototype):** DuckDB in the prototype;
  Snowflake/BigQuery are **planned** enterprise targets.
- **dbt (implemented):** Transforms raw data into a cleaned staging layer, then
  into a customer-level mart layer. `unique`, `not_null` and
  `accepted_values` tests are mandatory for every model. Details:
  [`dbt/`](../dbt/dbt_project.yml).
- **Feature Store (planned):** Feast is the target design. Current repo:
  local parquet/DuckDB with shared as-of feature definitions
  (**prototype**). Leakage is prevented with point-in-time (as-of) queries.

### 2.3 ML / MLOps (target architecture)

- Training pipeline (**implemented**): [`scripts/train_ensemble.py`](../scripts/train_ensemble.py)
  (legacy single-model trainer remains in `src/models/train.py`).
- Models and metrics (**prototype**): versioned local artifacts under
  `artifacts/model_ecommerce_ensemble/versions/` with an atomic `current`
  promotion. MLflow is an optional logger; MLflow Registry is **planned**.
- Validation uses **as-of holdout plus StratifiedKFold CV** (details:
  [`docs/metrics.md`](metrics.md)).
- Serving runs in two modes:
  1. **Batch (implemented):** Daily risk score computation and A/B assignment.
  2. **Online (implemented):** `/predict` validates the serving config feature
     schema, thresholds and model version; `/api/batch-score/{customer_id}` is
     the canonical name for stored batch score lookup.
- Data/concept drift detection (**prototype**): PSI helpers and a retrain
  trigger exist; production Evidently/whylogs monitoring is **planned**.

### 2.4 Experimentation

- Experiment group assignment is stratified over
  `risk decile + country + gender + tenure`.
- Analysis uses CUPED variance reduction and sequential testing
  (O'Brien-Fleming). Details: [`docs/ab_test_design.md`](ab_test_design.md).

### 2.5 Agentic AI / RAG

- The Orchestrator (LangGraph) coordinates the agents.
- RAG retrieves the product catalog + past campaign performance + brand
  guidelines over pgvector.
- The guardrail agent enforces KVKK/GDPR compliance and PII leak prevention.
- Details: [`docs/agentic_ai_design.md`](agentic_ai_design.md).

### 2.6 Component Status Matrix

| Component | Status | Current implementation |
|---|---|---|
| CSV ingest + dbt transformations + as-of features | implemented | `scripts/ingest.py`, `dbt/`, `scripts/build_features.py` |
| DuckDB warehouse | implemented (prototype) | `data/processed/warehouse.duckdb` |
| Calibrated ensemble training + local versioned artifacts | implemented | `scripts/train_ensemble.py`, `src/monitoring/retrain.py` |
| Batch and online serving (`/predict`, `/api/batch-score`) | implemented | `src/serving/batch_score.py`, `src/serving/api.py` |
| A/B assignment and CUPED/sequential analysis | implemented | `src/experiments/`, `scripts/run_ab_experiment.py` |
| Agent orchestration + deterministic RAG | prototype | `src/agents/`, keyword-overlap retriever |
| Airbyte batch ingestion | planned | target only |
| Kafka / Kinesis real-time streaming | planned | in-memory event bus prototype |
| Feast feature store | planned | local parquet features instead |
| Snowflake / BigQuery warehouse | planned | DuckDB only |
| MLflow Registry | planned | optional MLflow logging, local artifacts authoritative |
| pgvector production RAG | planned | embedding/vector abstraction + in-memory retriever prototype |
| Enterprise SSO, VPC, secret manager, PII vault | out-of-scope | prototype uses API keys, session cookies and local signing keys |
| Uplift modeling / Qini curves | out-of-scope | propensity risk model + A/B experiment instead (ADR 0004) |
| GrowthBook / Statsig experimentation platform | out-of-scope | in-repo stratified assignment and analysis |
| True real-time Kafka ingestion | planned | bounded in-memory event bus prototype only |

## 3. Data Flow (Point-in-time Correctness)

```mermaid
sequenceDiagram
    participant SRC as Source systems
    participant DWH as Warehouse (dbt)
    participant FS as Feature Store
    participant ML as Model training
    participant SRV as Serving
    participant AB as A/B
    SRC->>DWH: raw data (ingestion)
    DWH->>FS: as-of features (point-in-time)
    FS->>ML: timestamped feature set
    ML->>SRV: registered model + threshold
    SRV->>AB: daily risk score
    AB->>AB: stratified assignment + result logging
```

## 4. Enterprise Requirements (Non-functional, target architecture)

| Requirement | Target implementation | Current status |
|---|---|---|
| Reproducibility | Model + data + code versions recorded together (MLflow run ID) | prototype: versioned local artifacts + `serving_config.json`; MLflow optional |
| Traceability | Feature snapshot and model version logged for every prediction | implemented: `/predict` returns `model_version` and validates request version |
| Security | RBAC, VPC, PII masking, Vault secret management | prototype: API keys/session, PII masking, hashed rotation keys; VPC/Vault planned |
| Auditability | Audit log, model cards, SHAP explanations | implemented (file-locked JSONL audit, SHAP explanations) |
| Regulation | KVKK/GDPR: explicit consent, automated-decision notification, right to erasure | prototype: consent gate + PII masking; DSAR tooling planned |
| Scalability | Batch + streaming hybrid, horizontally scaled serving | prototype: batch + single API process; streaming planned |

## 5. Local Development Infrastructure

```mermaid
flowchart LR
    DEV["Developer"] --> MK["Makefile"]
    MK --> DOCK["docker compose: pgvector + MLflow + MinIO"]
    MK --> PY["Python env: uv / pip"]
    PY --> SRC["src/ modules"]
    DOCK --> MLF["MLflow UI :5000"]
    DOCK --> MIN["MinIO :9000"]
    DOCK --> PGV["pgvector :5432"]
```

Local infrastructure definition: [`docker-compose.yml`](../docker-compose.yml).
