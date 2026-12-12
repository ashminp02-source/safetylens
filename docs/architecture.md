# Phase 4 – System architecture

```mermaid
flowchart LR
    subgraph Sources["Open data (downloaded, not in Git)"]
        SIR["OSHA Severe Injury Reports<br/>106,827 narratives + OIICS codes"]
        CASE["ITA case detail<br/>1.58 M narratives + predicted codes"]
        SUM["ITA 300A summaries<br/>hours worked"]
        PPE["Construction-PPE / SH17 images"]
    end

    subgraph Pipeline["Data pipeline (scripts/)"]
        INS["inspect_data.py<br/>load + profile → Parquet"]
        DQ["data_quality.py<br/>checks → report"]
        PREP["prepare_data.py<br/>clean, label, time split"]
    end

    subgraph Models["Models (src/safetylens/)"]
        CLF["O2 Auto-coder<br/>TF-IDF+LR → DistilBERT"]
        RET["O4 Retrieval<br/>sentence embeddings + FAISS"]
        RISK["O5 Risk engine<br/>rates × severity, EB smoothing"]
        DET["O7 PPE detector<br/>YOLO"]
    end

    subgraph App["Streamlit app (app/)"]
        T1["Incident Explorer"]
        T2["HIRA Assistant"]
        T3["Auto-Coder"]
        T4["Risk Matrix & Trends"]
        T5["PPE Checker"]
        T6["Model Performance"]
        T7["Reports (PDF/CSV)"]
    end

    SIR & CASE & SUM --> INS --> DQ
    INS --> PREP
    PREP --> CLF & RET & RISK
    PPE --> DET
    CLF --> T3 & T6
    RET --> T2
    RISK --> T4 & T2
    DET --> T5
    PREP --> T1
    T2 & T3 & T4 & T5 --> T7
```

## Components

| Layer | Component | Input → Output | Stored as |
|---|---|---|---|
| Data | `prepare_data.py` | Parquet → cleaned SIR with labels and split column | `data/processed/sir_clean.parquet` |
| Model | Auto-coder (O2) | narrative → OIICS event division + calibrated probability | `models/*.joblib` / HF checkpoint |
| Model | Retrieval (O4) | task description → top-k similar incidents | embeddings `.npy` + FAISS index |
| Model | Risk engine (O5) | ITA cases + hours + SIR outcomes → sector × mechanism table with CIs | `data/processed/risk_matrix.parquet` |
| Model | PPE detector (O7) | image/video → boxes, violations | `models/ppe_yolo.pt` |
| App | Streamlit | the above → interactive tabs, exports | – |
| Evidence | `reports/` | metrics JSON, figures, markdown reports | committed (small files only) |

## Design principles
- **Reproducible:** every number in the report is produced by a script in `scripts/`; raw data and
  model weights are not committed (licence and size) but can be regenerated.
- **Baselines first:** no model is reported without the baselines it must beat.
- **Explainable outputs:** the app shows top contributing words (TF-IDF model) and the retrieved
  real incidents behind every suggestion; risk scores show their frequency and severity inputs.
- **Human in the loop:** low-confidence predictions are flagged "review", not auto-coded.
- **Compute budget:** everything except DistilBERT fine-tuning and YOLO training runs on CPU; those
  two fit on a 4 GB GTX 1650 Ti (fp16, small batch) or run on institute HPC.
