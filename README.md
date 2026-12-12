# SafetyLens

AI-assisted hazard identification and data-driven risk prioritisation from real
occupational severe-injury records, with a vision-based PPE compliance module.

> **Status:** Phase 5 – development environment set up. No model results yet.
> This is an academic prototype. It is not an industrially deployed system and
> does not claim compliance with any safety standard.

## Modules
| Module | Purpose | Data (all open) |
|---|---|---|
| 1. Incident auto-coder | Classify incident narratives into OIICS event/source categories | OSHA Severe Injury Reports (SIR) |
| 2. HIRA assistant | Retrieve similar real incidents for a task description | OSHA SIR, ITA case detail |
| 3. Risk matrix & trends | Rates per 200,000 hours worked × severity share | OSHA ITA 300A summary + SIR |
| 4. PPE checker | Detect PPE / missing PPE in images and video | Ultralytics Construction-PPE, SH17 |

## Quick start
Recommended (Windows / Anaconda – compiled packages come from conda, which avoids
Smart App Control blocking pip-built DLLs):
```bash
conda env create -f environment.yml
conda activate safetylens
python scripts/check_env.py
python -m pytest -q
python scripts/inspect_data.py        # after placing data in data/raw/ (see data/README.md)
python -m streamlit run app/streamlit_app.py
```
Without conda: `python -m venv .venv`, activate it, then `python -m pip install -r requirements.txt`.

Deep-learning packages (PyTorch with CUDA, Ultralytics, Transformers) are installed
separately – see `requirements-dl.txt`.

## Repository layout
```
app/            Streamlit dashboard
data/raw/       Downloaded source files (not committed to Git)
data/processed/ Cleaned files (not committed)
docs/           Phase log, data dictionary notes, report drafts
models/         Trained weights (not committed)
notebooks/      Exploratory analysis
reports/        Figures and exported reports
scripts/        Command-line utilities
src/safetylens/ Python package (loading, features, models, risk)
tests/          Unit tests
```

## Data sources and licences
See `data/README.md`. OSHA data is US federal public data (federal-OSHA jurisdiction
only). SH17 is CC BY-NC-SA 4.0 (non-commercial). Construction-PPE: see Ultralytics docs.

## Results
*To be filled in only with results actually obtained (Phase 9).*
