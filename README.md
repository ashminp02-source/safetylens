# SafetyLens

AI-assisted incident coding, hazard-identification support and data-derived risk prioritisation,
built on open OSHA injury records.

**Live demo (lite version):** https://safetylens-demo.streamlit.app

> **Status:** academic prototype (M.Tech, Safety Engineering & Analytics), validated offline against
> OSHA's own codes. Not deployed, not certified, no claim of compliance with any standard. It does not replace
> a competent person's hazard identification or risk assessment.

## What it does
| Module | What it does | Data (all open) | Headline result (test / evaluation) |
|---|---|---|---|
| Incident auto-coder | Codes a free-text incident narrative into one of 7 OIICS event divisions, with confidence and a human-review flag | OSHA Severe Injury Reports 2015–25 (106,827) | DistilBERT macro-F1 **0.920** (0.912–0.928) on 2024–25; TF-IDF 0.894; keyword rules 0.570 |
| Transfer check | Same coder on everyday recordable cases | OSHA ITA case detail 2023–24 (1.44 M scored) | Cohen's κ **0.742** vs OSHA predicted codes – moderate, not validated for this use |
| HIRA assistant | Finds similar past incidents for a task description and summarises their mechanisms, injuries, sources | SIR corpus (106,752 narratives) | Hybrid search P@5 **0.919** vs keyword 0.781 (32 queries, **AI-judged, not human-validated**) |
| Risk matrix | Likelihood (cases / 200,000 h) × severity (days away per case) per sector × mechanism, with smoothing and CIs | ITA case detail + 300A hours (1.55 M cases) | Top cell warehousing × overexertion (29.8 days away / 200k h); transportation 2.8% of cases but 46% of deaths |
| Dashboard | Streamlit app with all of the above, plus **Your Reports**: upload a CSV/Excel of your own reports to code and search them | – | 9 tabs; full version on a laptop, lite version online |
| PPE checker | (planned add-on) | – | **not built** |

## Key findings
- **OSHA changed how it codes animal bites in 2024** (from Violence to Contact). Harmonising labels
  raised macro-F1 by 0.034 before any deep learning.
- **DistilBERT beats TF-IDF** by +0.026 macro-F1 (paired 95% CI +0.019 to +0.032; McNemar p = 7.6e-26).
  At a 0.9 confidence threshold it auto-codes 93.3% of reports at 97.8% accuracy; the rest go to a human.
- **Robust to typos and to British/Indian vocabulary, not to very short reports**: with only the first
  12 words, macro-F1 falls to about 0.53 while the model stays confident (84% accuracy at ≥ 0.9).
- **Frequent ≠ severe**: overexertion causes 42% of days away; transportation causes 46% of deaths.
  A single days-away risk score under-ranks fatal hazards.

Full write-up: [`docs/report.md`](docs/report.md). Phase-by-phase record: [`docs/phase_log.md`](docs/phase_log.md).

## Quick start
Windows / Anaconda (compiled packages from conda avoid Smart App Control blocking pip-built DLLs):
```bash
conda env create -f environment.yml
conda activate safetylens
python -m pytest -q
```
Download the OSHA files into `data/raw/` (see `data/README.md`), then:
```bash
python scripts/reproduce.py              # rebuild everything (add --with-bert-training to retrain DistilBERT, ~2.7 h on a GTX 1650 Ti)
python scripts/reproduce.py --check      # compare reports with the recorded headline numbers
python -m streamlit run app/streamlit_app.py
```
Deep-learning packages (PyTorch with CUDA, Transformers, sentence-transformers): `requirements-dl.txt`.

## Use it online (lite version, Streamlit Community Cloud – free)
Live: https://safetylens-demo.streamlit.app

The online version runs without PyTorch: TF-IDF auto-coder, keyword HIRA search, risk matrix, Your Reports and all
result tables (DistilBERT and semantic search need the full local version). The small model files live on a
separate `deploy` branch:
```bash
python scripts/make_deploy_branch.py      # creates/updates and pushes the deploy branch
```
Then on share.streamlit.io: repository `safetylens`, branch `deploy`, main file `app/streamlit_app.py`.
The form fills in `main` by default – use "Paste GitHub URL" with the `.../blob/deploy/app/streamlit_app.py` link
so the branch is set correctly; the sidebar's *Deployment info* shows which branch the app runs from
(dependencies: `app/requirements.txt`). A Hugging Face Space package (`scripts/make_space.py`) also exists, but
Docker Spaces need a paid PRO plan.

## Use it on your own reports
"Your Reports" tab: upload a CSV or Excel file (one report per row, one column with the description).
Each report gets a predicted event type, confidence and a review flag (confidence < 0.9 or fewer than 20 words →
human), plus keyword search and a CSV download. Processed in memory only. The models were trained on US OSHA
severe-injury reports – check them on a hand-coded sample of your own reports first, and do not upload
confidential or personal data to the public online demo.

## Repository layout
```
app/            Streamlit dashboard (streamlit_app.py) and relevance-judging app (judge_app.py)
data/           Raw/processed data (not committed), HIRA queries, robustness challenge set
docs/           Report, phase log, architecture, interview prep, case studies, demo script
models/         Trained models (not committed)
reports/        Metrics (JSON/MD), figures, evaluation files
scripts/        Pipeline: prepare → train → evaluate → risk matrix → HIRA → robustness → benchmark
src/safetylens/ Package: data preparation, OIICS, evaluation, coder, HIRA retrieval, risk, perturbations
tests/          Unit tests (30) incl. a check that committed reports match the recorded results
```

## Data sources and licences
Code: MIT licence (`LICENSE`).
OSHA Severe Injury Reports and Injury Tracking Application (ITA) data: US federal public data
(federal-OSHA jurisdiction). Details and download links in `data/README.md`.
Sentence encoder: sentence-transformers/all-MiniLM-L6-v2 (Apache-2.0). DistilBERT: distilbert-base-uncased (Apache-2.0).

## Limitations (short)
Labels are OSHA's own (ITA codes are OSHA predictions); trained on severe injuries only; US data, transfer to
Indian plants untested; HIRA relevance judged by an AI because the human labelling attempt did not discriminate;
risk-matrix mechanism from predicted codes. See `docs/report.md` §6.
