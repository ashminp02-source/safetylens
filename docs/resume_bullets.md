# Resume bullets – SafetyLens

Every number below is in `reports/` and checked by `python scripts/reproduce.py --check`. Use "academic
prototype" / "validated offline" wording; do not write "deployed", "implemented at", "compliant" or "reduced
incidents" – none of that happened.

## Project heading
**SafetyLens – AI for incident coding, HIRA support and risk prioritisation** | M.Tech project, IIT Kharagpur | Python, scikit-learn, PyTorch, Hugging Face, FAISS, Streamlit
Live demo (lite version): https://safetylens-demo.streamlit.app

## Full version (pick 4–5)
- Built an NLP incident auto-coder that classifies free-text injury narratives into 7 OIICS event types;
  fine-tuned DistilBERT reached **macro-F1 0.920 (95% CI 0.912–0.928)** on 18,533 unseen 2024–25 OSHA severe-injury
  reports, vs 0.894 for TF-IDF and 0.570 for keyword rules (paired test p < 10⁻²⁵).
- Designed a human-in-the-loop review rule: at a 0.9 confidence threshold **93% of reports auto-coded at 97.8%
  accuracy**, routing the remaining 7% to a human coder; calibration checked (ECE 0.022).
- Detected a **2024 change in OSHA's coding of animal-related injuries** from year-by-year code analysis and
  harmonised labels, improving macro-F1 by 0.034 before any deep learning.
- Built a data-derived **risk matrix from 1.55 million recordable cases** and establishment hours
  (cases and days away per 200,000 h, empirical-Bayes smoothing, bootstrap CIs) for 8 sectors × 7 injury
  mechanisms; showed transportation is 2.8% of cases but 46% of deaths, so days-away scoring under-ranks fatal hazards.
- Developed a **HIRA assistant** that retrieves similar real incidents for a task description using hybrid
  semantic + keyword search over 106,752 narratives (precision@5 0.92 vs 0.78 for keyword search, AI-judged, 32 industrial tasks).
- Tested robustness and transfer honestly: stable under typos and Indian-English vocabulary (Δ ≤ 0.02 macro-F1),
  but over-confident on very short reports; agreement on 1.44 M everyday cases κ = 0.74 – documented as not validated.
- Delivered a 9-tab **Streamlit dashboard** (lite version online: TF-IDF coder, keyword HIRA, risk matrix, upload of
  own reports) and a one-command reproducible pipeline with 30 unit tests;
  DistilBERT runs at 33 ms per report on CPU (8 ms on a 4 GB GPU).

## Short version (one-page resume, 3 bullets)
- Fine-tuned DistilBERT to code OSHA injury narratives into 7 OIICS mechanisms: macro-F1 0.920 on unseen 2024–25
  data (TF-IDF 0.894, keyword rules 0.570); 93% auto-coded at 97.8% accuracy with human review for the rest.
- Built a data-driven risk matrix from 1.55 M recordable cases (rates per 200,000 h, Bayesian smoothing, CIs) and a
  semantic HIRA assistant over 106,752 incidents (precision@5 0.92, AI-judged).
- Found a 2024 OSHA coding change by data analysis (+0.034 macro-F1); tested robustness and transfer; Streamlit
  dashboard (live demo) and reproducible pipeline with 30 tests. Academic prototype, validated offline.

## For an EHS / HSE (less technical) role
- Analysed 1.55 million US workplace injury cases to rank sector × mechanism risks by frequency and lost days;
  showed overexertion drives 42% of lost days and transportation 46% of deaths.
- Built a tool that suggests hazards for a job (from similar past incidents) and automatically classifies incident
  reports with 95% accuracy, sending uncertain ones to a human reviewer.

## LinkedIn "Projects" summary (≈ 60 words)
SafetyLens: an academic prototype that applies NLP and statistics to open OSHA injury data. It codes incident
narratives into standard mechanisms (macro-F1 0.92 on future years), retrieves similar past incidents for HIRA,
and builds a data-derived risk matrix from 1.55 M cases. Includes robustness tests, honest limitations and a
Streamlit dashboard.
