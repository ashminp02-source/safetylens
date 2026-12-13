# Phase log

Record what was done, the output, and how completion was verified. Only real results.

## Phase 1 – Project selection: COMPLETE
Selected: SafetyLens (OSHA incident intelligence + HIRA assistant + PPE vision module).

## Phase 2 – Problem statement & objectives: COMPLETE – docs/phase2_problem_statement.md (approved)
## Phase 3 – Dataset verification: IN PROGRESS
Downloaded 12-12-2026 (`python scripts/inspect_data.py`):
- [x] SIR `January2015toDecember2025.csv` – 106,827 rows, 28 columns. Narrative + OSHA-assigned OIICS
      event/source/nature/part-of-body codes; hospitalized/amputation/loss_of_eye counts; primary NAICS.
- [x] ITA 300A summary 2023 + 2024 filings – 792,854 establishment-year rows, 32 columns, incl. total_hours_worked.
- [x] ITA case detail 2023 + 2024 (OIICS versions) – 1,579,583 cases, 50 columns. Narratives
      (`new_nar_*`) + OIICS codes with suffix `_pred` (machine-predicted by OSHA – to confirm in dictionary).
- Observations: 5 duplicate SIR `id`s (`upa` is unique); SIR event codes carry more titles (655) than
      codes (477) → use codes, not titles; ITA case filing year split across `year_filing_for` / `year_of_filing`.
- [x] `python scripts/data_quality.py` run; findings in docs/phase2_problem_statement.md §6
- [x] Date formats differ by year (01/12/2023 vs 16JAN2024) – fixed; 28 blank dates
- [ ] Label provenance of `_pred` columns confirmed in Case Detail Data Dictionary
## Phase 4 – Architecture: COMPLETE – docs/architecture.md
## Phase 5 – Environment: COMPLETE
- Python 3.11.18 (conda env "safetylens"); pandas 3.1.0, numpy 2.4.6, scikit-learn 1.9.1, streamlit 1.68.0
- Compiled packages installed via conda because Windows Smart App Control blocked pip-built DLLs
- pytest: 2 passed; Streamlit dashboard opens at localhost:8501
## Phase 6 – Baseline models: IN PROGRESS
- [x] `prepare_data.py`: 106,827 raw → 105,995 (832 nonclassifiable excluded); train ≤2022 78,575 |
      val 2023 8,887 | test 2024–25 18,533; 91 records in duplicate-narrative groups kept within one split.
- [x] `train_baseline.py` (test set 2024–25, n = 18,533):

| Model | Macro-F1 (95% CI) | Weighted-F1 | Accuracy |
|---|---|---|---|
| Majority class | 0.088 (0.088–0.089) | 0.278 | 0.449 |
| Keyword rules | 0.570 (0.556–0.583) | 0.711 | 0.703 |
| TF-IDF + LR (C = 8, chosen on 2023) | 0.860 (0.850–0.869) | 0.930 | 0.928 |

  ECE 0.013; 0.062 ms/report on CPU; validation macro-F1 0.917 vs test 0.860 (temporal drift).
  At confidence ≥ 0.9: 79.5% auto-coded at 97.4% accuracy.
- Weakest class: Violence/persons/animals – precision 0.451, recall 0.937 (239 Contact cases predicted
  as Violence). Error sample shows dog/snake/cat bites and bee stings in 2024–25 coded by OSHA as
  Contact.
- [x] CONFIRMED coding change (`error_analysis.py`): narratives mentioning bites/stings/animals coded
  Violence: 80–109/yr 2015–22, 71 in 2023, **4 in 2024, 3 in 2025**; coded Contact: 43 (2023) →
  122 (2024) → 158 (2025). Top codes 1311/1313 (div. 1) through 2023 → 6213/6212/6211/653 (div. 6)
  from 2024. Violence share 2.5% (2023) → 1.3% (2024–25).
- C = 8 was the largest value tried → widen grid in Phase 7 (selection on validation only).
- [ ] `python scripts/error_analysis.py` → reports/error_review.csv reviewed (90 rows, verdicts A–D)
## Phase 7 – Improvement & validation: COMPLETE (model side)
- Label harmonisation (decided from the year-by-year code evidence above, not from test scores):
  OIICS major group 13 (animal/insect) → division 6 for all years = `label_h`. Original-label results
  stay reported alongside. Hyper-parameters still chosen on 2023 validation only.
- [x] Results, TF-IDF + LR, same 2024–25 test set (test labels identical in both label versions –
      no group-13 codes occur in 2024–25):

| Run | C | Val macro-F1 | Test macro-F1 (95% CI) | Acc. | ECE | Violence P / R | Auto-coded at conf ≥ 0.9 (acc.) |
|---|---|---|---|---|---|---|---|
| Original labels, balanced | 8 | 0.917 | 0.860 (0.850–0.869) | 0.928 | 0.013 | 0.451 / 0.937 | 79.5% (97.4%) |
| **Harmonised, balanced (selected)** | 64 | **0.916** | **0.894 (0.885–0.902)** | 0.939 | 0.020 | 0.754 / 0.920 | 87.6% (97.6%) |
| Harmonised, no class weight | 64 | 0.909 | 0.891 (0.882–0.900) | 0.938 | 0.026 | 0.812 / 0.873 | 89.1% (97.4%) |

  - Harmonisation: +0.034 macro-F1, non-overlapping CIs; validation–test gap 0.057 → 0.022;
    macro-F1 without animal narratives 0.895 (≈ overall).
  - Class weighting: no macro-F1 difference on test (CIs overlap); it trades precision for recall on
    rare classes (recall overexertion 0.841 vs 0.776, transportation 0.831 vs 0.777, fires 0.845 vs
    0.807). Kept: chosen on validation, and missing a rare severe mechanism costs more than a false alarm.
  - C = 64 at grid edge but validation gain 32 → 64 only +0.0014: grid not widened further.
- [x] DistilBERT fine-tune (distilbert-base-uncased, harmonised labels, 2 epochs, fp16, max_len 128,
      lr 3e-5, effective batch 32), GTX 1650 Ti 4 GB. Epoch chosen on validation (epoch 1: 0.936,
      epoch 2: 0.946 → epoch 2). Training 81.7 min/epoch (2 h 43 min total).

| Model (harmonised labels) | Val macro-F1 | Test macro-F1 (95% CI) | Acc. | ECE | Auto-coded at conf ≥ 0.9 (acc.) | Inference | Training |
|---|---|---|---|---|---|---|---|
| Keyword rules | – | 0.570 (0.556–0.583) | 0.703 | – | – | – | none |
| TF-IDF + LR (balanced, C 64) | 0.916 | 0.894 (0.885–0.902) | 0.939 | 0.020 | 87.6% (97.6%) | 0.06 ms/report (CPU) | minutes (CPU) |
| **DistilBERT** | **0.946** | **0.920 (0.912–0.928)** | **0.955** | 0.022 | **93.3% (97.8%)** | 12.6 ms/report (GPU) | 2 h 43 min (GPU) |

  - +0.026 macro-F1 over TF-IDF. Paired test (`scripts/compare_models.py`, reports/model_comparison.md):
    paired bootstrap Δ = +0.026 (95% CI +0.019 to +0.032, 1000 resamples); McNemar exact: 529 reports
    only DistilBERT gets right vs 240 only TF-IDF, p = 7.6e-26. 600 reports both get wrong.
  - Per sector: gains everywhere; largest in construction (0.846 → 0.885). Cement & concrete stays
    weakest (0.749 → 0.755, n = 156 – small, wide uncertainty).
  - Review routing at equal workload (4.4% to a human): "auto-code only if both models agree" → 96.9%
    accuracy on the rest; DistilBERT confidence cut → 97.2%. The single-model confidence cut is as good
    and simpler, so the ensemble-agreement rule is not adopted.
  - Errors 1,129 → 840 (−26%). Per-class F1 gains largest on rare classes: transportation
    0.835 → 0.867, overexertion 0.847 → 0.894, violence 0.829 → 0.864, fires 0.884 → 0.911.
  - Confusion cells (from the confusion matrices): Contact→Transportation 214 → 133,
    Contact→Falls 145 → 108, Falls→Contact 113 → 70, Fires→Exposure 26 → 13,
    but **Transportation→Contact unchanged (176 → 182)**. That is the main residual error and the
    first place to look in the error review: likely genuinely ambiguous narratives (vehicle +
    object), not a model-capacity problem.
  - Calibration similar (ECE 0.022 vs 0.020); at the 0.9 confidence threshold DistilBERT auto-codes
    93.3% vs 87.6% of reports at the same accuracy, i.e. less human review.
  - Trade-off: ~200× slower inference and needs a GPU to train. TF-IDF stays as the fast/explainable
    fallback and for the dashboard on CPU.
  - Scope: this is a validated offline model on OSHA SIR text measured against OSHA's own codes, not a
    deployed coder.
### O3 – Transfer to ITA case narratives (2023–24 filings): DONE
- `scripts/transfer_ita.py` → reports/transfer_ita.md. Reference = OSHA `event_code_pred` (an OSHA-provided
  *predicted* code; provenance still to confirm in the data dictionary) → agreement, not accuracy.
- Cases: 1,579,583 raw → 1,437,368 eligible (120,941 without a predicted event code, 14,388 empty
  narratives, 6,823 duplicate cases, 63 narratives identical to SIR training text).

| Coder / text | n | Cohen's κ (95% CI) | Raw agreement |
|---|---|---|---|
| TF-IDF, what_happened, all cases | 1,437,368 | 0.684 (0.683–0.685) | 76.3% |
| TF-IDF, + before_incident + object (sample) | 50,000 | 0.726 (0.722–0.730) | 79.3% |
| DistilBERT, what_happened (sample) | 50,000 | 0.733 (0.728–0.738) | 80.2% |
| **DistilBERT, + before_incident + object (sample)** | 50,000 | **0.742 (0.738–0.747)** | **80.8%** |

- As expected, well below in-domain test accuracy (0.955): SIR = severe injuries only, ITA = all recordables.
- Systematic patterns (DistilBERT, sample): model over-assigns Contact (39.8% vs 30.6% in reference) and
  under-assigns Exposure (recall 0.53) and Overexertion (recall 0.79). In the 200-row disagreement file
  the Exposure→Contact rows are needlesticks/sharps that OSHA's predicted codes put in major group 55;
  SIR has almost no needlesticks, so the model reads them as "struck by object". Hypothesis, to be sized in
  manual review – not yet quantified on the full data.
- Overexertion→Contact rows are repetitive-motion finger/hand injuries (codes 71/72) – again rare in SIR.
- Reference noise visible: e.g. "walking to car… tripped… fell" carries code 13 (animal/insect). So some
  disagreement is error in the reference, not the model.
- Confidence is informative: 78.2% of cases have confidence ≥ 0.9, with 88.6% agreement; below 0.5
  (4.0% of cases) agreement is 31.1%.
- TF-IDF κ by sector 0.646 (motor vehicles) – 0.774 (construction); by year 0.694 (2023), 0.671 (2024).
- Conclusion: the SIR-trained coder transfers moderately to everyday recordables. Before any use on ITA-type
  data it would need ITA-labelled training data (with verified labels); a human-review threshold
  of 0.9 is the minimum safeguard. Not claimed as validated for ITA.
- [ ] Manual review of reports/transfer_ita_disagreements.csv (who is right: model / reference / ambiguous).

### O5 – Data-derived risk matrix (ITA case detail 2023–24): DONE
- `scripts/risk_matrix.py` → reports/risk_matrix.md, risk_matrix_cells.csv (dashboard input), figures/risk_*.png.
  Likelihood = cases / 200k h; severity = days away per case (cap 180); risk = days away / 200k h.
  Empirical-Bayes (rates) and credibility (severity, k = 30) smoothing; 95% CIs by establishment bootstrap.
- Bug found and fixed before interpretation: missing event codes had been harmonised to Contact
  (`<NA>` comparison inside `where`). Shared `harmonised_division()` + regression test; only the first
  O5 run was affected (O3 drops missing codes earlier). Visible from `cases_without_usable_event_code_%` = 0.0.
- Data: 1,548,250 cases used (15,944 duplicates, 13,884 implausible hours, 1,505 incident year ≠ data year
  excluded); 7.9% without a usable event code (kept in hours, not in cells); 154,077 establishment-years.
- Checks: case detail holds 94.0% of the 300A recordables for the 101,130 matched establishment-years;
  zero-case establishments (≥ 100 employees) are 11.2% of establishments but 1.6% of hours → the
  denominator bias inflates rates only slightly.
- Findings (smoothed; all CIs in the cells CSV):
  - Share of all days away: overexertion 42%, falls 25%, contact 20%, transportation 6%.
  - Top cell: warehousing × overexertion – 2.85 cases / 200k h (2.75–2.98), 29.8 days away / 200k h.
  - Highest severity among common cells: construction × falls – 26.1 days away per case, 9 deaths.
  - Metals / fabricated metal / cement × contact: highest-frequency group (≈ 2 cases / 200k h) but short
    absences (6–7 days) → high-likelihood, low-severity corner.
  - Transportation: few cases but the longest absences (27.6 days per case) and the most deaths
    (146 in "Other" alone). **A days-away matrix under-ranks fatal, low-frequency hazards** – fatal risk is
    reported separately and must be read alongside (same lesson as process safety vs personal safety).
  - Quintile levels compress differences: e.g. primary metals × contact is L5 × S1 = 5 but 9th by days-away
    rate. The continuous days-away rate is the better ranking; the 5×5 view is for communication.
- CIs in the cells CSV are for raw values; smoothed points can sit near a CI edge for small cells
  (e.g. chemical × falls 0.52 vs raw CI 0.39–0.57).
- Assumptions still open: incident_outcome coding (Form 300 order assumed); event type = OSHA predicted code.

## Phase 8 – Application & dashboard: COMPLETE
- `app/streamlit_app.py`: Overview (headline metrics from reports/*.json), Incident Auto-Coder (TF-IDF with
  word-level explanation; optional DistilBERT; review flag below 0.9 confidence), Risk Matrix (heatmap,
  likelihood–severity scatter, table with CIs), HIRA Assistant (hybrid/dense/TF-IDF search + summary),
  Model Performance, Incident Explorer, PPE (placeholder – O7 not built), About & Limitations.
- Verified in the build container with Streamlit's AppTest on synthetic artefacts: all tabs render without
  exceptions; DistilBERT path and missing-artefact fallbacks exercised.
- Run by the author on the real artefacts (laptop, 2026-12): all eight tabs render. Checks: forklift/trailer
  narrative → Transportation from both models; Deaths view highlights transportation (146 in "Other");
  HIRA query "Replacing the belt on a clinker conveyor" → top hits are belt-replacement caught-in amputations.
- Fixes from that run: same review flag/display for both models; deaths shown as integers; HIRA summary
  merges comma variants of OSHA titles ("Machinery, unspecified" / "Machinery unspecified").
- Known display limits: "Other" sector dominates count-based views (it is the largest group); SIR
  `amputation` flag (any amputation reported) can exceed the share of reports whose primary nature code is amputation.
## Phase 9 – Testing & evaluation: COMPLETE
- `scripts/robustness.py`: 5,000 test reports re-scored after typos (5%/15% of words), truncation (first
  12 words / first sentence), lower case without punctuation, British/Indian vocabulary
  (`src/safetylens/perturb.py`); paired bootstrap of Δ macro-F1, flip rate, auto-code share at 0.9.
  Plus `data/challenge_set.csv`: 30 hand-written narratives (Indian plant context, negations, short,
  informal, OIICS multi-event rules) – expected codes drafted with AI assistance; reviewed by the author 2026-12-13, accepted without changes.
- `scripts/benchmark.py`: latency (single/batch), size, memory for both coders and HIRA search.
- `scripts/reproduce.py`: all steps in order from raw data + `--check` of 16 headline numbers against
  `docs/expected_results.json`; `tests/test_results.py` runs the same check on the committed reports.
  Committed reports: 16/16 match.
- Author's laptop run (2026-12-13): `reproduce.py --check` 16/16, pytest 26 passed.
- Robustness (5,000 test reports; macro-F1, Δ vs clean with 95% CI):

| Change | TF-IDF macro-F1 (Δ) | DistilBERT macro-F1 (Δ) | Flipped TF-IDF / BERT |
|---|---|---|---|
| clean | 0.896 | 0.916 | – |
| typos 5% of words | 0.893 (−0.004, −0.012 to +0.004) | 0.906 (−0.010, −0.019 to −0.003) | 1.3% / 1.1% |
| typos 15% of words | 0.875 (−0.022, −0.033 to −0.012) | 0.901 (−0.015, −0.025 to −0.004) | 2.8% / 2.6% |
| first 12 words | 0.509 (−0.387) | 0.532 (−0.384) | 31.6% / 29.7% |
| first sentence | 0.655 (−0.242) | 0.673 (−0.243) | 21.5% / 20.6% |
| lower case, no punctuation | 0.896 (0.000 – TF-IDF already lower-cases) | 0.918 (+0.001) | 0.0% / 1.5% |
| British/Indian vocabulary | 0.878 (−0.018, −0.028 to −0.009) | 0.917 (+0.000, −0.004 to +0.005) | 4.2% / 1.0% |

  Findings: (1) both models tolerate typos (≤ 0.022 drop at 15% of words). (2) DistilBERT is insensitive to
  the vocabulary swap, TF-IDF loses 0.018 – unseen words ("lorry", "dumper") carry no TF-IDF weight, while
  sub-word pieces still help DistilBERT. 4,975/5,000 reports contained a replaced term, most likely because
  "employee" (→ "worker") occurs in nearly every OSHA narrative, so this mostly tests that swap.
  (3) Truncation is the real weakness and confidence does not drop enough: at ≥ 0.9 confidence DistilBERT
  still auto-codes 64.7% of 12-word reports, at 84.4% accuracy (vs 97.8% on full text); TF-IDF 46.5% at
  88.2%. DistilBERT is more over-confident on short text than TF-IDF. → Practical rule: route reports under
  ~20 words to a human regardless of confidence (not yet implemented or validated).
- Challenge set (30 items): TF-IDF 28/30, DistilBERT 28/30. Misses: X29 (vehicle collision → explosion;
  OIICS transportation precedence) wrong by both with high confidence (Fire 1.00 / 0.97) – the models learn
  surface cues, not OIICS precedence rules; X28 (fall after electric shock) DistilBERT → Fall 0.82;
  X08 (H2S in tank) TF-IDF → Fire 0.87. 30 items = qualitative only.
- Speed (Windows 10, 12-thread AMD CPU, GTX 1650 Ti): TF-IDF 0.83 ms per single report (14,794/s in batch;
  the 0.06 ms in Phase 6 was the batch-amortised figure), 6.9 MB. DistilBERT 8.2 ms GPU / 33.3 ms CPU per
  report, 153 / 28 reports/s in batch, 256 MB, 530 MB peak GPU memory. HIRA search over 106,752 reports:
  TF-IDF 11 ms, dense 31 ms, hybrid 38 ms. Peak process memory 2.0 GB (includes the test data frame and the
  HIRA corpus). → Even CPU-only, DistilBERT is fast enough for interactive use; a plant PC with ~4 GB free RAM
  would suffice for the dashboard (inferred from these measurements, not tested on such a PC).
- Dashboard: Model Performance tab now shows the robustness table, challenge-set score and speed table.
## Phase 10 – Report, repo, demo: COMPLETE (pending author review)
- `docs/report.md` (full report incl. limitations and ethics), `README.md` (results summary),
  `docs/resume_bullets.md`, `docs/interview_qa.md` (27 Q&As), `docs/case_studies.md` (5 cases),
  `docs/demo_script.md` (5-minute walk-through).
- `reports/hira_eval_llm.md` wording corrected: the human labels did not discriminate, so the AI-judged results
  are explicitly unvalidated (numbers unchanged).
- All numbers taken from reports/; `reproduce.py --check` 16/16.

### O4 note – human relevance labels
- First human pass (41 labels, C01–C04) discarded: 40/41 scored 2, including clearly unrelated items
  (e.g. a golf-course snake bite for "changing ball mill liners") → no discrimination; likely button-position
  habit (the "2" button was first). Kept unchanged in reports/hira_judgements_practice_discarded.csv.
  App fixed (0/1/2 order, two-question rule on screen). Human validation redone on a 64-row random set
  (2 per query, reports/hira_validation.csv).
- Validation pass (64 random rows): again 64/64 scored 2, including clearly unrelated pairs (e.g. masonry
  scaffold fall for "changing work rolls on a rolling mill stand"). Human labels therefore cannot validate the
  AI labels; agreement statistics are not reported as validation.

### O4 – HIRA retrieval: DONE (AI-judged, not human-validated)
- Corpus 106k distinct SIR narratives; retrievers TF-IDF, dense (all-MiniLM-L6-v2 + FAISS), hybrid (RRF).
- 32 task queries (drafted with AI assistance, reviewed by the author); top-5 per method pooled (375 items),
  relevance labelled by an AI judge (Claude) blind to method; reports/hira_eval_llm.md.

| Method | Precision@5 (95% CI) | nDCG@5 | MRR |
|---|---|---|---|
| TF-IDF | 0.781 (0.675–0.875) | 0.593 | 0.867 |
| Dense | 0.894 (0.812–0.956) | 0.760 | 0.953 |
| Hybrid | 0.919 (0.856–0.969) | 0.754 | 0.964 |

- Paired vs TF-IDF: hybrid P@5 +0.138 (+0.050 to +0.237), nDCG@5 +0.162 (+0.082 to +0.245); dense similar.
  Hybrid chosen as default. Typical TF-IDF failure: word-sense matches (e.g. "liners" → tote/pan liners).
- Limitation stated plainly: labels from a single AI judge; human validation attempted but produced no usable
  discrimination. Treat as indicative, not as a human-validated retrieval benchmark.

## After Phase 10 – sharing
- MIT licence added (author's choice).
- Dashboard tab "Your Reports" (`src/safetylens/batch.py`): upload CSV/Excel, batch coding with review flag
  (confidence < 0.9 or < 20 words → human; the 20-word rule follows the Phase 9 finding and is not validated),
  keyword search within the upload, CSV download. Tested with unit tests and a browser run on synthetic data.
- `scripts/make_space.py`: packages app + artefacts for a Hugging Face Space (Docker), versions pinned to the
  author's environment; `--push` uploads. Not yet published.
- Hugging Face Docker Spaces turned out to require a paid PRO plan (402 on create; nothing uploaded).
  Chosen instead: free Streamlit Community Cloud "lite" version (`deploy` branch via
  `scripts/make_deploy_branch.py`, `app/requirements.txt`, app auto-detects missing DistilBERT/semantic
  files and offers TF-IDF only) + a recorded demo video of the full version.
