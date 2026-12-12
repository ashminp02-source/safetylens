# Phase 2 – Problem statement, scope and objectives (DRAFT for review)

All numbers below come from `reports/data_quality.md` (run 12-12-2026 on the downloaded OSHA files).
Targets in section 5 are **acceptance criteria set before modelling**, not results.

## 1. Industrial problem

Hazard Identification and Risk Assessment (HIRA/JSA) and incident analysis in manufacturing and
heavy industry rely on (a) the experience of the people in the room to list hazards, (b) judgement
to score likelihood and severity, and (c) manual coding of free-text incident and near-miss reports.
This makes hazard lists incomplete, risk scores inconsistent between teams, and incident trends
hard to see because narratives are never coded consistently.

Large public records of real incidents exist but are not usable by practitioners in that form:
- OSHA Severe Injury Reports (SIR): **106,827** employer reports of amputations, in-patient
  hospitalisations and eye losses, Jan 2015 – Dec 2025, each with a narrative and OSHA-assigned
  OIICS codes.
- OSHA ITA case detail: **1,579,583** recordable cases (2023–2024 filings) with six narrative
  fields and OSHA's machine-predicted OIICS codes; ITA 300A summaries: **792,854**
  establishment-years with hours worked.

The data already show why judgement-based risk scoring is unreliable: the mechanisms that are
**frequent** are not the ones that are **severe**. Overexertion is 30.9% of all recordable cases
(ITA, predicted codes) but only 1.6% of severe injuries (SIR); contact with objects and equipment
is 27.5% of recordable cases but 45.6% of severe injuries. Sector patterns are strong:
fabricated metal 76.9% contact with objects/equipment, warehousing 43.2% transportation
incidents, construction 40.5% falls (SIR, share of each sector's severe injuries).

## 2. Problem statement (one paragraph)

Industrial safety teams lack a consistent, evidence-based way to (i) code free-text incident
reports into standard injury mechanisms, (ii) find relevant past incidents when preparing a HIRA
for a task, and (iii) score likelihood and severity from data instead of judgement. This project
builds and validates **SafetyLens**, a prototype that uses NLP models trained on OSHA-coded
severe-injury narratives and rates computed from OSHA hours-worked data to provide automatic
mechanism coding, similar-incident retrieval for HIRA support, and a data-derived risk matrix
for target industrial sectors.

## 3. Scope

**In scope**
- Sectors (NAICS): cement & concrete products (3273), primary metals incl. steel (331),
  fabricated metal (332), motor vehicles & parts (3361–3363), chemical manufacturing (325),
  warehousing & storage (4931), construction (23). Models are trained on all sectors; results
  are reported overall and per sector.
- Injury mechanism = OIICS **event/exposure**. Level 1 (7 divisions) is the main target; level 2
  (45 major groups, rare ones merged) is a secondary target.
- PPE vision module (Construction-PPE, SH17) as an add-on after the NLP core works.

**Out of scope / not claimed**
- Predicting or preventing individual accidents.
- Predicting severity (amputation vs hospitalisation) from narratives – narratives describe the
  outcome, so this would be label leakage. Severity enters only through statistics (section 4, O5).
- Indian statistics: no open record-level Indian dataset was found; the method is transferable,
  the numbers are US federal-OSHA jurisdiction only.
- Compliance with ISO 45001, IS 14489 or any standard; industrial deployment.

## 4. Objectives

| # | Objective | Data | Method | Primary metric |
|---|---|---|---|---|
| O1 | Reproducible cleaning pipeline with documented exclusions | all three | pandas scripts + tests | every exclusion counted in a report |
| O2 | Auto-code incident narratives into OIICS event divisions | SIR | TF-IDF + linear models → fine-tuned DistilBERT | macro-F1 on a time-based test set |
| O3 | Check transfer to everyday (non-severe) reports | ITA case detail | apply O2 model | agreement with OSHA's predicted codes (Cohen's κ) – not accuracy |
| O4 | Retrieve similar real incidents for a HIRA task description | SIR (+ITA) | sentence embeddings + FAISS | precision@5 / MRR; 30 hand-written industrial task queries judged by the author |
| O5 | Data-derived risk matrix per sector × mechanism | ITA case + summary, SIR | frequency = cases per 200,000 h; severity = median days away (ITA) and amputation share (SIR); empirical-Bayes smoothing | bootstrap 95% CIs; rank stability |
| O6 | Prototype application | outputs of O2–O5 | Streamlit | working demo; usability walk-through |
| O7 | (Add-on) PPE detection | Construction-PPE, SH17 | YOLO | mAP@0.5, per-class P/R, FPS on GTX 1650 Ti |

## 5. Evaluation protocol (fixed before modelling)

- **Split (O2):** by time to mimic real use – train 2015–2022, validation 2023, test 2024–2025
  (SIR event dates). Identical narratives kept in the same split. Nonclassifiable (0.8%) excluded
  from training and reported separately.
- **Baselines:** majority class; keyword rules; TF-IDF + logistic regression. A model is only
  "better" if it beats these on the test set with non-overlapping bootstrap CIs.
- **Metrics:** macro-F1 (primary – classes are imbalanced: 45.6% vs 1.6%), weighted-F1,
  per-class precision/recall, confusion matrix, calibration (expected calibration error) so the
  app's confidence scores mean something; abstain-to-human rate at a chosen confidence threshold.
- **Acceptance criteria (targets, not results):** O2 beats the TF-IDF baseline on macro-F1;
  every division with ≥ 1% of records has recall reported; O4 precision@5 well above a
  random-retrieval baseline; all numbers reproducible from scripts in the repository.

## 6. Data decisions from Phase 3

| Finding | Decision |
|---|---|
| 5 duplicate SIR `id` | use `upa` as key |
| 106 SIR records share narratives | group-aware split |
| 157 of 477 event codes have > 1 title wording | use codes; map titles from the OIICS manual |
| 14 of 45 major groups have < 50 records | level-2 task merges rare groups into "other within division" |
| ITA OIICS columns are `_pred` | weak labels only (confirm in dictionary) |
| ITA case: 1.0% duplicate establishment × case × date | drop duplicates |
| ITA case: incident dates outside the filing year (2022-02 … 2025-08); 28 blank | keep filing year ± 1 month, count the rest |
| 2.0% of 300A rows with implausible hours | excluded from rates |
| ITA establishments are not a random sample (size/industry rules) | rates described as "among ITA reporters", compared with BLS only via OSHA's comparison page |
