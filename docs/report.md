# SafetyLens – AI-assisted incident coding, hazard identification support and data-derived risk prioritisation from open OSHA records

**Project report (academic prototype).** M.Tech, Safety Engineering & Analytics, IIT Kharagpur.

Live demo (lite version): https://safetylens-demo.streamlit.app

> **Status statement.** SafetyLens is an academic prototype, validated offline against OSHA's own codes.
> It is not deployed in any plant, is not certified, and claims no compliance with any standard
> (ISO 45001, IS 14489 or other). It does not replace a competent person's hazard identification or risk
> assessment. All numbers in this report come from scripts in the repository and can be re-checked with
> `python scripts/reproduce.py --check` (16 headline numbers, all matching at the time of writing).

---

## 1. Problem

Hazard identification and risk assessment (HIRA/JSA) and incident analysis depend on three manual steps:

1. listing hazards for a task from the experience of the people in the room;
2. scoring likelihood and severity by judgement;
3. coding free-text incident reports into standard mechanisms so trends become visible.

Each step is inconsistent between teams. Large public incident records exist, but practitioners cannot use
them in raw form. The data also show why judgement-based scoring misleads: overexertion is 30.9% of all
recordable cases but 1.6% of severe injuries, while contact with objects and equipment is 27.5% of
recordable cases but 45.6% of severe injuries (§3). Frequent and severe are different things.

**Problem statement.** Build and validate a prototype that (i) codes incident narratives into OIICS event
divisions, (ii) retrieves similar real incidents for a HIRA task description, and (iii) derives a
likelihood × severity matrix from hours-worked data instead of judgement – and measure honestly where each
part works and where it fails.

## 2. Objectives and what was delivered

| # | Objective | Status |
|---|---|---|
| O1 | Reproducible cleaning pipeline, every exclusion counted | Done |
| O2 | Auto-code narratives into 7 OIICS event divisions | Done – TF-IDF + LR and DistilBERT, time-split test |
| O3 | Check transfer to everyday (non-severe) recordables | Done – agreement with OSHA predicted codes |
| O4 | Similar-incident retrieval for HIRA tasks | Done – evaluated with AI-judged relevance (human validation failed, §6.4) |
| O5 | Data-derived risk matrix, sector × mechanism | Done – 8 sectors × 7 mechanisms with CIs |
| O6 | Prototype application | Done – Streamlit dashboard, 9 tabs; lite version online |
| O7 | PPE detection (add-on) | **Not built** |

Acceptance criteria were fixed before modelling (docs/phase2_problem_statement.md §5): O2 must beat the
TF-IDF baseline on macro-F1, recall reported for every division with ≥ 1% of records, O4 precision@5 well
above random, all numbers reproducible. All four were met; for O4 the "well above random" check rests on
AI-judged labels.

## 3. Data (all open)

| Source | Content | Size used |
|---|---|---|
| OSHA Severe Injury Reports (SIR), Jan 2015 – Dec 2025 | Employer reports of amputations, in-patient hospitalisations, eye losses; narrative + OSHA-assigned OIICS codes | 106,827 raw → 105,995 after excluding 832 nonclassifiable |
| OSHA ITA Form 300/301 case detail, 2023–24 filings | Recordable cases with narratives and OSHA **predicted** OIICS codes (`_pred`), days away, outcome | 1,579,583 raw |
| OSHA ITA Form 300A summaries, 2023–24 | Establishment hours worked and recordable totals | 792,854 establishment-years |

Data decisions (full list in the problem statement §6): `upa` as SIR key (5 duplicate `id`s); identical
narratives kept in one split; codes, not titles (157 of 477 event codes have more than one title wording);
ITA duplicates and implausible hours excluded and counted.

**Discovered during modelling – an OSHA coding change.** Narratives about animal bites and insect stings
were coded *Violence and other injuries by persons or animals* (OIICS major group 13) 80–109 times per year
in 2015–22, 71 times in 2023, then **4 in 2024 and 3 in 2025**; over the same years the same narratives moved
to *Contact with objects and equipment* (43 → 122 → 158). The test period (2024–25) uses the new convention.
All models were therefore trained on harmonised labels (major group 13 → division 6 for every year); results
on the original labels are reported alongside.

## 4. Methods

### 4.1 Auto-coder (O2)
- Target: 7 OIICS event divisions (nonclassifiable excluded and reported).
- Split by time to mimic real use: train ≤ 2022 (78,575), validation 2023 (8,887), **test 2024–25
  (18,533), used once**.
- Baselines: majority class; keyword rules a safety officer could write; TF-IDF (1–2-grams) + logistic
  regression with C chosen on 2023 only.
- Model: DistilBERT (distilbert-base-uncased) fine-tuned 2 epochs, fp16, max length 128, on a 4 GB
  GTX 1650 Ti; epoch chosen on validation.
- Metrics: macro-F1 (primary – classes range from 1.3% to 45%) with bootstrap 95% CIs, accuracy,
  per-class precision/recall, expected calibration error (ECE), auto-code share and accuracy at a 0.9
  confidence threshold (below it → human coder). Paired comparison: paired bootstrap of Δ macro-F1 and
  McNemar's exact test.

### 4.2 Transfer to everyday recordables (O3)
The SIR-trained coders were applied to 1,437,368 ITA narratives (excluded: 120,941 without a predicted
code, 14,388 empty, 6,823 duplicates, 63 identical to SIR training text). The reference is OSHA's own
machine-predicted code, so the result is **agreement (Cohen's κ), not accuracy**.

### 4.3 HIRA retrieval (O4)
- Corpus: 106,752 de-duplicated SIR narratives with their codes and outcome flags.
- Retrievers: TF-IDF; dense (all-MiniLM-L6-v2 sentence embeddings, FAISS inner product); hybrid
  (reciprocal rank fusion, k = 60).
- Output: the most similar past incidents plus a summary of their event types, injuries, body parts,
  sources, hospitalisation and amputation shares – prompts for the HIRA team, not a risk assessment.
- Evaluation: 32 industrial task descriptions (cement, steel, fabricated metal, motor vehicles, chemical,
  warehousing, construction; drafted with AI assistance, reviewed by the author). Top 5 of each method pooled,
  shuffled and judged blind to method (2 = same task and mechanism, 1 = related, 0 = not useful).
  Precision@5 (grade ≥ 1), nDCG@5, MRR; bootstrap CIs over queries.

### 4.4 Data-derived risk matrix (O5)
- Unit: establishment-year in ITA case detail, joined to hours worked. 1,548,250 cases used
  (15,944 duplicates, 13,884 with implausible hours, 1,505 with incident year ≠ data year excluded).
- Likelihood = cases per 200,000 hours (the OSHA incidence-rate base); severity = days away per case
  (capped at 180, the OSHA recording cap); risk = days away per 200,000 hours.
- Mechanism = harmonised division of OSHA's predicted event code; 7.9% of cases have none and stay in the
  hours but not in any cell.
- Small cells are shrunk towards the pooled value: empirical-Bayes gamma–Poisson for rates, credibility
  weighting (k = 30 cases) for severity. 95% CIs by establishment bootstrap. Cells with < 30 cases flagged,
  not levelled. 5 × 5 levels = quintiles across cells (relative to these data, not an absolute scale).
- Checks: case detail holds 94.0% of the 300A recordables of the 101,130 matched establishment-years;
  zero-case establishments (missing from the denominator) hold only 1.6% of hours.

### 4.5 Application (O6)
Streamlit dashboard: Overview, Incident Auto-Coder (both models, word-level explanation for TF-IDF, review
flag below 0.9), Risk Matrix (heatmap with metric switch, likelihood–severity scatter, table with CIs),
Your Reports (upload a CSV/Excel of one's own reports to code and search them, in memory only), HIRA Assistant,
Model Performance, Incident Explorer, PPE (placeholder), About & Limitations.

Lite online version (Streamlit Community Cloud, free tier): https://safetylens-demo.streamlit.app – TF-IDF
auto-coder, keyword HIRA search, risk matrix, Your Reports and all result tables. DistilBERT and semantic search
need PyTorch and larger files and run only in the full local version. The online demo is a demonstration of the
prototype, not a deployment in any workplace.

## 5. Results

### 5.1 Auto-coder – test set 2024–25 (n = 18,533)

| Model | Macro-F1 (95% CI) | Accuracy | ECE | Auto-coded at conf ≥ 0.9 (accuracy) |
|---|---|---|---|---|
| Majority class | 0.088 | 0.449 | – | – |
| Keyword rules | 0.570 (0.556–0.583) | 0.703 | – | – |
| TF-IDF + LR, original labels | 0.860 (0.850–0.869) | 0.928 | 0.013 | 79.5% (97.4%) |
| TF-IDF + LR, harmonised labels | 0.894 (0.885–0.902) | 0.939 | 0.020 | 87.6% (97.6%) |
| **DistilBERT, harmonised labels** | **0.920 (0.912–0.928)** | **0.955** | 0.022 | **93.3% (97.8%)** |

- Label harmonisation alone: +0.034 macro-F1 for TF-IDF; Violence precision 0.451 → 0.754.
- DistilBERT vs TF-IDF (paired): Δ macro-F1 +0.026 (95% CI +0.019 to +0.032); McNemar 529 reports only
  DistilBERT gets right vs 240 only TF-IDF, p = 7.6 × 10⁻²⁶. Errors 1,129 → 840.
- Largest per-class gains on rare classes: transportation 0.835 → 0.867, overexertion 0.847 → 0.894.
- Main residual error: transportation coded as contact (176 → 182, unchanged) – narratives involving both a
  vehicle and an object.
- Per sector: construction 0.846 → 0.885; chemical 0.899 → 0.972; cement & concrete weakest
  (0.749 → 0.755, n = 156, wide uncertainty).
- Human-review design: an "auto-code only when both models agree" rule (96.9% accuracy at 4.4% sent to a
  human) was no better than DistilBERT's own confidence at the same workload (97.2%) → single-model rule kept.
- Cost: DistilBERT took 2 h 43 min to train on the laptop GPU; TF-IDF minutes on CPU.

### 5.2 Transfer to everyday recordables

| Coder / text | n | Cohen's κ (95% CI) | Agreement |
|---|---|---|---|
| TF-IDF, "what happened", all cases | 1,437,368 | 0.684 (0.683–0.685) | 76.3% |
| TF-IDF, + "before incident" + "object" fields (sample) | 50,000 | 0.726 | 79.3% |
| DistilBERT, "what happened" (sample) | 50,000 | 0.733 | 80.2% |
| **DistilBERT, all three fields (sample)** | 50,000 | **0.742 (0.738–0.747)** | **80.8%** |

Clearly lower than in-domain, as expected: severe injuries are a different population. Systematic gaps:
Exposure recall 0.53 (needlesticks, almost absent from SIR, read as "struck by object") and Overexertion
recall 0.79 (repetitive-motion hand injuries). Some disagreement is reference noise (a trip-and-fall carrying
an animal code). Confidence remains useful: 78.2% of cases have confidence ≥ 0.9 with 88.6% agreement;
below 0.5 (4.0% of cases) agreement is 31.1%. **Conclusion: not validated for everyday recordables**; it
would need verified ITA-type training labels.

### 5.3 HIRA retrieval (AI-judged relevance, 32 queries – not human-validated)

| Method | Precision@5 (95% CI) | nDCG@5 | MRR |
|---|---|---|---|
| TF-IDF | 0.781 (0.675–0.875) | 0.593 | 0.867 |
| Dense | 0.894 (0.812–0.956) | 0.760 | 0.953 |
| **Hybrid** | **0.919 (0.856–0.969)** | 0.754 | **0.964** |

Hybrid vs TF-IDF, paired over queries: P@5 +0.138 (+0.050 to +0.237), nDCG@5 +0.162 (+0.082 to +0.245).
Meaning-based search finds incidents described in different words (e.g. "trailer creep" for a forklift
dock task). See §6.4 for why these numbers are AI-judged.

### 5.4 Risk matrix (ITA case detail 2023–24)

- Share of all days away: overexertion 42%, falls 25%, contact 20%, transportation 6%.
- Highest risk cell: **warehousing × overexertion** – 2.85 cases per 200,000 h (2.75–2.98), 10.4 days
  per case, 29.8 days away per 200,000 h (26.9–32.2).
- Highest severity among common cells: **construction × falls** – 26.1 days per case, 9 deaths.
- Metals, fabricated metal and cement × contact: most frequent (≈ 2 cases per 200,000 h) but short
  absences (6–7 days per case).
- **Transportation: 2.8% of coded cases but 169 of 368 deaths (46%)**, with the longest absences (27.6 days per
  case in "Other", 30.5 in warehousing). A matrix built on days away under-ranks fatal, low-frequency
  hazards, so deaths are shown as a separate view – the same lesson as process safety vs personal safety.
- Quintile levels compress differences (primary metals × contact is L5 × S1 = 5 but 9th by days-away rate);
  the continuous rate is the better ranking, the 5 × 5 view is for communication.

### 5.5 Robustness (5,000 test reports re-scored after realistic changes)

| Change | TF-IDF macro-F1 (Δ) | DistilBERT macro-F1 (Δ) |
|---|---|---|
| Clean | 0.896 | 0.916 |
| Typos in 15% of words | 0.875 (−0.022) | 0.901 (−0.015) |
| British/Indian vocabulary | 0.878 (−0.018) | 0.917 (+0.000) |
| Only the first 12 words | 0.509 (−0.387) | 0.532 (−0.384) |

- Both models tolerate typos. DistilBERT is unaffected by the vocabulary swap; TF-IDF drops because unseen
  words carry no weight. (Most reports changed through "employee" → "worker", so this mostly tests that swap.)
- **Short reports are the weakness, and confidence does not fall enough:** at ≥ 0.9 confidence DistilBERT
  still auto-codes 64.7% of 12-word reports, at 84.4% accuracy (97.8% on full text). A minimum-length rule
  for automatic coding is recommended (not implemented or validated).
- Challenge set (30 hand-written narratives; expected codes drafted with AI assistance, reviewed by the
  author): both models 28/30. Both confidently miss X29 – a van hits a gas tank and the explosion burns the
  driver – coding it Fire (confidence 1.00 / 0.97) although OIICS gives transportation precedence. The
  models learn surface cues, not coding rules.

### 5.6 Speed (author's laptop: Windows 10, 12-thread AMD CPU, GTX 1650 Ti)

| Component | One report | Batch |
|---|---|---|
| TF-IDF auto-coder (6.9 MB) | 0.8 ms | 14,794 reports/s |
| DistilBERT, GPU (256 MB; 530 MB GPU memory) | 8.2 ms | 153 reports/s |
| DistilBERT, CPU only | 33.3 ms | 28 reports/s |
| HIRA search over 106,752 reports (TF-IDF / dense / hybrid) | 11 / 31 / 38 ms | – |

Peak process memory 2.0 GB (with test data and HIRA corpus loaded). Interactive use without a GPU is
feasible on these measurements; it has not been tested on a plant PC.

## 6. Limitations

1. **Labels are OSHA's, not independently verified.** SIR codes are assigned by OSHA; ITA codes are OSHA's
   own predictions (provenance of the `_pred` columns and the meaning of `incident_outcome` were taken from the
   column order and still need confirming in the data dictionaries).
2. **Severe injuries only for training.** Performance on everyday recordables is lower (κ 0.74) and not
   validated.
3. **US data, US industry mix.** No open record-level Indian dataset was found; transfer to Indian plants is
   untested. The vocabulary test is a proxy, not evidence.
4. **HIRA evaluation is AI-judged.** A human validation was attempted twice: the first 41 labels and the
   64-row validation set gave almost every item (64 of 64 in the validation set) the top grade, including
   clearly unrelated incidents, so they could not discriminate and were set aside (archived unchanged). The
   AI judge saw only query and narrative text, blind to method. Queries were drafted with AI assistance and
   are not taken from real HIRA worksheets.
5. **Risk matrix.** Denominator limited to establishments with ≥ 1 case (bias sized at 1.6% of hours);
   mechanism from predicted codes; days away under-ranks fatal hazards; "Other" pools all non-target
   industries; ITA reporters are not a random sample of US establishments.
6. **Short reports** are coded with misplaced confidence (§5.5).
7. **Open review items:** manual verdicts on the 90-row error sample and the 200-row ITA disagreement sample
   were not completed; the PPE module (O7) was not built.

## 7. Ethics and responsible use

- Public, de-identified government data; no personal data collected. Narratives can contain sensitive
  details of real injuries and are shown only as evidence for hazard identification.
- The tool supports, never replaces, a competent person: every HIRA output carries that statement, and
  low-confidence codes are routed to a human.
- Risk of misuse: automated coding could be used to down-code incidents. Keeping the human-review threshold,
  showing confidence and explanations, and logging overrides would be necessary before any real use.

## 8. Conclusions

- A fine-tuned DistilBERT codes OSHA severe-injury narratives at macro-F1 0.920 on future years, measurably
  better than TF-IDF (+0.026, p < 10⁻²⁵) and far better than keyword rules (0.570); at a 0.9 confidence
  threshold 93% of reports could be auto-coded at 97.8% accuracy, leaving 7% for a human.
- Careful data checks mattered as much as the model: finding OSHA's 2024 animal-coding change was worth
  +0.034 macro-F1 before any deep learning.
- The coder transfers only moderately to everyday reports (κ 0.74) and is over-confident on very short
  reports – both stated as limits, not hidden.
- Meaning-based retrieval surfaces relevant past incidents for HIRA tasks (hybrid P@5 0.92, AI-judged).
- Data-derived rates reproduce what safety practice knows – overexertion dominates lost time, transport
  dominates deaths – and show that a single risk number hides fatal, rare hazards.

**Next steps:** confirm label provenance in the data dictionaries; a discriminating human (or panel)
relevance study for HIRA retrieval; verified labels for everyday reports; a minimum-length rule for
automatic coding; a pilot on Indian plant incident reports with permission; the PPE module.

## Reproducing the results
```bash
python scripts/reproduce.py --list      # steps
python scripts/reproduce.py             # all steps from data/raw (DistilBERT training only with --with-bert-training)
python scripts/reproduce.py --check     # compare reports with docs/expected_results.json
```
Detailed per-phase record: `docs/phase_log.md`. Reports: `reports/*.md`.
