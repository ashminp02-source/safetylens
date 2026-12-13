# Five case studies – SafetyLens

Each case uses only outputs of the project (dashboard, `reports/`). They show how the tool would support a
safety professional, and where it must not be trusted. Not a site risk assessment.

---

## Case 1 – Replacing a conveyor belt: the lockout/tagout gap (HIRA assistant)

**Situation.** A cement plant team prepares a JSA for "Replacing the belt on a clinker conveyor".

**What the tool returned** (hybrid search, 50 most similar severe-injury reports, dashboard run by the author):
- Event types: contact with objects and equipment 98%.
- Injuries: amputations 54% (+ 8% amputations with bone loss); 70% of the reports record an amputation,
  42% a hospitalisation.
- Body parts: fingertips 28%, fingers 20% + 14%. Main source: belt conveyors 48%.
- Top incidents: "replacing a belt… fingers caught after testing the belt… amputated"; "replacing a belt on a
  conveyor when a coworker energised the conveyor… hand caught between drive chain and sprocket"; "cleaning a
  conveyor belt… running and unguarded"; "replacing a roller belt… the conveyor was running at the time".

**Safety reading.** The pattern is not "belts are sharp" – it is energy that was not isolated: belts tested with
hands near nip points, conveyors started by someone else, maintenance on running equipment. The JSA should
centre on energy isolation (lockout/tagout with personal locks, try-out before work, controlled test runs with
hands clear), guarding of nip points after the job, and communication with control-room operators.

**Value and limit.** The search found incidents in other industries (lumber, warehousing) that a cement team
would not think of. It does not know the plant's isolation procedure or conveyor design – a competent person
turns prompts into controls.

---

## Case 2 – Forklift at the loading dock: when keyword search is not enough (HIRA retrieval)

**Situation.** Warehouse task: "Forklift loading a trailer at the dock".

**What the tool returned.** In the author's run, the top 5 included incidents where the trailer moved away from
the dock while the forklift was entering or inside it – "trailer creep" / premature departure. The TF-IDF
explanation for a related narrative showed "forklift", "trailer pulled", "pulled away", "dock".

**Data context.**
- In SIR, transportation incidents are 43.2% of warehousing severe injuries.
- In ITA everyday cases, warehousing × transportation is only 3,467 cases (0.15 per 200,000 h, smoothed) – but the
  longest absences in warehousing (30.5 days per case) and 7 of the sector's 12 recorded deaths.

**Safety reading.** Low frequency, high severity: the kind of hazard that drops out of a frequency-driven risk
ranking. Controls point to vehicle restraints / wheel chocks, dock-lock interlocks with the driver, trailer
stands and a sign-off before departure.

**Why semantic search matters.** The task words ("loading a trailer") differ from the incident words ("trailer
pulled away", "driver left"). Meaning-based (hybrid) search scored P@5 0.919 vs 0.781 for keyword search on 32 tasks
(AI-judged relevance).

---

## Case 3 – Warehousing overexertion: the biggest lost-time burden (risk matrix)

**Data** (ITA 2023–24, smoothed, 95% CI):
- Warehousing × overexertion: 64,071 cases; **2.85 cases per 200,000 h (2.75–2.98)**; 10.4 days away per case;
  **29.8 days away per 200,000 h (26.9–32.2)** – the highest-risk cell of the whole matrix.
- Overexertion causes 42% of all days away across sectors. It is 30.9% of recordable cases but only 1.6% of severe
  injuries (SIR) – it rarely makes headlines.
- Recorded deaths in overexertion cells: 0.

**Safety reading.** A severe-injury lens alone would miss this; an hours-based rate shows it as the largest
source of lost time. Priorities: manual handling assessment (load weight, frequency, reach, twisting), mechanical
aids (vacuum lifters, adjustable-height conveyors), pick-face design, job rotation, early reporting of strain.

**Limit.** Rates are among ITA reporters (not a random sample of US establishments); mechanism codes are OSHA
predictions.

---

## Case 4 – Transportation: rare, but where people die (risk matrix, deaths view)

**Data** (ITA 2023–24, coded cases):
- Transportation = 39,738 of 1,426,038 coded cases (**2.8%**) but **169 of 368 deaths (46%)**.
- Longest absences: 27.6 days per case in "Other", 30.5 in warehousing; 55.6% of "Other" transportation cases
  involve days away.
- By contrast overexertion: 479,793 cases, 0 deaths.

**Safety reading.** A 5 × 5 built on days away (or on frequency) ranks transportation low – fatal outcomes add no
days away. This mirrors the process-safety lesson that a good lost-time injury rate says nothing about
major-accident risk. The dashboard therefore shows deaths as a separate view, and the report states that both must
be read together. In a plant: in-plant traffic management (segregated walkways, speed limits, reversing controls),
driver fitness and fatigue management, contractor vehicle rules.

**Limit.** Death counts are small per cell, and the outcome coding (`incident_outcome` = 1 for death) was
inferred from the Form 300 column order – to confirm in the data dictionary.

---

## Case 5 – When the model is confidently wrong (model limits)

**Two examples.**
1. *Data drift.* In 2024 OSHA moved animal bites and insect stings from *Violence* to *Contact* (80–109 per year
   coded Violence in 2015–22; 4 in 2024). A model trained on old labels kept predicting Violence: Violence precision
   0.451 on 2024–25. Detected by year-by-year code counts; harmonising labels raised macro-F1 0.860 → 0.894.
2. *A rule the model never learned.* Challenge item X29: "The van collided with a gas tank causing an explosion that
   burned the driver." OIICS gives transportation incidents precedence, so the correct code is Transportation. Both
   models said Fire – with confidence 1.00 (TF-IDF) and 0.97 (DistilBERT). The 0.9 review threshold would not have
   caught it.
   Similarly, with only the first 12 words of a report, DistilBERT still auto-codes 64.7% at 84.4% accuracy.

**Lessons for using AI in safety.**
- High confidence ≠ correct: confidence thresholds catch typical uncertainty, not systematic gaps.
- Coding standards change; models need monitoring for drift and periodic re-validation.
- Keep humans on rule-based edge cases (multi-event sequences, very short reports) and log overrides.
- Report limitations openly; that is what makes the tool trustworthy.
