# Interview questions and answers – SafetyLens

Answers use only results in `reports/`. Say them in your own words; the numbers are what matter.

## A. The project in general

**1. Explain your project in one minute.**
Safety teams code incident reports by hand, list hazards for a HIRA from memory, and score risk by judgement.
I used open OSHA data – 106,827 severe-injury reports and 1.58 million recordable cases – to build three things:
an NLP model that codes a narrative into one of 7 standard injury mechanisms (macro-F1 0.92 on future years),
a search tool that finds similar past incidents for a HIRA task, and a risk matrix computed from hours worked
instead of judgement. It is an academic prototype, validated offline, with a Streamlit dashboard.

**2. Why OSHA data and not Indian data?**
I needed open, record-level data with narratives and expert codes. I did not find an open record-level Indian
dataset. OSHA's is public and coded by OSHA with the OIICS system. The methods transfer; the numbers are US-only,
and I tested only a vocabulary proxy for Indian English, not real Indian reports.

**3. What is OIICS?**
The Occupational Injury and Illness Classification System used by the US Bureau of Labor Statistics. Event/
exposure describes how the injury happened; its 7 divisions are violence, transportation, fires/explosions,
falls, exposure to harmful substances/environments, contact with objects/equipment, and overexertion.

**4. What was the hardest part?**
Not the model – the data. Halfway through I saw the violence class collapse in the test years. Year-by-year
code counts showed OSHA moved animal bites and stings from Violence to Contact in 2024: 80–109 per year coded
Violence before, 4 in 2024. Harmonising the labels added 0.034 macro-F1, more than half the later gain from
deep learning.

## B. Machine learning

**5. Why macro-F1 and not accuracy?**
Classes are very unequal – contact is about 45% of reports, violence about 1.3%. A model can reach high accuracy
by ignoring rare classes. Macro-F1 averages F1 over classes equally, so rare mechanisms count as much as common ones.

**6. How did you split the data, and why?**
By time: train up to 2022, validate on 2023, test once on 2024–25. In use, a model always codes future reports, so
a random split would overstate performance. The time split exposed both drift (validation 0.917 vs test 0.860 for
the first TF-IDF model) and the coding change.

**7. Why start with TF-IDF and keyword rules?**
To know what "good" means. Keyword rules (0.570) are what a safety officer could write by hand; TF-IDF + logistic
regression (0.894) is fast, explainable and runs on any PC. DistilBERT had to beat both with statistical evidence.

**8. How do you know DistilBERT is really better?**
Same test reports, paired tests. Paired bootstrap Δ macro-F1 = +0.026 (95% CI +0.019 to +0.032). McNemar: 529 reports
only DistilBERT got right vs 240 only TF-IDF got right, p = 7.6 × 10⁻²⁶.

**9. What is calibration and why does it matter here?**
Whether 90% confidence means right 90% of the time. I measured expected calibration error (0.022 for DistilBERT).
It matters because the review rule relies on confidence: below 0.9 the report goes to a human.

**10. How does your human-in-the-loop rule work?**
If confidence ≥ 0.9 the code is accepted, otherwise a human codes it. On the test set DistilBERT auto-codes 93.3%
at 97.8% accuracy. I also tried "accept only when both models agree"; at equal workload it was no better
(96.9% vs 97.2%), so I kept the simpler rule.

**11. Where does the model still fail?**
(a) Transportation vs contact – narratives with both a vehicle and an object (176 → 182 errors, unchanged).
(b) Very short reports: with 12 words macro-F1 drops to 0.53 but the model still auto-codes 65% at only 84% accuracy –
confidence does not fall enough. I would add a minimum-length rule. (c) Coding rules: a van hitting a gas tank that
explodes is Transportation under OIICS precedence; both models said Fire with near-100% confidence.

**12. Did you check robustness?**
Yes, on 5,000 test reports: typos in 15% of words cost ≤ 0.022 macro-F1; swapping to British/Indian words (lorry,
dumper, spanner) cost TF-IDF 0.018 and DistilBERT nothing; truncation was the real weakness. Plus a 30-item
challenge set (Indian plant situations, negations, short reports): 28/30 for both.

**13. How well does it work on everyday (non-severe) cases?**
Moderately. On 1.44 million ITA cases, agreement with OSHA's predicted codes is κ 0.742 (80.8%). It misses
needlesticks and repetitive-motion injuries, which are rare in severe-injury data. I report it as not validated
for that use.

**14. Why is that agreement and not accuracy?**
ITA codes are OSHA's own machine predictions, not verified expert codes. Some disagreement is error in the
reference – I found a trip-and-fall carrying an animal code.

**15. How did you explain the predictions?**
For TF-IDF the dashboard shows the words pushing towards the chosen class (weight × coefficient): for a forklift
dock narrative, "forklift", "trailer pulled", "dock". DistilBERT gives confidence only, which is one reason TF-IDF
stays in the tool.

## C. HIRA assistant and retrieval

**16. How does the HIRA assistant work?**
You type a task, e.g. "replacing the belt on a clinker conveyor". It searches 106,752 incidents by meaning
(sentence embeddings) and by keywords, fuses the rankings, and summarises the top 50: 98% contact with
equipment, 70% amputations, conveyor belts the main source – mostly fingers caught while the belt was running or
was switched on by a coworker. That points the team at lockout/tagout. It gives prompts, not a risk assessment.

**17. How did you evaluate retrieval?**
32 industrial tasks, top 5 from each method pooled and judged blind to method. Hybrid precision@5 0.919 vs 0.781 for
keyword search (paired Δ +0.138, CI +0.050 to +0.237).

**18. Who judged relevance? Can you trust it?**
An AI judge (Claude), blind to the method. I tried to validate it with my own labels, but they gave almost every
item the top grade – including unrelated incidents – so they could not discriminate. I set them aside rather than
change them, and I report the HIRA numbers as AI-judged, not human-validated. A proper panel study is the next step.

## D. Safety and risk

**19. How is your risk matrix different from a normal 5 × 5?**
Likelihood is measured – cases per 200,000 hours worked (the OSHA incidence-rate base) – and severity is days away
per case, for each sector × mechanism, from 1.55 million cases. Small cells are smoothed (empirical Bayes) and every
value has a bootstrap CI. Levels are quintiles relative to these data, not an absolute scale.

**20. What did the risk matrix show?**
Overexertion causes 42% of all days away; the top cell is warehousing × overexertion (29.8 days away per 200,000 h).
Construction falls are the most severe common cell (26.1 days per case). Transportation is 2.8% of cases but 46% of deaths.

**21. What is the main weakness of a days-away risk score?**
Deaths add no days away, so fatal, rare hazards rank low. That is the same trap as judging process safety by lost-time
injury rates. I show deaths as a separate view and say both must be read together.

**22. Why smoothing?**
A small cell, e.g. 11 transportation cases in chemical manufacturing, gives an unstable rate. Empirical-Bayes
shrinkage pulls it towards the overall rate in proportion to how little data it has; cells under 30 cases are
flagged and not levelled.

**23. How would you use this in an Indian plant?**
As a support tool: code the plant's own incident and near-miss reports (after validating on a labelled sample of
them), use the HIRA assistant as a hazard prompt list during JSA meetings, and compute rates from the plant's own
man-hours. Under the Factories Act / OSH Code and ISO 45001-style systems, a competent person still does the
assessment. I have not tested it on Indian data.

**24. What would you need before real deployment?**
Validation on the target plant's reports with verified labels, a minimum-length rule, override logging and
periodic monitoring for drift (the 2024 coding change shows why), a human relevance study for retrieval, and
management-of-change around any automated coding.

## E. Honesty and judgement

**25. What would you do differently?**
Confirm label provenance in the data dictionaries first, plan the human relevance study with clearer grading
instructions and a second judge, and start the error review earlier.

**26. Did AI tools help you build this?**
Answer openly and accurately – adjust this to what is true for you. The record shows: an AI coding assistant
helped write code and drafts, and an AI judge labelled retrieval relevance; both are stated in the report.
Point to what you checked and decided yourself (for example the review of outputs, the decision to discard
non-discriminating labels rather than alter them, the safety interpretation), and that every number is
reproducible from the scripts.

**27. What does "validated offline" mean in your project?**
Measured on held-out historical data against OSHA's codes. It does not mean deployed, tested in a plant, or shown to
reduce incidents.
