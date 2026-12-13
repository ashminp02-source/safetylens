# 5-minute demo script – SafetyLens dashboard

**Before the interview:** `conda activate safetylens`, `python -m streamlit run app/streamlit_app.py`, open the
browser tab, close other heavy apps. If the GPU is not available DistilBERT runs on CPU (≈ 33 ms per report) –
fine for a demo. Keep `docs/report.md` open in another tab as a backup.

| Time | Tab | What to do | What to say |
|---|---|---|---|
| 0:00–0:30 | Overview | Point at the headline numbers and the disclaimer | "Academic prototype on open OSHA data: 106,827 severe-injury reports and 1.58 M recordable cases. Validated offline against OSHA's codes – not deployed, not certified." |
| 0:30–1:45 | Incident Auto-Coder | Use the forklift / trailer-pulled-away narrative you tested in Phase 8 (both models: Transportation, 1.00 / 0.98). Tick DistilBERT. Rehearse with the exact text beforehand. | "Both models say Transportation with high confidence. The table shows why – 'forklift', 'trailer pulled', 'dock'. Above 0.9 confidence it would be auto-coded; on the test years that is 93% of reports at 97.8% accuracy. The rest go to a person." |
| | | Then paste: *"Worker hurt his back."* | "Short reports are the known weakness: with only 12 words macro-F1 drops to about 0.53, and confidence doesn't fall enough – so I recommend a minimum-length rule." (Show whatever the flag says; do not predict it.) |
| 1:45–3:00 | HIRA Assistant | Type *"Replacing the belt on a clinker conveyor"*, method hybrid | "It searches 106,752 incidents by meaning. 98% contact with equipment, 70% amputations, belt conveyors the main source. The top incidents are belts tested by hand or started by a coworker – the gap is lockout/tagout. It gives prompts for the JSA; the competent person decides the controls." |
| 3:00–4:15 | Risk Matrix | Show default (days away per 200k h), then switch to **Deaths (count)** | "Likelihood from hours worked, severity from days away, smoothed with CIs. Warehousing overexertion is the biggest lost-time burden. Now deaths: transportation is 2.8% of cases but 46% of deaths – a days-away matrix hides it, so I show both." |
| 4:15–4:50 | Model Performance | Scroll: model table → robustness table | "Keyword rules 0.57, TF-IDF 0.89, DistilBERT 0.92 – the gain is significant in a paired test. I also stress-tested typos, Indian-English words and short reports." |
| 4:50–5:00 | About & Limitations | Show the list | "Every limitation is stated: OSHA labels, US data, AI-judged retrieval. Everything reproduces with one command." |

## Likely follow-up questions during the demo
- *"Why does it say Transportation and not Contact?"* → OIICS: a powered industrial vehicle in motion → transportation.
- *"Can I try my own?"* → Let them type; if it is wrong, say so and point at the confidence and the review flag.
- *"Is this used in a company?"* → "No. It is an academic prototype validated on historical data. Next steps would be
  validation on a plant's own reports with verified labels."

## If something breaks
- Model files missing → the tab shows which script to run; switch to the Model Performance tab (reads committed reports).
- HIRA dense search fails (no internet for the encoder the first time) → choose method **tfidf**; it is offline.
