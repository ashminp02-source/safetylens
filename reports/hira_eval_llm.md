# O4 – HIRA retrieval evaluation (AI-assisted judgements (Claude) – not human-validated)

32 of 32 queries fully judged; top-5 per method pooled and judged without method labels (2 = same task & mechanism, 1 = related, 0 = not useful). 95% CIs: bootstrap over queries.

| Method | Precision@5 | nDCG@5 | MRR |
|---|---|---|---|
| tfidf | 0.781 (0.675–0.875) | 0.593 (0.491–0.689) | 0.867 (0.773–0.948) |
| dense | 0.894 (0.812–0.956) | 0.760 (0.677–0.836) | 0.953 (0.875–1.000) |
| hybrid | 0.919 (0.856–0.969) | 0.754 (0.693–0.810) | 0.964 (0.911–1.000) |

Paired difference vs TF-IDF (same queries):

- dense: p@5 +0.112 (+0.019 to +0.213); ndcg@5 +0.167 (+0.052 to +0.287); mrr +0.086 (-0.026 to +0.198)
- hybrid: p@5 +0.138 (+0.050 to +0.237); ndcg@5 +0.162 (+0.082 to +0.245); mrr +0.096 (+0.021 to +0.185)

## Agreement of AI labels with human labels (n = 64 rows judged by both, hira_validation.csv)

- Exact agreement 40.6%; within one grade 85.9%; relevant (≥1) vs not 85.9%; linear-weighted κ = 0.00.
- Mean grade: human 2.00, AI 1.27.
- Confusion (rows = human 0/1/2, cols = AI 0/1/2): [[0, 0, 0], [0, 0, 0], [9, 29, 26]]
- The AI judge saw only the query and narrative text (not the method mapping, not the human labels).
- **The human labels gave the same grade to every row, so they do not discriminate and cannot validate the AI labels.** The AI-judged results above are therefore unvalidated.

Caveats: a single AI judge, not validated by a discriminating human judgement (see above); pooled judgements (documents no method retrieved are unjudged); queries are task descriptions drafted with AI assistance and reviewed by the author (data/hira_queries.csv), not sampled from real HIRA worksheets.