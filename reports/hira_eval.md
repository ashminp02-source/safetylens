# O4 – HIRA retrieval evaluation (blinded human judgements)

1 of 32 queries fully judged; top-5 per method pooled and judged without method labels (2 = same task & mechanism, 1 = related, 0 = not useful). 95% CIs: bootstrap over queries.

| Method | Precision@5 | nDCG@5 | MRR |
|---|---|---|---|
| tfidf | 1.000 (1.000–1.000) | 0.857 (0.857–0.857) | 1.000 (1.000–1.000) |
| dense | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| hybrid | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |

Paired difference vs TF-IDF (same queries):

- dense: p@5 +0.000 (+0.000 to +0.000); ndcg@5 +0.143 (+0.143 to +0.143); mrr +0.000 (+0.000 to +0.000)
- hybrid: p@5 +0.000 (+0.000 to +0.000); ndcg@5 +0.143 (+0.143 to +0.143); mrr +0.000 (+0.000 to +0.000)

Caveats: one judge (the author); pooled judgements (documents no method retrieved are unjudged); queries are hand-written task descriptions (see data/hira_queries.csv), not sampled from real HIRA worksheets.