# Phase 9 – Speed, memory and size

Machine: Windows 10, CPU AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD (12 logical cores), GPU NVIDIA GeForce GTX 1650 Ti, Python 3.11.18, PyTorch 2.14.1+cu126.

Wall-clock times on this machine; other machines will differ. Single = one report at a time (dashboard use); batch = many reports at once (back-office recoding).

| Component | Device | Size on disk | Single: median (p95) | Batch throughput | Peak GPU memory |
|---|---|---|---|---|---|
| Auto-coder TF-IDF + LR | CPU | 6.9 MB | 0.83 ms (1.32) | 14,794 reports/s | – |
| Auto-coder DistilBERT | GPU | 256.1 MB | 8.2 ms (11.2) | 153 reports/s | 530 MB |
| Auto-coder DistilBERT | CPU | 256.1 MB | 33.3 ms (50.2) | 28 reports/s | – |
| HIRA search (tfidf, top 50 of 106,752) | CPU | 39.4 MB | 11.4 ms (12.3) | – | – |
| HIRA search (dense, top 50 of 106,752) | encoder: GPU/CPU | 156.4 MB | 30.7 ms (35.3) | – | – |
| HIRA search (hybrid, top 50 of 106,752) | encoder: GPU/CPU | 156.4 MB | 37.8 ms (40.4) | – | – |

Process memory (RSS): 593 MB after loading data → 2012 MB peak measured (includes the test data frame).
