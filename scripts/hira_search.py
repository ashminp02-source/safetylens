"""O4 demo: search past severe-injury reports for a task description and print a HIRA starter.

Usage:
  python scripts/hira_search.py "replacing a conveyor belt at the clinker cooler"
  python scripts/hira_search.py "forklift loading trailer at dock" --method tfidf --sector "Warehousing & storage"
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from safetylens.hira import load_retriever  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("query")
ap.add_argument("--method", default="hybrid", choices=["tfidf", "dense", "hybrid"])
ap.add_argument("--sector", default=None)
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--summary-k", type=int, default=50, help="hits used for the HIRA summary")
ap.add_argument("--tag", default="")
args = ap.parse_args()

r = load_retriever(args.tag, dense=args.method != "tfidf")
hits = r.search(args.query, args.method, k=args.summary_k, sector=args.sector)
print(f"Query: {args.query}\nMethod: {args.method}" + (f" | sector: {args.sector}" if args.sector else ""))
for i, h in enumerate(hits.head(args.k).itertuples(), 1):
    print(f"\n[{i}] {h.year:.0f} | {h.sector} | {h.event_name} | {h.nature_title} – {h.part_title}\n    {h.text[:400]}")
print("\nHIRA starter (top", len(hits), "similar reports):")
summary = r.summarise(hits)
summary.pop("examples")
print(json.dumps(summary, indent=2))
print("\nThis lists past incidents for similar work as prompts for hazard identification;"
      " it is not a risk assessment.")
