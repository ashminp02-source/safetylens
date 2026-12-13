"""Phase 9: rebuild every result from the raw OSHA files, in order, then check the headline numbers.

Steps (raw files must be in data/raw/, see data/README.md):
  prepare, data_quality, baseline_original, baseline_harmonised_noweight, baseline_harmonised,
  error_analysis, [distilbert – only with --with-bert-training, ~2 h 45 min on a GTX 1650 Ti],
  compare_models, transfer_ita, risk_matrix, hira_index, hira_score, robustness, benchmark, tests

Usage:
  python scripts/reproduce.py --list
  python scripts/reproduce.py                     # all steps except DistilBERT training
  python scripts/reproduce.py --from risk_matrix  # resume
  python scripts/reproduce.py --only robustness benchmark
  python scripts/reproduce.py --skip-bert         # no PyTorch/GPU: DistilBERT parts skipped
  python scripts/reproduce.py --check             # only compare reports/*.json with docs/expected_results.json
Writes reports/reproduce_log.json (step, command, seconds, exit code) and prints the check table.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from safetylens.results_check import run_checks  # noqa: E402

PY = sys.executable
HARM = ["--label", "label_h", "--c-grid", "2", "8", "32", "64"]


def steps(skip_bert: bool, train_bert: bool) -> list[tuple[str, list[str]]]:
    s = [("prepare", ["scripts/prepare_data.py"]),
         ("data_quality", ["scripts/data_quality.py"]),
         ("baseline_original", ["scripts/train_baseline.py"]),
         ("baseline_harmonised_noweight", ["scripts/train_baseline.py", *HARM, "--class-weight", "none",
                                           "--tag", "harmonised_noweight"]),
         ("baseline_harmonised", ["scripts/train_baseline.py", *HARM, "--tag", "harmonised"]),
         ("error_analysis", ["scripts/error_analysis.py"])]
    if train_bert and not skip_bert:
        s.append(("distilbert", ["scripts/train_distilbert.py", "--label", "label_h", "--epochs", "2",
                                 "--tag", "harmonised"]))
    s += [("compare_models", ["scripts/compare_models.py"]),   # uses the saved DistilBERT test probabilities
          ("transfer_ita", ["scripts/transfer_ita.py"] + (["--skip-bert"] if skip_bert else [])),
          ("risk_matrix", ["scripts/risk_matrix.py"]),
          ("hira_index", ["scripts/build_hira_index.py"]),
          ("hira_score", ["scripts/hira_eval.py", "score", "--judge", "llm"]),
          ("robustness", ["scripts/robustness.py"] + (["--skip-bert"] if skip_bert else [])),
          ("benchmark", ["scripts/benchmark.py"] + (["--skip-bert"] if skip_bert else [])),
          ("tests", ["-m", "pytest", "-q"])]
    return s


def check() -> bool:
    rows = run_checks(ROOT / "docs" / "expected_results.json", ROOT / "reports")
    w = max(len(r["what"]) for r in rows)
    print(f"\n{'Result':<{w}}  {'expected':>12}  {'found':>12}  status")
    for r in rows:
        found = "–" if r["found"] is None else (f"{r['found']:.4g}" if isinstance(r["found"], float) else r["found"])
        print(f"{r['what']:<{w}}  {r['value']:>12}  {found!s:>12}  {r['status']}")
    bad = [r for r in rows if r["status"] not in ("ok", "missing")]
    print(f"\n{sum(r['status'] == 'ok' for r in rows)}/{len(rows)} match; {len(bad)} different/broken; "
          f"{sum(r['status'] == 'missing' for r in rows)} report files missing.")
    return not bad


ap = argparse.ArgumentParser()
ap.add_argument("--list", action="store_true")
ap.add_argument("--from", dest="start")
ap.add_argument("--only", nargs="+")
ap.add_argument("--skip-bert", action="store_true", help="no DistilBERT inference (CPU-only machine)")
ap.add_argument("--with-bert-training", action="store_true", help="also retrain DistilBERT (hours on GPU)")
ap.add_argument("--check", action="store_true")
ap.add_argument("--keep-going", action="store_true", help="continue after a failed step")
args = ap.parse_args()

plan = steps(args.skip_bert, args.with_bert_training)
names = [n for n, _ in plan]
if args.list:
    for n, cmd in plan:
        print(f"{n:<30} python {' '.join(cmd)}")
    sys.exit(0)
if args.check:
    sys.exit(0 if check() else 1)
if args.only:
    unknown = set(args.only) - set(names)
    if unknown:
        sys.exit(f"unknown step(s) {sorted(unknown)}; see --list")
    plan = [p for p in plan if p[0] in args.only]
elif args.start:
    if args.start not in names:
        sys.exit(f"unknown step {args.start}; see --list")
    plan = plan[names.index(args.start):]

log = []
for n, cmd in plan:
    print(f"\n=== {n}: python {' '.join(cmd)}", flush=True)
    t0 = time.time()
    rc = subprocess.call([PY, *cmd], cwd=ROOT)
    log.append({"step": n, "command": " ".join(cmd), "seconds": round(time.time() - t0, 1), "exit_code": rc})
    (ROOT / "reports" / "reproduce_log.json").write_text(json.dumps(log, indent=2))
    if rc != 0:
        print(f"!!! step {n} failed (exit {rc})")
        if not args.keep_going:
            break
ok = check()
print("\nStep times:", ", ".join(f"{x['step']} {x['seconds']:.0f}s" for x in log))
sys.exit(0 if ok and all(x["exit_code"] == 0 for x in log) else 1)
