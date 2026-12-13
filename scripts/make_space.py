"""Package the dashboard for a Hugging Face Space (Docker) and optionally upload it.

Collects the app, the package, the committed reports and the trained artefacts (which are not in Git)
into space_build/, writes a Dockerfile, a Space README and a requirements file pinned to the versions
installed in THIS environment (so the saved scikit-learn model loads exactly as on your laptop).

Usage (in the conda env "safetylens", after all phases have been run):
  python scripts/make_space.py                         # build space_build/ and list what is in it
  hf auth login                                        # once; paste a token with "write" access
  python scripts/make_space.py --push <hf-user>/safetylens
Then open https://huggingface.co/spaces/<hf-user>/safetylens (first build takes ~10 minutes).

The Space is public unless you pass --private. Only OSHA public data, your trained models and the
reports are uploaded – never data/raw/ or anything else.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "space_build"

REQUIRED = ["models/tfidf_lr_event_div_harmonised.joblib", "data/processed/hira_corpus.parquet",
            "models/hira_tfidf.joblib", "reports/risk_matrix_cells.csv"]
OPTIONAL = ["models/distilbert_harmonised", "models/hira_emb.npy", "models/hira_emb.json"]
ALWAYS = ["app", "src", "reports", "LICENSE"]
SKIP_REPORT_SUFFIXES = {".npy"}  # large probability dumps not needed by the app
PACKAGES = ["streamlit", "plotly", "pandas", "numpy", "scipy", "scikit-learn", "joblib", "pyarrow", "openpyxl",
            "transformers", "sentence-transformers", "faiss-cpu", "safetensors", "tokenizers", "huggingface-hub"]

DOCKERFILE = """FROM python:{py}-slim
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH HF_HOME=/home/user/.cache/huggingface
WORKDIR /home/user/app
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && pip install --no-cache-dir -r requirements.txt
{encoder}COPY --chown=user . .
EXPOSE 7860
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port", "7860", "--server.address", "0.0.0.0", \\
     "--server.enableXsrfProtection", "false", "--server.enableCORS", "false", "--browser.gatherUsageStats", "false"]
"""
ENCODER = ('RUN python -c "from sentence_transformers import SentenceTransformer; '
           'SentenceTransformer(\'sentence-transformers/all-MiniLM-L6-v2\')"\n')

SPACE_README = """---
title: SafetyLens
emoji: 🦺
colorFrom: blue
colorTo: red
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: AI incident coding, HIRA support, risk matrix (OSHA data)
---

# SafetyLens – academic prototype

Incident auto-coder, HIRA similar-incident search and a data-derived risk matrix built on open OSHA injury
records. Validated offline against OSHA's own codes; **not deployed, not certified, and not a substitute for a
competent person's hazard identification or risk assessment.**

- Auto-coder: DistilBERT macro-F1 0.920 on unseen 2024–25 OSHA severe-injury reports (TF-IDF 0.894).
- HIRA search over 106,752 real incidents (hybrid P@5 0.92, AI-judged relevance – not human-validated).
- Risk matrix from 1.55 M recordable cases and hours worked.
- "Your Reports" tab: upload your own reports (processed in memory only). Do not upload confidential or personal data.

Data: OSHA Severe Injury Reports and Injury Tracking Application data (US public data). Code: MIT licence.
"""


def version(pkg: str) -> str | None:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


def size_mb(p: Path) -> float:
    return (p.stat().st_size if p.is_file() else sum(f.stat().st_size for f in p.rglob("*") if f.is_file())) / 2**20


ap = argparse.ArgumentParser()
ap.add_argument("--push", metavar="USER/SPACE", help="create/update this Hugging Face Space and upload")
ap.add_argument("--private", action="store_true", help="make the Space private")
ap.add_argument("--lite", action="store_true", help="leave out DistilBERT and the dense HIRA index (smaller, faster build)")
args = ap.parse_args()

missing = [f for f in REQUIRED if not (ROOT / f).exists()]
if missing:
    sys.exit("Missing (run the pipeline first): " + ", ".join(missing))

if OUT.exists():
    shutil.rmtree(OUT)
OUT.mkdir()
for item in ALWAYS:
    src = ROOT / item
    if src.is_dir():
        shutil.copytree(src, OUT / item, ignore=shutil.ignore_patterns("__pycache__", "*.pyc",
                                                                       *[f"*{s}" for s in SKIP_REPORT_SUFFIXES]))
    else:
        shutil.copy2(src, OUT / item)
optional = [] if args.lite else OPTIONAL
for f in REQUIRED + optional:
    src, dst = ROOT / f, OUT / f
    if not src.exists():
        print(f"  (optional, not found – skipped) {f}")
        continue
    dst.parent.mkdir(parents=True, exist_ok=True)
    (shutil.copytree if src.is_dir() else shutil.copy2)(src, dst)

dense = (OUT / "models/hira_emb.npy").exists()
bert = (OUT / "models/distilbert_harmonised").exists()
DL_ONLY = {"transformers", "safetensors", "tokenizers", "sentence-transformers", "faiss-cpu"}
reqs = [f"{p}=={v}" for p in PACKAGES if (v := version(p)) and ((bert or dense) or p not in DL_ONLY)]
if dense and not version("sentence-transformers"):
    reqs.append("sentence-transformers")  # needed for semantic HIRA search
tv = version("torch")
if (bert or dense) and tv:
    reqs = ["--extra-index-url https://download.pytorch.org/whl/cpu", f"torch=={tv.split('+')[0]}"] + reqs
(OUT / "requirements.txt").write_text("\n".join(reqs) + "\n")
py = ".".join(map(str, sys.version_info[:2]))
(OUT / "Dockerfile").write_text(DOCKERFILE.format(py=py, encoder=ENCODER if dense else ""))
(OUT / "README.md").write_text(SPACE_README, encoding="utf-8")

print(f"\nBuilt {OUT} ({size_mb(OUT):.0f} MB): DistilBERT {'yes' if bert else 'no'}, "
      f"semantic HIRA search {'yes' if dense else 'no (TF-IDF only)'}")
for p in sorted(OUT.rglob("*")):
    if p.is_file() and size_mb(p) > 5:
        print(f"  {size_mb(p):7.1f} MB  {p.relative_to(OUT)}")
print("requirements.txt:\n  " + "\n  ".join(reqs))

if args.push:
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(args.push, repo_type="space", space_sdk="docker", private=args.private, exist_ok=True)
    api.upload_folder(folder_path=str(OUT), repo_id=args.push, repo_type="space",
                      commit_message="Upload SafetyLens dashboard")
    print(f"\nUploaded. Build log and app: https://huggingface.co/spaces/{args.push}")
