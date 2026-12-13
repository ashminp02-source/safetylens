"""Create or update the `deploy` branch used by Streamlit Community Cloud (lite online version).

The branch = main + the small trained files the lite app needs (they are git-ignored on main):
  models/tfidf_lr_event_div_harmonised.joblib   (~7 MB)
  models/hira_tfidf.joblib                      (~40 MB)
  data/processed/hira_corpus.parquet            (~20 MB)
DistilBERT and the embedding index are NOT included (too large for the free tier).

It works in a separate folder (git worktree, ../safetylens-deploy) so your main folder and its model
files are never touched by a branch switch.

Usage (from the repository folder, after committing your work on main):
  python scripts/make_deploy_branch.py          # create/update and push the deploy branch
Run it again whenever main changes and you want the online app updated.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WT = ROOT.parent / f"{ROOT.name}-deploy"
FILES = ["models/tfidf_lr_event_div_harmonised.joblib", "models/hira_tfidf.joblib",
         "data/processed/hira_corpus.parquet"]


def git(*args, cwd=ROOT, check=True):
    print("  git", " ".join(args))
    r = subprocess.run(["git", *args], cwd=cwd, text=True, capture_output=True)
    if r.stdout.strip():
        print("   ", r.stdout.strip().replace("\n", "\n    "))
    if check and r.returncode != 0:
        sys.exit(f"git {' '.join(args)} failed:\n{r.stderr}")
    return r


missing = [f for f in FILES if not (ROOT / f).exists()]
if missing:
    sys.exit("Missing (run the pipeline first): " + ", ".join(missing))
if git("status", "--porcelain", "--untracked-files=no").stdout.strip():
    sys.exit("You have uncommitted changes on main. Commit or discard them first.")
branch = git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
if branch != "main":
    sys.exit(f"Run this from the main branch (currently on {branch}).")

if not WT.exists():
    exists_remote = git("ls-remote", "--heads", "origin", "deploy").stdout.strip()
    if exists_remote:
        git("fetch", "origin", "deploy")
        git("worktree", "add", str(WT), "-B", "deploy", "origin/deploy")
    else:
        git("worktree", "add", str(WT), "-b", "deploy", "main")
git("merge", "main", "--no-edit", "-m", "Merge main into deploy", cwd=WT)

# Un-ignore the lite files on the deploy branch only, so they stay tracked there whatever main's .gitignore says.
# (The online "not found" problem was the app being created from main – set the branch to deploy.)
MARK = "# --- deploy branch: lite files for Streamlit Community Cloud ---"
gi = WT / ".gitignore"
text = gi.read_text(encoding="utf-8")
if MARK not in text:
    gi.write_text(text.rstrip("\n") + "\n\n" + MARK + "\n" + "".join(f"!{f}\n" for f in FILES), encoding="utf-8")

for f in FILES:
    dst = WT / f
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / f, dst)
git("add", "-f", ".gitignore", *FILES, cwd=WT)
if git("diff", "--cached", "--quiet", cwd=WT, check=False).returncode != 0:
    git("commit", "-m", "Deploy: lite model files for Streamlit Community Cloud", cwd=WT)
else:
    print("  model files unchanged")
git("push", "-u", "origin", "deploy", cwd=WT)
print(f"\nDone. Branch 'deploy' pushed (working copy in {WT}).\n"
      "Streamlit Cloud redeploys automatically within a minute or two (or use Manage app > Reboot).\n"
      "On share.streamlit.io: repository <you>/safetylens, branch deploy, main file app/streamlit_app.py.")
