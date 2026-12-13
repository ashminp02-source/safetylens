"""Objective O5: data-derived risk matrix, sector x injury event type, from OSHA ITA case detail.

Likelihood = recordable cases per 200,000 hours worked.
Severity   = days away from work per case (DAFW days, capped at 180 as on the OSHA 300 log;
             cases without days away count as 0), with share of days-away cases and deaths alongside.
Risk       = days away per 200,000 hours (= likelihood x severity), plus 5x5 levels from quantiles.

Cells: target sectors (+ Other) x event division from OSHA `event_code_pred` (harmonised as label_h).
Small cells are stabilised with empirical-Bayes shrinkage (rates) and credibility weighting (severity);
95% CIs come from resampling establishments (Poisson bootstrap), because cases cluster in workplaces.

Assumption to verify in the Case Detail data dictionary: incident_outcome 1 = death, 2 = days away,
3 = job transfer/restriction, 4 = other recordable (the Form 300 column order).

Known bias: case-detail data only contains establishments that recorded >= 1 case, so their hours
are the denominator; zero-case establishments are missing. The script sizes this from the 300A data.

Usage:
  python scripts/risk_matrix.py [--min-cases 30] [--n-boot 200]
Outputs:
  reports/risk_matrix.md, reports/risk_matrix_cells.csv, reports/figures/risk_matrix.png,
  reports/figures/risk_heatmap_days_away_rate.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from safetylens.data_prep import ANIMAL_MAJOR_GROUP, HARMONISED_DIVISION  # noqa: E402
from safetylens.io import parse_dates  # noqa: E402
from safetylens.oiics import EVENT_DIVISIONS, TARGET_SECTORS, sector_of, truncate  # noqa: E402
from safetylens.paths import DATA_PROCESSED, REPORTS  # noqa: E402
from safetylens.risk import (PER_HOURS, credibility_mean, gamma_poisson_shrink, levels,  # noqa: E402
                             poisson_bootstrap_ratio)

ap = argparse.ArgumentParser()
ap.add_argument("--min-cases", type=int, default=30, help="cells with fewer raw cases are flagged, not levelled")
ap.add_argument("--n-boot", type=int, default=200)
ap.add_argument("--days-cap", type=int, default=180)
args = ap.parse_args()

# ------------------------------------------------------------------ load + clean
cols = ["establishment_id", "case_number", "naics_code", "annual_average_employees", "total_hours_worked",
        "date_of_incident", "incident_outcome", "dafw_num_away", "event_code_pred",
        "year_filing_for", "year_of_filing"]
case = pd.read_parquet(DATA_PROCESSED / "ita_case.parquet", columns=cols)
log: dict = {"raw_cases": len(case)}
case["data_year"] = case["year_filing_for"].fillna(case["year_of_filing"])
case["date"] = parse_dates(case["date_of_incident"])
steps = [
    ("no_data_year", case["data_year"].isna()),
    ("incident_year_not_data_year", case["date"].dt.year != case["data_year"]),
    ("duplicate_case", case.duplicated(["establishment_id", "case_number", "date_of_incident"])),
    ("implausible_hours", (case["total_hours_worked"] <= 0) | (case["annual_average_employees"] <= 0)
     | ~(case["total_hours_worked"] / case["annual_average_employees"].clip(lower=1)).between(100, 8760)),
]
keep = pd.Series(True, index=case.index)
for name, mask in steps:
    mask = mask.fillna(False).astype(bool)
    log[f"excluded_{name}"] = int((keep & mask).sum())
    keep &= ~mask
case = case[keep].copy()
log["cases_used"] = len(case)

case["sector"] = sector_of(case["naics_code"])
div, mg = truncate(case["event_code_pred"], 1), truncate(case["event_code_pred"], 2)
case["event"] = div.where(mg != ANIMAL_MAJOR_GROUP, HARMONISED_DIVISION)
case.loc[~case["event"].isin([k for k in EVENT_DIVISIONS if k != "9"]), "event"] = "uncoded"
log["cases_without_usable_event_code_%"] = round(100 * float((case["event"] == "uncoded").mean()), 1)
case["days"] = case["dafw_num_away"].fillna(0).clip(lower=0, upper=args.days_cap)
case.loc[case["incident_outcome"] != 2, "days"] = 0
case["dafw"] = case["incident_outcome"] == 2
case["death"] = case["incident_outcome"] == 1

# Establishment-year units: hours once per unit (the value repeats on every case row)
case["unit"] = case["establishment_id"].astype(str) + "_" + case["data_year"].astype(int).astype(str)
units = case.groupby("unit").agg(sector=("sector", "first"), hours=("total_hours_worked", "first"),
                                 n_hours_values=("total_hours_worked", "nunique"))
log["units_establishment_years"] = len(units)
log["units_with_inconsistent_hours"] = int((units["n_hours_values"] > 1).sum())

# ------------------------------------------------------------------ zero-case bias, sized from 300A
try:
    s = pd.read_parquet(DATA_PROCESSED / "ita_summary.parquet",
                        columns=["establishment_id", "year_filing_for", "annual_average_employees",
                                 "total_hours_worked", "total_deaths", "total_dafw_cases", "total_djtr_cases",
                                 "total_other_cases"])
    s = s[(s["total_hours_worked"] > 0) & (s["annual_average_employees"] >= 100)]
    s["recordable"] = s[["total_deaths", "total_dafw_cases", "total_djtr_cases", "total_other_cases"]].sum(axis=1)
    zero = s["recordable"] == 0
    s["unit"] = s["establishment_id"].astype(str) + "_" + s["year_filing_for"].astype(int).astype(str)
    matched = s.set_index("unit")["recordable"].reindex(units.index).dropna()
    per_unit_cases = case.groupby("unit").size().reindex(matched.index)
    log["300A_estabs_100plus_zero_case_share_%"] = round(100 * float(zero.mean()), 1)
    log["300A_estabs_100plus_zero_case_hours_share_%"] = round(
        100 * float(s.loc[zero, "total_hours_worked"].sum() / s["total_hours_worked"].sum()), 1)
    log["units_matched_to_300A"] = int(len(matched))
    log["case_detail_cases_vs_300A_recordables_matched_%"] = round(100 * float(per_unit_cases.sum() / matched.sum()), 1)
except Exception as err:  # 300A file missing or columns differ: report, do not fail
    log["300A_check"] = f"skipped: {err}"

# ------------------------------------------------------------------ cells
events = [k for k in EVENT_DIVISIONS if k != "9"]
short = {k: EVENT_DIVISIONS[k].split(" ")[0].rstrip(",") for k in events}
sectors = list(TARGET_SECTORS) + ["Other"]
sector_hours = units.groupby("sector")["hours"].sum()

# unit x event matrices for the bootstrap
ue = case.groupby(["unit", "event"]).agg(n=("days", "size"), days=("days", "sum"))
rows = []
for sec in sectors:
    if sec not in sector_hours:
        continue
    u = units.index[units["sector"] == sec]
    h = units.loc[u, "hours"].to_numpy(float)
    for ev in events:
        sub = ue.xs(ev, level="event").reindex(u).fillna(0) if ev in ue.index.get_level_values("event") else \
            pd.DataFrame({"n": 0.0, "days": 0.0}, index=u)
        n, d = sub["n"].to_numpy(float), sub["days"].to_numpy(float)
        cell = case[(case["sector"] == sec) & (case["event"] == ev)]
        r = {"sector": sec, "event": short[ev], "event_code": ev, "cases": int(n.sum()), "hours": float(h.sum()),
             "establishment_years": int(len(u)), "days_total": float(d.sum()),
             "dafw_share_%": round(100 * float(cell["dafw"].mean()), 1) if len(cell) else np.nan,
             "deaths": int(cell["death"].sum()),
             "median_days_if_dafw": float(cell.loc[cell["dafw"], "days"].median()) if cell["dafw"].any() else np.nan}
        r["rate_raw"] = PER_HOURS * r["cases"] / r["hours"]
        r["rate_ci95"] = [PER_HOURS * x for x in poisson_bootstrap_ratio(n, h, args.n_boot)]
        if r["cases"]:
            r["severity_raw"] = r["days_total"] / r["cases"]
            r["severity_ci95"] = list(poisson_bootstrap_ratio(d, n, args.n_boot))
        else:
            r["severity_raw"], r["severity_ci95"] = np.nan, [np.nan, np.nan]
        r["days_rate_raw"] = PER_HOURS * r["days_total"] / r["hours"]
        r["days_rate_ci95"] = [PER_HOURS * x for x in poisson_bootstrap_ratio(d, h, args.n_boot)]
        rows.append(r)
cells = pd.DataFrame(rows)

# Shrinkage within each event type across sectors
for ev, g in cells.groupby("event_code"):
    post, prior = gamma_poisson_shrink(g["cases"].to_numpy(), g["hours"].to_numpy())
    cells.loc[g.index, "rate_eb"] = PER_HOURS * post
    sev_prior = g["days_total"].sum() / max(g["cases"].sum(), 1)
    cells.loc[g.index, "severity_eb"] = credibility_mean(g["days_total"].to_numpy(), g["cases"].to_numpy(), sev_prior)
cells["days_rate_eb"] = cells["rate_eb"] * cells["severity_eb"]
cells["reliable"] = cells["cases"] >= args.min_cases
rel = cells["reliable"]
cells["likelihood_level"] = np.nan
cells["severity_level"] = np.nan
cells.loc[rel, "likelihood_level"] = levels(cells.loc[rel, "rate_eb"])
cells.loc[rel, "severity_level"] = levels(cells.loc[rel, "severity_eb"].clip(lower=0.01))
cells["risk_score"] = cells["likelihood_level"] * cells["severity_level"]
cells = cells.sort_values("days_rate_eb", ascending=False).reset_index(drop=True)
rel = cells["reliable"]  # re-align with the sorted index

out = cells.copy()
for c in ("rate_ci95", "severity_ci95", "days_rate_ci95"):
    out[c] = out[c].map(lambda v: f"{v[0]:.3f}–{v[1]:.3f}")
out.round(4).to_csv(REPORTS / "risk_matrix_cells.csv", index=False)
(REPORTS / "risk_matrix_log.json").write_text(json.dumps(log, indent=2))

# ------------------------------------------------------------------ figures
(REPORTS / "figures").mkdir(parents=True, exist_ok=True)
fig, ax = plt.subplots(figsize=(10, 7))
grid = np.array([[l * s for l in range(1, 6)] for s in range(1, 6)])
ax.imshow(grid, origin="lower", cmap="RdYlGn_r", alpha=0.35, extent=(0.5, 5.5, 0.5, 5.5))
rng = np.random.default_rng(0)
for _, r in cells[rel].iterrows():
    x = r["likelihood_level"] + rng.uniform(-0.35, 0.35)
    y = r["severity_level"] + rng.uniform(-0.35, 0.35)
    ax.scatter(x, y, s=12, c="k")
    if r["risk_score"] >= 16:
        ax.annotate(f"{r['sector'][:14]} · {r['event']}", (x, y), fontsize=6, xytext=(3, 2), textcoords="offset points")
ax.set_xticks(range(1, 6))
ax.set_yticks(range(1, 6))
ax.set_xlabel("Likelihood level (quintile of cases per 200k h, smoothed)")
ax.set_ylabel("Severity level (quintile of days away per case, smoothed)")
ax.set_title("Data-derived risk matrix – OSHA ITA case detail 2023–24 (labels: score ≥ 16)", fontsize=10)
fig.tight_layout()
fig.savefig(REPORTS / "figures" / "risk_matrix.png", dpi=150)
plt.close(fig)

piv = cells.pivot(index="sector", columns="event", values="days_rate_eb").reindex(
    [s for s in sectors if s in cells["sector"].values])[[short[e] for e in events]]
fig, ax = plt.subplots(figsize=(10, 5.5))
im = ax.imshow(piv.to_numpy(), cmap="Reds")
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]):
        v = piv.iat[i, j]
        ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8,
                color="white" if v > np.nanmax(piv.to_numpy()) * 0.6 else "black")
ax.set_xticks(range(piv.shape[1]), piv.columns, rotation=30, ha="right")
ax.set_yticks(range(piv.shape[0]), piv.index)
ax.set_title("Days away per 200,000 hours (smoothed), sector × event type", fontsize=10)
fig.colorbar(im, ax=ax, fraction=0.03)
fig.tight_layout()
fig.savefig(REPORTS / "figures" / "risk_heatmap_days_away_rate.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------------ report
L = ["# O5 – Data-derived risk matrix (OSHA ITA case detail, 2023–24)", "",
     "Likelihood = cases per 200,000 h; severity = days away per case (capped at "
     f"{args.days_cap}); risk = days away per 200,000 h. Smoothed values (empirical Bayes / credibility, "
     "k = 30 cases) are used for levels; raw values and 95% establishment-bootstrap CIs are in "
     "`reports/risk_matrix_cells.csv`. Levels are quintiles across cells – relative to these data, "
     "not an absolute or standard scale.", "",
     "## Data", "", "| Item | Value |", "|---|---|"]
L += [f"| {k} | {v:,} |" if isinstance(v, int) else f"| {k} | {v} |" for k, v in log.items()]
L += ["", "## Highest-risk cells (days away per 200,000 h, smoothed)", "",
      "| # | Sector | Event | Cases | Rate /200k h (95% CI) | Days away per case (95% CI) | Days-away rate (95% CI) | DAFW share | Deaths | L×S |",
      "|---|---|---|---|---|---|---|---|---|---|"]
for i, r in cells.head(15).iterrows():
    L.append(f"| {i + 1} | {r['sector']} | {r['event']} | {r['cases']:,} | {r['rate_eb']:.2f} "
             f"({r['rate_ci95'][0]:.2f}–{r['rate_ci95'][1]:.2f}) | {r['severity_eb']:.1f} "
             f"({r['severity_ci95'][0]:.1f}–{r['severity_ci95'][1]:.1f}) | {r['days_rate_eb']:.1f} "
             f"({r['days_rate_ci95'][0]:.1f}–{r['days_rate_ci95'][1]:.1f}) | {r['dafw_share_%']}% | {r['deaths']} | "
             f"{'' if pd.isna(r['risk_score']) else int(r['risk_score'])} |")
L += ["", f"Cells with < {args.min_cases} cases (not levelled): " +
      (", ".join(f"{r.sector} · {r.event} ({r.cases})" for r in cells[~rel].itertuples()) or "none"), "",
      "## Caveats", "",
      "- Event type is OSHA's *predicted* code (`event_code_pred`), not a verified manual code.",
      "- incident_outcome meaning assumed from the Form 300 column order – verify in the data dictionary.",
      "- Denominator = hours of establishments with ≥ 1 case in the case-detail data (zero-case "
      "establishments missing → rates overstated; size of this bias in the Data table, from 300A).",
      "- Days away capped at 180 (OSHA recording rule); deaths add no days, so fatal risk is shown separately.",
      "- 'Other' pools every non-target industry and is heterogeneous.",
      "- Descriptive, for prioritising where to look. Not a site risk assessment and not a substitute for HIRA."]
(REPORTS / "risk_matrix.md").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L))
print("\nSaved reports/risk_matrix.md, risk_matrix_cells.csv, risk_matrix_log.json, figures/risk_*.png")
