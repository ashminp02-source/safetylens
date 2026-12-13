"""SafetyLens dashboard. Run: python -m streamlit run app/streamlit_app.py

Every tab reads artefacts produced by the scripts (models/, reports/, data/processed/). A tab whose
inputs are missing says which script to run instead of failing.
"""
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

from safetylens.coder import REVIEW_THRESHOLD, explain_tfidf, load_bert, predict_bert, predict_tfidf  # noqa: E402
from safetylens.paths import DATA_PROCESSED, MODELS, REPORTS  # noqa: E402

st.set_page_config(page_title="SafetyLens – Industrial Safety Analytics", page_icon="🛡️", layout="wide")

# Full version (laptop) vs lite online version (no DistilBERT / no semantic search files or packages).
BERT_OK = (MODELS / "distilbert_harmonised").exists() and importlib.util.find_spec("torch") is not None
DENSE_OK = ((MODELS / "hira_emb.npy").exists()
            and importlib.util.find_spec("sentence_transformers") is not None)
FULL = BERT_OK and DENSE_OK

# ------------------------------------------------------------------ Look and feel
# One fixed colour per OIICS event division, used in every chart (validated for the dark theme:
# lightness band, colour-blind separation and 3:1 contrast all pass).
_EVENT_HEX = {"Violence": "#e24d8b", "Transportation": "#e76624", "Fires": "#d28e05", "Falls": "#338ced",
              "Exposure": "#00a888", "Contact": "#9887ef", "Overexertion": "#0aac23"}
EVENT_COLORS = {**_EVENT_HEX, **{name: _EVENT_HEX[name.split()[0].rstrip(",")] for name in
                                 ["Violence and other injuries by persons or animals", "Transportation incidents",
                                  "Fires and explosions", "Falls, slips, trips",
                                  "Exposure to harmful substances or environments",
                                  "Contact with objects and equipment", "Overexertion and bodily reaction"]}}
EVENT_ORDER = list(EVENT_COLORS)  # fixed legend order
RISK_SCALE = ["#24282f", "#5a2a2c", "#8f3132", "#c23b3c", "#ec4647", "#ff7a7a"]  # one hue, dark → bright
PLOT_CONFIG = {"displayModeBar": False}
INK, MUTED, GRID = "#e6e8eb", "#9aa3ad", "#2a3039"


def style(fig, height=320, legend=True):
    """Shared chart look: transparent background, recessive grid, rounded bar ends, legend on top."""
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=30 if legend else 10, b=0),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color=INK, size=13), barcornerradius=4, bargap=0.25,
                      showlegend=legend, legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, title=None),
                      hoverlabel=dict(bgcolor="#1d2229", font_color=INK, bordercolor=GRID))
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont_color=MUTED, title_font_color=MUTED)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont_color=MUTED, title_font_color=MUTED)
    return fig


def chart(fig, **kw):
    st.plotly_chart(style(fig, **kw), width="stretch", config=PLOT_CONFIG)


st.markdown("""
<style>
.block-container {padding-top: 3.6rem; padding-bottom: 2rem; max-width: 1400px;}
.sl-head {display:flex; align-items:center; justify-content:space-between; gap:1rem;
          padding:0.9rem 1.2rem; border:1px solid #2c333d; border-radius:0.75rem;
          background:linear-gradient(90deg,#17324f 0%,#1d2229 60%); margin-bottom:0.6rem;}
.sl-title {font-size:1.6rem; font-weight:700; color:#fff; letter-spacing:0.2px; line-height:1.2;}
.sl-sub {font-size:0.9rem; color:#b8c2cc; margin-top:0.15rem;}
.sl-badges {display:flex; gap:0.4rem; flex-wrap:wrap; justify-content:flex-end;}
.sl-badge {font-size:0.75rem; padding:0.2rem 0.6rem; border-radius:999px; border:1px solid #3a4350;
           color:#d5dbe1; background:#14171c; white-space:nowrap;}
.sl-badge.full {border-color:#0aac23; color:#7ee08b;}
.sl-badge.lite {border-color:#d28e05; color:#f2c45c;}
.sl-card {border:1px solid #2c333d; border-radius:0.6rem; padding:0.8rem 1rem; background:#1a1e24; height:100%;}
.sl-card h4 {margin:0 0 0.3rem 0; font-size:1rem;}
.sl-card p {margin:0; color:#aeb7c0; font-size:0.88rem;}
.sl-pred {border:1px solid #2c333d; border-radius:0.6rem; padding:0.9rem 1.1rem; background:#1a1e24;
          margin-bottom:0.6rem;}
.sl-pred .lab {color:#9aa3ad; font-size:0.8rem; text-transform:uppercase; letter-spacing:0.6px;}
.sl-pred .val {font-size:1.35rem; font-weight:700; margin:0.15rem 0 0.5rem 0; display:flex; align-items:flex-start; gap:0.55rem; line-height:1.3;}
.sl-dot {width:0.8rem; height:0.8rem; border-radius:50%; display:inline-block; flex:none; margin-top:0.45rem;}
.sl-bar {height:8px; border-radius:4px; background:#2a3039; overflow:hidden;}
.sl-bar > div {height:100%; border-radius:4px;}
.sl-foot {margin-top:2.5rem; padding-top:0.8rem; border-top:1px solid #2c333d; color:#8b949e; font-size:0.8rem;}
div[data-testid="stTabs"] button p {font-size:0.95rem;}
div[data-testid="stMetric"] {border:1px solid #2c333d; border-radius:0.6rem; padding:0.7rem 1rem; background:#1a1e24;}
div[data-testid="stMetricValue"] {font-size:1.8rem; font-weight:700;}
</style>
""", unsafe_allow_html=True)

st.markdown(f"""
<div class="sl-head">
  <div><div class="sl-title">🛡️ SafetyLens</div>
  <div class="sl-sub">Industrial safety analytics on open OSHA data – incident auto-coding, risk matrix and HIRA support</div></div>
  <div class="sl-badges">
    <span class="sl-badge">Validated prototype</span>
    <span class="sl-badge">Open OSHA data</span>
    <span class="sl-badge {'full' if FULL else 'lite'}">{'Full version' if FULL else 'Lite online version'}</span>
  </div>
</div>
""", unsafe_allow_html=True)
if not FULL:
    st.info("Lite online version: TF-IDF auto-coder and keyword HIRA search. DistilBERT (macro-F1 0.920) and "
            "semantic search are in the full version, which runs locally – results for all models are in Model Performance.")

with st.sidebar:
    st.markdown("### 🛡️ SafetyLens")
    st.caption("AI/ML for industrial safety – academic project")
    st.markdown("**Components**")
    st.markdown(f"""
{'🟢' if (MODELS / 'tfidf_lr_event_div_harmonised.joblib').exists() else '⚪'} TF-IDF auto-coder  
{'🟢' if BERT_OK else '⚪'} DistilBERT auto-coder  
{'🟢' if (MODELS / 'hira_tfidf.joblib').exists() else '⚪'} HIRA keyword search  
{'🟢' if DENSE_OK else '⚪'} HIRA semantic search  
{'🟢' if (REPORTS / 'risk_matrix_cells.csv').exists() else '⚪'} Risk matrix  
""")
    st.caption("🟢 available here · ⚪ full version only")
    st.markdown("**Open data sources**")
    st.markdown("- OSHA Severe Injury Reports 2015–2025\n- OSHA ITA Form 300A summaries\n"
                "- OSHA ITA Form 300/301 case detail 2023–24")
    st.markdown("**Evaluation**")
    st.caption("Time split: train ≤ 2022 · tune 2023 · test 2024–25 (n = 18,533). Macro-F1 with bootstrap CIs.")
    with st.expander("Deployment info"):
        root = MODELS.parent
        head = root / ".git" / "HEAD"
        try:
            ref = head.read_text().strip() if head.is_file() else "no .git folder"
        except OSError as err:
            ref = f"unreadable ({err})"
        st.caption(f"Git HEAD: {ref.replace('ref: refs/heads/', 'branch ')}")
        for folder in (MODELS, DATA_PROCESSED):
            names = sorted(f.name for f in folder.iterdir()) if folder.is_dir() else ["(folder missing)"]
            st.caption(f"{folder.relative_to(root)}/: " + (", ".join(names) or "(empty)"))
    st.divider()
    st.caption("Not a deployed or certified safety system. Does not replace a competent person's hazard "
               "identification or risk assessment. MIT licence.")


def jload(name):
    p = REPORTS / name
    return json.loads(p.read_text()) if p.exists() else None


def show_prediction(res):
    """Predicted class, confidence and review flag (same rule for both models)."""
    top = res.iloc[0]
    conf = top["probability"]
    colour = EVENT_COLORS.get(top["name"], "#338ced")
    st.markdown(f"""<div class="sl-pred"><div class="lab">Predicted event type</div>
<div class="val"><span class="sl-dot" style="background:{colour}"></span>{top['name']}</div>
<div class="lab">Confidence {'> 0.99' if conf > 0.99 else f'{conf:.2f}'} · review threshold {REVIEW_THRESHOLD}</div>
<div class="sl-bar"><div style="width:{100 * conf:.0f}%;background:{colour}"></div></div></div>""",
                unsafe_allow_html=True)
    if conf < REVIEW_THRESHOLD:
        st.warning(f"Confidence below {REVIEW_THRESHOLD} → send to a human coder.")
    else:
        st.success(f"Confidence ≥ {REVIEW_THRESHOLD} → auto-code (still auditable).")


def missing(what, cmd):
    st.info(f"{what} not found. Run `{cmd}` first.")


@st.cache_resource
def tfidf_model():
    import joblib
    p = MODELS / "tfidf_lr_event_div_harmonised.joblib"
    return joblib.load(p) if p.exists() else None


@st.cache_resource
def bert_model():
    return load_bert(MODELS / "distilbert_harmonised")


@st.cache_resource
def retriever(dense: bool):
    from safetylens.hira import load_retriever
    return load_retriever(dense=dense)


TAB_NAMES = ["Overview", "Incident Auto-Coder", "Your Reports", "Risk Matrix", "HIRA Assistant",
             "Model Performance", "Incident Explorer", "PPE Checker", "About & Limitations"]
T = dict(zip(TAB_NAMES, st.tabs(TAB_NAMES)))

# ------------------------------------------------------------------ Overview
with T["Overview"]:
    bert, tf, ita, cmp_ = (jload("distilbert_harmonised_metrics.json"), jload("baseline_harmonised_metrics.json"),
                           jload("transfer_ita.json"), jload("model_comparison.json"))
    st.markdown("#### Headline results")
    c = st.columns(4)
    if bert:
        c[0].metric("DistilBERT macro-F1", f"{bert['macro_f1']:.3f}",
                    help="Test set 2024–25, OIICS event division, n = 18,533 unseen reports")
        c[1].metric("Auto-coded (conf ≥ 0.9)",
                    f"{bert['abstention'][-1]['auto_coded_%']}%",
                    help=f"accuracy on those: {bert['abstention'][-1]['accuracy_auto_coded_%']}%")
    if tf:
        c[2].metric("TF-IDF baseline macro-F1", f"{tf['tfidf_logreg']['macro_f1']:.3f}")
    if ita and "bert_sample_text_full" in ita:
        c[3].metric("ITA agreement (κ)", f"{ita['bert_sample_text_full']['kappa']:.3f}",
                    help="Agreement with OSHA predicted codes on everyday recordables (coder vs coder), not accuracy")
    st.markdown("#### Modules")
    cards = [("🏷️ Incident Auto-Coder", "Classifies a free-text incident description into an OIICS event type, "
              "with confidence and a human-review flag."),
             ("📤 Your Reports", "Upload a CSV/Excel of your own incident or near-miss reports to code and search "
              "them (processed in memory only)."),
             ("🧮 Risk Matrix", "Sector × event-type likelihood and severity from 1.55 M OSHA recordable cases."),
             ("🔎 HIRA Assistant", "Finds past severe-injury reports similar to a planned task, as prompts for "
              "hazard identification."),
             ("📊 Model Performance", "How each model was evaluated: confidence intervals, robustness, speed."),
             ("🗂️ Incident Explorer", "Filter the 106,752 severe-injury reports by sector, event type and keyword.")]
    for row in (cards[:3], cards[3:]):
        for col, (title, body) in zip(st.columns(3), row):
            col.markdown(f'<div class="sl-card"><h4>{title}</h4><p>{body}</p></div>', unsafe_allow_html=True)
        st.write("")
    st.markdown("#### How it was built")
    st.markdown("""
1. **Data** – OSHA Severe Injury Reports (105,995 cleaned reports) and ITA case detail (1.58 M cases), all public.
2. **Labels** – OIICS event divisions, harmonised for OSHA's 2024 coding change.
3. **Models** – TF-IDF + logistic regression and a fine-tuned DistilBERT, with a confidence threshold for human review.
4. **Evaluation** – trained on ≤ 2022, tuned on 2023, tested once on 2024–25; bootstrap CIs, calibration, robustness tests.
""")
    st.caption("Status: validated prototype (offline evaluation on held-out years). Not deployed in any workplace.")

# ------------------------------------------------------------------ Auto-coder
with T["Incident Auto-Coder"]:
    pipe = tfidf_model()
    if pipe is None:
        missing("TF-IDF model", "python scripts/train_baseline.py --label label_h --c-grid 8 16 32 64 --tag harmonised")
    else:
        examples = {
            "(type your own)": "",
            "Forklift at dock": "An employee was unloading a trailer with a forklift when the trailer pulled away "
                                "from the dock and the forklift fell to the ground.",
            "Conveyor jam": "While clearing a jam on the conveyor, the worker's hand was pulled into the tail pulley.",
            "Hot material": "Employee was rodding a blocked cyclone chute when hot raw meal flushed out and burned his legs.",
            "Lifting": "Worker felt a sharp pain in the lower back while lifting a 25 kg bag onto a pallet.",
        }
        ex = st.selectbox("Example", list(examples))
        text = st.text_area("Incident description", value=examples[ex], height=120)
        use_bert = BERT_OK and st.checkbox("Also run DistilBERT (slower on CPU)", value=False)
        if text.strip():
            res = predict_tfidf(pipe, text)
            top = res.iloc[0]
            col1, col2 = st.columns([1, 1])
            with col1:
                st.markdown("##### TF-IDF + logistic regression")
                show_prediction(res)
                chart(px.bar(res, x="probability", y="name", color="name", orientation="h", range_x=[0, 1],
                                     color_discrete_map=EVENT_COLORS, labels={"name": "", "probability": "Probability"})
                              .update_layout(yaxis={"categoryorder": "total ascending"}), height=300, legend=False)
                st.caption("Words pushing towards this prediction:")
                st.dataframe(explain_tfidf(pipe, text, top["division"]).round(3), hide_index=True, width="stretch")
            if use_bert:
                with col2:
                    st.markdown("##### DistilBERT")
                    b = bert_model()
                    if b is None:
                        missing("DistilBERT model or torch", "python scripts/train_distilbert.py --label label_h --epochs 2 --tag harmonised")
                    else:
                        rb = predict_bert(b, text, list(pipe.classes_))
                        show_prediction(rb)
                        chart(px.bar(rb, x="probability", y="name", color="name", orientation="h", range_x=[0, 1],
                                             color_discrete_map=EVENT_COLORS,
                                             labels={"name": "", "probability": "Probability"})
                                      .update_layout(yaxis={"categoryorder": "total ascending"}), height=300,
                                      legend=False)
        st.caption("Trained on OSHA Severe Injury Reports 2015–2022. On everyday (non-severe) recordables "
                   "agreement drops (κ ≈ 0.74) – e.g. needlesticks and repetitive-motion injuries are under-represented.")

# ------------------------------------------------------------------ Your reports (upload)
with T["Your Reports"]:
    from safetylens.batch import MIN_WORDS, code_reports, guess_text_column, read_reports, search_own
    from safetylens.coder import predict_bert_batch

    st.markdown("Code and search **your own incident or near-miss reports**: upload a CSV or Excel file with one "
                "report per row and a column containing the description of what happened.")
    st.warning("Do not upload confidential or personal data to a public online demo – remove names and IDs, or run "
               "SafetyLens on your own computer. The file is processed in memory for this session only and is not "
               "stored. The models were trained on US OSHA severe-injury reports: check them against a hand-coded "
               "sample of your reports before relying on them.")
    template = pd.DataFrame({"date": ["2026-01-05", "2026-01-09", "2026-01-12"],
                             "department": ["Kiln", "Packing", "Dispatch"],
                             "description": ["While clearing a jam on the clinker conveyor the fitter's glove was caught "
                                             "in the tail pulley and his finger was crushed.",
                                             "Packer felt sharp pain in lower back while lifting 50 kg cement bags "
                                             "onto the truck for the whole shift.",
                                             "Loader reversing in the yard struck a helper who was walking behind it."]})
    st.download_button("Download an example file (CSV)", template.to_csv(index=False).encode("utf-8"),
                       "safetylens_example_reports.csv", "text/csv")
    up = st.file_uploader("Upload reports (.csv or .xlsx, up to 20,000 rows)", type=["csv", "xlsx"])
    pipe = tfidf_model()
    if up is not None and pipe is None:
        missing("TF-IDF model", "python scripts/train_baseline.py --label label_h --c-grid 2 8 32 64 --tag harmonised")
    elif up is not None:
        try:
            raw = read_reports(up.getvalue(), up.name)
        except Exception as e:  # unreadable file, too many rows
            st.error(f"Could not read the file: {e}")
            raw = None
        if raw is not None and len(raw.columns):
            cols = list(raw.columns)
            text_col = st.selectbox("Column with the incident description", cols,
                                    index=cols.index(guess_text_column(raw)))
            use_b = BERT_OK and st.checkbox("Use DistilBERT (more accurate; slower without a GPU)", value=False,
                                            key="up_bert")
            if st.button("Code reports", type="primary"):
                fn = None
                if use_b:
                    b = bert_model()
                    if b is None:
                        st.info("DistilBERT not available here – using TF-IDF.")
                    else:
                        fn = lambda texts: predict_bert_batch(b, texts)  # noqa: E731
                with st.spinner(f"Coding {len(raw):,} reports…"):
                    st.session_state["coded"] = (up.name, text_col, code_reports(raw, text_col, pipe, fn))
            coded = st.session_state.get("coded")
            if coded and coded[0] == up.name and coded[1] == text_col:
                res = coded[2]
                n = len(res)
                auto = (res["review"] != "send to human").sum()
                c1, c2, c3 = st.columns(3)
                c1.metric("Reports", f"{n:,}")
                c2.metric("Auto-coded", f"{100 * auto / n:.0f}%", help="Confidence ≥ 0.9 and ≥ 20 words")
                c3.metric("Sent to a human", f"{100 * (n - auto) / n:.0f}%")
                st.caption(f"Model: {res['model'].iloc[0]}. Reports under {MIN_WORDS} words always go to a human "
                           "(Phase 9: short reports are coded with misplaced confidence).")
                dist = res["predicted_event"].value_counts().rename_axis("event").reset_index(name="reports")
                chart(px.bar(dist, x="reports", y="event", color="event", orientation="h", text="reports",
                             color_discrete_map=EVENT_COLORS, labels={"event": "", "reports": "Reports"})
                      .update_layout(yaxis={"categoryorder": "total ascending"}), legend=False)
                show = st.radio("Show", ["all", "send to human", "auto-code (audit sample)"], horizontal=True)
                view = res if show == "all" else res[res["review"] == show]
                first = [text_col, "predicted_event", "confidence", "review", "review_reason", "words"]
                st.dataframe(view[first + [c for c in view.columns if c not in first]], hide_index=True,
                             width="stretch", column_config={
                                 text_col: st.column_config.TextColumn("Description", width="large"),
                                 "predicted_event": "Predicted event", "review": "Decision",
                                 "review_reason": "Reason", "words": "Words",
                                 "confidence": st.column_config.ProgressColumn("Confidence", min_value=0.0,
                                                                               max_value=1.0, format="%.2f")})
                st.download_button("Download coded reports (CSV)", res.to_csv(index=False).encode("utf-8"),
                                   "safetylens_coded_reports.csv", "text/csv")
                st.subheader("Search your reports")
                q = st.text_input("Task or keywords, e.g. 'conveyor cleaning'", key="own_q")
                if q.strip():
                    hits = search_own(res[text_col], q)
                    if hits.empty:
                        st.write("No matching reports.")
                    for _, h in hits.iterrows():
                        r = res.loc[h["row"]]
                        with st.container(border=True):
                            st.caption(r["predicted_event"] or "–")
                            st.write(h["text"])
    else:
        st.info("No file uploaded. Try the example file above.")

# ------------------------------------------------------------------ Risk matrix
with T["Risk Matrix"]:
    p = REPORTS / "risk_matrix_cells.csv"
    if not p.exists():
        missing("Risk matrix", "python scripts/risk_matrix.py")
    else:
        cells = pd.read_csv(p)
        metrics = {"Days away per 200k h (risk)": "days_rate_eb", "Cases per 200k h (likelihood)": "rate_eb",
                   "Days away per case (severity)": "severity_eb", "Deaths (count)": "deaths"}
        m = st.radio("Show", list(metrics), horizontal=True)
        piv = cells.pivot(index="sector", columns="event", values=metrics[m])
        piv = piv[[e for e in EVENT_ORDER if e in piv.columns]]
        hm = px.imshow(piv, text_auto=".0f" if metrics[m] == "deaths" else ".1f", aspect="auto",
                       color_continuous_scale=RISK_SCALE, labels=dict(x="", y="", color=""))
        hm.update_traces(xgap=2, ygap=2, textfont_color="#ffffff",
                         hovertemplate="%{y} · %{x}<br>" + m + ": %{z:.2f}<extra></extra>")
        st.markdown(f"**{m} by sector and event type**")
        chart(hm.update_xaxes(side="top", showgrid=False).update_yaxes(showgrid=False), height=440, legend=False)
        rel = cells[cells["reliable"]]
        st.markdown("**Likelihood vs severity** (bubble size = days away per 200k h; reliable cells only)")
        sc = px.scatter(rel, x="rate_eb", y="severity_eb", size="days_rate_eb", color="event",
                        color_discrete_map=EVENT_COLORS, category_orders={"event": EVENT_ORDER},
                        hover_data=["sector", "cases", "deaths", "rate_ci95", "severity_ci95"],
                        log_x=True, labels={"rate_eb": "Cases per 200k h (log)", "severity_eb": "Days away per case",
                                            "event": "Event"})
        sc.update_traces(marker=dict(line=dict(width=1, color="#14171c"), opacity=0.85))
        chart(sc, height=450)
        sec = st.multiselect("Filter sectors", sorted(cells["sector"].unique()))
        view = cells[cells["sector"].isin(sec)] if sec else cells
        cfg = st.column_config
        st.dataframe(view[["sector", "event", "cases", "rate_eb", "rate_ci95", "severity_eb", "severity_ci95",
                           "days_rate_eb", "days_rate_ci95", "dafw_share_%", "deaths", "likelihood_level",
                           "severity_level", "risk_score", "reliable"]].sort_values("risk_score", ascending=False),
                     hide_index=True, width="stretch", column_config={
                         "sector": "Sector", "event": "Event", "cases": cfg.NumberColumn("Cases", format="%d"),
                         "rate_eb": cfg.NumberColumn("Cases /200k h", format="%.2f"), "rate_ci95": "95% CI",
                         "severity_eb": cfg.NumberColumn("Days / case", format="%.1f"), "severity_ci95": "95% CI ",
                         "days_rate_eb": cfg.NumberColumn("Days /200k h", format="%.1f"), "days_rate_ci95": "95% CI  ",
                         "dafw_share_%": cfg.NumberColumn("Days-away share", format="%.0f%%"),
                         "deaths": cfg.NumberColumn("Deaths", format="%d"), "likelihood_level": "Likelihood (1–5)",
                         "severity_level": "Severity (1–5)",
                         "risk_score": cfg.ProgressColumn("Risk score", min_value=0, max_value=25, format="%d"),
                         "reliable": cfg.CheckboxColumn("Reliable")})
        st.caption("Source: OSHA ITA case detail 2023–24 (1.55 M cases). Event type = OSHA predicted code. "
                   "Smoothed (empirical Bayes); CIs from establishment bootstrap are for raw values. "
                   "Days-away ranking under-weights rare fatal hazards (e.g. transportation) – read deaths alongside. "
                   "Levels are quintiles within these data, not a standard's scale.")

# ------------------------------------------------------------------ HIRA
with T["HIRA Assistant"]:
    if not (DATA_PROCESSED / "hira_corpus.parquet").exists():
        missing("HIRA index", "python scripts/build_hira_index.py")
    else:
        q = st.text_input("Describe the task", "Replacing the belt on a clinker conveyor")
        c1, c2, c3 = st.columns(3)
        method = c1.selectbox("Method", ["hybrid", "dense", "tfidf"] if DENSE_OK else ["tfidf"],
                              help="hybrid = keyword + semantic (best in evaluation)" if DENSE_OK
                              else "Lite version: keyword search only (semantic/hybrid in the full version)")
        sectors = ["(all)", "Cement & concrete products", "Primary metals (incl. steel)", "Fabricated metal products",
                   "Motor vehicles & parts", "Chemical manufacturing", "Warehousing & storage", "Construction", "Other"]
        sector = c2.selectbox("Sector filter", sectors)
        k = c3.slider("Similar reports for the summary", 10, 100, 50, 10)
        if q.strip():
            try:
                r = retriever(dense=method != "tfidf")
            except Exception as err:  # e.g. embedding model not downloaded
                st.error(f"Could not load the {method} retriever ({err}). Falling back to TF-IDF.")
                method, r = "tfidf", retriever(dense=False)
            hits = r.search(q, method, k=k, sector=None if sector == "(all)" else sector)
            s = r.summarise(hits)
            a, b, c = st.columns(3)
            a.metric("Similar reports", s["n_similar_reports"])
            b.metric("Hospitalised", f"{s['hospitalised_%']}%")
            c.metric("Amputation", f"{s['amputation_%']}%")
            st.markdown("**What happened in similar past incidents**")
            cols = st.columns(4)
            for col, key, title in zip(cols, ["event_types", "injuries", "body_parts", "sources"],
                                       ["Event types", "Injuries", "Body parts", "Sources"]):
                with col.container(border=True):
                    st.markdown(f"**{title}**")
                    for item in s[key]:
                        st.progress(min(1.0, item["share_%"] / 100), text=f"{item['name']} – {item['share_%']}%")
            st.markdown("**Most similar past incidents**")
            for h in hits.head(8).itertuples():
                with st.container(border=True):
                    st.caption(f"{int(h.year) if h.year == h.year else ''} · {h.sector} · {h.event_name}")
                    st.write(h.text)
            st.caption("Prompts for hazard identification drawn from past US severe-injury reports. Not a risk "
                       "assessment; site conditions, controls and local regulations must be assessed by a competent person. "
                       "Retrieval quality: hybrid P@5 0.92 vs keyword 0.78 (AI-judged relevance, not human-validated).")

# ------------------------------------------------------------------ Model performance
with T["Model Performance"]:
    rows = []
    for f, key, name in [("baseline_harmonised_metrics.json", "keyword_rules", "Keyword rules"),
                         ("baseline_metrics.json", "tfidf_logreg", "TF-IDF + LR (original labels)"),
                         ("baseline_harmonised_noweight_metrics.json", "tfidf_logreg", "TF-IDF + LR (harmonised, no weight)"),
                         ("baseline_harmonised_metrics.json", "tfidf_logreg", "TF-IDF + LR (harmonised, balanced)")]:
        d = jload(f)
        if d:
            m = d[key]
            rows.append({"model": name, "macro_F1": m["macro_f1"], "CI_low": m["macro_f1_ci95"][0],
                         "CI_high": m["macro_f1_ci95"][1], "accuracy": m["accuracy"], "ECE": m.get("ece")})
    if bert:
        rows.append({"model": "DistilBERT (harmonised)", "macro_F1": bert["macro_f1"], "CI_low": bert["macro_f1_ci95"][0],
                     "CI_high": bert["macro_f1_ci95"][1], "accuracy": bert["accuracy"], "ECE": bert["ece"]})
    if rows:
        st.subheader("Incident auto-coder – test set 2024–25 (n = 18,533), trained ≤ 2022, tuned on 2023")
        st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")
    if cmp_:
        pb, mc = cmp_["paired_bootstrap"], cmp_["mcnemar"]
        st.write(f"DistilBERT vs TF-IDF: Δ macro-F1 {pb['delta_macro_f1']:+.3f} "
                 f"(95% CI {pb['ci95'][0]:+.3f} to {pb['ci95'][1]:+.3f}); McNemar p = {mc['p_value']:.1e}.")
    figs = [f for f in ["cm_distilbert_harmonised.png", "cm_tfidf_lr_harmonised.png"] if (REPORTS / "figures" / f).exists()]
    if figs:
        cols = st.columns(len(figs))
        for col, f in zip(cols, figs):
            col.image(str(REPORTS / "figures" / f), caption=f)
    if ita:
        st.subheader("Transfer to ITA everyday recordables (agreement with OSHA predicted codes)")
        st.dataframe(pd.DataFrame([{"setting": k, "n": v["n"], "kappa": round(v["kappa"], 3),
                                    "agreement": round(v["agreement"], 3)}
                                   for k, v in ita.items() if isinstance(v, dict) and "kappa" in v]), hide_index=True)
    hira = jload("hira_eval_llm.json")
    if hira:
        st.subheader("HIRA retrieval (AI-judged relevance, 32 queries – not human-validated)")
        st.dataframe(pd.DataFrame([{"method": m, **{k: round(v["mean"], 3) for k, v in r.items()}}
                                   for m, r in hira["results"].items()]), hide_index=True)
    rob = jload("robustness.json")
    if rob:
        st.subheader(f"Robustness – {rob['n_test_sample']:,} test reports re-scored after realistic text changes")
        st.dataframe(pd.DataFrame([{"model": m, "variant": v, "macro_F1": round(r["macro_f1"], 3),
                                    "Δ vs clean": round(r["delta_macro_f1"], 3),
                                    "Δ CI": f"{r['delta_ci95'][0]:+.3f} to {r['delta_ci95'][1]:+.3f}",
                                    "flipped_%": round(r["flip_vs_clean_%"], 1),
                                    "auto-coded_%": round(r["auto_coded_%"], 1),
                                    "auto accuracy_%": None if r["auto_accuracy_%"] is None else round(r["auto_accuracy_%"], 1)}
                                   for m, vs in rob["perturbations"].items() for v, r in vs.items()]),
                     hide_index=True, width="stretch")
        st.caption("Challenge set (30 hand-written narratives, qualitative): "
                   + "; ".join(f"{m} {c['correct']}/{c['n']}" for m, c in rob["challenge_set"].items())
                   + ". Truncated reports lose information that the OSHA label was based on, so a drop is expected; "
                     "the auto-code accuracy on them shows the 0.9 threshold is less reliable for very short reports.")
    bench = jload("benchmark.json")
    if bench:
        st.subheader("Speed on the author's laptop")
        rows = [{"component": "Auto-coder TF-IDF (CPU)", "single_ms": bench["tfidf_coder"]["single"]["median_ms"],
                 "batch_per_s": bench["tfidf_coder"]["batch"]["reports_per_s"]}]
        for dev, r in (bench.get("distilbert_coder") or {}).items():
            if isinstance(r, dict) and "single" in r:
                rows.append({"component": f"Auto-coder DistilBERT ({'GPU' if dev == 'cuda' else 'CPU'})",
                             "single_ms": r["single"]["median_ms"], "batch_per_s": r["batch"]["reports_per_s"]})
        for m in ("tfidf", "dense", "hybrid"):
            if m in bench.get("hira", {}):
                rows.append({"component": f"HIRA search ({m})", "single_ms": bench["hira"][m]["median_ms"],
                             "batch_per_s": None})
        st.dataframe(pd.DataFrame(rows).round(1), hide_index=True, width="stretch")
        env = bench["environment"]
        st.caption(f"{env['os']}, {env['cpu_count']} logical cores, GPU {env['gpu'] or 'none'}. Wall-clock medians.")

# ------------------------------------------------------------------ Explorer
with T["Incident Explorer"]:
    p = DATA_PROCESSED / "hira_corpus.parquet"
    if not p.exists():
        missing("Narrative corpus", "python scripts/build_hira_index.py")
    else:
        df = pd.read_parquet(p)
        c1, c2, c3 = st.columns(3)
        sec = c1.multiselect("Sector", sorted(df["sector"].dropna().unique()))
        ev = c2.multiselect("Event type", sorted(df["event_name"].dropna().unique()))
        kw = c3.text_input("Keyword in narrative")
        view = df
        if sec:
            view = view[view["sector"].isin(sec)]
        if ev:
            view = view[view["event_name"].isin(ev)]
        if kw:
            view = view[view["text"].str.contains(kw, case=False, na=False)]
        st.metric("Matching severe-injury reports", f"{len(view):,}")
        if len(view):
            yr = view.dropna(subset=["year"]).groupby(["year", "event_name"]).size().reset_index(name="reports")
            chart(px.bar(yr, x="year", y="reports", color="event_name", color_discrete_map=EVENT_COLORS,
                         category_orders={"event_name": EVENT_ORDER},
                         labels={"event_name": "Event", "reports": "Reports", "year": ""})
                  .update_traces(marker_line_width=1.5, marker_line_color="#14171c"), height=340)
        st.dataframe(view[["year", "sector", "event_name", "nature_title", "part_title", "text"]].head(300),
                     hide_index=True, width="stretch", column_config={
                         "year": st.column_config.NumberColumn("Year", format="%d"), "sector": "Sector",
                         "event_name": "Event", "nature_title": "Injury", "part_title": "Body part",
                         "text": st.column_config.TextColumn("Narrative", width="large")})

# ------------------------------------------------------------------ PPE
with T["PPE Checker"]:
    st.info("PPE detection (YOLO on open construction-PPE datasets) is a planned add-on module (objective O7) "
            "and has not been built yet.")

# ------------------------------------------------------------------ About
with T["About & Limitations"]:
    st.markdown("""
**Data** – OSHA Severe Injury Reports 2015–2025; OSHA ITA Form 300A summaries and Form 300/301 case detail 2023–24.
All public.

**Evaluation design** – time-based split (train ≤ 2022, tune on 2023, test once on 2024–25); macro-F1 with
bootstrap CIs; calibration (ECE); paired tests between models; human-review threshold analysis.

**Main limitations**
- Labels are OSHA codes (SIR) or OSHA *predicted* codes (ITA) – not independently verified.
- SIR covers severe injuries only; performance is lower on everyday recordables.
- OSHA changed animal/insect coding in 2024; handled by label harmonisation.
- Risk matrix: denominator limited to establishments with ≥ 1 case; days-away metric under-ranks fatal, rare hazards.
- HIRA retrieval relevance was judged by an AI; a human validation attempt did not yield usable labels.
- US data and US industry mix; transfer to Indian plants is untested.

**Status** – academic prototype, validated offline. Not deployed, not certified, not compliant with any standard by claim.
""")

st.markdown('<div class="sl-foot">SafetyLens · academic prototype built on open OSHA data (Severe Injury Reports, '
            'ITA Forms 300A/300/301). Models are validated offline against OSHA\'s own codes; this is not a deployed '
            'or certified safety system and does not replace a competent person\'s hazard identification or risk '
            'assessment. MIT licence.</div>', unsafe_allow_html=True)
