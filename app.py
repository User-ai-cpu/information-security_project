"""
AI-NIDS — app.py

Streamlit dashboard entry point.

Run with:
    streamlit run app.py

Pages
-----
1. Overview          — project status, model status, key counts
2. Analyse Traffic   — upload CSV, run detection, show progress
3. Alerts            — searchable, filterable alert list
4. Flow Details      — individual flow inspection
5. Visual Analytics  — charts and time trends
6. Model Evaluation  — metrics, confusion matrices, comparison
7. Export            — download results as CSV
"""

from __future__ import annotations

import copy
import html
import json
import sys
import time
import traceback
from pathlib import Path

# ── Make src/ importable & hot-reload safe on Streamlit Cloud ────────────────
_ROOT = Path(__file__).parent.resolve()
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


def _sync_local_nids_modules(src_dir: Path) -> None:
    """Evict stale cached ``nids`` modules when ``src/nids/*.py`` changes on hot-deploy."""
    pkg_dir = src_dir / "nids"
    if not pkg_dir.exists():
        return
    current_snapshot = {
        str(p): p.stat().st_mtime_ns for p in pkg_dir.rglob("*.py")
    }
    prev_snapshot = getattr(sys, "_nids_mtime_snapshot", None)
    src_prefix = str(src_dir.resolve())
    stale_path = any(
        (m := sys.modules.get(k)) is not None
        and getattr(m, "__file__", None) is not None
        and not str(Path(m.__file__).resolve()).startswith(src_prefix)
        for k in list(sys.modules)
        if k == "nids" or k.startswith("nids.")
    )
    if prev_snapshot != current_snapshot or stale_path:
        for k in [k for k in list(sys.modules) if k == "nids" or k.startswith("nids.")]:
            sys.modules.pop(k, None)
        setattr(sys, "_nids_mtime_snapshot", current_snapshot)


_sync_local_nids_modules(_SRC)

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from nids.utils import load_config, get_logger, Timer
from nids.hybrid_detector import AlertStatus
from nids.ui_theme import (
    PALETTE,
    PASTEL_HEATMAP_SCALE,
    apply_plotly_theme,
    inject_global_theme_css,
    render_analysis_summary_card,
    render_kpi_card,
    render_page_header,
    render_sidebar_brand,
    render_sidebar_model_status,
    status_badge_html,
)

logger = get_logger("app")

# ---------------------------------------------------------------------------
# Page config — must be the FIRST Streamlit call
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI-NIDS | Network Intrusion Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Centralized warm-cream & pastel SaaS theme
# ---------------------------------------------------------------------------
inject_global_theme_css()

# ---------------------------------------------------------------------------
# Session-state keys
# ---------------------------------------------------------------------------
_STATE_KEYS = {
    "results_df": None,          # full analysis results DataFrame
    "raw_df": None,              # raw loaded DataFrame (for display)
    "summary": None,             # analysis summary dict
    "supervised_artefact": None, # loaded supervised model artefact
    "anomaly_artefact": None,    # loaded anomaly model artefact
    "config": None,              # settings dict
    "analysis_done": False,
    "models_loaded": False,
    "selected_flow_idx": None,
}

for key, default in _STATE_KEYS.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def _load_config_cached(config_path: str) -> dict:
    try:
        return load_config(config_path)
    except FileNotFoundError:
        return {}


@st.cache_resource(show_spinner=False)
def _load_single_model_cached(path_str: str, mtime_ns: int) -> object:
    """Load and share a trained model artefact across reruns and sessions."""
    import joblib
    return joblib.load(path_str)


def _load_models(config: dict) -> tuple[object | None, object | None]:
    """Attempt to load saved model artefacts from disk (cached by path + mtime)."""
    cfg_paths = config.get("paths", {})
    cfg_sup = config.get("supervised", {})
    cfg_an = config.get("anomaly", {})

    model_dir = Path(cfg_paths.get("model_dir", "models"))
    sup_path = model_dir / cfg_sup.get("model_filename", "supervised_pipeline.joblib")
    an_path = model_dir / cfg_an.get("model_filename", "anomaly_pipeline.joblib")

    supervised = None
    anomaly = None

    if sup_path.exists():
        try:
            sup_stat = sup_path.stat()
            supervised = _load_single_model_cached(
                str(sup_path.resolve()), sup_stat.st_mtime_ns
            )
            logger.info("Loaded supervised model from %s", sup_path)
        except Exception as exc:
            st.warning(f"⚠️ Could not load supervised model: {exc}")

    if an_path.exists():
        try:
            an_stat = an_path.stat()
            anomaly = _load_single_model_cached(
                str(an_path.resolve()), an_stat.st_mtime_ns
            )
            logger.info("Loaded anomaly model from %s", an_path)
        except Exception as exc:
            st.warning(f"⚠️ Could not load anomaly model: {exc}")

    return supervised, anomaly


def _status_badge(status: str) -> str:
    return status_badge_html(status)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    render_sidebar_brand()

    page = st.radio(
        "Navigation",
        [
            "🏠 Overview",
            "🗂️ Dataset & Training",
            "🔍 Analyse Traffic",
            "🚨 Alerts",
            "📋 Flow Details",
            "📊 Visual Analytics",
            "📈 Model Evaluation",
            "💾 Export",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    config = _load_config_cached(str(_ROOT / "config" / "settings.yaml"))
    st.session_state["config"] = config

    if config:
        sup_ok = (
            Path(config.get("paths", {}).get("model_dir", "models"))
            / config.get("supervised", {}).get("model_filename", "supervised_pipeline.joblib")
        ).exists()
        an_ok = (
            Path(config.get("paths", {}).get("model_dir", "models"))
            / config.get("anomaly", {}).get("model_filename", "anomaly_pipeline.joblib")
        ).exists()
        raw_dir_sb = Path(config.get("paths", {}).get("raw_data_dir", "data/raw/CIC-IDS2017"))
        raw_count_sb = len(list(raw_dir_sb.glob("*.csv"))) if raw_dir_sb.exists() else 0
        render_sidebar_model_status(sup_ok, an_ok, raw_count_sb)
    else:
        st.warning("settings.yaml not found.")

    st.divider()
    st.caption(
        "**Offline Academic Mode** · Outputs are model-generated assessments "
        "requiring human review, not automated blocking or live capture."
    )


# ---------------------------------------------------------------------------
# Page 1 — Overview
# ---------------------------------------------------------------------------

if page == "🏠 Overview":
    render_page_header(
        "AI-Based Network Intrusion Detection System",
        "Offline cybersecurity flow analytics combining supervised DDoS detection with behavioural anomaly screening.",
        tag="OFFLINE BENCHMARK ANALYTICS",
    )

    col1, col2, col3, col4 = st.columns(4)
    results_df = st.session_state.get("results_df")

    total = len(results_df) if results_df is not None else 0
    n_attack = int((results_df["alert_status"] == "LIKELY_KNOWN_ATTACK").sum()) if results_df is not None else 0
    n_anomaly = int((results_df["alert_status"] == "ANOMALOUS_REVIEW").sum()) if results_df is not None else 0
    n_ok = int((results_df["alert_status"] == "NO_ALERT").sum()) if results_df is not None else 0

    with col1:
        render_kpi_card(
            "Total Flows Analysed",
            f"{total:,}",
            subtitle="Current session batch" if results_df is not None else "Run analysis to populate",
            icon="📡",
            tone="blue",
        )
    with col2:
        render_kpi_card(
            "Likely Known Attacks",
            f"{n_attack:,}",
            subtitle="Supervised DDoS detections",
            icon="⚠️",
            tone="coral",
            accent_surface=True,
        )
    with col3:
        render_kpi_card(
            "Anomalies · Investigate",
            f"{n_anomaly:,}",
            subtitle="Unusual flows for review",
            icon="🔎",
            tone="purple",
            accent_surface=True,
        )
    with col4:
        render_kpi_card(
            "Benign · No Alert",
            f"{n_ok:,}",
            subtitle="Cleared network flows",
            icon="✓",
            tone="peach",
        )

    st.markdown("<div style='height: 1rem'></div>", unsafe_allow_html=True)

    c_arch, c_scope = st.columns([3, 2])
    with c_arch:
        st.markdown(
            """
            <div class="nids-panel">
                <h3 style="margin-top:0;">Hybrid Detection Architecture</h3>
                <p style="color:#6B7280; font-size:0.9rem; margin-bottom:12px;">
                    Each flow is evaluated independently by both models before the transparent rule-based policy assigns an alert category:
                </p>
                <div style="display:flex; flex-direction:column; gap:10px;">
                    <div><span class="badge-attack">⚠ LIKELY KNOWN ATTACK</span>
                        <span style="font-size:0.88rem; color:#252832; margin-left:8px;">Random Forest predicts a known attack class above its calibrated threshold.</span>
                    </div>
                    <div><span class="badge-anomaly">🔍 ANOMALY · INVESTIGATE</span>
                        <span style="font-size:0.88rem; color:#252832; margin-left:8px;">Isolation Forest flags unusual flow behaviour when no known attack class is matched.</span>
                    </div>
                    <div><span class="badge-ok">✓ BENIGN · NO ALERT</span>
                        <span style="font-size:0.88rem; color:#252832; margin-left:8px;">Neither detector crosses its validated alert threshold.</span>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_scope:
        st.markdown(
            """
            <div class="nids-panel">
                <h3 style="margin-top:0;">Operational Boundaries</h3>
                <ul style="color:#6B7280; font-size:0.88rem; line-height:1.65; padding-left:18px; margin-bottom:0;">
                    <li><strong>Offline benchmark analysis</strong> on public flow datasets (CIC-IDS2017).</li>
                    <li><strong>No live packet sniffing</strong> or automated firewall blocking.</li>
                    <li><strong>Explainable outputs:</strong> individual model scores are always preserved alongside hybrid alerts.</li>
                    <li><strong>Zero-day realism:</strong> anomalies indicate statistical deviation, not confirmed attacks.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if not st.session_state.get("analysis_done"):
        st.info(
            "No analysis has been run yet. "
            "Upload or select a CSV file in **Analyse Traffic**, or inspect/retrain models in **Dataset & Training**.",
        )
    else:
        summary = st.session_state.get("summary")
        if summary:
            render_analysis_summary_card(summary)


# ---------------------------------------------------------------------------
# Page 1b — Dataset & Training
# ---------------------------------------------------------------------------

elif page == "🗂️ Dataset & Training":
    render_page_header(
        "Dataset Explorer, Model Training & Evaluation",
        "Inspect CIC-IDS2017 CSV schemas, train leakage-aware models, calibrate validation thresholds, and regenerate 3-way benchmarks.",
        tag="PIPELINE WORKSPACE",
    )

    config = copy.deepcopy(st.session_state.get("config") or {})
    cfg_paths = config.get("paths", {})
    raw_dir = Path(cfg_paths.get("raw_data_dir", "data/raw/CIC-IDS2017"))
    eval_dir = Path(cfg_paths.get("evaluation_dir", "reports/evaluation"))

    tab_ds, tab_train, tab_eval = st.tabs([
        "1. Dataset Explorer", "2. Train Models", "3. Full 3-Way Evaluation"
    ])

    with tab_ds:
        st.subheader("Raw CIC-IDS2017 Files")
        raw_files = sorted(raw_dir.glob("*.csv")) if raw_dir.exists() else []
        if raw_files:
            file_rows = [
                {
                    "File": f.name,
                    "Size (MB)": round(f.stat().st_size / (1024 * 1024), 2),
                }
                for f in raw_files
            ]
            st.dataframe(pd.DataFrame(file_rows), width="stretch")
        else:
            st.warning(
                f"No CIC-IDS2017 CSV files found in `{raw_dir}`. "
                "Place CSVs there (see `data/README.md`) or fetch the 3 core public CSVs below."
            )
            if st.button("⬇️ Download Core CIC-IDS2017 CSVs (~330 MB)", key="btn_dl_cic"):
                from scripts.download_cicids2017 import download_files, DEFAULT_FILES
                with st.spinner("Downloading CIC-IDS2017 CSV files from Hugging Face mirror…"):
                    download_files(DEFAULT_FILES, raw_dir)
                st.success("Download complete. Refresh or click Inspect & Validate below.")
                st.rerun()

        row_cap = st.number_input(
            "Max rows per file during inspection (0 = full file)",
            min_value=0,
            max_value=1_000_000,
            value=0,
            step=50_000,
        )
        if st.button("🔎 Inspect & Validate Dataset", disabled=not raw_files, type="primary"):
            from nids.explore_dataset import inspect_raw_datasets, write_dataset_summary_reports
            with st.spinner("Inspecting CSV schemas, labels, duplicates, and Inf/NaN values…"):
                summary = inspect_raw_datasets(
                    config,
                    max_rows_per_file=int(row_cap) if row_cap > 0 else None,
                )
                write_dataset_summary_reports(summary, eval_dir)
            st.success("Dataset exploration summary saved to `reports/evaluation/dataset_summary.json` & `.md`.")

        ds_summary_path = eval_dir / "dataset_summary.json"
        if ds_summary_path.exists():
            with ds_summary_path.open(encoding="utf-8") as fh:
                ds_sum = json.load(fh)
            st.divider()
            st.subheader("Latest Dataset Summary")
            st.caption(
                f"Generated: {ds_sum.get('generated_at', '—')} | "
                f"Schema consistent: {ds_sum.get('schema_consistent_across_files')} "
                f"({ds_sum.get('n_common_columns')} common columns)"
            )
            per_file = [
                {
                    "File": f["file_name"],
                    "Size": f["file_size_human"],
                    "Raw Rows": f["n_rows_raw"],
                    "After Dedup": f["n_rows_after_dedup"],
                    "Duplicates": f["duplicates_removed"],
                    "Missing": f["n_missing_values"],
                    "Inf": f["n_infinite_values"],
                    "Constant Cols": len(f["constant_columns"]),
                    "Status": "PASS" if f["validation_passed"] else "FAIL",
                }
                for f in ds_sum.get("files", [])
            ]
            if per_file:
                st.dataframe(pd.DataFrame(per_file), width="stretch")

            with st.expander("Observed Label Mappings & Schema Notes"):
                st.json(ds_sum.get("observed_label_mapping", {}))
                schema_doc = _ROOT / "docs" / "DATASET_SCHEMA.md"
                if schema_doc.exists():
                    st.markdown(schema_doc.read_text(encoding="utf-8"))

    with tab_train:
        st.subheader("Configure & Train Models")
        st.caption(
            "All preprocessing (imputation, variance filtering, scaling) is fitted strictly on training data. "
            "Decision thresholds are calibrated on the validation split, never the test split."
        )

        raw_files = sorted(raw_dir.glob("*.csv")) if raw_dir.exists() else []
        if not raw_files:
            st.info("Add CIC-IDS2017 CSVs in the **Dataset Explorer** tab first to train models.")
        else:
            c1, c2, c3 = st.columns(3)
            with c1:
                cfg_max_rows = st.number_input(
                    "Training dataset max_rows",
                    min_value=10_000,
                    max_value=1_000_000,
                    value=int(config.get("dataset", {}).get("max_rows") or 200_000),
                    step=50_000,
                )
                cfg_seed = st.number_input(
                    "Random seed",
                    min_value=0,
                    max_value=99999,
                    value=int(config.get("dataset", {}).get("random_seed", 42)),
                )
            with c2:
                rf_estimators = st.slider(
                    "Random Forest n_estimators",
                    min_value=50,
                    max_value=400,
                    value=int(config.get("supervised", {}).get("n_estimators", 200)),
                    step=50,
                )
                rf_depth = st.slider(
                    "Random Forest max_depth",
                    min_value=5,
                    max_value=50,
                    value=int(config.get("supervised", {}).get("max_depth") or 25),
                    step=5,
                )
            with c3:
                if_estimators = st.slider(
                    "Isolation Forest n_estimators",
                    min_value=50,
                    max_value=300,
                    value=int(config.get("anomaly", {}).get("n_estimators", 150)),
                    step=25,
                )
                if_target_fpr = st.slider(
                    "Anomaly validation target FPR",
                    min_value=0.01,
                    max_value=0.20,
                    value=float(config.get("anomaly", {}).get("target_fpr", 0.05)),
                    step=0.01,
                )

            run_cfg = copy.deepcopy(config)
            run_cfg.setdefault("dataset", {})["max_rows"] = int(cfg_max_rows)
            run_cfg["dataset"]["random_seed"] = int(cfg_seed)
            run_cfg.setdefault("supervised", {})["n_estimators"] = int(rf_estimators)
            run_cfg["supervised"]["max_depth"] = int(rf_depth)
            run_cfg.setdefault("anomaly", {})["n_estimators"] = int(if_estimators)
            run_cfg["anomaly"]["target_fpr"] = float(if_target_fpr)

            b1, b2 = st.columns(2)
            with b1:
                if st.button("🚀 Train Supervised Classifier (LR + RF)", type="primary"):
                    from nids.train_supervised import train_supervised
                    pbar = st.progress(0.0, text="Starting supervised training…")
                    status = st.empty()

                    def _sup_cb(msg: str, pct: float) -> None:
                        pbar.progress(min(max(pct, 0.0), 1.0), text=msg)
                        status.caption(msg)

                    try:
                        m = train_supervised(run_cfg, progress_callback=_sup_cb)
                        _load_single_model_cached.clear()
                        st.session_state["models_loaded"] = False
                        st.success(
                            f"Supervised training finished! Test Accuracy={m['classification_report']['accuracy']:.4f}, "
                            f"DDoS F1={m['classification_report']['DDOS_ATTACK']['f1-score']:.4f}, "
                            f"Benign FPR={m['false_positive_rate']:.5f}"
                        )
                    except Exception as exc:
                        st.error(f"Training failed: {exc}")

            with b2:
                if st.button("🌲 Train Anomaly Detector (Isolation Forest)", type="primary"):
                    from nids.train_anomaly import train_anomaly
                    pbar = st.progress(0.0, text="Starting anomaly training…")
                    status = st.empty()

                    def _an_cb(msg: str, pct: float) -> None:
                        pbar.progress(min(max(pct, 0.0), 1.0), text=msg)
                        status.caption(msg)

                    try:
                        m = train_anomaly(run_cfg, progress_callback=_an_cb)
                        _load_single_model_cached.clear()
                        st.session_state["models_loaded"] = False
                        st.success(
                            f"Anomaly training finished! Threshold={m['threshold_used']:.5f}, "
                            f"Benign FPR={m['false_positive_rate_benign']:.4f}, "
                            f"DDoS TPR={m['true_positive_rate_attack']:.4f}"
                        )
                    except Exception as exc:
                        st.error(f"Training failed: {exc}")

    with tab_eval:
        st.subheader("Full 3-Way Evaluation & Chart Generation")
        st.caption(
            "Compares Supervised (RF), Anomaly (IF), and Hybrid on the held-out chronological DDoS split "
            "and on the withheld PortScan unseen-attack capture, regenerating figures and `EVALUATION_REPORT.md`."
        )
        raw_files = sorted(raw_dir.glob("*.csv")) if raw_dir.exists() else []
        if st.button("📊 Run Full 3-Way Evaluation", disabled=not raw_files, type="primary"):
            from nids.evaluate_all import run_full_evaluation
            with st.spinner("Running 3-way evaluation across test split and held-out PortScan capture…"):
                res = run_full_evaluation(config)
            st.success(
                f"Evaluation complete ({res['known_ddos_test']['supervised']['n_test']:,} test flows, "
                f"{len(res['saved_figures'])} figures saved). View results in **📈 Model Evaluation**."
            )


# ---------------------------------------------------------------------------
# Page 2 — Analyse Traffic
# ---------------------------------------------------------------------------

elif page == "🔍 Analyse Traffic":
    render_page_header(
        "Analyse Network Traffic",
        "Upload a CIC-IDS2017 flow CSV or select a local dataset to run supervised DDoS classification and anomaly screening.",
        tag="BATCH DETECTION ENGINE",
    )

    config = st.session_state.get("config") or {}
    max_upload_mb = config.get("dashboard", {}).get("upload_limit_mb", 500)
    max_rows = config.get("dashboard", {}).get("max_analysis_rows", 100_000)

    cfg_paths = config.get("paths", {})
    raw_dir = Path(cfg_paths.get("raw_data_dir", "data/raw/CIC-IDS2017"))
    available_csvs = sorted(raw_dir.glob("*.csv")) if raw_dir.exists() else []

    selected_local = None
    sample_csv = Path(cfg_paths.get("sample_data_dir", "data/samples")) / "synthetic_sample.csv"
    local_options = ["— None —"] + [f.name for f in available_csvs]
    if sample_csv.exists():
        local_options.append("[SYNTHETIC TEST FIXTURE] synthetic_sample.csv")

    with st.container(border=True):
        col_src1, col_src2 = st.columns([3, 2])
        with col_src1:
            uploaded_file = st.file_uploader(
                f"Upload CSV file (max {max_upload_mb} MB)",
                type=["csv"],
                help="Place CIC-IDS2017 CSV files in data/raw/CIC-IDS2017/ or upload directly.",
            )
        with col_src2:
            selected_name = st.selectbox(
                "Or select a dataset from workspace",
                local_options,
            )
            if selected_name == "[SYNTHETIC TEST FIXTURE] synthetic_sample.csv":
                selected_local = sample_csv
                st.caption("Synthetic software-test fixture (not benchmark traffic).")
            elif selected_name != "— None —":
                selected_local = raw_dir / selected_name

            if not available_csvs:
                st.caption(
                    f"No raw CSVs in `{raw_dir}`. Upload a CSV on the left or fetch datasets in **Dataset & Training**."
                )

        # Ensure models are loaded so we can show calibrated default thresholds
        if not st.session_state.get("models_loaded"):
            sup_init, an_init = _load_models(config)
            st.session_state["supervised_artefact"] = sup_init
            st.session_state["anomaly_artefact"] = an_init
            st.session_state["models_loaded"] = True

        sup_art_cur = st.session_state.get("supervised_artefact")
        an_art_cur = st.session_state.get("anomaly_artefact")
        default_sup_thr = float(
            (sup_art_cur or {}).get("decision_threshold")
            or config.get("hybrid", {}).get("attack_probability_threshold", 0.60)
        )
        default_an_thr = float(
            (an_art_cur or {}).get("score_threshold")
            or config.get("anomaly", {}).get("score_threshold", -0.10)
        )

        col_ctrl, col_btn = st.columns([4, 1], vertical_alignment="bottom")
        with col_ctrl:
            analysis_row_limit = st.slider(
                "Row limit per run",
                min_value=1_000,
                max_value=int(max_rows),
                value=min(50_000, int(max_rows)),
                step=5_000,
            )
        with col_btn:
            run_clicked = st.button(
                "Run Analysis",
                type="primary",
                width="stretch",
                disabled=not (uploaded_file or selected_local),
            )

        with st.expander("Policy & threshold settings", expanded=False):
            use_anomaly_ui = st.checkbox(
                "Enable Isolation Forest anomaly signal (Hybrid mode)",
                value=bool(config.get("hybrid", {}).get("use_anomaly_detector", True)),
            )
            tcol1, tcol2 = st.columns(2)
            with tcol1:
                sup_thr_ui = st.slider(
                    "Supervised attack probability threshold",
                    min_value=0.10,
                    max_value=0.99,
                    value=min(max(default_sup_thr, 0.10), 0.99),
                    step=0.01,
                )
            with tcol2:
                an_thr_ui = st.slider(
                    "Anomaly score threshold (flag scores below)",
                    min_value=-0.30,
                    max_value=0.20,
                    value=min(max(default_an_thr, -0.30), 0.20),
                    step=0.005,
                    format="%.3f",
                )

    just_ran = False
    if run_clicked:
        from nids.data_loader import load_uploaded_file, load_dataset
        from nids.validation import validate_dataset, DataValidationError
        from nids.preprocessing import clean_dataframe
        from nids.feature_selection import get_safe_feature_columns
        from nids.predict import run_inference
        from nids.hybrid_detector import HybridDetector
        from nids.reporting import build_analysis_summary

        progress_slot = st.empty()

        def _prog(msg: str, pct: float) -> None:
            progress_slot.progress(pct, text=msg)

        try:
            # Release previous run buffers first to keep container RAM headroom high
            st.session_state["results_df"] = None
            st.session_state["raw_df"] = None

            # 1. Load (enforce upload size limit before reading into memory)
            _prog("Loading dataset…", 0.08)
            if uploaded_file:
                max_bytes = int(max_upload_mb) * 1024 * 1024
                if getattr(uploaded_file, "size", 0) > max_bytes:
                    progress_slot.empty()
                    st.error(
                        f"Uploaded file exceeds the configured {max_upload_mb} MB limit."
                    )
                    st.stop()
                raw_df = load_uploaded_file(uploaded_file, max_rows=analysis_row_limit)
                loaded_files = [uploaded_file.name]
            else:
                raw_df, loaded_files = load_dataset(
                    data_dir=selected_local.parent,
                    max_rows=analysis_row_limit,
                    file_filter=selected_local.name,
                )

            # 2. Validate (skip full-row duplicate hashing since batch inference scores all rows)
            _prog("Validating schema and feature columns…", 0.22)
            cfg_feat = config.get("features", {})
            exclude_always = cfg_feat.get("exclude_always", [])
            report = validate_dataset(
                raw_df,
                exclude_columns=exclude_always,
                check_duplicates=False,
            )
            if report.has_errors:
                progress_slot.empty()
                st.error("Dataset validation failed:\n" + "\n".join(report.errors))
                for w in report.warnings:
                    st.warning(w)
                st.stop()

            label_col = report.detected_label_column
            raw_df, _ = clean_dataframe(
                raw_df,
                label_col=label_col,
                extra_exclude=exclude_always,
                drop_duplicates=False,
            )

            # 3. Load models
            _prog("Checking trained model pipelines…", 0.38)
            if not st.session_state.get("models_loaded"):
                sup, an = _load_models(config)
                st.session_state["supervised_artefact"] = sup
                st.session_state["anomaly_artefact"] = an
                st.session_state["models_loaded"] = True

            sup_art = st.session_state.get("supervised_artefact")
            an_art = st.session_state.get("anomaly_artefact")

            if sup_art is None and an_art is None:
                progress_slot.empty()
                st.warning(
                    "No trained models found in `models/`. "
                    "Train the models first in **Dataset & Training**."
                )
                st.stop()

            # 4. Build feature view directly from cleaned DataFrame (zero redundant copies)
            _prog("Preparing feature matrix…", 0.52)
            feature_cols = get_safe_feature_columns(
                raw_df,
                label_col=label_col,
                extra_exclude=exclude_always,
            )
            X = raw_df[feature_cols]

            # 5. Run inference
            _prog("Running supervised and anomaly models…", 0.68)
            with Timer("Inference") as t:
                inference_df = run_inference(sup_art, an_art, X)

            # 6. Apply hybrid decision (using UI/calibrated thresholds)
            _prog("Applying hybrid decision policy…", 0.86)
            hybrid = HybridDetector(
                attack_prob_threshold=float(sup_thr_ui),
                use_anomaly=bool(use_anomaly_ui),
                anomaly_score_threshold=float(an_thr_ui),
            )
            hybrid_results = hybrid.decide_batch(
                supervised_predictions=inference_df["supervised_prediction"],
                supervised_probabilities=inference_df["supervised_probability"],
                anomaly_scores=inference_df["anomaly_score"],
            )

            # 7. Assemble full results in-place without duplicating raw_df in RAM
            results_df = raw_df.reset_index(drop=True)
            for col in hybrid_results.columns:
                results_df[col] = hybrid_results[col].to_numpy()

            st.session_state["results_df"] = results_df
            st.session_state["analysis_done"] = True

            summary = build_analysis_summary(results_df, loaded_files, t.elapsed, config)
            st.session_state["summary"] = summary
            st.session_state["analysis_warnings"] = list(report.warnings)

            progress_slot.empty()
            just_ran = True
            render_analysis_summary_card(summary, warnings=report.warnings)

        except DataValidationError as exc:
            progress_slot.empty()
            st.error(f"Validation error: {exc}")
        except Exception as exc:
            progress_slot.empty()
            st.error(f"Unexpected error: {exc}")
            with st.expander("Traceback"):
                st.code(traceback.format_exc())

    if not just_ran and st.session_state.get("analysis_done") and st.session_state.get("summary"):
        render_analysis_summary_card(
            st.session_state["summary"],
            warnings=st.session_state.get("analysis_warnings"),
        )


# ---------------------------------------------------------------------------
# Page 3 — Alerts
# ---------------------------------------------------------------------------

elif page == "🚨 Alerts":
    render_page_header(
        "Security Alerts & Triage",
        "Search, filter, and prioritise flagged DDoS detections and anomalous flows requiring human investigation.",
        tag="ALERT QUEUE",
    )

    results_df = st.session_state.get("results_df")
    if results_df is None:
        st.info("No analysis results yet.  Run analysis in the **Analyse Traffic** page.", icon="ℹ️")
        st.stop()

    ak1, ak2, ak3 = st.columns(3)
    with ak1:
        render_kpi_card(
            "Likely Known Attacks",
            f"{int((results_df['alert_status'] == 'LIKELY_KNOWN_ATTACK').sum()):,}",
            subtitle="High-confidence classifier alerts",
            icon="⚠️",
            tone="coral",
            accent_surface=True,
        )
    with ak2:
        render_kpi_card(
            "Anomalies · Investigate",
            f"{int((results_df['alert_status'] == 'ANOMALOUS_REVIEW').sum()):,}",
            subtitle="Isolation Forest deviations",
            icon="🔎",
            tone="purple",
            accent_surface=True,
        )
    with ak3:
        render_kpi_card(
            "Benign · No Alert",
            f"{int((results_df['alert_status'] == 'NO_ALERT').sum()):,}",
            subtitle="Flows below alert thresholds",
            icon="✓",
            tone="blue",
        )
    st.markdown("<div style='height: 0.9rem'></div>", unsafe_allow_html=True)

    # Filters & search
    col_f1, col_f2, col_f3, col_f4 = st.columns([2, 2, 1, 1])
    with col_f1:
        status_filter = st.multiselect(
            "Filter by alert status",
            options=["LIKELY_KNOWN_ATTACK", "ANOMALOUS_REVIEW", "NO_ALERT"],
            default=["LIKELY_KNOWN_ATTACK", "ANOMALOUS_REVIEW"],
        )
    with col_f2:
        search_query = st.text_input(
            "Search alerts (prediction, reason, label, or file)",
            value="",
            placeholder="e.g. DDOS, threshold, PortScan…",
        ).strip()
    with col_f3:
        min_conf = st.slider("Min confidence", 0.0, 1.0, 0.0, 0.05)
    with col_f4:
        max_rows_display = st.number_input(
            "Max rows to display", min_value=10, max_value=10_000, value=500, step=100
        )

    filtered = results_df[results_df["alert_status"].isin(status_filter)]
    if min_conf > 0 and "supervised_probability" in filtered.columns:
        filtered = filtered[filtered["supervised_probability"].fillna(0) >= min_conf]
    if search_query:
        search_cols = [
            c for c in ["source_file", "supervised_prediction", "alert_reason", "Label"]
            if c in filtered.columns
        ]
        if search_cols:
            mask = pd.Series(False, index=filtered.index)
            for c in search_cols:
                mask = mask | filtered[c].astype(str).str.contains(search_query, case=False, na=False)
            filtered = filtered[mask]

    st.caption(f"Showing {min(len(filtered), max_rows_display):,} of {len(filtered):,} matching flows")

    display_cols = [
        c for c in [
            "source_file", "Label", "alert_status", "supervised_prediction",
            "supervised_probability", "anomaly_score", "anomaly_flag",
            "alert_reason",
        ]
        if c in filtered.columns
    ]

    display_df = filtered[display_cols].head(max_rows_display).reset_index(drop=True)

    if display_df.empty:
        st.success("✅ No alerts matching the current filter.")
    else:
        st.dataframe(
            display_df,
            width="stretch",
            column_config={
                "supervised_probability": st.column_config.ProgressColumn(
                    "Confidence", min_value=0, max_value=1,
                ),
                "anomaly_score": st.column_config.NumberColumn(
                    "Anomaly Score", format="%.4f"
                ),
                "anomaly_flag": st.column_config.CheckboxColumn("Flagged"),
            },
        )

        # Row selection for Flow Details
        selected_idx = st.number_input(
            "Select row index to inspect in Flow Details",
            min_value=0,
            max_value=max(0, len(display_df) - 1),
            value=0,
        )
        if st.button("🔎 Inspect this flow"):
            # Map display index back to results_df index
            actual_idx = filtered.index[selected_idx] if selected_idx < len(filtered) else 0
            st.session_state["selected_flow_idx"] = actual_idx
            st.info("Switch to **📋 Flow Details** to see the full record.")


# ---------------------------------------------------------------------------
# Page 4 — Flow Details
# ---------------------------------------------------------------------------

elif page == "📋 Flow Details":
    render_page_header(
        "Individual Flow Investigation",
        "Inspect per-flow model predictions, calibrated thresholds, anomaly scores, and key feature comparisons.",
        tag="FLOW FORENSICS",
    )

    results_df = st.session_state.get("results_df")
    if results_df is None:
        st.info("No analysis results yet.", icon="ℹ️")
        st.stop()

    default_idx = min(int(st.session_state.get("selected_flow_idx") or 0), max(0, len(results_df) - 1))
    idx = int(st.number_input("Row index", min_value=0, max_value=max(0, len(results_df) - 1), value=default_idx))

    row = results_df.iloc[idx]

    alert_status = row.get("alert_status", "—")
    src_name = html.escape(str(row.get("source_file", "—")))
    reason_safe = html.escape(str(row.get("alert_reason", "—")))
    st.markdown(
        f"""
        <div class="nids-panel">
            <div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:10px; margin-bottom:10px;">
                <div>{_status_badge(alert_status)}</div>
                <span style="font-size:0.82rem; color:#6B7280;">Flow Record <strong>#{idx:,}</strong> · Source: <code>{src_name}</code></span>
            </div>
            <div style="font-size:0.92rem; color:#252832;">
                <strong>Decision Rationale:</strong> {reason_safe}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    sup_prob = row.get("supervised_probability")
    anom_score = row.get("anomaly_score")
    col1, col2, col3 = st.columns(3)
    with col1:
        pred_val = str(row.get("supervised_prediction") or "—")
        render_kpi_card(
            "Supervised Prediction",
            pred_val,
            subtitle="Random Forest class output",
            icon="🎯",
            tone="coral" if pred_val != "BENIGN" and pred_val != "—" else "blue",
        )
    with col2:
        render_kpi_card(
            "Classifier Confidence",
            f"{sup_prob:.2%}" if pd.notna(sup_prob) else "—",
            subtitle="Predicted class probability",
            icon="📐",
            tone="peach",
        )
    with col3:
        render_kpi_card(
            "Anomaly Score",
            f"{anom_score:.4f}" if pd.notna(anom_score) else "—",
            subtitle="Lower / negative = more unusual",
            icon="🧭",
            tone="purple",
        )

    st.divider()
    sup_art = st.session_state.get("supervised_artefact")
    if sup_art and sup_art.get("metrics", {}).get("top_feature_importances"):
        st.subheader("Key Model Features for This Flow")
        top_feats = sup_art["metrics"]["top_feature_importances"][:10]
        feat_rows = []
        for item in top_feats:
            fname = item["feature"]
            if fname in row.index:
                feat_rows.append({
                    "Feature": fname,
                    "Flow Value": row[fname],
                    "RF Global Importance": round(item["importance"], 4),
                    "Dataset Median": results_df[fname].median() if pd.api.types.is_numeric_dtype(results_df[fname]) else None,
                })
        if feat_rows:
            st.dataframe(pd.DataFrame(feat_rows), width="stretch")

    st.subheader("All Available Fields")
    display_row = row.drop(
        labels=["alert_status", "alert_reason", "supervised_prediction",
                "supervised_probability", "anomaly_score", "anomaly_flag"],
        errors="ignore",
    )
    fields_df = (
        display_row.astype(str)
        .to_frame(name="Value")
        .reset_index()
        .rename(columns={"index": "Field"})
    )
    st.dataframe(fields_df, width="stretch")

    st.caption(
        "ℹ️ Anomaly scores from Isolation Forest: more negative = more unusual.  "
        "A flagged flow is *suspicious*, not a confirmed attack."
    )


# ---------------------------------------------------------------------------
# Page 5 — Visual Analytics
# ---------------------------------------------------------------------------

elif page == "📊 Visual Analytics":
    render_page_header(
        "Visual Traffic Analytics",
        "Explore alert distributions, anomaly score histograms, class predictions, and temporal flow trends.",
        tag="VISUAL TELEMETRY",
    )

    results_df = st.session_state.get("results_df")
    if results_df is None:
        st.info("Run analysis first to see charts.", icon="ℹ️")
        st.stop()

    from nids.evaluation import (
        plot_alert_distribution,
        plot_anomaly_score_distribution,
        plot_time_trend,
    )

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(plot_alert_distribution(results_df), width="stretch")

    with col2:
        if "anomaly_score" in results_df.columns and results_df["anomaly_score"].notna().any():
            scores = results_df["anomaly_score"].dropna().values
            labels_arr = None
            if "Label" in results_df.columns:
                valid_score_df = results_df[results_df["anomaly_score"].notna()]
                labels_arr = (valid_score_df["Label"].astype(str).str.upper() != "BENIGN").astype(int).values
            an_art = st.session_state.get("anomaly_artefact")
            threshold = an_art.get("score_threshold") if an_art else None
            st.plotly_chart(
                plot_anomaly_score_distribution(scores, labels=labels_arr, threshold=threshold),
                width="stretch",
            )
        else:
            st.info("Anomaly scores not available.")

    # Predicted / ground-truth class distribution
    if "supervised_prediction" in results_df.columns:
        pred_counts = results_df["supervised_prediction"].value_counts().reset_index()
        pred_counts.columns = ["Predicted Class", "Flows"]
        bar_colours = [
            PALETTE["pastel_blue"] if str(c).upper() == "BENIGN" else PALETTE["pastel_coral"]
            for c in pred_counts["Predicted Class"]
        ]
        bar_borders = [
            PALETTE["benign_ink"] if str(c).upper() == "BENIGN" else PALETTE["attack_ink"]
            for c in pred_counts["Predicted Class"]
        ]
        fig_pred = go.Figure(go.Bar(
            x=pred_counts["Predicted Class"],
            y=pred_counts["Flows"],
            marker=dict(color=bar_colours, line=dict(color=bar_borders, width=1.1)),
            text=[f"{v:,}" for v in pred_counts["Flows"]],
            textposition="outside",
            textfont=dict(color=PALETTE["text_primary"]),
        ))
        apply_plotly_theme(fig_pred, title="Supervised Classifier Predictions")
        max_pred_y = float(pred_counts["Flows"].max()) if len(pred_counts) else 1.0
        fig_pred.update_layout(
            xaxis_title="Class",
            yaxis_title="Number of Flows",
            yaxis=dict(range=[0, max_pred_y * 1.16]),
        )
        st.plotly_chart(fig_pred, width="stretch")

    # Time trend
    st.divider()
    time_fig = plot_time_trend(results_df)
    if time_fig:
        st.plotly_chart(time_fig, width="stretch")
    else:
        st.info(
            "ℹ️ Time-based trend chart is not available because "
            "the dataset does not contain parseable timestamps, or timestamps "
            "were excluded from analysis.",
        )


# ---------------------------------------------------------------------------
# Page 6 — Model Evaluation
# ---------------------------------------------------------------------------

elif page == "📈 Model Evaluation":
    render_page_header(
        "Academic Model Evaluation",
        "Held-out test metrics, confusion matrices, feature importances, and unseen-attack generalisation results on CIC-IDS2017.",
        tag="BENCHMARK VALIDATION",
    )

    import json
    cfg_paths = (st.session_state.get("config") or {}).get("paths", {})
    eval_dir = Path(cfg_paths.get("evaluation_dir", "reports/evaluation"))

    sup_metrics = None
    an_metrics = None
    hybrid_comp = None

    sup_metrics_path = eval_dir / "supervised_metrics.json"
    an_metrics_path = eval_dir / "anomaly_metrics.json"
    hybrid_comp_path = eval_dir / "hybrid_comparison.json"

    if sup_metrics_path.exists():
        with sup_metrics_path.open(encoding="utf-8") as fh:
            sup_metrics = json.load(fh)

    if an_metrics_path.exists():
        with an_metrics_path.open(encoding="utf-8") as fh:
            an_metrics = json.load(fh)

    if hybrid_comp_path.exists():
        with hybrid_comp_path.open(encoding="utf-8") as fh:
            hybrid_comp = json.load(fh)

    if sup_metrics is None and an_metrics is None:
        st.warning(
            "No evaluation metrics found in `reports/evaluation/`.  "
            "Train the models first to generate metrics."
        )
        st.stop()

    from nids.evaluation import build_comparison_table

    tab_sup, tab_an, tab_comp, tab_rep = st.tabs([
        "Supervised Model", "Anomaly Detector", "Comparison & Unseen Attack", "Evaluation Report"
    ])

    with tab_sup:
        if sup_metrics:
            st.subheader("Random Forest Classifier — Test Metrics")
            cr = sup_metrics.get("classification_report", {})
            m_df = pd.DataFrame(cr).T
            st.dataframe(m_df.style.format("{:.4f}", na_rep="—"), width="stretch")

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("False Positive Rate", f"{sup_metrics.get('false_positive_rate', 0):.5f}")
            col2.metric("ROC-AUC", f"{sup_metrics.get('roc_auc', 0):.5f}" if sup_metrics.get("roc_auc") else "—")
            col3.metric("PR-AUC", f"{sup_metrics.get('pr_auc', 0):.5f}" if sup_metrics.get("pr_auc") else "—")
            col4.metric("Test Flows", f"{sup_metrics.get('n_test', 0):,}")

            cm = sup_metrics.get("confusion_matrix")
            if cm:
                fig_cm = go.Figure(go.Heatmap(
                    z=cm,
                    colorscale=PASTEL_HEATMAP_SCALE,
                    text=[[f"{v:,}" for v in row] for row in cm],
                    texttemplate="%{text}",
                    textfont={"color": PALETTE["text_primary"], "size": 13},
                    x=["Pred: BENIGN", "Pred: DDOS_ATTACK"],
                    y=["True: BENIGN", "True: DDOS_ATTACK"],
                ))
                apply_plotly_theme(
                    fig_cm,
                    title="Random Forest Confusion Matrix (Held-Out Test Set)",
                )
                st.plotly_chart(fig_cm, width="stretch")

            top_feats = sup_metrics.get("top_feature_importances")
            if top_feats:
                st.subheader("Top 15 Feature Importances (Random Forest)")
                tf_df = pd.DataFrame(top_feats).iloc[::-1]
                fig_fi = go.Figure(go.Bar(
                    x=tf_df["importance"],
                    y=tf_df["feature"],
                    orientation="h",
                    marker=dict(
                        color=PALETTE["pastel_blue"],
                        line=dict(color=PALETTE["brand"], width=1.0),
                    ),
                ))
                apply_plotly_theme(
                    fig_fi,
                    title="Top Random Forest Features",
                    height=440,
                )
                fig_fi.update_layout(xaxis_title="Mean Decrease in Impurity")
                st.plotly_chart(fig_fi, width="stretch")

            lr_base = sup_metrics.get("baseline_logistic_regression")
            if lr_base:
                st.subheader("Logistic Regression Baseline (Same Split)")
                st.dataframe(
                    pd.DataFrame(lr_base.get("classification_report", {})).T.style.format("{:.4f}", na_rep="—"),
                    width="stretch",
                )
        else:
            st.info("No supervised metrics available.")

    with tab_an:
        if an_metrics:
            st.subheader("Isolation Forest Anomaly Detector — Test Metrics")
            st.info(
                "ℹ️ **Interpretation:** An 'anomaly' flag means the flow differs from "
                "the benign traffic pattern seen during training.  "
                "It is *not* a confirmed attack.",
                icon="ℹ️",
            )
            cr = an_metrics.get("classification_report", {})
            m_df = pd.DataFrame(cr).T
            st.dataframe(m_df.style.format("{:.4f}", na_rep="—"), width="stretch")

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("FPR (Benign)", f"{an_metrics.get('false_positive_rate_benign', 0):.4f}")
            col2.metric("TPR (Known DDoS)", f"{an_metrics.get('true_positive_rate_attack', 0):.4f}")
            col3.metric("ROC-AUC", f"{an_metrics.get('roc_auc', 0):.4f}" if an_metrics.get("roc_auc") else "—")
            col4.metric("Threshold", f"{an_metrics.get('threshold_used', 0):.4f}")

            unseen = an_metrics.get("unseen_attack_experiment")
            if unseen:
                st.divider()
                st.subheader("Held-Out Unseen Attack Experiment (Withheld from Training)")
                st.caption(unseen.get("scope_disclaimer", ""))
                u1, u2, u3, u4 = st.columns(4)
                u1.metric("Attack Category", ", ".join(unseen.get("unseen_attack_labels", [])))
                u2.metric("TPR (Unseen Attack)", f"{unseen.get('true_positive_rate_attack', 0):.4f}")
                u3.metric("FPR (Benign)", f"{unseen.get('false_positive_rate_benign', 0):.4f}")
                u4.metric("ROC-AUC", f"{unseen.get('roc_auc', 0):.4f}" if unseen.get("roc_auc") else "—")
        else:
            st.info("No anomaly metrics available.")

    with tab_comp:
        st.subheader("Approach Comparison (Known DDoS Test Split)")
        hybrid_test_metrics = (hybrid_comp or {}).get("known_ddos_test", {}).get("hybrid")
        comp_table = build_comparison_table(sup_metrics, an_metrics, hybrid_test_metrics)
        st.dataframe(comp_table, width="stretch")

        if hybrid_comp and hybrid_comp.get("unseen_portscan_test"):
            st.subheader("Held-Out Unseen Attack Comparison (PortScan Capture)")
            unseen_data = hybrid_comp["unseen_portscan_test"]
            unseen_summary = {}
            for label, key in [
                ("Supervised (RF)", "supervised"),
                ("Anomaly (IF)", "anomaly"),
                ("Hybrid", "hybrid"),
            ]:
                m = unseen_data.get(key) or {}
                if m:
                    unseen_summary[label] = {
                        "Precision (Detected)": f"{m.get('precision_attack', 0):.4f}",
                        "Recall (Unseen PortScan)": f"{m.get('recall_attack', 0):.4f}",
                        "F1": f"{m.get('f1_attack', 0):.4f}",
                        "FPR (Benign)": f"{m.get('false_positive_rate', 0):.5f}",
                        "ROC-AUC": f"{m.get('roc_auc', 0):.4f}" if m.get("roc_auc") is not None else "—",
                    }
            if unseen_summary:
                st.dataframe(pd.DataFrame(unseen_summary).T, width="stretch")
        elif not hybrid_comp:
            st.caption(
                "Run `python -m nids.evaluate_all --config config/settings.yaml` "
                "to generate the full 3-way comparison (`hybrid_comparison.json`)."
            )

        fig_dir = Path(cfg_paths.get("figures_dir", "reports/figures"))
        pngs = sorted(fig_dir.glob("*.png")) if fig_dir.exists() else []
        if pngs:
            st.divider()
            st.subheader("Saved Evaluation Charts")
            for png in pngs:
                st.image(str(png), caption=png.stem.replace("_", " ").title(), width="stretch")

    with tab_rep:
        report_md_path = eval_dir / "EVALUATION_REPORT.md"
        if report_md_path.exists():
            report_text = report_md_path.read_text(encoding="utf-8")
            st.download_button(
                "📥 Download EVALUATION_REPORT.md",
                data=report_text.encode("utf-8"),
                file_name="EVALUATION_REPORT.md",
                mime="text/markdown",
                on_click="ignore",
            )
            st.markdown(report_text)
        else:
            st.info(
                "No evaluation report found yet. Run **3. Full 3-Way Evaluation** "
                "in **🗂️ Dataset & Training** to generate it."
            )


# ---------------------------------------------------------------------------
# Page 7 — Export
# ---------------------------------------------------------------------------

elif page == "💾 Export":
    render_page_header(
        "Export Analysis & Reports",
        "Download complete flow detection records, filtered alert subsets, JSON run summaries, and the academic evaluation report.",
        tag="DATA EXPORT",
    )

    results_df = st.session_state.get("results_df")
    if results_df is None:
        st.info("No results to export.  Run analysis first.", icon="ℹ️")
        st.stop()

    def _df_to_csv_bytes_fast(df_in: pd.DataFrame) -> bytes:
        """Serialize DataFrame to UTF-8 CSV bytes on-demand (PyArrow fast path)."""
        import io
        try:
            import pyarrow as pa
            import pyarrow.csv as pacsv

            buf = io.BytesIO()
            table = pa.Table.from_pandas(df_in, preserve_index=False)
            pacsv.write_csv(table, buf)
            return buf.getvalue()
        except Exception:
            return df_in.to_csv(index=False).encode("utf-8")

    ts_slug = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    n_total_exp = len(results_df)
    n_alerts_exp = int((results_df["alert_status"] != "NO_ALERT").sum())

    col1, col2 = st.columns(2)

    with col1:
        with st.container(border=True):
            st.subheader("Export all analysed flows")
            st.caption(f"Full dataset output including hybrid verdicts ({n_total_exp:,} rows).")
            st.download_button(
                label="📥 Download all results (CSV)",
                data=lambda: _df_to_csv_bytes_fast(results_df),
                file_name=f"nids_all_results_{ts_slug}.csv",
                mime="text/csv",
                on_click="ignore",
            )

    with col2:
        with st.container(border=True):
            st.subheader("Export flagged alerts only")
            st.caption(f"Filtered subset of attacks and anomalies ({n_alerts_exp:,} rows).")
            st.download_button(
                label=f"📥 Download alerts only ({n_alerts_exp:,} rows, CSV)",
                data=lambda: _df_to_csv_bytes_fast(
                    results_df[results_df["alert_status"] != "NO_ALERT"]
                ),
                file_name=f"nids_alerts_{ts_slug}.csv",
                mime="text/csv",
                on_click="ignore",
            )

    st.markdown("<div style='height: 0.6rem'></div>", unsafe_allow_html=True)
    c_extra1, c_extra2 = st.columns(2)
    with c_extra1:
        summary = st.session_state.get("summary")
        if summary:
            with st.container(border=True):
                st.subheader("Export analysis summary (JSON)")
                st.caption("Batch timing, throughput, and alert counts metadata.")
                st.download_button(
                    label="📥 Download summary (JSON)",
                    data=lambda: json.dumps(summary, indent=2, default=str).encode("utf-8"),
                    file_name=f"nids_summary_{ts_slug}.json",
                    mime="application/json",
                    on_click="ignore",
                )
    with c_extra2:
        eval_dir_exp = Path((st.session_state.get("config") or {}).get("paths", {}).get("evaluation_dir", "reports/evaluation"))
        rep_path_exp = eval_dir_exp / "EVALUATION_REPORT.md"
        if rep_path_exp.exists():
            with st.container(border=True):
                st.subheader("Export academic evaluation report")
                st.caption("Methodology, benchmark metrics, and unseen-attack discussion.")
                st.download_button(
                    label="📥 Download EVALUATION_REPORT.md",
                    data=lambda: rep_path_exp.read_text(encoding="utf-8").encode("utf-8"),
                    file_name="EVALUATION_REPORT.md",
                    mime="text/markdown",
                    on_click="ignore",
                )

    st.divider()
    st.caption(
        "⚠️ Exported files contain model-generated assessments only.  "
        "They are not certified security incident reports."
    )
