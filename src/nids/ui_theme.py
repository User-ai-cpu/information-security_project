"""
AI-NIDS — src/nids/ui_theme.py

Centralized visual theme, pastel color tokens, CSS styling, reusable HTML
card/badge helpers, and Plotly layout styling for the warm light-pastel
cybersecurity analytics interface.

Purely presentation-layer — contains no data processing or ML logic.
"""

from __future__ import annotations

import html
from typing import Optional

import plotly.graph_objects as go
import streamlit as st


# ---------------------------------------------------------------------------
# Color Palette & Design Tokens
# ---------------------------------------------------------------------------

PALETTE = {
    # Surfaces
    "bg_main": "#F6F1E8",
    "bg_secondary": "#F0E8D9",
    "bg_panel": "#FBF9F5",
    "bg_card": "#FFFFFF",
    "bg_sidebar": "#F2EBDD",
    # Text
    "text_primary": "#252832",
    "text_secondary": "#6B7280",
    "text_muted": "#9095A0",
    # Borders & grid
    "border": "#E7E2D8",
    "border_strong": "#D8CFC1",
    "grid": "#ECE6DC",
    # Pastel accents (fills)
    "pastel_blue": "#A9C8EA",
    "pastel_purple": "#C8A5E8",
    "pastel_pink": "#E8A6D4",
    "pastel_peach": "#F3C3A9",
    "pastel_coral": "#F2A5B7",
    "pastel_yellow": "#F2D5A7",
    "pastel_lavender": "#E6D9F5",
    # Semantic cybersecurity accents (richer strokes for lines/text contrast)
    "benign": "#7FB0E0",
    "benign_ink": "#2B547E",
    "benign_tint": "#EAF2FB",
    "attack": "#EA8CA3",
    "attack_ink": "#9E2F4B",
    "attack_tint": "#FCEBEF",
    "anomaly": "#B88CE0",
    "anomaly_ink": "#62378F",
    "anomaly_tint": "#F3ECFA",
    "peach_ink": "#8E4B2A",
    "peach_tint": "#FDF1EA",
    "yellow_ink": "#855B1A",
    "yellow_tint": "#FDF6E7",
    "neutral": "#9AA3B2",
    "brand": "#5B7DB1",
    "brand_hover": "#4A6B9C",
}

FONT_FAMILY = (
    "'Plus Jakarta Sans', 'DM Sans', 'Inter', -apple-system, "
    "BlinkMacSystemFont, 'Segoe UI', sans-serif"
)

# Soft pastel confusion-matrix colorscale (ivory -> soft lavender -> pastel blue)
PASTEL_HEATMAP_SCALE = [
    [0.0, "#FBF9F5"],
    [0.25, "#EEF3FA"],
    [0.6, "#CFE0F5"],
    [1.0, "#A9C8EA"],
]


# ---------------------------------------------------------------------------
# Global CSS Injection
# ---------------------------------------------------------------------------

def inject_global_theme_css() -> None:
    """Inject the centralized warm-cream & soft-pastel SaaS stylesheet."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@500;600;700&display=swap');

        /* ── Global Typography & Page Canvas ── */
        html, body, [class*="css"] {{
            font-family: {FONT_FAMILY};
            color: {PALETTE["text_primary"]};
        }}

        .stApp {{
            background-color: {PALETTE["bg_main"]};
            color: {PALETTE["text_primary"]};
        }}

        .stApp header[data-testid="stHeader"] {{
            background-color: rgba(246, 241, 232, 0.85);
            backdrop-filter: blur(8px);
            border-bottom: 1px solid transparent;
        }}

        .block-container {{
            padding-top: 2.1rem;
            padding-bottom: 3rem;
            padding-left: 2.4rem;
            padding-right: 2.4rem;
            max-width: 1380px;
        }}

        h1, h2, h3, h4 {{
            font-family: 'Plus Jakarta Sans', 'DM Sans', sans-serif !important;
            color: {PALETTE["text_primary"]} !important;
            letter-spacing: -0.02em;
        }}

        h1 {{ font-weight: 700 !important; font-size: 1.85rem !important; }}
        h2 {{ font-weight: 650 !important; font-size: 1.32rem !important; margin-top: 0.6rem !important; }}
        h3 {{ font-weight: 600 !important; font-size: 1.08rem !important; }}

        p, li, label, .stMarkdown {{
            color: {PALETTE["text_primary"]};
        }}

        .stCaption, [data-testid="stCaptionContainer"] p {{
            color: {PALETTE["text_secondary"]} !important;
            font-size: 0.86rem !important;
        }}

        hr {{
            border-color: {PALETTE["border"]} !important;
            margin: 1.4rem 0 !important;
        }}

        /* ── Modern SaaS Sidebar ── */
        section[data-testid="stSidebar"] {{
            background-color: {PALETTE["bg_sidebar"]} !important;
            border-right: 1px solid {PALETTE["border"]} !important;
        }}

        section[data-testid="stSidebar"] .block-container {{
            padding-top: 1.4rem !important;
            padding-left: 1.1rem !important;
            padding-right: 1.1rem !important;
        }}

        /* Sidebar Navigation Radio -> Clean SaaS Pill Menu (React-Aria + BaseWeb) */
        section[data-testid="stSidebar"] div[role="radiogroup"],
        section[data-testid="stSidebar"] [data-testid="stRadioGroup"] {{
            gap: 0.35rem !important;
        }}

        section[data-testid="stSidebar"] div[role="radiogroup"] > label,
        section[data-testid="stSidebar"] label[data-testid="stRadioOption"] {{
            display: flex !important;
            align-items: center !important;
            background: transparent;
            border: 1px solid transparent;
            border-radius: 13px !important;
            padding: 0.56rem 0.85rem !important;
            margin: 0 !important;
            transition: all 0.16s ease;
            cursor: pointer;
            width: 100% !important;
            box-sizing: border-box;
        }}

        section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover,
        section[data-testid="stSidebar"] label[data-testid="stRadioOption"]:hover {{
            background: {PALETTE["bg_secondary"]};
            border-color: {PALETTE["border"]};
        }}

        /* Hide raw radio circle inside sidebar nav */
        section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child,
        section[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child {{
            display: none !important;
        }}

        section[data-testid="stSidebar"] div[role="radiogroup"] > label p,
        section[data-testid="stSidebar"] label[data-testid="stRadioOption"] p {{
            font-size: 0.93rem !important;
            font-weight: 500 !important;
            color: {PALETTE["text_secondary"]} !important;
            margin: 0 !important;
        }}

        /* Active navigation pill */
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked),
        section[data-testid="stSidebar"] label[data-testid="stRadioOption"]:has(input:checked) {{
            background: {PALETTE["pastel_lavender"]} !important;
            border: 1px solid #D5C3EC !important;
            box-shadow: 0 3px 10px rgba(98, 55, 143, 0.07);
        }}

        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p,
        section[data-testid="stSidebar"] label[data-testid="stRadioOption"]:has(input:checked) p {{
            color: {PALETTE["text_primary"]} !important;
            font-weight: 600 !important;
        }}

        /* ── Native Streamlit Metric Containers ── */
        div[data-testid="stMetric"],
        div[data-testid="metric-container"] {{
            background-color: {PALETTE["bg_card"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 18px;
            padding: 16px 20px;
            box-shadow: 0 3px 14px rgba(37, 40, 50, 0.04);
        }}

        div[data-testid="stMetricLabel"] p {{
            color: {PALETTE["text_secondary"]} !important;
            font-size: 0.82rem !important;
            font-weight: 600 !important;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }}

        div[data-testid="stMetricValue"] {{
            color: {PALETTE["text_primary"]} !important;
            font-weight: 700 !important;
        }}

        /* ── Custom SaaS Surfaces, KPI Cards & Badges ── */
        .nids-brand-card {{
            background: {PALETTE["bg_panel"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 18px;
            padding: 14px 16px;
            margin-bottom: 1rem;
            box-shadow: 0 2px 10px rgba(37, 40, 50, 0.03);
        }}
        .nids-brand-row {{
            display: flex;
            align-items: center;
            gap: 11px;
        }}
        .nids-brand-icon {{
            width: 38px;
            height: 38px;
            border-radius: 12px;
            background: linear-gradient(135deg, {PALETTE["pastel_blue"]} 0%, {PALETTE["pastel_lavender"]} 100%);
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.15rem;
            flex-shrink: 0;
        }}
        .nids-brand-title {{
            font-weight: 700;
            font-size: 1.08rem;
            color: {PALETTE["text_primary"]};
            line-height: 1.2;
        }}
        .nids-brand-sub {{
            font-size: 0.76rem;
            color: {PALETTE["text_secondary"]};
            margin-top: 2px;
        }}

        .nids-sidebar-panel {{
            background: {PALETTE["bg_panel"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 16px;
            padding: 12px 14px;
            margin-top: 0.5rem;
        }}
        .nids-sidebar-heading {{
            font-size: 0.73rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {PALETTE["text_muted"]};
            margin-bottom: 8px;
        }}
        .nids-status-row {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            font-size: 0.83rem;
            color: {PALETTE["text_primary"]};
            padding: 5px 0;
        }}
        .nids-dot {{
            display: inline-block;
            width: 8px;
            height: 8px;
            border-radius: 50%;
            margin-right: 7px;
        }}
        .nids-dot-ok {{ background: #4C9A70; box-shadow: 0 0 0 3px rgba(76, 154, 112, 0.16); }}
        .nids-dot-off {{ background: #D97373; box-shadow: 0 0 0 3px rgba(217, 115, 115, 0.16); }}
        .nids-pill-mini {{
            font-size: 0.70rem;
            font-weight: 600;
            padding: 2px 8px;
            border-radius: 999px;
        }}
        .nids-pill-ready {{ background: #E6F4EC; color: #2D6A4F; }}
        .nids-pill-missing {{ background: {PALETTE["attack_tint"]}; color: {PALETTE["attack_ink"]}; }}

        .nids-page-header {{
            background: {PALETTE["bg_panel"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 20px;
            padding: 20px 24px;
            margin-bottom: 1.35rem;
            box-shadow: 0 4px 16px rgba(37, 40, 50, 0.035);
        }}
        .nids-page-tag {{
            display: inline-block;
            font-size: 0.73rem;
            font-weight: 600;
            padding: 3px 10px;
            border-radius: 999px;
            background: {PALETTE["pastel_lavender"]};
            color: {PALETTE["anomaly_ink"]};
            margin-bottom: 8px;
            letter-spacing: 0.02em;
        }}
        .nids-page-title {{
            font-size: 1.58rem;
            font-weight: 700;
            color: {PALETTE["text_primary"]};
            margin: 0;
            line-height: 1.25;
        }}
        .nids-page-sub {{
            font-size: 0.92rem;
            color: {PALETTE["text_secondary"]};
            margin: 6px 0 0 0;
            line-height: 1.5;
        }}

        /* KPI Cards */
        .nids-kpi-card {{
            background: {PALETTE["bg_card"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 18px;
            padding: 18px 20px;
            box-shadow: 0 4px 16px rgba(37, 40, 50, 0.04);
            height: 100%;
        }}
        .nids-kpi-top {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 10px;
        }}
        .nids-kpi-label {{
            font-size: 0.81rem;
            font-weight: 600;
            color: {PALETTE["text_secondary"]};
        }}
        .nids-kpi-icon {{
            width: 34px;
            height: 34px;
            border-radius: 11px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 0.98rem;
        }}
        .nids-kpi-value {{
            font-size: 1.72rem;
            font-weight: 700;
            color: {PALETTE["text_primary"]};
            letter-spacing: -0.02em;
            line-height: 1.15;
        }}
        .nids-kpi-sub {{
            font-size: 0.78rem;
            color: {PALETTE["text_muted"]};
            margin-top: 6px;
        }}

        .tone-blue {{ background: {PALETTE["benign_tint"]}; color: {PALETTE["benign_ink"]}; border-color: #D2E3F6; }}
        .tone-coral {{ background: {PALETTE["attack_tint"]}; color: {PALETTE["attack_ink"]}; border-color: #F6CFD8; }}
        .tone-purple {{ background: {PALETTE["anomaly_tint"]}; color: {PALETTE["anomaly_ink"]}; border-color: #E2CEF5; }}
        .tone-peach {{ background: {PALETTE["peach_tint"]}; color: {PALETTE["peach_ink"]}; border-color: #F7DACB; }}
        .tone-yellow {{ background: {PALETTE["yellow_tint"]}; color: {PALETTE["yellow_ink"]}; border-color: #F5E2BF; }}

        .nids-kpi-card.accent-coral {{ background: linear-gradient(180deg, #FFFDFD 0%, #FDF3F5 100%); border-color: #F3D4DC; }}
        .nids-kpi-card.accent-purple {{ background: linear-gradient(180deg, #FFFEFF 0%, #F7F2FC 100%); border-color: #E3D4F4; }}
        .nids-kpi-card.accent-blue {{ background: linear-gradient(180deg, #FDFEFF 0%, #F2F7FD 100%); border-color: #D5E5F6; }}
        .nids-kpi-card.accent-peach {{ background: linear-gradient(180deg, #FFFEFD 0%, #FCF4EE 100%); border-color: #F2DDD0; }}

        /* Soft Surface Panel */
        .nids-panel {{
            background: {PALETTE["bg_card"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 18px;
            padding: 18px 22px;
            margin-bottom: 1rem;
            box-shadow: 0 3px 14px rgba(37, 40, 50, 0.035);
        }}

        /* Structured Analysis Summary Card */
        .nids-summary-card {{
            background: {PALETTE["bg_card"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 18px;
            padding: 20px 24px;
            margin-top: 0.75rem;
            margin-bottom: 1rem;
            box-shadow: 0 4px 16px rgba(37, 40, 50, 0.04);
        }}
        .nids-summary-head {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 10px;
            padding-bottom: 14px;
            border-bottom: 1px solid {PALETTE["grid"]};
            margin-bottom: 16px;
        }}
        .nids-summary-title-group {{
            display: flex;
            align-items: center;
            gap: 10px;
        }}
        .nids-summary-title {{
            font-size: 1.02rem;
            font-weight: 700;
            color: {PALETTE["text_primary"]};
            margin: 0;
        }}
        .nids-summary-meta {{
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 12px;
            font-size: 0.82rem;
            color: {PALETTE["text_secondary"]};
        }}
        .nids-summary-file {{
            background: {PALETTE["bg_panel"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 8px;
            padding: 2px 9px;
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 0.79rem;
            color: {PALETTE["text_primary"]};
        }}
        .nids-summary-grid {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 12px;
            margin-bottom: 16px;
        }}
        .nids-summary-stat {{
            background: {PALETTE["bg_panel"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 14px;
            padding: 13px 16px;
        }}
        .nids-summary-stat.stat-attack {{
            background: #FDF7F8;
            border-color: #F3D4DC;
        }}
        .nids-summary-stat.stat-anomaly {{
            background: #FAF7FD;
            border-color: #E3D4F4;
        }}
        .nids-summary-stat.stat-benign {{
            background: #F6FAFE;
            border-color: #D5E5F6;
        }}
        .nids-summary-stat-label {{
            font-size: 0.76rem;
            font-weight: 600;
            color: {PALETTE["text_secondary"]};
            text-transform: uppercase;
            letter-spacing: 0.03em;
            margin-bottom: 5px;
        }}
        .nids-summary-stat-val {{
            font-size: 1.38rem;
            font-weight: 700;
            color: {PALETTE["text_primary"]};
            letter-spacing: -0.02em;
            line-height: 1.2;
        }}
        .nids-summary-foot {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 10px;
            padding-top: 12px;
            border-top: 1px solid {PALETTE["grid"]};
            font-size: 0.82rem;
            color: {PALETTE["text_secondary"]};
        }}
        .nids-summary-metrics {{
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 16px;
        }}
        .nids-summary-metrics strong {{
            color: {PALETTE["text_primary"]};
            font-weight: 600;
        }}
        .nids-summary-note {{
            font-size: 0.79rem;
            color: {PALETTE["text_muted"]};
        }}
        @media (max-width: 860px) {{
            .nids-summary-grid {{
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }}
        }}

        /* Detection Status Badges */
        .badge-attack {{
            background: {PALETTE["attack_tint"]};
            color: {PALETTE["attack_ink"]};
            border: 1px solid {PALETTE["pastel_coral"]};
            padding: 5px 13px;
            border-radius: 999px;
            font-size: 0.80rem;
            font-weight: 700;
            letter-spacing: 0.02em;
            display: inline-block;
        }}
        .badge-anomaly {{
            background: {PALETTE["anomaly_tint"]};
            color: {PALETTE["anomaly_ink"]};
            border: 1px solid {PALETTE["pastel_purple"]};
            padding: 5px 13px;
            border-radius: 999px;
            font-size: 0.80rem;
            font-weight: 700;
            letter-spacing: 0.02em;
            display: inline-block;
        }}
        .badge-ok {{
            background: {PALETTE["benign_tint"]};
            color: {PALETTE["benign_ink"]};
            border: 1px solid {PALETTE["pastel_blue"]};
            padding: 5px 13px;
            border-radius: 999px;
            font-size: 0.80rem;
            font-weight: 700;
            letter-spacing: 0.02em;
            display: inline-block;
        }}

        /* ── Buttons ── */
        .stButton > button,
        .stDownloadButton > button {{
            border-radius: 12px !important;
            font-weight: 600 !important;
            padding: 0.5rem 1.15rem !important;
            border: 1px solid {PALETTE["border_strong"]} !important;
            background-color: {PALETTE["bg_card"]} !important;
            color: {PALETTE["text_primary"]} !important;
            box-shadow: 0 2px 6px rgba(37, 40, 50, 0.04);
            transition: all 0.16s ease !important;
        }}

        .stButton > button:hover,
        .stDownloadButton > button:hover {{
            background-color: {PALETTE["bg_secondary"]} !important;
            border-color: #C7BCAE !important;
            transform: translateY(-1px);
        }}

        .stButton > button[kind="primary"] {{
            background: linear-gradient(135deg, #BFD7F2 0%, #D9C4F0 100%) !important;
            color: {PALETTE["text_primary"]} !important;
            border: 1px solid #B5C7E3 !important;
            box-shadow: 0 4px 12px rgba(91, 125, 177, 0.15) !important;
        }}

        .stButton > button[kind="primary"]:hover {{
            background: linear-gradient(135deg, #AECBEE 0%, #CEB5EC 100%) !important;
            border-color: #9FB6DA !important;
        }}

        .stButton > button:disabled {{
            opacity: 0.52 !important;
            transform: none !important;
        }}

        /* ── Tabs (React-Aria + BaseWeb) ── */
        div[data-baseweb="tab-list"],
        div[role="tablist"] {{
            background: {PALETTE["bg_secondary"]} !important;
            padding: 5px !important;
            border-radius: 14px !important;
            gap: 6px !important;
            border: 1px solid {PALETTE["border"]} !important;
            width: fit-content;
        }}

        button[data-baseweb="tab"],
        div[data-testid="stTab"] {{
            border-radius: 10px !important;
            padding: 7px 16px !important;
            color: {PALETTE["text_secondary"]} !important;
            font-weight: 600 !important;
            border-bottom: none !important;
            background: transparent !important;
            cursor: pointer;
        }}

        button[data-baseweb="tab"][aria-selected="true"],
        div[data-testid="stTab"][aria-selected="true"] {{
            background: {PALETTE["bg_card"]} !important;
            color: {PALETTE["text_primary"]} !important;
            box-shadow: 0 2px 8px rgba(37, 40, 50, 0.06);
        }}

        div[data-testid="stTab"][aria-selected="true"] p {{
            color: {PALETTE["text_primary"]} !important;
            font-weight: 600 !important;
        }}

        div[data-baseweb="tab-highlight"],
        .react-aria-SelectionIndicator {{
            display: none !important;
        }}

        /* ── Inputs, Selectboxes, File Uploader, Expanders ── */
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        .stNumberInput > div > div {{
            background-color: {PALETTE["bg_card"]} !important;
            border-color: {PALETTE["border_strong"]} !important;
            border-radius: 12px !important;
            color: {PALETTE["text_primary"]} !important;
        }}

        section[data-testid="stFileUploaderDropzone"] {{
            background-color: {PALETTE["bg_panel"]} !important;
            border: 1.5px dashed {PALETTE["border_strong"]} !important;
            border-radius: 18px !important;
            padding: 1.2rem !important;
        }}

        details[data-testid="stExpander"] {{
            background-color: {PALETTE["bg_panel"]} !important;
            border: 1px solid {PALETTE["border"]} !important;
            border-radius: 16px !important;
            overflow: hidden;
        }}

        div[data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: {PALETTE["bg_card"]} !important;
            border: 1px solid {PALETTE["border"]} !important;
            border-radius: 18px !important;
            padding: 16px 20px !important;
            box-shadow: 0 3px 14px rgba(37, 40, 50, 0.035);
        }}

        /* ── DataFrames, Charts & Alerts ── */
        div[data-testid="stDataFrame"] {{
            background: {PALETTE["bg_card"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 16px;
            padding: 4px;
            box-shadow: 0 3px 12px rgba(37, 40, 50, 0.035);
        }}

        div[data-testid="stPlotlyChart"] {{
            background: {PALETTE["bg_card"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 18px;
            padding: 10px 12px 4px 12px;
            box-shadow: 0 4px 16px rgba(37, 40, 50, 0.04);
        }}

        .stAlert {{
            border-radius: 15px !important;
            border: 1px solid {PALETTE["border"]} !important;
        }}

        /* Responsive adjustments for smaller laptop screens */
        @media (max-width: 992px) {{
            .block-container {{
                padding-left: 1.1rem;
                padding-right: 1.1rem;
            }}
            .nids-kpi-value {{
                font-size: 1.4rem;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Reusable HTML Component Builders
# ---------------------------------------------------------------------------

def render_sidebar_brand() -> None:
    """Render the elevated AI-NIDS SaaS brand card in the sidebar."""
    st.markdown(
        """
        <div class="nids-brand-card">
            <div class="nids-brand-row">
                <div class="nids-brand-icon">🛡️</div>
                <div>
                    <div class="nids-brand-title">AI-NIDS</div>
                    <div class="nids-brand-sub">Cybersecurity Flow Analytics</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_model_status(
    sup_ok: bool,
    an_ok: bool,
    raw_file_count: int = 0,
) -> None:
    """Render subtle, clean model & system status indicators in the sidebar."""
    sup_dot = "nids-dot-ok" if sup_ok else "nids-dot-off"
    sup_pill = (
        '<span class="nids-pill-mini nids-pill-ready">Ready</span>'
        if sup_ok
        else '<span class="nids-pill-mini nids-pill-missing">Missing</span>'
    )
    an_dot = "nids-dot-ok" if an_ok else "nids-dot-off"
    an_pill = (
        '<span class="nids-pill-mini nids-pill-ready">Ready</span>'
        if an_ok
        else '<span class="nids-pill-mini nids-pill-missing">Missing</span>'
    )
    ds_pill = (
        f'<span class="nids-pill-mini tone-blue">{raw_file_count} CSV</span>'
        if raw_file_count > 0
        else '<span class="nids-pill-mini tone-peach">Upload / Sample</span>'
    )

    st.markdown(
        f"""
        <div class="nids-sidebar-panel">
            <div class="nids-sidebar-heading">System & Model Status</div>
            <div class="nids-status-row">
                <span><span class="nids-dot {sup_dot}"></span>Random Forest</span>
                {sup_pill}
            </div>
            <div class="nids-status-row">
                <span><span class="nids-dot {an_dot}"></span>Isolation Forest</span>
                {an_pill}
            </div>
            <div class="nids-status-row">
                <span><span class="nids-dot nids-dot-ok"></span>Local Dataset</span>
                {ds_pill}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(
    title: str,
    subtitle: str,
    tag: Optional[str] = None,
) -> None:
    """Render a consistent warm-ivory SaaS header panel for a dashboard page."""
    tag_html = f'<div class="nids-page-tag">{html.escape(tag)}</div>' if tag else ""
    st.markdown(
        f"""
        <div class="nids-page-header">
            {tag_html}
            <h1 class="nids-page-title">{html.escape(title)}</h1>
            <p class="nids-page-sub">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    subtitle: str = "",
    icon: str = "📊",
    tone: str = "blue",
    accent_surface: bool = False,
) -> None:
    """Render a rounded KPI summary card using real application metrics only."""
    accent_cls = f" accent-{tone}" if accent_surface else ""
    sub_html = f'<div class="nids-kpi-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="nids-kpi-card{accent_cls}">
            <div class="nids-kpi-top">
                <span class="nids-kpi-label">{html.escape(label)}</span>
                <span class="nids-kpi-icon tone-{html.escape(tone)}">{icon}</span>
            </div>
            <div class="nids-kpi-value">{html.escape(value)}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def status_badge_html(status: str) -> str:
    """Return consistent pastel cybersecurity status pill HTML."""
    if status == "LIKELY_KNOWN_ATTACK":
        return '<span class="badge-attack">⚠ LIKELY KNOWN ATTACK</span>'
    if status == "ANOMALOUS_REVIEW":
        return '<span class="badge-anomaly">🔍 ANOMALY · INVESTIGATE</span>'
    return '<span class="badge-ok">✓ BENIGN · NO ALERT</span>'


def render_analysis_summary_card(
    summary: dict,
    warnings: Optional[list[str]] = None,
) -> None:
    """Render a clean, structured enterprise summary card for a completed batch run."""
    raw_ts = str(summary.get("timestamp", "—"))
    clean_ts = raw_ts.replace("T", " ").split(".")[0] if "T" in raw_ts else raw_ts
    files = ", ".join(str(f) for f in summary.get("dataset_files", ["—"])) or "—"

    n_total = int(summary.get("n_total_flows", 0))
    n_attack = int(summary.get("n_likely_attack", 0))
    n_anomaly = int(summary.get("n_anomalous_review", 0))
    n_ok = int(summary.get("n_no_alert", 0))
    elapsed = float(summary.get("elapsed_seconds", 0.0))
    fps = float(summary.get("flows_per_second", 0.0))
    raw_mode = str(summary.get("mode", "OFFLINE_BATCH_ANALYSIS"))
    mode_label = raw_mode.replace("_", " ").title()
    note = str(
        summary.get(
            "note",
            "Offline batch evaluation on benchmark flow records; throughput is not live capture latency.",
        )
    )

    warn_html = ""
    if warnings:
        joined_w = " · ".join(html.escape(str(w).strip()) for w in warnings if w)
        if joined_w:
            warn_html = (
                '<div style="margin-top:10px; padding:8px 12px; border-radius:10px; '
                f'background:{PALETTE["yellow_tint"]}; border:1px solid #F2DFB8; '
                f'color:{PALETTE["yellow_ink"]}; font-size:0.80rem;">'
                f'<strong>Preprocessing note:</strong> {joined_w}'
                '</div>'
            )

    card_html = (
        '<div class="nids-summary-card">'
        '<div class="nids-summary-head">'
        '<div class="nids-summary-title-group">'
        '<span class="nids-summary-title">Batch Analysis Summary</span>'
        '<span class="nids-pill-mini nids-pill-ready">Completed</span>'
        '</div>'
        '<div class="nids-summary-meta">'
        f'<span class="nids-summary-file">{html.escape(files)}</span>'
        f'<span>{html.escape(clean_ts)}</span>'
        '</div>'
        '</div>'
        '<div class="nids-summary-grid">'
        '<div class="nids-summary-stat">'
        '<div class="nids-summary-stat-label">Total Flows</div>'
        f'<div class="nids-summary-stat-val">{n_total:,}</div>'
        '</div>'
        '<div class="nids-summary-stat stat-attack">'
        '<div class="nids-summary-stat-label">Likely Attacks</div>'
        f'<div class="nids-summary-stat-val">{n_attack:,}</div>'
        '</div>'
        '<div class="nids-summary-stat stat-anomaly">'
        '<div class="nids-summary-stat-label">Review Needed</div>'
        f'<div class="nids-summary-stat-val">{n_anomaly:,}</div>'
        '</div>'
        '<div class="nids-summary-stat stat-benign">'
        '<div class="nids-summary-stat-label">No Alert</div>'
        f'<div class="nids-summary-stat-val">{n_ok:,}</div>'
        '</div>'
        '</div>'
        '<div class="nids-summary-foot">'
        '<div class="nids-summary-metrics">'
        f'<span>Elapsed: <strong>{elapsed:.2f}s</strong></span>'
        f'<span>Throughput: <strong>{fps:,.1f} flows/s</strong></span>'
        f'<span>Mode: <strong>{html.escape(mode_label)}</strong></span>'
        '</div>'
        f'<div class="nids-summary-note">{html.escape(note)}</div>'
        '</div>'
        f'{warn_html}'
        '</div>'
    )
    st.markdown(card_html, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Centralized Plotly Theme Helper
# ---------------------------------------------------------------------------

def apply_plotly_theme(
    fig: go.Figure,
    title: Optional[str] = None,
    height: Optional[int] = None,
) -> go.Figure:
    """Apply consistent warm-light surfaces, pastel gridlines, and dark readable text."""
    layout_kwargs: dict = {
        "paper_bgcolor": PALETTE["bg_card"],
        "plot_bgcolor": PALETTE["bg_panel"],
        "font": {
            "family": FONT_FAMILY,
            "color": PALETTE["text_primary"],
            "size": 12,
        },
        "margin": {"l": 48, "r": 28, "t": 54, "b": 46},
        "xaxis": {
            "gridcolor": PALETTE["grid"],
            "linecolor": PALETTE["border"],
            "zerolinecolor": PALETTE["grid"],
            "tickfont": {"color": PALETTE["text_secondary"]},
            "title_font": {"color": PALETTE["text_primary"], "size": 12},
        },
        "yaxis": {
            "gridcolor": PALETTE["grid"],
            "linecolor": PALETTE["border"],
            "zerolinecolor": PALETTE["grid"],
            "tickfont": {"color": PALETTE["text_secondary"]},
            "title_font": {"color": PALETTE["text_primary"], "size": 12},
        },
        "legend": {
            "bgcolor": "rgba(255,255,255,0.88)",
            "bordercolor": PALETTE["border"],
            "borderwidth": 1,
            "font": {"color": PALETTE["text_primary"], "size": 11},
        },
    }
    if title is not None:
        layout_kwargs["title"] = {
            "text": title,
            "font": {"size": 15, "color": PALETTE["text_primary"]},
            "x": 0.02,
        }
    if height is not None:
        layout_kwargs["height"] = height

    fig.update_layout(**layout_kwargs)
    return fig
