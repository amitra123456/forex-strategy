"""
Antigravity Quantitative Forex Trading Platform (ANT_FOREX)
Clean, Professional, Institutional-Grade UI for MetaTrader 5 Currency Trading
Dedicated Model Architecture per Currency Pair
"""

import os
import sys
import time
import re
import html
from pathlib import Path
from datetime import datetime, timezone, timedelta

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from config.pairs import FOREX_PAIRS, get_pair_config
from data.data_loader import load_candles, get_pip_multiplier
from data.db_manager import get_pair_parameters, save_pair_parameters, record_optimization_run
from models.hmm_detector import get_pair_model, get_hmm_regime_summary
from data.macro_data_loader import get_equity_macro_regime
from analysis.simulation_engine import (
    run_forex_simulation, optimize_parameters, clear_model_cache,
    compute_ml_probabilities, compute_model3_probabilities,
    get_lgbm_model, get_model3_model
)
from trading.bot_manager import (
    is_bot_running, start_bot, stop_bot, get_recent_logs,
    get_mt5_account_info, get_mt5_open_positions, close_mt5_position,
    emergency_flatten_all, place_manual_order, get_mt5_today_deals
)
from trading.mt5_feed import get_live_tick
from analysis.shap_engine import (
    compute_model1_shap, compute_model3_shap,
    compute_global_importance, get_model_metadata
)
from analysis.portfolio_risk import (
    compute_correlation_matrix, compute_currency_exposures,
    compute_portfolio_var, get_simulated_positions,
    SOVEREIGN_CURRENCIES
)
from analysis.comparison_engine import (
    get_actual_trades, get_backtest_trades, build_comparison_summary
)
from analysis.research_engine import (
    get_available_research_models, compute_research_m1_probabilities, compute_research_m3_probabilities
)

from config.sessions import (
    MASTER_SESSION_WINDOWS, PAIR_OPTIMAL_SESSIONS, COMMON_SESSIONS,
    get_pair_session_options, get_pair_default_session, is_in_session
)
SESSION_WINDOWS = MASTER_SESSION_WINDOWS

# ---------------- PAGE CONFIGURATION ----------------
st.set_page_config(
    page_title="Antigravity Quant Desk | Forex Intraday",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- CUSTOM HIGH-END BLOOMBERG / TRADINGVIEW THEME ----------------
st.markdown("""
<style>
    /* Global Base */
    .stApp {
        background-color: #0b0e14;
        color: #e2e8f0;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    
    /* Headers & Text */
    h1, h2, h3, h4, h5, h6 {
        color: #f8fafc;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    
    /* Metric Cards */
    .metric-card {
        background: #111622;
        border: 1px solid #1e2638;
        border-radius: 8px;
        padding: 14px 18px;
        margin-bottom: 10px;
        transition: border-color 0.2s;
    }
    .metric-card:hover {
        border-color: #2e3a52;
    }
    .metric-title {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94a3b8;
        margin-bottom: 4px;
    }
    .metric-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #f8fafc;
        letter-spacing: -0.02em;
    }
    .metric-sub {
        font-size: 0.8rem;
        color: #64748b;
        margin-top: 3px;
    }
    
    /* Status Badges */
    .badge-pill {
        display: inline-block;
        padding: 3px 9px;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.02em;
    }
    .badge-bull { background-color: rgba(16, 185, 129, 0.15); color: #10b981; border: 1px solid rgba(16, 185, 129, 0.3); }
    .badge-bear { background-color: rgba(239, 68, 68, 0.15); color: #ef4444; border: 1px solid rgba(239, 68, 68, 0.3); }
    .badge-info { background-color: rgba(56, 189, 248, 0.15); color: #38bdf8; border: 1px solid rgba(56, 189, 248, 0.3); }
    .badge-warn { background-color: rgba(245, 158, 11, 0.15); color: #f59e0b; border: 1px solid rgba(245, 158, 11, 0.3); }
    .badge-btn-green { background-color: #059669 !important; color: #ffffff !important; font-weight: 700 !important; padding: 4px 10px !important; border-radius: 6px !important; border: 1px solid #10b981 !important; display: inline-block !important; font-size: 0.75rem !important; letter-spacing: 0.02em !important; box-shadow: 0 1px 3px rgba(0,0,0,0.25) !important; white-space: nowrap !important; }
    .badge-btn-yellow { background-color: #b45309 !important; color: #ffffff !important; font-weight: 700 !important; padding: 4px 10px !important; border-radius: 6px !important; border: 1px solid #f59e0b !important; display: inline-block !important; font-size: 0.75rem !important; letter-spacing: 0.02em !important; box-shadow: 0 1px 3px rgba(0,0,0,0.25) !important; white-space: nowrap !important; }
    .badge-btn-red { background-color: #b91c1c !important; color: #ffffff !important; font-weight: 700 !important; padding: 4px 10px !important; border-radius: 6px !important; border: 1px solid #ef4444 !important; display: inline-block !important; font-size: 0.75rem !important; letter-spacing: 0.02em !important; box-shadow: 0 1px 3px rgba(0,0,0,0.25) !important; white-space: nowrap !important; }
    
    /* Clean Tab Styling - Strictly Single-Line Fit */
    .stTabs [data-baseweb="tab-list"] {
        display: flex !important;
        flex-wrap: nowrap !important;
        overflow-x: auto !important;
        gap: 4px !important;
        border-bottom: 1px solid #1e2638 !important;
        padding-bottom: 4px !important;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 6px 11px !important;
        border-radius: 6px !important;
        color: #94a3b8 !important;
        font-weight: 600 !important;
        font-size: 0.80rem !important;
        border: none !important;
        background: transparent !important;
        white-space: nowrap !important;
        flex-shrink: 0 !important;
    }
    .stTabs [data-baseweb="tab"] p {
        font-size: 0.80rem !important;
        font-weight: 600 !important;
        margin: 0 !important;
        white-space: nowrap !important;
    }
    .stTabs [aria-selected="true"] {
        background-color: #171d2b !important;
        color: #38bdf8 !important;
        border: 1px solid #2e3a52 !important;
    }
    .stTabs [aria-selected="true"] p {
        color: #38bdf8 !important;
    }
    
    /* Buttons */
    .stButton > button {
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.88rem;
        transition: all 0.15s ease-in-out;
    }
    
    /* Inputs */
    .stSelectbox, .stSlider, .stNumberInput {
        font-size: 0.9rem;
    }
    
    /* Institutional Telemetry Matrix Table */
    .matrix-container {
        width: 100%;
        overflow-x: auto;
        margin-top: 8px;
        margin-bottom: 16px;
        border-radius: 8px;
        border: 1px solid #1e2638;
        background: #0e131f;
    }
    .matrix-table {
        width: 100%;
        table-layout: fixed;
        border-collapse: collapse;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, monospace;
        font-size: 0.74rem;
    }
    .matrix-table th {
        background-color: #131a29;
        color: #f8fafc;
        font-weight: 700;
        padding: 6px 3px;
        text-align: center;
        border: 1px solid #1e2638;
        overflow: hidden;
    }
    .matrix-table th.matrix-attr-col {
        text-align: left;
        color: #94a3b8;
        background-color: #0b0f19;
        width: 17%;
        padding-left: 8px;
    }
    .matrix-table th.matrix-pair-col {
        width: 10.375%;
    }
    .matrix-table td {
        padding: 5px 3px;
        text-align: center;
        border: 1px solid #1a2233;
        color: #cbd5e1;
        font-size: 0.72rem;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
    }
    .matrix-table td.matrix-attr-label {
        text-align: left;
        font-weight: 600;
        color: #94a3b8;
        background-color: #0e131f;
        border-right: 1px solid #23314d;
        padding-left: 8px;
        width: 17%;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
    }
    .matrix-table tr.matrix-section-hdr td {
        background: linear-gradient(90deg, #162035 0%, #101626 100%);
        font-weight: 800;
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        text-align: left;
        padding: 5px 8px;
        border-top: 2px solid #283756;
        border-bottom: 1px solid #283756;
    }
    .matrix-table tr:hover td {
        background-color: #141c2c;
    }
    .matrix-table tr.matrix-section-hdr:hover td {
        background: linear-gradient(90deg, #162035 0%, #101626 100%);
    }

    /* Segmented Control Panel (Asset Selector / Pairs Panel) */
    div[data-testid="stSegmentedControl"],
    .stSegmentedControl {
        background-color: #0e131f !important;
        border: 1px solid #1e2638 !important;
        border-radius: 8px !important;
        padding: 4px !important;
        margin-bottom: 8px !important;
    }
    div[data-testid="stSegmentedControl"] [data-baseweb="button-group"],
    .stSegmentedControl [data-baseweb="button-group"] {
        background-color: #0e131f !important;
        border: none !important;
        gap: 6px !important;
    }
    div[data-testid="stSegmentedControl"] button,
    .stSegmentedControl button,
    div[data-testid="stSegmentedControl"] [role="radiogroup"] button {
        background-color: #131a29 !important;
        color: #f8fafc !important;
        border: 1px solid #1e2638 !important;
        border-radius: 6px !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
        letter-spacing: 0.02em !important;
        padding: 6px 14px !important;
        transition: all 0.15s ease-in-out !important;
    }
    div[data-testid="stSegmentedControl"] button p,
    div[data-testid="stSegmentedControl"] button span,
    div[data-testid="stSegmentedControl"] button div,
    .stSegmentedControl button p,
    .stSegmentedControl button span {
        color: #f8fafc !important;
        font-weight: 600 !important;
    }
    div[data-testid="stSegmentedControl"] button:hover,
    .stSegmentedControl button:hover {
        background-color: #1e2638 !important;
        border-color: #38bdf8 !important;
    }
    div[data-testid="stSegmentedControl"] button:hover p,
    div[data-testid="stSegmentedControl"] button:hover span {
        color: #38bdf8 !important;
    }
    div[data-testid="stSegmentedControl"] button[aria-checked="true"],
    div[data-testid="stSegmentedControl"] button[aria-selected="true"],
    div[data-testid="stSegmentedControl"] button[data-checked="true"],
    .stSegmentedControl button[aria-checked="true"],
    .stSegmentedControl button[aria-selected="true"] {
        background: linear-gradient(135deg, #1e293b 0%, #172554 100%) !important;
        border: 1px solid #38bdf8 !important;
        box-shadow: 0 0 12px rgba(56, 189, 248, 0.25) !important;
    }
    div[data-testid="stSegmentedControl"] button[aria-checked="true"] p,
    div[data-testid="stSegmentedControl"] button[aria-checked="true"] span,
    div[data-testid="stSegmentedControl"] button[aria-selected="true"] p,
    div[data-testid="stSegmentedControl"] button[aria-selected="true"] span {
        color: #38bdf8 !important;
        font-weight: 700 !important;
    }

    /* Selectboxes & Dropdowns */
    div[data-baseweb="select"] {
        background-color: #131a29 !important;
        border-radius: 6px !important;
    }
    div[data-baseweb="select"] > div {
        background-color: #131a29 !important;
        border-color: #1e2638 !important;
        color: #f8fafc !important;
        border-radius: 6px !important;
    }
    div[data-baseweb="select"] span,
    div[data-baseweb="select"] div {
        color: #f8fafc !important;
    }
    div[data-baseweb="select"] input {
        color: #f8fafc !important;
    }
    div[data-baseweb="popover"],
    div[data-baseweb="popover"] > div,
    ul[data-baseweb="menu"] {
        background-color: #111622 !important;
        border: 1px solid #1e2638 !important;
        border-radius: 6px !important;
    }
    li[data-baseweb="menu-item"] {
        background-color: #111622 !important;
        color: #e2e8f0 !important;
    }
    li[data-baseweb="menu-item"]:hover {
        background-color: #1e2638 !important;
        color: #38bdf8 !important;
    }

    /* Text & Number Inputs */
    div[data-baseweb="input"] {
        background-color: #131a29 !important;
        border-color: #1e2638 !important;
        border-radius: 6px !important;
    }
    div[data-baseweb="input"] > div {
        background-color: #131a29 !important;
    }
    div[data-baseweb="input"] input {
        background-color: #131a29 !important;
        color: #f8fafc !important;
        -webkit-text-fill-color: #f8fafc !important;
    }
    div[data-baseweb="input"] input::placeholder {
        color: #64748b !important;
    }

    /* Buttons */
    .stButton > button {
        background-color: #131a29 !important;
        color: #e2e8f0 !important;
        border: 1px solid #1e2638 !important;
        border-radius: 6px !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
        transition: all 0.15s ease-in-out !important;
    }
    .stButton > button:hover {
        background-color: #1e2638 !important;
        border-color: #38bdf8 !important;
        color: #38bdf8 !important;
    }
    .stButton > button p {
        color: inherit !important;
    }
    .stButton > button[kind="primary"],
    button[data-testid="stBaseButton-primary"] {
        background: linear-gradient(135deg, #0284c7 0%, #0369a1 100%) !important;
        color: #ffffff !important;
        border: 1px solid #38bdf8 !important;
    }
    .stButton > button[kind="primary"]:hover,
    button[data-testid="stBaseButton-primary"]:hover {
        background: linear-gradient(135deg, #0369a1 0%, #075985 100%) !important;
        box-shadow: 0 0 10px rgba(56, 189, 248, 0.4) !important;
    }

    /* Radio Groups */
    div[data-testid="stRadio"] [role="radiogroup"] {
        background-color: #0e131f !important;
        border: 1px solid #1e2638 !important;
        border-radius: 8px !important;
        padding: 4px 8px !important;
        gap: 8px !important;
    }
    div[data-testid="stRadio"] label p,
    div[data-testid="stRadio"] label span {
        color: #e2e8f0 !important;
    }

    /* Expanders */
    div[data-testid="stExpander"],
    details[data-testid="stExpander"] {
        background-color: #0e131f !important;
        border: 1px solid #1e2638 !important;
        border-radius: 8px !important;
    }
    summary[data-testid="stExpanderToggle"] {
        background-color: #111622 !important;
        color: #e2e8f0 !important;
        border-radius: 8px !important;
    }
    summary[data-testid="stExpanderToggle"] p,
    summary[data-testid="stExpanderToggle"] span {
        color: #f8fafc !important;
    }
    div[data-testid="stExpanderDetails"] {
        background-color: #0b0e14 !important;
        color: #cbd5e1 !important;
    }

    /* Code Blocks / Terminals */
    div[data-testid="stCodeBlock"],
    div[data-testid="stCodeBlock"] pre {
        background-color: #0a0e17 !important;
        border: 1px solid #1a2333 !important;
        color: #cbd5e1 !important;
        border-radius: 6px !important;
    }
    div[data-testid="stCodeBlock"] code {
        color: #cbd5e1 !important;
        background-color: transparent !important;
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #090c13 !important;
        border-right: 1px solid #1a2233 !important;
    }
    section[data-testid="stSidebar"] hr {
        border-color: #1e2638 !important;
    }

    /* Download Buttons */
    div[data-testid="stDownloadButton"] > button {
        background-color: #131a29 !important;
        color: #38bdf8 !important;
        border: 1px solid #1e2638 !important;
    }
    div[data-testid="stDownloadButton"] > button:hover {
        border-color: #38bdf8 !important;
        background-color: #1c2638 !important;
    }

    /* Scrollable Log Terminal Window */
    .log-terminal-window {
        height: 440px;
        max-height: 440px;
        overflow-y: auto;
        overflow-x: auto;
        background-color: #080c14;
        border: 1px solid #1e2638;
        border-radius: 8px;
        padding: 12px 16px;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
        font-size: 0.80rem;
        line-height: 1.5;
        color: #cbd5e1;
        white-space: pre;
    }
    .log-terminal-window::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    .log-terminal-window::-webkit-scrollbar-track {
        background: #0b0f19;
    }
    .log-terminal-window::-webkit-scrollbar-thumb {
        background: #1e2638;
        border-radius: 4px;
    }
    .log-terminal-window::-webkit-scrollbar-thumb:hover {
        background: #2e3a52;
    }

    div[data-testid="stCodeBlock"] pre {
        max-height: 440px !important;
        overflow-y: auto !important;
    }

    /* =========================================================
       3D TACTILE INSTITUTIONAL NAVIGATION TABS (STREAMLIT 1.64+)
       ========================================================= */
    /* 1. Recessed 3D Dock Track Container */
    div[data-testid="stTabs"] [role="tablist"],
    div[data-testid="stTabs"] > div:first-child,
    div[data-testid="stTabs"] div[data-baseweb="tab-list"],
    .stTabs [role="tablist"] {
        background: #060911 !important;
        border: 1px solid #1a2333 !important;
        border-radius: 12px !important;
        padding: 6px 8px !important;
        gap: 10px !important;
        box-shadow: inset 0 3px 8px rgba(0, 0, 0, 0.8), 0 1px 0 rgba(255, 255, 255, 0.06) !important;
        margin-bottom: 24px !important;
        display: flex !important;
        flex-wrap: wrap !important;
        align-items: center !important;
        position: relative !important;
    }

    /* 2. Hide Flat Bottom Underlines & Reaction Lines */
    div[data-testid="stTabs"] [role="tablist"]::after,
    div[data-testid="stTabs"] .react-aria-SelectionIndicator,
    div[data-testid="stTabs"] div[data-baseweb="tab-highlight"],
    div[data-testid="stTabs"] div[data-baseweb="tab-border"] {
        display: none !important;
        opacity: 0 !important;
        height: 0 !important;
        background-color: transparent !important;
    }

    /* 3. 3D Raised Inactive Tab Buttons (Chunky Tactile Cards) */
    div[data-testid="stTabs"] [data-testid="stTab"],
    div[data-testid="stTabs"] [role="tab"],
    div[data-testid="stTabs"] button[data-baseweb="tab"],
    .stTabs [role="tab"] {
        background: linear-gradient(180deg, #182336 0%, #0d1524 100%) !important;
        border: 1px solid #233148 !important;
        border-top: 1px solid #3d5073 !important; /* Top light bevel reflection */
        border-bottom: 2px solid #080d16 !important; /* Bottom depth shadow */
        border-radius: 8px !important;
        padding: 10px 20px !important;
        height: auto !important;
        min-height: 44px !important;
        color: #94a3b8 !important;
        font-size: 0.92rem !important;
        font-weight: 600 !important;
        letter-spacing: -0.01em !important;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.6), 0 2px 4px -2px rgba(0, 0, 0, 0.5), inset 0 1px 0 rgba(255, 255, 255, 0.12) !important;
        transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1) !important;
        cursor: pointer !important;
        text-shadow: 0 1px 2px rgba(0, 0, 0, 0.8) !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
    }

    /* 4. 3D Inactive Tab Hover (Interactive Lift) */
    div[data-testid="stTabs"] [data-testid="stTab"]:hover,
    div[data-testid="stTabs"] [data-testid="stTab"][data-hovered],
    div[data-testid="stTabs"] [role="tab"]:hover,
    div[data-testid="stTabs"] [role="tab"][data-hovered],
    div[data-testid="stTabs"] button[data-baseweb="tab"]:hover {
        background: linear-gradient(180deg, #22324b 0%, #131f33 100%) !important;
        border-color: #38bdf8 !important;
        border-top: 1px solid #7dd3fc !important;
        color: #f8fafc !important;
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 16px -2px rgba(0, 0, 0, 0.7), 0 0 14px rgba(56, 189, 248, 0.3), inset 0 1px 0 rgba(255, 255, 255, 0.25) !important;
    }

    /* 5. 3D Elevated Active Tab (Prominent High-Contrast Cyan Card) */
    div[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"],
    div[data-testid="stTabs"] [data-testid="stTab"][data-selected],
    div[data-testid="stTabs"] [role="tab"][aria-selected="true"],
    div[data-testid="stTabs"] [role="tab"][data-selected],
    div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {
        background: linear-gradient(180deg, #0284c7 0%, #034870 100%) !important;
        border: 1px solid #38bdf8 !important;
        border-top: 2px solid #bae6fd !important; /* Vivid top-lit neon bevel */
        border-bottom: 3px solid #022f4d !important; /* Thick bottom bevel for 3D extrusion */
        border-radius: 8px !important;
        color: #ffffff !important;
        font-weight: 700 !important;
        font-size: 0.94rem !important;
        transform: translateY(-3px) !important;
        box-shadow: 0 10px 22px rgba(0, 0, 0, 0.8), 0 0 20px rgba(56, 189, 248, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.45) !important;
        text-shadow: 0 2px 4px rgba(0, 0, 0, 0.9), 0 0 10px rgba(56, 189, 248, 0.6) !important;
    }

    /* 6. Enforce Text Inheritance Inside Tabs */
    div[data-testid="stTabs"] [data-testid="stTab"] p,
    div[data-testid="stTabs"] [data-testid="stTab"] span,
    div[data-testid="stTabs"] [data-testid="stTab"] div,
    div[data-testid="stTabs"] [role="tab"] p,
    div[data-testid="stTabs"] [role="tab"] span,
    div[data-testid="stTabs"] [role="tab"] div {
        color: inherit !important;
        font-weight: inherit !important;
        font-size: inherit !important;
        text-shadow: inherit !important;
    }

    /* Distinct Box Frames for Strategy Console Sections 1, 2, 3 */
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.section-box-1),
    div[data-testid="stExpander"]:has(.section-box-1),
    details[data-testid="stExpander"]:has(.section-box-1) {
        background: linear-gradient(180deg, rgba(14, 27, 48, 0.70) 0%, rgba(9, 17, 33, 0.55) 100%) !important;
        border: 1px solid #1e3a6a !important;
        border-radius: 10px !important;
        margin-bottom: 12px !important;
        box-shadow: 0 4px 20px rgba(5, 12, 24, 0.5) !important;
    }
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.section-box-2),
    div[data-testid="stExpander"]:has(.section-box-2),
    details[data-testid="stExpander"]:has(.section-box-2) {
        background: linear-gradient(180deg, rgba(10, 36, 28, 0.70) 0%, rgba(6, 24, 18, 0.55) 100%) !important;
        border: 1px solid #135540 !important;
        border-radius: 10px !important;
        margin-bottom: 12px !important;
        box-shadow: 0 4px 20px rgba(4, 18, 14, 0.5) !important;
    }
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.section-box-3),
    div[data-testid="stExpander"]:has(.section-box-3),
    details[data-testid="stExpander"]:has(.section-box-3) {
        background: linear-gradient(180deg, rgba(42, 30, 10, 0.70) 0%, rgba(26, 18, 6, 0.55) 100%) !important;
        border: 1px solid #5c4314 !important;
        border-radius: 10px !important;
        margin-bottom: 12px !important;
        box-shadow: 0 4px 20px rgba(20, 14, 4, 0.5) !important;
    }

    /* Compact Top Console Selectboxes (Candle Timeframe, Historical Range, Trading Time Window) */
    div[data-testid="stColumn"]:has(.top-mid-marker) div[data-baseweb="select"] {
        min-height: 28px !important;
        height: 28px !important;
    }
    div[data-testid="stColumn"]:has(.top-mid-marker) div[data-baseweb="select"] > div {
        min-height: 28px !important;
        height: 28px !important;
        padding: 0 6px !important;
        font-size: 0.77rem !important;
        border-radius: 5px !important;
        border-color: #23314d !important;
        background-color: #0f1624 !important;
        display: flex !important;
        align-items: center !important;
    }
    div[data-testid="stColumn"]:has(.top-mid-marker) div[data-baseweb="select"] span,
    div[data-testid="stColumn"]:has(.top-mid-marker) div[data-baseweb="select"] div {
        font-size: 0.77rem !important;
        line-height: 26px !important;
    }
    div[data-testid="stColumn"]:has(.top-mid-marker) div[data-baseweb="select"] svg {
        width: 14px !important;
        height: 14px !important;
        fill: #94a3b8 !important;
    }
    div[data-testid="stColumn"]:has(.top-mid-marker) div[data-testid="stSelectbox"] {
        margin-bottom: 0 !important;
        padding-bottom: 0 !important;
    }
    div[data-testid="stColumn"]:has(.top-mid-marker) div[data-testid="stVerticalBlock"] {
        gap: 4px !important;
    }

    /* Top Console Card Frame */
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.section-box-0),
    div[data-testid="stExpander"]:has(.section-box-0),
    details[data-testid="stExpander"]:has(.section-box-0) {
        background: linear-gradient(180deg, rgba(16, 23, 38, 0.75) 0%, rgba(11, 16, 28, 0.60) 100%) !important;
        border: 1px solid #23314d !important;
        border-radius: 10px !important;
        margin-bottom: 12px !important;
        box-shadow: 0 4px 20px rgba(5, 10, 20, 0.5) !important;
    }

    /* Top DB Buttons (Sync DB & Store Setup to DB) */
    div[data-testid="stColumn"]:has(.top-db-marker) .stButton > button {
        min-height: 28px !important;
        height: 28px !important;
        padding: 0 8px !important;
        font-size: 0.77rem !important;
        border-radius: 5px !important;
        line-height: 26px !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        margin-bottom: 0 !important;
    }
    div[data-testid="stColumn"]:has(.top-db-marker) div[data-testid="stVerticalBlock"] {
        gap: 4px !important;
    }

    /* =========================================================
       RESEARCH LAB THEME (ELECTRIC VIOLET / FUCHSIA / NEON CYAN)
       ========================================================= */
    .research-card {
        background: linear-gradient(180deg, #130f24 0%, #0d0a1a 100%);
        border: 1px solid #6b21a8;
        border-radius: 8px;
        padding: 14px 18px;
        margin-bottom: 10px;
        transition: all 0.2s ease-in-out;
        box-shadow: 0 4px 16px rgba(107, 33, 168, 0.2);
    }
    .research-card:hover {
        border-color: #a855f7;
        box-shadow: 0 0 18px rgba(168, 85, 247, 0.35);
    }
    .research-title {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #c084fc;
        margin-bottom: 4px;
    }
    .research-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #f8fafc;
        letter-spacing: -0.02em;
    }
    .research-sub {
        font-size: 0.8rem;
        color: #d8b4fe;
        margin-top: 3px;
    }
    .badge-research {
        background-color: rgba(168, 85, 247, 0.2);
        color: #d8b4fe;
        border: 1px solid rgba(168, 85, 247, 0.45);
        display: inline-block;
        padding: 3px 9px;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.02em;
    }
    .badge-fuchsia {
        background-color: rgba(217, 70, 239, 0.2);
        color: #f0abfc;
        border: 1px solid rgba(217, 70, 239, 0.45);
        display: inline-block;
        padding: 3px 9px;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.02em;
    }
    .badge-cyan-neon {
        background-color: rgba(6, 182, 212, 0.2);
        color: #67e8f9;
        border: 1px solid rgba(6, 182, 212, 0.45);
        display: inline-block;
        padding: 3px 9px;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.02em;
    }
    /* Distinct Box Frames for Research Console Windows */
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.res-box-0),
    div[data-testid="stExpander"]:has(.res-box-0),
    details[data-testid="stExpander"]:has(.res-box-0) {
        background: linear-gradient(180deg, rgba(28, 18, 54, 0.75) 0%, rgba(18, 12, 36, 0.60) 100%) !important;
        border: 1px solid #581c87 !important;
        border-radius: 10px !important;
        margin-bottom: 12px !important;
        box-shadow: 0 4px 20px rgba(45, 10, 80, 0.4) !important;
    }
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.res-box-1),
    div[data-testid="stExpander"]:has(.res-box-1),
    details[data-testid="stExpander"]:has(.res-box-1) {
        background: linear-gradient(180deg, rgba(35, 15, 60, 0.75) 0%, rgba(20, 8, 38, 0.60) 100%) !important;
        border: 1px solid #7c3aed !important;
        border-radius: 10px !important;
        margin-bottom: 12px !important;
        box-shadow: 0 4px 20px rgba(60, 15, 110, 0.4) !important;
    }
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.res-box-2),
    div[data-testid="stExpander"]:has(.res-box-2),
    details[data-testid="stExpander"]:has(.res-box-2) {
        background: linear-gradient(180deg, rgba(45, 12, 50, 0.75) 0%, rgba(26, 7, 30, 0.60) 100%) !important;
        border: 1px solid #c026d3 !important;
        border-radius: 10px !important;
        margin-bottom: 12px !important;
        box-shadow: 0 4px 20px rgba(80, 10, 90, 0.4) !important;
    }
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.res-box-3),
    div[data-testid="stExpander"]:has(.res-box-3),
    details[data-testid="stExpander"]:has(.res-box-3) {
        background: linear-gradient(180deg, rgba(14, 25, 55, 0.75) 0%, rgba(9, 15, 35, 0.60) 100%) !important;
        border: 1px solid #3b82f6 !important;
        border-radius: 10px !important;
        margin-bottom: 12px !important;
        box-shadow: 0 4px 20px rgba(10, 20, 70, 0.4) !important;
    }
</style>
""", unsafe_allow_html=True)


def format_log_html(lines_list: list) -> str:
    """Renders log lines with color-coded tags inside a scrollable terminal window."""
    formatted = []
    for l in lines_list:
        esc = html.escape(str(l))
        if "[FAIL]" in esc or "[ERROR]" in esc or "failed" in esc.lower() or "error" in esc.lower():
            formatted.append(f'<div style="color:#f87171; font-weight:600;">{esc}</div>')
        elif "[SIGNAL]" in esc or "[SUCCESS]" in esc or "Order Approved" in esc or "[ORDER PLACED]" in esc:
            formatted.append(f'<div style="color:#34d399; font-weight:600;">{esc}</div>')
        elif "[MODEL 3 VETO]" in esc or "cancelled due to" in esc or "[STACKING PREVENTED]" in esc or "cooldown" in esc.lower():
            formatted.append(f'<div style="color:#fbbf24; font-weight:600;">{esc}</div>')
        elif "[MIDPOINT ALPHA" in esc or "[MAX HOLD" in esc or "Take-Profit" in esc or "Stop-Loss" in esc or "Flattened" in esc:
            formatted.append(f'<div style="color:#38bdf8;">{esc}</div>')
        else:
            formatted.append(f'<div style="color:#94a3b8;">{esc}</div>')
    return f"<div class='log-terminal-window'>{''.join(formatted)}</div>"


# ---------------- SIDEBAR: GLOBAL CONTROLS & DIAGNOSTICS ----------------
with st.sidebar:
    st.markdown("### ⚡ ANT_FOREX QUANT DESK")
    st.caption("MetaTrader 5 Multi-Model Currency Alpha & Regime Engine")
    st.markdown("---")
    
    # Portfolio Capital Input
    sidebar_capital = st.number_input("Portfolio Capital ($)", min_value=1000, max_value=5000000, value=100000, step=5000)
    
    # Lot Sizing & Risk Mode
    sidebar_risk_mode = st.radio("Risk Sizing Mode", ["Pip-Risk % of Capital", "Fixed Lot Size"], index=0)
    if sidebar_risk_mode == "Fixed Lot Size":
        sidebar_lot = st.slider("Lot Size per Trade", 0.01, 2.0, 0.20, step=0.01)
    else:
        sidebar_risk_pct = st.slider("Risk per Trade (%)", 0.25, 5.0, 1.0, step=0.25)
        sidebar_lot = round((sidebar_capital * (sidebar_risk_pct / 100.0)) / (20.0 * 10.0), 2)
        st.caption(f"Calculated Dynamic Lot: **{sidebar_lot} Lots**")

    sidebar_slippage = st.slider(
        "Spread / Slippage Buffer (Pips)",
        0.0, 3.0, 0.8, step=0.1,
        help="Broker bid-ask spread and slippage cost deducted per round-trip trade."
    )
    
    st.markdown("---")
    st.markdown("### 📡 System Diagnostics")
    
    # MT5 Terminal Diagnostics
    acct = get_mt5_account_info()
    if acct.get("connected"):
        st.markdown('<span class="badge-pill badge-bull">● MT5 CONNECTED</span>', unsafe_allow_html=True)
        if acct.get("trade_expert"):
            st.markdown('<span class="badge-pill badge-bull" style="margin-top:2px; font-size:0.75rem;">⚡ ALGO TRADING: ACTIVE</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="badge-pill badge-bear" style="font-weight:700; margin-top:2px; font-size:0.75rem;">⚠️ ALGO TRADING: OFF (Ctrl+E)</span>', unsafe_allow_html=True)
        st.caption(f"Account: #{acct.get('login')} | Server: {acct.get('server')}")
        st.caption(f"Balance: ${acct.get('balance', 0):,.2f} | Leverage: 1:{acct.get('leverage')}")
    else:
        st.markdown('<span class="badge-pill badge-bear">○ MT5 TERMINAL OFFLINE</span>', unsafe_allow_html=True)
        st.caption("Start MT5 desktop app with Algo Trading enabled.")

    # Execution Bot Status
    bot_active, bot_pid = is_bot_running()
    if bot_active:
        st.markdown(f'<span class="badge-pill badge-bull" style="margin-top:4px;">● BOT RUNNING (PID {bot_pid})</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="badge-pill" style="background:#2a2e39; color:#94a3b8; margin-top:4px;">○ BOT IDLE</span>', unsafe_allow_html=True)
        
    st.caption("Feed: MetaTrader 5 Zero-Latency Bridge")
    st.caption("Architecture: Dedicated Isolated Model per Pair")


# ---------------- TOP ASSET NAVIGATION RIBBON ----------------
all_pairs = list(FOREX_PAIRS.keys())
if "active_pair" not in st.session_state or st.session_state["active_pair"] not in all_pairs:
    st.session_state["active_pair"] = "EURUSD"

st.markdown("""
<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
    <div>
        <span style="font-size:1.4rem; font-weight:800; color:#f8fafc; letter-spacing:-0.03em;">⚡ ANT_FOREX QUANT DESK</span>
        <span style="color:#64748b; font-size:0.88rem; margin-left:10px;">Institutional Currency Strategy Studio & MT5 Execution</span>
    </div>
</div>
""", unsafe_allow_html=True)

# Clean Segmented Asset Selector
active_pair = st.segmented_control(
    "Active Asset:",
    options=all_pairs,
    default=st.session_state.get("active_pair", "EURUSD"),
    format_func=lambda x: FOREX_PAIRS.get(x, {}).get("display_name", x),
    key="global_forex_segmented_control",
    label_visibility="collapsed"
)
if not active_pair:
    active_pair = st.session_state.get("active_pair", "EURUSD")

# Handle Instrument Switch
if active_pair != st.session_state.get("active_pair"):
    st.session_state["active_pair"] = active_pair

p_cfg = get_pair_config(active_pair)
p_params = p_cfg.get("params", {})
p_pref = active_pair.lower()

def sync_session_with_db(pref: str, params: dict, force: bool = False):
    clear_model_cache()
    db_updated_at = str(params.get("updated_at", ""))
    sync_key = f"{pref}_last_db_updated_at"
    
    if force or st.session_state.get(sync_key) != db_updated_at or f"{pref}_sl_atr" not in st.session_state:
        st.session_state[f"{pref}_sl"] = float(params.get("sl_pips", 15.0))
        st.session_state[f"{pref}_tp"] = float(params.get("tp_pips", 30.0))
        st.session_state[f"{pref}_hold"] = int(params.get("max_hold_bars", 12))
        st.session_state[f"{pref}_filter_chop"] = bool(params.get("filter_chop", True))
        st.session_state[f"{pref}_timeframe"] = params.get("timeframe", "M15")
        st.session_state[f"{pref}_engine"] = params.get("engine_mode", "LightGBM ML Conviction")
        st.session_state[f"{pref}_breakeven"] = False  # Breakeven completely disabled by design
        st.session_state[f"{pref}_be_trigger_atr"] = float(params.get("breakeven_trigger_atr_mult", 0.65))
        st.session_state[f"{pref}_be_trigger_pips"] = float(params.get("breakeven_trigger_pips", 10.0))
        st.session_state[f"{pref}_be_offset_pips"] = float(params.get("breakeven_offset_pips", 0.5))
        st.session_state[f"{pref}_trailing"] = bool(params.get("enable_trailing", False))
        st.session_state[f"{pref}_use_meta"] = bool(params.get("use_meta_model", False))
        st.session_state[f"{pref}_meta_thresh"] = float(params.get("meta_threshold", 0.08))
        st.session_state[f"{pref}_sl_atr"] = float(params.get("sl_atr_mult", 1.5))
        st.session_state[f"{pref}_sl_buffer"] = float(params.get("sl_buffer_pips", 0.0))
        st.session_state[f"{pref}_tp_atr"] = float(params.get("tp_atr_mult", 3.0))
        st.session_state[f"{pref}_target_mode"] = params.get("target_mode", "Dynamic ATR Multipliers")
        st.session_state[f"{pref}_lot"] = float(params.get("lot_size", 0.20))
        st.session_state[f"{pref}_slippage"] = float(params.get("spread_pips", 1.0))
        st.session_state[f"{pref}_buy_thresh"] = float(params.get("long_thresh", 0.53))
        st.session_state[f"{pref}_sell_thresh"] = float(params.get("short_thresh", 0.47))
        st.session_state[f"{pref}_filter_smc"] = bool(params.get("filter_smc", False))
        db_sess = params.get("session_window")
        best_sess = get_pair_default_session(pref)
        if not db_sess or "Best:" not in db_sess:
            default_sess = best_sess
        else:
            default_sess = db_sess
        st.session_state[f"{pref}_session_window"] = default_sess
        st.session_state[f"{pref}_use_model3"] = bool(params.get("use_model3", True))
        st.session_state[f"{pref}_model3_thresh"] = float(params.get("model3_threshold", 0.50))
        st.session_state[f"{pref}_midpoint_check"] = bool(params.get("enable_midpoint_check", False))
        st.session_state[f"{pref}_max_spread"] = float(params.get("max_spread_pips", 1.5))
        st.session_state[f"{pref}_enable_spread_armor"] = bool(params.get("enable_spread_armor", True))
        st.session_state[f"{pref}_block_rollover"] = bool(params.get("block_rollover", True))
        st.session_state[f"{pref}_midpoint_tp_pct"] = float(params.get("midpoint_tp_pct", 0.50))
        st.session_state[f"{pref}_china_macro_pause"] = bool(params.get("enable_china_macro_pause", pref == "audusd"))
        st.session_state[f"{pref}_long_slope"] = str(params.get("long_slope_filter", "Off") or "Off")
        st.session_state[f"{pref}_short_slope"] = str(params.get("short_slope_filter", "Off") or "Off")
        st.session_state[f"{pref}_entry_delay"] = int(params.get("entry_delay_min", 0) or 0)
        st.session_state[f"{pref}_rolling_15m"] = bool(params.get("enable_rolling_15m", False))
        st.session_state[f"{pref}_rolling_alpha_exit"] = bool(params.get("enable_rolling_alpha_exit", True))
        st.session_state[f"{pref}_rolling_grace_10m"] = bool(params.get("enable_rolling_grace_10m", True))

        # Clear widget keys so Streamlit widgets re-read from fresh session_state
        widget_keys = [
            f"{pref}_sl_atr_slider", f"{pref}_sl_buffer_slider", f"{pref}_tp_atr_slider", f"{pref}_hold_slider",
            f"{pref}_sl_slider", f"{pref}_tp_slider",
            f"{pref}_buy_thresh_slider", f"{pref}_sell_thresh_slider",
            f"{pref}_meta_thresh_slider", f"{pref}_m3_thresh_slider",
            f"{pref}_chop_chk", f"{pref}_smc_chk", f"{pref}_meta_chk",
            f"{pref}_m3_chk", f"{pref}_be_chk", f"{pref}_be_trigger_atr_slider", f"{pref}_be_offset_slider",
            f"{pref}_trail_chk",
            f"{pref}_spread_armor_chk", f"{pref}_max_spread_slider",
            f"{pref}_block_rollover_chk", f"{pref}_china_macro_pause_chk",
            f"{pref}_tgt_mode_radio", f"{pref}_engine_select", f"{pref}_session_select",
            f"{pref}_long_slope_select", f"{pref}_short_slope_select", f"{pref}_entry_delay_select",
            f"{pref}_rolling_15m_chk", f"{pref}_rolling_alpha_exit_chk", f"{pref}_rolling_grace_10m_chk"
        ]
        for wk in widget_keys:
            if wk in st.session_state:
                del st.session_state[wk]

        st.session_state[sync_key] = db_updated_at


# Initialize or re-sync session parameters for this pair from SQLite DB
db_params = get_pair_parameters(active_pair)
sync_session_with_db(p_pref, db_params, force=False)


# ---------------- PRIMARY TABS ----------------
tab_studio, tab_research, tab_live, tab_analysis, tab_sessions, tab_audit, tab_shap, tab_risk, tab_sentinel = st.tabs([
    "📊 Strategy Studio",
    "🧪 Research Lab",
    "🤖 Live Desk (MT5)",
    "🔬 Backtest vs. Actual",
    "🌐 24H Session Matrix",
    "📜 Trade Logs & Audit",
    "🧠 AI Models & SHAP",
    "💼 Portfolio Risk",
    "🚨 Sentinel & Retrain Alerts"
])


# ==============================================================================
# TAB 1: STRATEGY STUDIO & BACKTESTER
# ==============================================================================
with tab_studio:

    st.markdown("<h3 style='color: #34d399;'>⚡ M1/M3 Advanced Strategy Tester</h3>", unsafe_allow_html=True)
    st.markdown("Instant vector-based backtesting for the 99,000-bar GBPUSD Live Pipeline.")
    
    import pandas as pd
    import numpy as np
    import plotly.graph_objects as go
    from pathlib import Path
    
    def load_parquet_live():
        p = Path("15m_system/data/gbpusd_m1m3_matrix.parquet")
        if p.exists():
            return pd.read_parquet(p)
        return pd.DataFrame()
        
    p_df = load_parquet_live()
    if p_df.empty:
        st.error("Matrix not found in 15m_system/data/")
    else:
        # Time Span Selection
        time_span = st.selectbox("Select Time Span", ["All Available (4 Years)", "1 Month", "3 Months", "6 Months", "1 Year"], index=0)
        trading_window = st.selectbox("Trading Session Window", ["Global (24H Continuous)", "London (03:00 - 11:30)", "NY Overlap (08:00 - 11:30)", "NY Afternoon (11:30 - 17:00)", "Asia (18:00 - 03:00)"], index=0)
        
        c1, c2, c3, c4 = st.columns(4)
        m1_up = c1.slider("M1 Long Probability Required", 0.10, 0.90, 0.40, 0.01)
        m1_dn = c2.slider("M1 Short Probability Required", 0.10, 0.90, 0.40, 0.01)
        m3_gate = c3.slider("M3 Gate (Success) Required", 0.10, 0.90, 0.35, 0.01)
        cost_limit = c4.slider("Max Cost Limit (Spread/Target)", 0.05, 0.50, 0.20, 0.01)
        
        st.info("🛡️ NY Overlap Mean Reversion, Asian Compression, and FVG rules are permanently enforced.")
        # Apply optimal cost ratio limit natively
        cost_ratio = p_df['sim_spread'] / (p_df['atr_15'] * p_df['dynamic_tp_mult'])
        p_df = p_df[cost_ratio <= cost_limit]
        
        # Filter interactively
        valid_longs = (p_df['m1_prob_up'] >= m1_up) & (p_df['gate_success_prob'] >= m3_gate)
        valid_shorts = (p_df['m1_prob_dn'] >= m1_dn) & (p_df['gate_success_prob'] >= m3_gate)
        
        ny_chop_mask = (p_df['session'] == 'NY_Overlap') & (p_df['london_break_state'] == 0)
        asia_chop_mask = (p_df['session'] == 'Asia') & (p_df['london_break_state'] == 0)
        compressed_mask = (p_df['asian_range_z'] < 0) & (p_df['london_break_state'] == 0)
        long_fvg_miss = (p_df['london_break_state'] == 0) & (p_df['fvg_up'] != 1)
        short_fvg_miss = (p_df['london_break_state'] == 0) & (p_df['fvg_dn'] != 1)
        
        # Overextension Block (Block late-stage exhausted breakouts)
        long_overextended = (p_df['dist_ema_200'] > 3.0) | (p_df['rsi_14'] > 70)
        short_overextended = (p_df['dist_ema_200'] < -3.0) | (p_df['rsi_14'] < 30)
        
        valid_longs = valid_longs & ~ny_chop_mask & ~asia_chop_mask & ~compressed_mask & ~long_fvg_miss & ~long_overextended
        valid_shorts = valid_shorts & ~ny_chop_mask & ~asia_chop_mask & ~compressed_mask & ~short_fvg_miss & ~short_overextended
        
        if trading_window == "London (03:00 - 11:30)":
            valid_longs = valid_longs & (p_df['session'] == 'London')
            valid_shorts = valid_shorts & (p_df['session'] == 'London')
        elif trading_window == "NY Overlap (08:00 - 11:30)":
            valid_longs = valid_longs & (p_df['session'] == 'NY_Overlap')
            valid_shorts = valid_shorts & (p_df['session'] == 'NY_Overlap')
        elif trading_window == "NY Afternoon (11:30 - 17:00)":
            valid_longs = valid_longs & (p_df['session'] == 'NY_Afternoon')
            valid_shorts = valid_shorts & (p_df['session'] == 'NY_Afternoon')
        elif trading_window == "Asia (18:00 - 03:00)":
            valid_longs = valid_longs & (p_df['session'] == 'Asia')
            valid_shorts = valid_shorts & (p_df['session'] == 'Asia')
        p_df['ui_trade'] = 0
        p_df.loc[valid_longs, 'ui_trade'] = 1
        p_df.loc[valid_shorts, 'ui_trade'] = -1
        
        exec_df = p_df[p_df['ui_trade'] != 0].copy()
        
        if not exec_df.empty:
            # Time slicing
            end_date = exec_df.index.max()
            if time_span == "1 Month":
                exec_df = exec_df[exec_df.index >= end_date - pd.DateOffset(months=1)]
            elif time_span == "3 Months":
                exec_df = exec_df[exec_df.index >= end_date - pd.DateOffset(months=3)]
            elif time_span == "6 Months":
                exec_df = exec_df[exec_df.index >= end_date - pd.DateOffset(months=6)]
            elif time_span == "1 Year":
                exec_df = exec_df[exec_df.index >= end_date - pd.DateOffset(years=1)]
                
        if not exec_df.empty:
            exec_df['is_buy'] = exec_df['ui_trade'] == 1
            exec_df['pnl_r'] = 0.0
            
            buy_tp = exec_df['is_buy'] & (exec_df['gate_label_long'] == 1)
            buy_sl = exec_df['is_buy'] & (exec_df['gate_label_long'] == -1)
            buy_time = exec_df['is_buy'] & (exec_df['gate_label_long'] == 0)
            exec_df.loc[buy_tp, 'pnl_r'] = exec_df.loc[buy_tp, 'dynamic_tp_mult']
            exec_df.loc[buy_sl, 'pnl_r'] = -1.2
            exec_df.loc[buy_time, 'pnl_r'] = exec_df.loc[buy_time, 'target_ret_16b'] * (exec_df.loc[buy_time, 'Close'] / exec_df.loc[buy_time, 'atr_15'])
            
            sell_tp = (~exec_df['is_buy']) & (exec_df['gate_label_short'] == 1)
            sell_sl = (~exec_df['is_buy']) & (exec_df['gate_label_short'] == -1)
            sell_time = (~exec_df['is_buy']) & (exec_df['gate_label_short'] == 0)
            exec_df.loc[sell_tp, 'pnl_r'] = exec_df.loc[sell_tp, 'dynamic_tp_mult']
            exec_df.loc[sell_sl, 'pnl_r'] = -1.2
            exec_df.loc[sell_time, 'pnl_r'] = -exec_df.loc[sell_time, 'target_ret_16b'] * (exec_df.loc[sell_time, 'Close'] / exec_df.loc[sell_time, 'atr_15'])
            
            exec_df['pnl_r'] -= (exec_df['sim_spread'] / exec_df['atr_15'])
            
            # 1% risk calculations
            exec_df['equity'] = 100.0 + exec_df['pnl_r'].cumsum()
            
            total_trades = len(exec_df)
            win_rate = (exec_df['pnl_r'] > 0).mean() * 100
            net_return = exec_df['pnl_r'].sum()
            
            wins = exec_df[exec_df['pnl_r'] > 0]['pnl_r']
            losses = exec_df[exec_df['pnl_r'] < 0]['pnl_r']
            
            avg_win = wins.mean() if len(wins) > 0 else 0
            avg_loss = losses.mean() if len(losses) > 0 else 0
            pf = abs(wins.sum() / losses.sum()) if len(losses) > 0 and losses.sum() != 0 else 99.9
            
            daily_returns = exec_df.resample('D')['pnl_r'].sum()
            sharpe = (daily_returns.mean() / daily_returns.std() * np.sqrt(252)) if daily_returns.std() > 0 else 0
            
            st.markdown("#### 📊 Trade Statistics (1% Risk per Trade)")
            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("Net Return", f"{net_return:+.2f}%")
            mc2.metric("Win Rate", f"{win_rate:.1f}%")
            mc3.metric("Total Trades", total_trades)
            mc4.metric("Sharpe Ratio", f"{sharpe:.2f}")
            
            mc5, mc6, mc7, mc8 = st.columns(4)
            mc5.metric("Profit Factor", f"{pf:.2f}")
            mc6.metric("Avg Win", f"{avg_win:+.2f}%")
            mc7.metric("Avg Loss", f"{avg_loss:.2f}%")
            mc8.metric("Expectancy", f"{(win_rate/100 * avg_win) + ((1 - win_rate/100) * avg_loss):+.2f}%")
            
            # Plotly Equity Curve
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=exec_df.index, y=exec_df['equity'], mode='lines', fill='tozeroy', line=dict(color='#34d399', width=2)))
            fig.update_layout(title="Simulated Account Equity (%)", template="plotly_dark", height=400, margin=dict(l=0, r=0, t=40, b=0))
            st.plotly_chart(fig, use_container_width=True)
            
            # Bar chart by month
            st.markdown("#### 📅 Monthly Returns (%)")
            monthly_returns = exec_df.resample('ME')['pnl_r'].sum()
            fig_bar = go.Figure()
            colors = ['#10b981' if val >= 0 else '#ef4444' for val in monthly_returns]
            fig_bar.add_trace(go.Bar(x=monthly_returns.index.strftime('%Y-%b'), y=monthly_returns.values, marker_color=colors))
            fig_bar.update_layout(template="plotly_dark", height=300, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig_bar, use_container_width=True)
            
with tab_research:
    # ── Master Panel Collapse / Expand Toolbar ──
    c_bar_l, c_bar_r = st.columns([3.2, 1.8])
    with c_bar_l:
        st.markdown(
            f"<div style='display:flex; align-items:center; gap:8px; padding:3px 0 6px 0; flex-wrap:wrap;'>"
            f"<span style='font-size:1.05rem; font-weight:800; color:#f8fafc;'>🧪 AI Research Laboratory: Multi-Model Sandbox</span>"
            f"<span class='badge-pill badge-research'>{p_cfg['display_name']}</span>"
            f"<span style='font-size:0.75rem; color:#a78bfa;'>| Dynamic Model 1 (Alpha) & Model 3 (Confluence Gate) Evaluation</span>"
            f"</div>",
            unsafe_allow_html=True
        )
    with c_bar_r:
        c_exp1, c_exp2 = st.columns(2)
        with c_exp1:
            if st.button("⛶ Maximize All", key=f"res_{p_pref}_expand_all_btn", use_container_width=True, help="Expand all research configuration windows"):
                st.session_state[f"res_{p_pref}_exp_profile"] = True
                st.session_state[f"res_{p_pref}_exp_m1"] = True
                st.session_state[f"res_{p_pref}_exp_m3"] = True
                st.session_state[f"res_{p_pref}_exp_risk"] = True
                st.rerun()
        with c_exp2:
            if st.button("⊟ Minimize All", key=f"res_{p_pref}_collapse_all_btn", use_container_width=True, help="Minimize all windows for clean charts & ledger view"):
                st.session_state[f"res_{p_pref}_exp_profile"] = False
                st.session_state[f"res_{p_pref}_exp_m1"] = False
                st.session_state[f"res_{p_pref}_exp_m3"] = False
                st.session_state[f"res_{p_pref}_exp_risk"] = False
                st.rerun()

    # Discover Available Models for this pair
    avail_models = get_available_research_models(active_pair)
    m1_list = avail_models.get("m1_models", [])
    m3_list = avail_models.get("m3_models", [])

    if not m1_list:
        m1_list = [{
            "filename": f"lgbm_{p_pref}.joblib",
            "display_name": f"🌟 Default Model 1 | lgbm_{p_pref}.joblib",
            "tag": "🌟 Active Production"
        }]
    if not m3_list:
        m3_list = [{
            "filename": f"lgbm_model3_{p_pref}_m15.joblib",
            "display_name": f"🌟 Default Gate | lgbm_model3_{p_pref}_m15.joblib",
            "tag": "🌟 Active Production"
        }]

    # ── Window 0: Research Environment, Pair & History ──
    with st.expander(
        f"⚙️ 0. Research Environment & Historical Range ({p_cfg['display_name']})",
        expanded=st.session_state.get(f"res_{p_pref}_exp_profile", True)
    ):
        st.markdown('<span class="res-box-0" style="display:none;"></span>', unsafe_allow_html=True)
        c_top1, c_top_mid, c_top_db = st.columns([1.35, 2.50, 1.15])

        with c_top1:
            st.markdown("<div style='display:flex; align-items:center; height:20px; font-size:0.78rem; font-weight:700; color:#c084fc; margin-bottom:4px;'>🔬 Research Setup & Badges:</div>", unsafe_allow_html=True)
            res_badges = [
                f'<span style="font-size:1.35rem; font-weight:800; color:#f8fafc; letter-spacing:-0.02em;">{p_cfg["display_name"]}</span>',
                f'<span class="badge-pill badge-research">🧪 Laboratory Mode</span>',
                f'<span class="badge-pill badge-fuchsia">{len(m1_list)} M1 Models</span>',
                f'<span class="badge-pill badge-cyan-neon">{len(m3_list)} M3 Gates</span>',
            ]
            st.markdown(f'<div style="display:flex; align-items:center; gap:6px; flex-wrap:wrap; padding-top:2px;">{" ".join(res_badges)}</div>', unsafe_allow_html=True)

        with c_top_mid:
            st.markdown("<div style='display:flex; align-items:center; height:20px; font-size:0.78rem; font-weight:700; color:#c084fc; margin-bottom:4px;'>⏱️ Timeframe, History & Session Window:</div>", unsafe_allow_html=True)
            c_tf_l, c_tf_s, c_dr_l, c_dr_s = st.columns([0.80, 0.55, 0.80, 1.15])
            with c_tf_l:
                st.markdown("<div style='display:flex; align-items:center; height:28px; font-size:0.77rem; font-weight:700; color:#cbd5e1; white-space:nowrap;'>⏱️ Timeframe:</div>", unsafe_allow_html=True)
            with c_tf_s:
                res_tf_choice = st.selectbox(
                    "Research Candle Timeframe",
                    options=["M1", "M5", "M15", "H1"],
                    index=["M1", "M5", "M15", "H1"].index(st.session_state.get(f"res_{p_pref}_timeframe", "M15")),
                    key=f"res_{p_pref}_tf_select",
                    label_visibility="collapsed"
                )
                st.session_state[f"res_{p_pref}_timeframe"] = res_tf_choice

            with c_dr_l:
                st.markdown("<div style='display:flex; align-items:center; height:28px; font-size:0.77rem; font-weight:700; color:#cbd5e1; white-space:nowrap;'>📅 History:</div>", unsafe_allow_html=True)
            with c_dr_s:
                date_range_options = [
                    "Last 1 Day", "Last 1 Week", "1 Month", "3 Months", "6 Months", "1 Year", "All History",
                    "Year 2026", "Year 2025", "Year 2024", "Year 2023", "Year 2022",
                    "September 2026", "August 2026", "July 2026", "June 2026", "May 2026", "April 2026",
                    "March 2026", "February 2026", "January 2026", "December 2025", "November 2025", "October 2025",
                    "Custom Date Range..."
                ]
                saved_res_range = st.session_state.get(f"res_{p_pref}_range_choice", "6 Months")
                res_range_idx = date_range_options.index(saved_res_range) if saved_res_range in date_range_options else 4
                res_date_range_choice = st.selectbox(
                    "Research Historical Date Range",
                    options=date_range_options,
                    index=res_range_idx,
                    key=f"res_{p_pref}_range_select",
                    label_visibility="collapsed"
                )
                st.session_state[f"res_{p_pref}_range_choice"] = res_date_range_choice

            c_tw_l, c_tw_s = st.columns([1.00, 2.30])
            with c_tw_l:
                st.markdown("<div style='display:flex; align-items:center; height:28px; font-size:0.77rem; font-weight:700; color:#cbd5e1; white-space:nowrap;'>⏰ Trading Window:</div>", unsafe_allow_html=True)
            with c_tw_s:
                pair_sess_opts = get_pair_session_options(active_pair)
                sess_keys = list(pair_sess_opts.keys())
                pair_best_sess = get_pair_default_session(active_pair)
                saved_sess = st.session_state.get(f"res_{p_pref}_session_window", pair_best_sess)
                sess_idx = sess_keys.index(saved_sess) if saved_sess in sess_keys else 0
                res_session_window_choice = st.selectbox(
                    "Research Trading Time Window",
                    options=sess_keys,
                    index=sess_idx,
                    key=f"res_{p_pref}_session_select",
                    label_visibility="collapsed"
                )
                st.session_state[f"res_{p_pref}_session_window"] = res_session_window_choice

        with c_top_db:
            st.markdown("<div style='display:flex; justify-content:space-between; align-items:center; height:20px; font-size:0.78rem; font-weight:700; color:#c084fc; margin-bottom:4px;'><span>🧪 Lab Sync:</span><span style='font-size:0.74rem; font-weight:600; color:#d8b4fe;'>Sandbox Active</span></div>", unsafe_allow_html=True)
            if st.button("🔄 Sync Production Setup", key=f"res_{p_pref}_sync_prod_btn", use_container_width=True, help="Copy current production settings from SQLite DB into Research Lab"):
                st.session_state[f"res_{p_pref}_sl_atr"] = float(db_params.get("sl_atr_mult", 1.8))
                st.session_state[f"res_{p_pref}_sl_buffer"] = float(db_params.get("sl_buffer_pips", 0.0))
                st.session_state[f"res_{p_pref}_tp_atr"] = float(db_params.get("tp_atr_mult", 3.0))
                st.session_state[f"res_{p_pref}_hold"] = int(db_params.get("max_hold_bars", 12))
                st.session_state[f"res_{p_pref}_buy_thresh"] = float(db_params.get("long_thresh", 0.53))
                st.session_state[f"res_{p_pref}_sell_thresh"] = float(db_params.get("short_thresh", 0.47))
                st.session_state[f"res_{p_pref}_use_m3"] = bool(db_params.get("use_model3", True))
                st.session_state[f"res_{p_pref}_m3_thresh"] = float(db_params.get("model3_threshold", 0.50))
                st.session_state[f"res_{p_pref}_long_slope"] = str(db_params.get("long_slope_filter", "Off"))
                st.session_state[f"res_{p_pref}_short_slope"] = str(db_params.get("short_slope_filter", "Off"))
                st.session_state[f"res_{p_pref}_entry_delay"] = int(db_params.get("entry_delay_min", 0))
                st.session_state[f"res_{p_pref}_asian_armor"] = bool(db_params.get("enable_asian_range_filter", False))
                st.session_state[f"res_{p_pref}_wick_armor"] = bool(db_params.get("enable_long_macro_wick_armor", False))
                st.session_state[f"res_{p_pref}_london_fix"] = bool(db_params.get("enable_london_fix_filter", False))
                st.session_state[f"res_{p_pref}_macro_armor"] = bool(db_params.get("enable_macro_news_armor", True))
                st.session_state.pop(f"res_{p_pref}_long_slope_select", None)
                st.session_state.pop(f"res_{p_pref}_short_slope_select", None)
                st.session_state.pop(f"res_{p_pref}_entry_delay_select", None)
                st.session_state.pop(f"res_{p_pref}_buy_slider", None)
                st.session_state.pop(f"res_{p_pref}_sell_slider", None)
                st.session_state.pop(f"res_{p_pref}_m3_slider", None)
                st.session_state.pop(f"res_{p_pref}_m3_chk", None)
                st.session_state.pop(f"res_{p_pref}_asian_armor_chk", None)
                st.session_state.pop(f"res_{p_pref}_wick_armor_chk", None)
                st.session_state.pop(f"res_{p_pref}_london_fix_chk", None)
                st.session_state.pop(f"res_{p_pref}_macro_armor_chk", None)
                st.toast("✅ Synced production parameters into Research Lab!", icon="🧪")
                st.rerun()

            if st.button("💾 Promote Setup to DB", key=f"res_{p_pref}_promote_top_btn", use_container_width=True, help="Deploy research parameters directly to SQLite DB for live MT5 execution"):
                st.session_state[f"res_{p_pref}_do_save_db"] = True

        res_custom_start = None
        res_custom_end = None
        if res_date_range_choice == "Custom Date Range...":
            c_cust1, c_cust2 = st.columns(2)
            with c_cust1:
                res_custom_start = st.date_input("Start Date", value=datetime.now(timezone.utc) - timedelta(days=180), key=f"res_{p_pref}_cust_start")
            with c_cust2:
                res_custom_end = st.date_input("End Date", value=datetime.now(timezone.utc), key=f"res_{p_pref}_cust_end")

    # Load Candles for Research
    df_res_candles = load_candles(
        symbol=active_pair,
        timeframe_str=res_tf_choice,
        date_range=res_date_range_choice if res_date_range_choice != "Custom Date Range..." else None,
        start_date=res_custom_start,
        end_date=res_custom_end,
        prefer_live=False
    )

    # ── Window 1: Model 1 Directional Alpha Engine Selection & Thresholds ──
    with st.expander(
        "🧠 1. Model 1 (Directional Alpha) Selection & Probability Thresholds",
        expanded=st.session_state.get(f"res_{p_pref}_exp_m1", True)
    ):
        st.markdown('<span class="res-box-1" style="display:none;"></span>', unsafe_allow_html=True)
        c_m1_sel, c_m1_th1, c_m1_th2 = st.columns([1.7, 1.15, 1.15])

        m1_labels = [m["display_name"] for m in m1_list]
        saved_m1_label = st.session_state.get(f"res_{p_pref}_m1_choice")
        res_m1_def_idx = next((i for i, m in enumerate(m1_list) if "11pillar" in m["filename"].lower() or "structural_v7_hl180d" in m["filename"].lower() or "system_e" in m["filename"].lower() or "system e" in m["tag"].lower() or "research" in m["filename"].lower() or "Research" in m["tag"]), 0)
        default_m1_idx = m1_labels.index(saved_m1_label) if saved_m1_label in m1_labels else res_m1_def_idx

        with c_m1_sel:
            res_m1_selected_label = st.selectbox(
                "Choose Model 1 Artifact (Directional Alpha):",
                options=m1_labels,
                index=default_m1_idx,
                key=f"res_{p_pref}_m1_select",
                help="Select any Model 1 LightGBM artifact from the repository to evaluate directional edge."
            )
            st.session_state[f"res_{p_pref}_m1_choice"] = res_m1_selected_label
            res_selected_m1 = next(m for m in m1_list if m["display_name"] == res_m1_selected_label)

        is_11pillar = "11pillar" in res_selected_m1["filename"].lower()
        is_system_e = "system_e" in res_selected_m1["filename"].lower()
        is_structural_v7 = "structural_v7" in res_selected_m1["filename"].lower() or "structural" in res_selected_m1["filename"].lower()

        with c_m1_th1:
            def_buy = 0.60 if is_11pillar else (0.70 if is_system_e else (0.58 if is_structural_v7 else 0.55))
            raw_res_buy = float(st.session_state.get(f"res_{p_pref}_buy_thresh", def_buy))
            res_buy_thresh = st.slider(
                "🟢 Long (Bull) Threshold",
                0.10, 0.90, min(max(raw_res_buy, 0.10), 0.90), step=0.01,
                key=f"res_{p_pref}_buy_slider",
                help="Minimum LightGBM probability required to trigger a BUY signal."
            )
            st.session_state[f"res_{p_pref}_buy_thresh"] = res_buy_thresh

        with c_m1_th2:
            def_sell = 0.40 if is_11pillar else (0.30 if is_system_e else (0.42 if is_structural_v7 else 0.45))
            raw_res_sell = float(st.session_state.get(f"res_{p_pref}_sell_thresh", def_sell))
            res_sell_thresh = st.slider(
                "🔴 Short (Bear) Threshold",
                0.10, 0.90, min(max(raw_res_sell, 0.10), 0.90), step=0.01,
                key=f"res_{p_pref}_sell_slider",
                help="Maximum LightGBM probability required to trigger a SELL signal."
            )
            st.session_state[f"res_{p_pref}_sell_thresh"] = res_sell_thresh

        # 11-Pillar Option 1 (Upgraded M1 + Zero-Overlap Challenger Veto) Quick Preset Ribbon
        if is_11pillar:
            p_sl_map = {"GBPUSD": 2.8, "XAUUSD": 2.8, "GBPJPY": 2.8, "USDJPY": 2.8, "EURUSD": 2.6, "AUDUSD": 2.8, "USDCAD": 2.8, "EURJPY": 2.8}
            p_tp_map = {"GBPUSD": 1.5, "XAUUSD": 1.5, "GBPJPY": 1.5, "USDJPY": 1.5, "EURUSD": 1.5, "AUDUSD": 1.6, "USDCAD": 1.6, "EURJPY": 1.5}
            p_mh_map = {"GBPUSD": 18, "XAUUSD": 18, "GBPJPY": 18, "USDJPY": 18, "EURUSD": 16, "AUDUSD": 18, "USDCAD": 18, "EURJPY": 18}
            rec_sl = p_sl_map.get(active_pair, 2.8)
            rec_tp = p_tp_map.get(active_pair, 1.5)
            rec_mh = p_mh_map.get(active_pair, 18)
            c_pil_info, c_pil_btn = st.columns([3.3, 1.2])
            with c_pil_info:
                st.markdown(f"""
                <div style='background:linear-gradient(90deg, #2d1b06, #451a03); border:1px solid #f59e0b; border-radius:6px; padding:7px 12px; margin-top:6px; margin-bottom:6px; font-size:0.80rem; color:#fef3c7;'>
                    <span style='font-weight:800; color:#fbbf24;'>🏆 Option 1 (Upgraded M1 + Zero-Overlap Challenger Veto) Active ({active_pair}):</span>
                    0% Feature Overlap &bull; <b>SL {rec_sl}x ATR</b>, <b>TP {rec_tp}x ATR</b>, <b>Max-Hold {rec_mh}</b>, <b>Buy &ge; 0.60</b>, <b>Sell &le; 0.40</b>, <b>Challenger Veto &ge; 0.60</b>, <b>No Breakeven</b>.
                </div>
                """, unsafe_allow_html=True)
            with c_pil_btn:
                st.markdown("<div style='height:6px;'></div>", unsafe_allow_html=True)
                if st.button("🏆 Apply Pillar Presets", key=f"res_{p_pref}_apply_pillar_btn", type="primary", use_container_width=True):
                    st.session_state[f"res_{p_pref}_sl_atr"] = rec_sl
                    st.session_state[f"res_{p_pref}_tp_atr"] = rec_tp
                    st.session_state[f"res_{p_pref}_sl_buffer"] = 0.0
                    st.session_state[f"res_{p_pref}_tp_cap"] = 0.0
                    st.session_state[f"res_{p_pref}_hold"] = rec_mh
                    st.session_state[f"res_{p_pref}_buy_thresh"] = 0.60
                    st.session_state[f"res_{p_pref}_sell_thresh"] = 0.40
                    st.session_state[f"res_{p_pref}_use_m3"] = True
                    st.session_state[f"res_{p_pref}_m3_thresh"] = 0.60
                    st.session_state[f"res_{p_pref}_m3_calib"] = False
                    st.session_state[f"res_{p_pref}_long_slope"] = "Off"
                    st.session_state[f"res_{p_pref}_short_slope"] = "Off"
                    st.session_state[f"res_{p_pref}_entry_delay"] = 0
                    st.session_state[f"res_{p_pref}_anti_chase"] = False
                    st.session_state[f"res_{p_pref}_london_pause"] = False
                    st.session_state[f"res_{p_pref}_us_data_armor"] = False
                    st.session_state[f"res_{p_pref}_short_overext"] = False
                    st.session_state[f"res_{p_pref}_rolling_alpha"] = False
                    st.session_state[f"res_{p_pref}_asian_armor"] = False
                    st.session_state[f"res_{p_pref}_wick_armor"] = False
                    st.session_state[f"res_{p_pref}_london_fix"] = False
                    st.session_state[f"res_{p_pref}_macro_armor"] = False
                    st.session_state[f"res_{p_pref}_china_pause"] = False
                    st.session_state[f"res_{p_pref}_spread_armor"] = False
                    st.session_state[f"res_{p_pref}_rollover"] = True
                    st.session_state[f"res_{p_pref}_session_window"] = "🌍 All Sessions (24 Hours)"
                    pil_gate = next((m["display_name"] for m in m3_list if "11pillar" in m["filename"].lower()), None)
                    if pil_gate:
                        st.session_state[f"res_{p_pref}_m3_choice"] = pil_gate
                    for k_pop in [
                        "buy_slider", "sell_slider", "m3_chk", "m3_slider", "m3_select", "m3_calib",
                        "tp_atr_slider", "sl_atr_slider", "sl_buf_slider", "tp_cap_slider", "hold_slider",
                        "long_slope_select", "short_slope_select", "entry_delay_select",
                        "anti_chase_chk", "london_pause_chk", "us_data_armor_chk", "short_overext_chk",
                        "rolling_alpha_chk", "asian_armor_chk", "wick_armor_chk", "london_fix_chk",
                        "macro_armor_chk", "china_pause_chk", "spread_armor_chk", "rollover_chk", "session_select"
                    ]:
                        st.session_state.pop(f"res_{p_pref}_{k_pop}", None)
                    st.toast(f"🏆 Loaded {active_pair} Era-Invariant Pillar Presets!", icon="🏆")
                    st.rerun()

        # Structural v7 Quick Balanced Preset Ribbon
        if is_structural_v7:
            c_st_info, c_st_btn = st.columns([3.3, 1.2])
            with c_st_info:
                st.markdown("""
                <div style='background:linear-gradient(90deg, #09203f, #1e3a5f); border:1px solid #38bdf8; border-radius:6px; padding:7px 12px; margin-top:6px; margin-bottom:6px; font-size:0.80rem; color:#e0f2fe;'>
                    <span style='font-weight:800; color:#38bdf8;'>🧪 Structural v7 180d Decay (Balanced Alpha) Active:</span>
                    Causal Microstructure + Orthogonal Gate &bull; <b>TP 2.6x ATR</b>, <b>SL 2.3x ATR + 1.5p</b>, <b>Max-Hold 16</b>, <b>Buy &ge; 0.58</b>, <b>Sell &le; 0.42</b>, <b>M3 Gate &ge; 0.55</b>, <b>NY Afternoon / London Fix Session</b>.
                </div>
                """, unsafe_allow_html=True)
            with c_st_btn:
                st.markdown("<div style='height:6px;'></div>", unsafe_allow_html=True)
                if st.button("⚡ Apply Structural v7 Presets", key=f"res_{p_pref}_apply_struct_v7_btn", type="primary", use_container_width=True, help="Load calibrated Balanced presets for Structural v7 (2.6x TP, 2.3x SL, 0.58/0.42 M1, 0.55 M3 Gate)"):
                    st.session_state[f"res_{p_pref}_tp_atr"] = 2.6
                    st.session_state[f"res_{p_pref}_sl_atr"] = 2.3
                    st.session_state[f"res_{p_pref}_sl_buffer"] = 1.5
                    st.session_state[f"res_{p_pref}_hold"] = 16
                    st.session_state[f"res_{p_pref}_buy_thresh"] = 0.58
                    st.session_state[f"res_{p_pref}_sell_thresh"] = 0.42
                    st.session_state[f"res_{p_pref}_use_m3"] = True
                    st.session_state[f"res_{p_pref}_m3_thresh"] = 0.55
                    st.session_state[f"res_{p_pref}_long_slope"] = "Off"
                    st.session_state[f"res_{p_pref}_short_slope"] = "Off"
                    st.session_state[f"res_{p_pref}_entry_delay"] = 0
                    st.session_state[f"res_{p_pref}_anti_chase"] = False
                    st.session_state[f"res_{p_pref}_london_pause"] = False
                    st.session_state[f"res_{p_pref}_us_data_armor"] = False
                    st.session_state[f"res_{p_pref}_short_overext"] = False
                    st.session_state[f"res_{p_pref}_rolling_alpha"] = True
                    st.session_state[f"res_{p_pref}_rolling_grace"] = True
                    st.session_state[f"res_{p_pref}_asian_armor"] = False
                    st.session_state[f"res_{p_pref}_wick_armor"] = False
                    st.session_state[f"res_{p_pref}_london_fix"] = False
                    st.session_state[f"res_{p_pref}_session_window"] = "🌟 EUR/USD Best: NY Afternoon & London Fix (11:00 AM – 4:00 PM NY)"

                    # Also select the orthogonal gate artifact if present
                    struct_gate = next((m["display_name"] for m in m3_list if "structural_v7" in m["filename"].lower() or "structural" in m["filename"].lower()), None)
                    if struct_gate:
                        st.session_state[f"res_{p_pref}_m3_choice"] = struct_gate

                    st.session_state.pop(f"res_{p_pref}_buy_slider", None)
                    st.session_state.pop(f"res_{p_pref}_sell_slider", None)
                    st.session_state.pop(f"res_{p_pref}_m3_chk", None)
                    st.session_state.pop(f"res_{p_pref}_m3_slider", None)
                    st.session_state.pop(f"res_{p_pref}_m3_select", None)
                    st.session_state.pop(f"res_{p_pref}_tp_atr_slider", None)
                    st.session_state.pop(f"res_{p_pref}_sl_atr_slider", None)
                    st.session_state.pop(f"res_{p_pref}_sl_buf_slider", None)
                    st.session_state.pop(f"res_{p_pref}_hold_slider", None)
                    st.session_state.pop(f"res_{p_pref}_long_slope_select", None)
                    st.session_state.pop(f"res_{p_pref}_short_slope_select", None)
                    st.session_state.pop(f"res_{p_pref}_entry_delay_select", None)
                    st.session_state.pop(f"res_{p_pref}_anti_chase_chk", None)
                    st.session_state.pop(f"res_{p_pref}_london_pause_chk", None)
                    st.session_state.pop(f"res_{p_pref}_us_data_armor_chk", None)
                    st.session_state.pop(f"res_{p_pref}_short_overext_chk", None)
                    st.session_state.pop(f"res_{p_pref}_asian_armor_chk", None)
                    st.session_state.pop(f"res_{p_pref}_wick_armor_chk", None)
                    st.session_state.pop(f"res_{p_pref}_london_fix_chk", None)
                    st.session_state.pop(f"res_{p_pref}_session_select", None)
                    st.toast("⚡ Loaded Structural v7 Balanced Presets into Research Lab!", icon="🧪")
                    st.rerun()

        # System E Quick Champion Preset Ribbon
        if is_system_e:
            c_se_info, c_se_btn = st.columns([3.3, 1.2])
            with c_se_info:
                st.markdown("""
                <div style='background:linear-gradient(90deg, #1b0e36, #2d0b3f); border:1px solid #c084fc; border-radius:6px; padding:7px 12px; margin-top:6px; margin-bottom:6px; font-size:0.80rem; color:#f3e8ff;'>
                    <span style='font-weight:800; color:#f0abfc;'>⚡ System E (Triple-Barrier Alpha Engine) Active:</span>
                    100% Causal 61-feature model &bull; <b>TP 2.5x ATR</b>, <b>SL 1.5x ATR</b>, <b>Max-Hold 16</b>, <b>Buy &ge; 0.70</b>, <b>Sell &le; 0.30</b>, <b>M3 Gate: OFF</b> (Bypassed).
                </div>
                """, unsafe_allow_html=True)
            with c_se_btn:
                st.markdown("<div style='height:6px;'></div>", unsafe_allow_html=True)
                if st.button("⚡ Apply System E Presets", key=f"res_{p_pref}_apply_sys_e_btn", type="primary", use_container_width=True, help="Load calibrated 2.5x/1.5x/16-bar/0.70-0.30 presets for System E"):
                    st.session_state[f"res_{p_pref}_tp_atr"] = 2.5
                    st.session_state[f"res_{p_pref}_sl_atr"] = 1.5
                    st.session_state[f"res_{p_pref}_sl_buffer"] = 0.0
                    st.session_state[f"res_{p_pref}_hold"] = 16
                    st.session_state[f"res_{p_pref}_buy_thresh"] = 0.70
                    st.session_state[f"res_{p_pref}_sell_thresh"] = 0.30
                    st.session_state[f"res_{p_pref}_use_m3"] = False
                    st.session_state[f"res_{p_pref}_long_slope"] = "Off"
                    st.session_state[f"res_{p_pref}_short_slope"] = "Off"
                    st.session_state[f"res_{p_pref}_entry_delay"] = 0
                    st.session_state[f"res_{p_pref}_anti_chase"] = True
                    st.session_state[f"res_{p_pref}_london_pause"] = True
                    st.session_state[f"res_{p_pref}_us_data_armor"] = True
                    st.session_state[f"res_{p_pref}_short_overext"] = True
                    st.session_state[f"res_{p_pref}_rolling_alpha"] = True
                    st.session_state[f"res_{p_pref}_rolling_grace"] = True
                    st.session_state[f"res_{p_pref}_asian_armor"] = False
                    st.session_state[f"res_{p_pref}_wick_armor"] = False
                    st.session_state[f"res_{p_pref}_london_fix"] = False
                    st.session_state[f"res_{p_pref}_lot"] = 1.25
                    st.session_state.pop(f"res_{p_pref}_lot_slider", None)
                    st.session_state.pop(f"res_{p_pref}_buy_slider", None)
                    st.session_state.pop(f"res_{p_pref}_sell_slider", None)
                    st.session_state.pop(f"res_{p_pref}_m3_chk", None)
                    st.session_state.pop(f"res_{p_pref}_tp_atr_slider", None)
                    st.session_state.pop(f"res_{p_pref}_sl_atr_slider", None)
                    st.session_state.pop(f"res_{p_pref}_hold_slider", None)
                    st.session_state.pop(f"res_{p_pref}_long_slope_select", None)
                    st.session_state.pop(f"res_{p_pref}_short_slope_select", None)
                    st.session_state.pop(f"res_{p_pref}_entry_delay_select", None)
                    st.session_state.pop(f"res_{p_pref}_anti_chase_chk", None)
                    st.session_state.pop(f"res_{p_pref}_london_pause_chk", None)
                    st.session_state.pop(f"res_{p_pref}_us_data_armor_chk", None)
                    st.session_state.pop(f"res_{p_pref}_short_overext_chk", None)
                    st.session_state.pop(f"res_{p_pref}_asian_armor_chk", None)
                    st.session_state.pop(f"res_{p_pref}_wick_armor_chk", None)
                    st.session_state.pop(f"res_{p_pref}_london_fix_chk", None)
                    st.toast("⚡ Loaded System E Champion Presets into Research Lab!", icon="⚡")
                    st.rerun()

        # Row 2: Pre-Signal Conviction Slope Gates & Confirmation Entry Timing
        c_res_slp1, c_res_slp2, c_res_slp3 = st.columns([1.3, 1.3, 1.4])
        with c_res_slp1:
            res_long_slope_options = [
                "Off",
                "T-5m (M1_0 >= M1_-5m)",
                "T-10m (M1_0 >= M1_-10m)",
                "Both (T-5m & T-10m)",
                "Continuous 2-Bar (-10m <= -5m <= T0)"
            ]
            cur_res_l_slope = st.session_state.get(f"res_{p_pref}_long_slope", db_params.get("long_slope_filter", "Off"))
            idx_res_l_slope = res_long_slope_options.index(cur_res_l_slope) if cur_res_l_slope in res_long_slope_options else 0
            res_long_slope_choice = st.selectbox(
                "📈 Long Pre-Signal Slope (BUY)",
                options=res_long_slope_options,
                index=idx_res_l_slope,
                key=f"res_{p_pref}_long_slope_select",
                help="Requires Model 1 probability to be accelerating into candle close. T-5m checks the final 5m push; T-10m checks 10m momentum; Continuous requires both consecutive 5m bars to rise."
            )
            st.session_state[f"res_{p_pref}_long_slope"] = res_long_slope_choice

        with c_res_slp2:
            res_short_slope_options = [
                "Off",
                "T-5m (M1_0 <= M1_-5m)",
                "T-10m (M1_0 <= M1_-10m)",
                "Both (T-5m & T-10m)",
                "Continuous 2-Bar (-10m >= -5m >= T0)"
            ]
            cur_res_s_slope = st.session_state.get(f"res_{p_pref}_short_slope", db_params.get("short_slope_filter", "Off"))
            idx_res_s_slope = res_short_slope_options.index(cur_res_s_slope) if cur_res_s_slope in res_short_slope_options else 0
            res_short_slope_choice = st.selectbox(
                "📉 Short Pre-Signal Slope (SELL)",
                options=res_short_slope_options,
                index=idx_res_s_slope,
                key=f"res_{p_pref}_short_slope_select",
                help="Requires bearish conviction to be strengthening into candle close (raw M1 dropping). Avoids exhaustion wicks and bull-trap bounces."
            )
            st.session_state[f"res_{p_pref}_short_slope"] = res_short_slope_choice

        with c_res_slp3:
            res_delay_options = [
                "T+0 (Immediate Candle Close)",
                "T+5 min Entry (+1 M5 Bar)",
                "T+10 min Entry (+2 M5 Bars)",
                "T+15 min Entry (+3 M5 Bars / 1 M15 Bar)"
            ]
            cur_res_delay_min = int(st.session_state.get(f"res_{p_pref}_entry_delay", db_params.get("entry_delay_min", 0)))
            res_delay_idx = 0
            if cur_res_delay_min == 5: res_delay_idx = 1
            elif cur_res_delay_min == 10: res_delay_idx = 2
            elif cur_res_delay_min == 15: res_delay_idx = 3

            res_entry_delay_choice = st.selectbox(
                "⏱️ Confirmation Entry Timing",
                options=res_delay_options,
                index=res_delay_idx,
                key=f"res_{p_pref}_entry_delay_select",
                help="Execution delay window after signal candle close to verify price action and prevent false breakout traps."
            )
            res_entry_delay_val = 0
            if "T+5" in res_entry_delay_choice: res_entry_delay_val = 5
            elif "T+10" in res_entry_delay_choice: res_entry_delay_val = 10
            elif "T+15" in res_entry_delay_choice: res_entry_delay_val = 15
            st.session_state[f"res_{p_pref}_entry_delay"] = res_entry_delay_val

        # Summary Ribbon for Model 1
        m1_deadband = (res_buy_thresh - res_sell_thresh) * 100.0
        st.markdown(f"""
        <div style='background:#1a102f; border:1px solid #6b21a8; border-radius:6px; padding:6px 14px; margin-bottom:4px; font-size:0.8rem; color:#d8b4fe; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;'>
            <div><b>Active M1 Artifact:</b> <code style='color:#f0abfc; background:#2e1065; padding:2px 6px; border-radius:4px;'>{res_selected_m1['filename']}</code></div>
            <div>🟢 <b>BUY:</b> P &ge; {res_buy_thresh:.2f} &bull; 🔴 <b>SELL:</b> P &le; {res_sell_thresh:.2f}</div>
            <div>📈 <b>Long Slope:</b> <span style='color:#38bdf8;'>{res_long_slope_choice.split('(')[0].strip()}</span> &bull; 📉 <b>Short Slope:</b> <span style='color:#38bdf8;'>{res_short_slope_choice.split('(')[0].strip()}</span> &bull; ⏱️ <b>Timing:</b> <span style='color:#facc15;'>+{res_entry_delay_val}m</span></div>
            <div>⚖️ <b>Neutral Zone:</b> {res_sell_thresh:.2f} – {res_buy_thresh:.2f} ({m1_deadband:.0f}% width)</div>
            <div>🛡️ <b>Lookahead Protection:</b> <span style='color:#34d399;'>Verified Zero-Lookahead</span></div>
        </div>
        """, unsafe_allow_html=True)

    # ── Window 2: Model 3 Confluence Gate Selection & Cutoff ──
    with st.expander(
        "🌐 2. Model 3 (Confluence & Headroom Gate) Selection & Cutoff",
        expanded=st.session_state.get(f"res_{p_pref}_exp_m3", True)
    ):
        st.markdown('<span class="res-box-2" style="display:none;"></span>', unsafe_allow_html=True)
        c_m3_tog, c_m3_sel, c_m3_th = st.columns([1.1, 1.8, 1.1])

        with c_m3_tog:
            st.markdown("<div style='height:4px;'></div>", unsafe_allow_html=True)
            res_use_m3 = st.checkbox(
                "🌐 Enable Model 3 Gate",
                value=bool(st.session_state.get(f"res_{p_pref}_use_m3", False if is_system_e else True)),
                key=f"res_{p_pref}_m3_chk",
                help="Filters trades based on Model 3 confluence, structural headroom, and attainability. (Recommended: OFF for System E self-contained alpha)."
            )
            st.session_state[f"res_{p_pref}_use_m3"] = res_use_m3

        m3_labels = [m["display_name"] for m in m3_list]
        saved_m3_label = st.session_state.get(f"res_{p_pref}_m3_choice")
        res_m3_def_idx = next((i for i, m in enumerate(m3_list) if "11pillar" in m["filename"].lower() or "structural_v7" in m["filename"].lower() or "structural" in m["filename"].lower() or "research" in m["filename"].lower() or "Research" in m["tag"]), 0)
        default_m3_idx = m3_labels.index(saved_m3_label) if saved_m3_label in m3_labels else res_m3_def_idx

        with c_m3_sel:
            res_m3_selected_label = st.selectbox(
                "Choose Model 3 Gate Artifact:",
                options=m3_labels,
                index=default_m3_idx,
                disabled=not res_use_m3,
                key=f"res_{p_pref}_m3_select",
                help="Select any Model 3 artifact (Production Gate, New H1 Headroom Gate, Orthogonal Decay, etc.)"
            )
            st.session_state[f"res_{p_pref}_m3_choice"] = res_m3_selected_label
            res_selected_m3 = next(m for m in m3_list if m["display_name"] == res_m3_selected_label)

        # Dynamic default for Model 3 threshold
        is_new_m3 = "_m3_new" in res_selected_m3["filename"]
        is_11pillar_gate = "11pillar" in res_selected_m3["filename"].lower()
        is_structural_gate = "structural" in res_selected_m3["filename"].lower() or "v7" in res_selected_m3["filename"].lower()
        default_m3_thresh = 0.60 if is_11pillar_gate else (0.28 if is_new_m3 else (0.55 if is_structural_gate else 0.70))

        with c_m3_th:
            raw_res_m3_th = float(st.session_state.get(f"res_{p_pref}_m3_thresh", default_m3_thresh))
            res_m3_thresh = st.slider(
                "🌐 M3 Cutoff Threshold",
                0.05, 0.95, min(max(raw_res_m3_th, 0.05), 0.95), step=0.01,
                disabled=not res_use_m3,
                key=f"res_{p_pref}_m3_slider",
                help="Threshold required for entry approval. (Calibrated models: ~0.50–0.70; Uncalibrated hit-rate models: ~0.25–0.35)."
            )
            st.session_state[f"res_{p_pref}_m3_thresh"] = res_m3_thresh

            res_m3_calibrate = st.checkbox(
                "🎛️ V2 Calibration",
                value=bool(st.session_state.get(f"res_{p_pref}_m3_calib", True)),
                disabled=not res_use_m3,
                key=f"res_{p_pref}_m3_calib",
                help="Scales V2 strict penalty outputs (0.33-0.42) to standard 0.0-1.0 range."
            )

        # Summary Ribbon for Model 3
        m3_status_badge = f"<span style='color:#34d399;'>ACTIVE (Cutoff &ge; {res_m3_thresh:.2f})</span>" if res_use_m3 else "<span style='color:#94a3b8;'>DISABLED</span>"
        st.markdown(f"""
        <div style='background:#2a0f28; border:1px solid #c026d3; border-radius:6px; padding:6px 14px; margin-bottom:4px; font-size:0.8rem; color:#f0abfc; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;'>
            <div><b>Active M3 Artifact:</b> <code style='color:#fbcfe8; background:#701a75; padding:2px 6px; border-radius:4px;'>{res_selected_m3['filename'] if res_use_m3 else 'None (Bypassed)'}</code></div>
            <div>🌐 <b>Gate Status:</b> {m3_status_badge}</div>
            <div>📐 <b>Architecture:</b> <span style='color:#67e8f9;'>Direction-Conditioned + Headroom + Macro Tailwinds</span></div>
        </div>
        """, unsafe_allow_html=True)

    # ── Window 3: Execution Controls, Defenses & Sizing ──
    latest_atr = float(df_res_candles["atr_14"].iloc[-1]) if ("atr_14" in df_res_candles.columns and not df_res_candles.empty) else 10.0

    with st.expander(
        "🛡️ 3. Execution Defenses, Risk Targets & Position Sizing",
        expanded=st.session_state.get(f"res_{p_pref}_exp_risk", True)
    ):
        st.markdown('<span class="res-box-3" style="display:none;"></span>', unsafe_allow_html=True)

        # Row 1: Defenses
        c_d1, c_d2, c_d3, c_d4 = st.columns(4)
        with c_d1:
            res_rolling_alpha = st.checkbox(
                "⚡ 5-Min Rolling Alpha Exit",
                value=bool(st.session_state.get(f"res_{p_pref}_rolling_alpha", db_params.get("enable_rolling_alpha_exit", True))),
                key=f"res_{p_pref}_rolling_alpha_chk",
                help="Continuously evaluates rolling 15m M1 directional conviction every 5 minutes after entry. Liquidates position immediately if directional conviction flips adverse (< 0.50), dynamically cutting losses while letting runners reach full 100% TP."
            )
            st.session_state[f"res_{p_pref}_rolling_alpha"] = res_rolling_alpha

            res_rolling_grace = st.checkbox(
                "🛡️ 10-Min Entry Grace Period",
                value=bool(st.session_state.get(f"res_{p_pref}_rolling_grace", db_params.get("enable_rolling_grace_10m", True))),
                key=f"res_{p_pref}_rolling_grace_chk",
                disabled=not res_rolling_alpha,
                help="When enabled, conviction monitoring activates after 10 minutes (skipping the first 2 M5 bars) to prevent premature exit caused by initial entry noise."
            )
            st.session_state[f"res_{p_pref}_rolling_grace"] = res_rolling_grace

            res_midpoint = False
            res_midpoint_pct = 0.50
        with c_d2:
            res_spread_armor = st.checkbox("🛡️ Spread Armor", value=bool(st.session_state.get(f"res_{p_pref}_spread_armor", True)), key=f"res_{p_pref}_spread_armor_chk")
            res_max_spread = st.slider("🛡️ Max Spread (Pips)", 0.5, 8.0, float(st.session_state.get(f"res_{p_pref}_max_spread", 1.5)), step=0.1, disabled=not res_spread_armor, key=f"res_{p_pref}_max_spread_slider")
        with c_d3:
            res_rollover = st.checkbox("🛑 17:00 ET Rollover Shield", value=bool(st.session_state.get(f"res_{p_pref}_rollover", True)), key=f"res_{p_pref}_rollover_chk")
            res_china_pause = st.checkbox("🇨🇳 China Macro Pause", value=bool(st.session_state.get(f"res_{p_pref}_china_pause", active_pair == "AUDUSD")), key=f"res_{p_pref}_china_pause_chk")
            res_macro_armor = st.checkbox("🇺🇸 US Macro Armor (11 & 14 UTC)", value=bool(st.session_state.get(f"res_{p_pref}_macro_armor", True)), key=f"res_{p_pref}_macro_armor_chk", help="Pauses trade entries during high-volatility US macro announcement windows (CPI, NFP, GDP, NYSE cash open) to eliminate whipsaw stop-losses.")
            st.session_state[f"res_{p_pref}_macro_armor"] = res_macro_armor
            res_london_fix = st.checkbox("🇬🇧 London 4 PM Fix Filter (15:45–16:15 UTC)", value=bool(st.session_state.get(f"res_{p_pref}_london_fix", db_params.get("enable_london_fix_filter", False))), key=f"res_{p_pref}_london_fix_chk", help="Pauses trade entries between 15:45 and 16:15 UTC (11:45–12:15 NY) to prevent whipsaw stop-losses caused by large institutional WMR benchmark fix flow rebalancing.")
            st.session_state[f"res_{p_pref}_london_fix"] = res_london_fix
        with c_d4:
            res_slippage = st.slider("Spread + Slippage (Pips)", 0.0, 4.0, float(st.session_state.get(f"res_{p_pref}_slippage", 1.0)), step=0.1, key=f"res_{p_pref}_slippage_slider")
            res_asian_armor = st.checkbox("🌏 Blown Asian Range Armor (<= 3.5x ATR)", value=bool(st.session_state.get(f"res_{p_pref}_asian_armor", db_params.get("enable_asian_range_filter", False))), key=f"res_{p_pref}_asian_armor_chk", help="Blocks NY afternoon entries on days where overnight Asian session range exceeded 3.5x ATR, indicating intraday directional energy is already exhausted.")
            st.session_state[f"res_{p_pref}_asian_armor"] = res_asian_armor
            res_wick_armor = st.checkbox("🛡️ Long Rejection Wick Armor", value=bool(st.session_state.get(f"res_{p_pref}_wick_armor", db_params.get("enable_long_macro_wick_armor", False))), key=f"res_{p_pref}_wick_armor_chk", help="Blocks BUY orders when German Bund yields fall (bund_ret_1d <= 0) and entry candle prints an upper rejection wick (> 20%), preventing buying into false breakouts.")
            st.session_state[f"res_{p_pref}_wick_armor"] = res_wick_armor

        # Row 1b: System E Failure Mitigation Guardrails
        c_g1, c_g2, c_g3, c_g4 = st.columns(4)
        with c_g1:
            res_anti_chase = st.checkbox(
                "🎯 Anti-Chase Pullback Filter",
                value=bool(st.session_state.get(f"res_{p_pref}_anti_chase", is_system_e)),
                key=f"res_{p_pref}_anti_chase_chk",
                help="Gating: Buys must pull back (RSI-2 < 45 or BB %B < 0.45); Sells must bounce (RSI-2 > 55 or BB %B > 0.55). Prevents buying peaks & shorting troughs."
            )
            st.session_state[f"res_{p_pref}_anti_chase"] = res_anti_chase
        with c_g2:
            res_london_pause = st.checkbox(
                "🇬🇧 London Open Pause (06:45–07:15 UTC)",
                value=bool(st.session_state.get(f"res_{p_pref}_london_pause", is_system_e)),
                key=f"res_{p_pref}_london_pause_chk",
                help="Avoids entering on the first 30 minutes of London session liquidity sweeps."
            )
            st.session_state[f"res_{p_pref}_london_pause"] = res_london_pause
        with c_g3:
            res_us_data_armor = st.checkbox(
                "🇺🇸 US Data Armor (12:15–13:45 UTC)",
                value=bool(st.session_state.get(f"res_{p_pref}_us_data_armor", is_system_e)),
                key=f"res_{p_pref}_us_data_armor_chk",
                help="Pauses new entries around high-impact US macro events (CPI, NFP, PPI) to eliminate whipsaws."
            )
            st.session_state[f"res_{p_pref}_us_data_armor"] = res_us_data_armor
        with c_g4:
            res_short_overext = st.checkbox(
                "📉 Short Overextension Guard",
                value=bool(st.session_state.get(f"res_{p_pref}_short_overext", is_system_e)),
                key=f"res_{p_pref}_short_overext_chk",
                help="Blocks Short entries when price is already stretched > 0.8x ATR below 200 EMA unless Copper momentum is actively negative."
            )
            st.session_state[f"res_{p_pref}_short_overext"] = res_short_overext

        # Row 2: Targets & Sizing
        c_r1, c_r2, c_r3, c_r4, c_r5 = st.columns([1.0, 1.0, 1.0, 1.0, 1.4])
        with c_r1:
            res_sl_atr = st.slider("Stop-Loss (x ATR)", 1.0, 10.0, float(st.session_state.get(f"res_{p_pref}_sl_atr", 1.5 if is_system_e else 1.8)), step=0.1, key=f"res_{p_pref}_sl_atr_slider")
            st.session_state[f"res_{p_pref}_sl_atr"] = res_sl_atr
        with c_r2:
            res_sl_buf = st.slider("SL Buffer (+ pips)", 0.0, 5.0, float(st.session_state.get(f"res_{p_pref}_sl_buffer", 0.0)), step=0.1, key=f"res_{p_pref}_sl_buf_slider")
            st.session_state[f"res_{p_pref}_sl_buffer"] = res_sl_buf
            res_sl_val = round(latest_atr * res_sl_atr + res_sl_buf, 1)
        with c_r3:
            res_tp_atr = st.slider("Take-Profit (x ATR)", 1.0, 10.0, float(st.session_state.get(f"res_{p_pref}_tp_atr", 2.5 if is_system_e else (2.6 if active_pair == "EURUSD" else 3.0))), step=0.1, key=f"res_{p_pref}_tp_atr_slider")
            st.session_state[f"res_{p_pref}_tp_atr"] = res_tp_atr
            res_tp_cap = st.slider("Max TP Cap (Pips, 0=Off)", 0.0, 50.0, float(st.session_state.get(f"res_{p_pref}_tp_cap", 24.0 if active_pair == "EURUSD" else 0.0)), step=1.0, key=f"res_{p_pref}_tp_cap_slider", help="Hard upper ceiling on dynamic ATR take-profit targets to prevent targets from extending beyond intraday reversal thresholds on high-volatility days.")
            st.session_state[f"res_{p_pref}_tp_cap"] = res_tp_cap
            raw_tp = round(latest_atr * res_tp_atr, 1)
            res_tp_val = min(raw_tp, res_tp_cap) if res_tp_cap > 0 else raw_tp
        with c_r4:
            res_hold = st.slider("Max Holding (Bars)", 2, 36, int(st.session_state.get(f"res_{p_pref}_hold", 16 if is_system_e else 12)), step=1, key=f"res_{p_pref}_hold_slider")
            st.session_state[f"res_{p_pref}_hold"] = res_hold
        with c_r5:
            res_capital = st.number_input("Portfolio Capital ($)", min_value=1000, max_value=5000000, value=int(st.session_state.get(f"res_{p_pref}_capital", 10000)), step=2500, key=f"res_{p_pref}_capital_input")
            st.session_state[f"res_{p_pref}_capital"] = res_capital

        c_s1, c_s2 = st.columns([1.5, 2.5])
        with c_s1:
            res_sizing_options = ["Fixed Lot Size", "Pip-Risk % of Capital"]
            cur_sizing = st.session_state.get(f"res_{p_pref}_sizing_mode", "Fixed Lot Size")
            sizing_idx = res_sizing_options.index(cur_sizing) if cur_sizing in res_sizing_options else 0
            res_sizing_mode = st.selectbox("Position Sizing Mode", res_sizing_options, index=sizing_idx, key=f"res_{p_pref}_sizing_select")
            st.session_state[f"res_{p_pref}_sizing_mode"] = res_sizing_mode
        with c_s2:
            pip_val_per_lot = 10.0 if "JPY" not in active_pair else (1000.0 / (df_res_candles["close"].iloc[-1] if not df_res_candles.empty else 150.0))
            if res_sizing_mode == "Fixed Lot Size":
                default_lot = 1.25 if is_system_e else 0.20
                res_lot = st.slider("Lot Size per Position", 0.01, 5.0, float(st.session_state.get(f"res_{p_pref}_lot", default_lot)), step=0.01, key=f"res_{p_pref}_lot_slider")
                st.session_state[f"res_{p_pref}_lot"] = res_lot
                est_risk_dollar = res_sl_val * pip_val_per_lot * res_lot
                est_risk_pct = (est_risk_dollar / max(float(res_capital), 1.0)) * 100.0
                st.markdown(f"<div style='color:#38bdf8; font-size:0.75rem; margin-top:-4px;'>Risk at active SL (~{res_sl_val:.1f}p): <b>${est_risk_dollar:.1f} ({est_risk_pct:.2f}% of capital)</b></div>", unsafe_allow_html=True)
            else:
                res_risk_pct = st.slider("Risk per Trade (% Capital)", 0.25, 5.0, float(st.session_state.get(f"res_{p_pref}_risk_pct", 1.0)), step=0.25, key=f"res_{p_pref}_risk_slider")
                st.session_state[f"res_{p_pref}_risk_pct"] = res_risk_pct
                res_risk_dollar = res_capital * (res_risk_pct / 100.0)
                res_calc_lot = res_risk_dollar / (max(res_sl_val, 1.0) * pip_val_per_lot)
                res_lot = round(max(0.01, min(res_calc_lot, 50.0)), 2)
                st.session_state[f"res_{p_pref}_lot"] = res_lot
                st.markdown(f"<div style='color:#34d399; font-size:0.75rem; margin-top:-4px;'>Dynamic Lot Size: <b>{res_lot:.2f} Lots</b> (${res_risk_dollar:.0f} risk per trade on ~{res_sl_val:.1f}p SL)</div>", unsafe_allow_html=True)

        # Target Live Feedback Ribbon
        res_rr = res_tp_val / max(res_sl_val, 0.1)
        rolling_str = "5m (10m Grace)" if (res_rolling_alpha and res_rolling_grace) else ("5m Rolling" if res_rolling_alpha else "Off")
        cap_badge = f" [Cap: {res_tp_cap:.0f}p]" if res_tp_cap > 0 else ""
        st.markdown(f"""
        <div style='background:#101528; border:1px solid #1e3a8a; border-radius:6px; padding:5px 12px; margin-bottom:8px; display:flex; justify-content:space-between; align-items:center; font-size:0.8rem; color:#93c5fd;'>
            <div>📊 <b>ATR(14):</b> {latest_atr:.1f}p</div>
            <div>🛡️ <b>SL:</b> <span style='color:#f87171;'>~{res_sl_val:.1f}p</span> ({res_sl_atr:.1f}x + {res_sl_buf:.1f}p)</div>
            <div>🎯 <b>TP:</b> <span style='color:#34d399;'>~{res_tp_val:.1f}p</span> ({res_tp_atr:.1f}x{cap_badge})</div>
            <div>⚖️ <b>R:R:</b> 1 : {res_rr:.2f}</div>
            <div>⚡ <b>Alpha Exit:</b> <span style='color:{'#34d399' if res_rolling_alpha else '#94a3b8'};'>{rolling_str}</span></div>
            <div>⚡ <b>Lot Size:</b> {res_lot:.2f} Lots</div>
        </div>
        """, unsafe_allow_html=True)

    # ── Window: ⚡ 2x2 Model Permutation Benchmark ──
    with st.expander("⚡ Quick 2x2 Model Matrix Benchmark (Base M1 vs New M1 × Base M3 vs New M3)", expanded=False):
        c_bench_desc, c_bench_btn = st.columns([3.2, 1.3])
        with c_bench_desc:
            st.markdown(f"""
            Evaluates the complete **2x2 Permutation Matrix** for **{active_pair}** across this date range ({len(df_res_candles):,} bars):
            - **Permutation 1:** Base M1 + Base M3 (Current Production Baseline)
            - **Permutation 2:** New M1 (H1 Structure) + Base M3
            - **Permutation 3:** Base M1 + New M3 (H1 Headroom Gate)
            - **Permutation 4:** New M1 + New M3 (Full Structural Upgrade)
            """)
        with c_bench_btn:
            run_matrix_clicked = st.button("🚀 Run 2x2 Audit", key=f"res_{p_pref}_run_matrix_btn", type="primary", use_container_width=True)

        if run_matrix_clicked:
            base_m1_obj = next((m for m in m1_list if "Active Production" in m["tag"] or "lgbm_" in m["filename"]), m1_list[0])
            new_m1_obj = next((m for m in m1_list if "Research" in m["tag"] or "New H1" in m["tag"] or "_m1_new" in m["filename"]), m1_list[-1])
            base_m3_obj = next((m for m in m3_list if "Active Production" in m["tag"] or ("model3" in m["filename"] and "_new" not in m["filename"] and "research" not in m["filename"])), m3_list[0])
            new_m3_obj = next((m for m in m3_list if "Research" in m["tag"] or "New H1" in m["tag"] or "_m3_new" in m["filename"]), m3_list[-1])

            sys_e_obj = next((m for m in m1_list if "system_e" in m["filename"].lower()), None)
            bench_configs = [
                {"name": "1. Base M1 + Base M3 (Production)", "m1": base_m1_obj["filename"], "m3": base_m3_obj["filename"], "m3_th": 0.50},
                {"name": "2. Research M1 + Base M3", "m1": new_m1_obj["filename"], "m3": base_m3_obj["filename"], "m3_th": 0.50},
                {"name": "3. Base M1 + Research M3", "m1": base_m1_obj["filename"], "m3": new_m3_obj["filename"], "m3_th": 0.52},
                {"name": "4. Research M1 + Research M3 (Full Upgrade)", "m1": new_m1_obj["filename"], "m3": new_m3_obj["filename"], "m3_th": 0.52},
            ]
            if sys_e_obj:
                bench_configs.append({
                    "name": "⚡ 5. System E (Triple-Barrier Alpha Engine)",
                    "m1": sys_e_obj["filename"],
                    "m3": base_m3_obj["filename"],
                    "m3_th": 0.50,
                    "use_m3": False,
                    "buy_th": 0.70,
                    "sell_th": 0.30,
                    "tp_mult": 2.5,
                    "sl_mult": 1.5,
                    "hold": 16
                })

            struct_v7_obj = next((m for m in m1_list if "structural_v7_hl180d" in m["filename"].lower()), None)
            struct_gate_obj = next((m for m in m3_list if "structural_v7" in m["filename"].lower() or "structural" in m["filename"].lower()), None)
            if struct_v7_obj and struct_gate_obj:
                bench_configs.append({
                    "name": "🧪 6. Structural v7 180d Balanced (Microstructure + Orthogonal Gate)",
                    "m1": struct_v7_obj["filename"],
                    "m3": struct_gate_obj["filename"],
                    "m3_th": 0.55,
                    "use_m3": True,
                    "buy_th": 0.58,
                    "sell_th": 0.42,
                    "tp_mult": 2.6,
                    "sl_mult": 2.3,
                    "hold": 16
                })

            matrix_rows = []
            with st.spinner("Executing Benchmark Matrix Sweep across all model configurations..."):
                for cfg in bench_configs:
                    p_m1 = compute_research_m1_probabilities(df_res_candles, active_pair, cfg["m1"], timeframe=res_tf_choice)
                    use_m3_cfg = cfg.get("use_m3", True)
                    if use_m3_cfg:
                        p_m3_l = compute_research_m3_probabilities(df_res_candles, active_pair, cfg["m3"], p_m1, direction=1, timeframe=res_tf_choice, apply_calibration=res_m3_calibrate)
                        p_m3_s = compute_research_m3_probabilities(df_res_candles, active_pair, cfg["m3"], p_m1, direction=-1, timeframe=res_tf_choice, apply_calibration=res_m3_calibrate)
                    else:
                        p_m3_l, p_m3_s = None, None

                    b_trades, _, b_metrics = run_forex_simulation(
                        df=df_res_candles,
                        symbol=active_pair,
                        target_mode="Dynamic ATR Multipliers",
                        sl_atr_mult=cfg.get("sl_mult", res_sl_atr),
                        sl_buffer_pips=res_sl_buf,
                        tp_atr_mult=cfg.get("tp_mult", res_tp_atr),
                        sl_pips=res_sl_val,
                        tp_pips=res_tp_val,
                        max_hold_bars=cfg.get("hold", res_hold),
                        filter_chop=False,
                        filter_smc=False,
                        session_allowed=SESSION_WINDOWS.get(res_session_window_choice, [(0, 24)]),
                        spread_pips=res_slippage,
                        lot_size=res_lot,
                        capital=float(res_capital),
                        engine_mode="LightGBM ML Conviction",
                        long_thresh=cfg.get("buy_th", res_buy_thresh),
                        short_thresh=cfg.get("sell_th", res_sell_thresh),
                        use_model3_gate=use_m3_cfg,
                        model3_threshold=cfg["m3_th"],
                        ml_probs_custom=p_m1,
                        m3_probs_long=p_m3_l,
                        m3_probs_short=p_m3_s,
                        timeframe=res_tf_choice,
                        enable_midpoint_check=False,
                        midpoint_tp_pct=0.50,
                        block_rollover=res_rollover,
                        enable_china_macro_pause=res_china_pause,
                        enable_macro_news_armor=res_macro_armor,
                        enable_london_fix_filter=res_london_fix,
                        enable_asian_range_filter=res_asian_armor,
                        asian_range_max_atr=3.5,
                        enable_long_macro_wick_armor=res_wick_armor,
                        max_tp_pips_cap=res_tp_cap if res_tp_cap > 0 else None,
                        max_spread_pips=res_max_spread if res_spread_armor else None,
                        long_slope_mode=res_long_slope_choice if use_m3_cfg else "Off",
                        short_slope_mode=res_short_slope_choice if use_m3_cfg else "Off",
                        entry_delay_min=res_entry_delay_val if use_m3_cfg else 0,
                        enable_rolling_alpha_exit=res_rolling_alpha,
                        enable_rolling_grace_10m=res_rolling_grace,
                        enable_anti_chase_pullback=res_anti_chase,
                        enable_london_pause=res_london_pause,
                        enable_us_data_armor=res_us_data_armor,
                        enable_short_overextension_guard=res_short_overext,
                        enable_breakeven=False
                    )

                    matrix_rows.append({
                        "Configuration": cfg["name"],
                        "Net Return (%)": b_metrics["net_return_pct"],
                        "Net Pips": b_metrics["total_pips"],
                        "Win Rate (%)": b_metrics["win_rate_pct"],
                        "Profit Factor": b_metrics["profit_factor"],
                        "Max Drawdown (%)": b_metrics["max_dd_pct"],
                        "Trades": b_metrics["trades"]
                    })

            m_df = pd.DataFrame(matrix_rows)
            st.session_state[f"res_{p_pref}_matrix_results"] = m_df

        if f"res_{p_pref}_matrix_results" in st.session_state:
            res_table = st.session_state[f"res_{p_pref}_matrix_results"]
            st.dataframe(
                res_table,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Configuration": st.column_config.TextColumn("🔬 Model Permutation", width="large"),
                    "Net Return (%)": st.column_config.NumberColumn("📈 Net Return", format="%+.2f%%"),
                    "Net Pips": st.column_config.NumberColumn("🎯 Net Pips", format="%+.1f p"),
                    "Win Rate (%)": st.column_config.ProgressColumn("🏆 Win Rate", format="%.1f%%", min_value=0.0, max_value=100.0),
                    "Profit Factor": st.column_config.NumberColumn("⚖️ Profit Factor", format="%.2f"),
                    "Max Drawdown (%)": st.column_config.NumberColumn("📉 Max DD", format="%.2f%%"),
                    "Trades": st.column_config.NumberColumn("🔢 Trades", format="%d")
                }
            )

    # ── Execute Research Simulation ──
    m1_probs = compute_research_m1_probabilities(
        df=df_res_candles,
        symbol=active_pair,
        model_filename=res_selected_m1["filename"],
        timeframe=res_tf_choice
    )

    if res_use_m3 and res_selected_m3:
        m3_probs_long = compute_research_m3_probabilities(
            df=df_res_candles,
            symbol=active_pair,
            model_filename=res_selected_m3["filename"],
            primary_probs=m1_probs,
            direction=1,
            timeframe=res_tf_choice,
            apply_calibration=res_m3_calibrate
        )
        m3_probs_short = compute_research_m3_probabilities(
            df=df_res_candles,
            symbol=active_pair,
            model_filename=res_selected_m3["filename"],
            primary_probs=m1_probs,
            direction=-1,
            timeframe=res_tf_choice,
            apply_calibration=res_m3_calibrate
        )
    else:
        m3_probs_long = None
        m3_probs_short = None

    trades_df, eq_series, metrics = run_forex_simulation(
        df=df_res_candles,
        symbol=active_pair,
        target_mode="Dynamic ATR Multipliers",
        sl_atr_mult=res_sl_atr,
        sl_buffer_pips=res_sl_buf,
        tp_atr_mult=res_tp_atr,
        sl_pips=res_sl_val,
        tp_pips=res_tp_val,
        max_hold_bars=res_hold,
        filter_chop=False,
        filter_smc=False,
        session_allowed=SESSION_WINDOWS.get(res_session_window_choice, [(0, 24)]),
        spread_pips=res_slippage,
        lot_size=res_lot,
        capital=float(res_capital),
        engine_mode="LightGBM ML Conviction",
        long_thresh=res_buy_thresh,
        short_thresh=res_sell_thresh,
        use_model3_gate=res_use_m3,
        model3_threshold=res_m3_thresh,
        ml_probs_custom=m1_probs,
        m3_probs_long=m3_probs_long,
        m3_probs_short=m3_probs_short,
        timeframe=res_tf_choice,
        enable_midpoint_check=False,
        midpoint_tp_pct=0.50,
        block_rollover=res_rollover,
        enable_china_macro_pause=res_china_pause,
        enable_macro_news_armor=res_macro_armor,
        enable_london_fix_filter=res_london_fix,
        enable_asian_range_filter=res_asian_armor,
        asian_range_max_atr=3.5,
        enable_long_macro_wick_armor=res_wick_armor,
        max_tp_pips_cap=res_tp_cap if res_tp_cap > 0 else None,
        max_spread_pips=res_max_spread if res_spread_armor else None,
        long_slope_mode=res_long_slope_choice,
        short_slope_mode=res_short_slope_choice,
        entry_delay_min=res_entry_delay_val,
        enable_rolling_alpha_exit=res_rolling_alpha,
        enable_rolling_grace_10m=res_rolling_grace,
        enable_anti_chase_pullback=res_anti_chase,
        enable_london_pause=res_london_pause,
        enable_us_data_armor=res_us_data_armor,
        enable_short_overextension_guard=res_short_overext,
        enable_breakeven=False
    )


    # Handle Database Save/Promotion Trigger
    if st.session_state.pop(f"res_{p_pref}_do_save_db", False):
        params_to_save = {
            "symbol": active_pair,
            "timeframe": res_tf_choice,
            "target_mode": "Dynamic ATR Multipliers",
            "sl_atr_mult": float(res_sl_atr),
            "sl_buffer_pips": float(res_sl_buf),
            "tp_atr_mult": float(res_tp_atr),
            "sl_pips": float(res_sl_val),
            "tp_pips": float(res_tp_val),
            "max_hold_bars": int(res_hold),
            "filter_chop": False,
            "filter_smc": False,
            "session_window": res_session_window_choice,
            "use_model3": bool(res_use_m3),
            "model3_threshold": float(res_m3_thresh),
            "enable_midpoint_check": False,
            "enable_spread_armor": bool(res_spread_armor),
            "max_spread_pips": float(res_max_spread),
            "block_rollover": bool(res_rollover),
            "enable_china_macro_pause": bool(res_china_pause),
            "enable_macro_news_armor": bool(res_macro_armor),
            "enable_london_fix_filter": bool(res_london_fix),
            "enable_asian_range_filter": bool(res_asian_armor),
            "enable_long_macro_wick_armor": bool(res_wick_armor),
            "max_tp_pips_cap": float(res_tp_cap) if res_tp_cap > 0 else None,
            "midpoint_tp_pct": 0.50,
            "engine_mode": "LightGBM ML Conviction",
            "enable_breakeven": False,  # Breakeven completely disabled by design
            "breakeven_trigger_atr_mult": float(st.session_state.get(f"{p_pref}_be_trigger_atr", db_params.get("breakeven_trigger_atr_mult", 0.65))),
            "breakeven_trigger_pips": float(st.session_state.get(f"{p_pref}_be_trigger_pips", db_params.get("breakeven_trigger_pips", 10.0))),
            "breakeven_offset_pips": float(st.session_state.get(f"{p_pref}_be_offset_pips", db_params.get("breakeven_offset_pips", 0.5))),
            "enable_trailing": False,
            "trail_dist_pips": float(res_sl_val),
            "use_meta_model": False,
            "meta_threshold": 0.0,
            "lot_size": float(res_lot),
            "spread_pips": float(res_slippage),
            "long_thresh": float(res_buy_thresh),
            "short_thresh": float(res_sell_thresh),
            "long_slope_filter": res_long_slope_choice,
            "short_slope_filter": res_short_slope_choice,
            "entry_delay_min": int(res_entry_delay_val),
            "enable_rolling_15m": bool(st.session_state.get(f"{p_pref}_rolling_15m", db_params.get("enable_rolling_15m", False))),
            "enable_rolling_alpha_exit": bool(res_rolling_alpha),
            "enable_rolling_grace_10m": bool(res_rolling_grace),
            "notes": f"Promoted from Research Lab ({res_selected_m1['filename']} + {res_selected_m3['filename'] if res_use_m3 else 'None'}) on {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}"
        }
        save_pair_parameters(active_pair, params_to_save)
        st.toast(f"✅ Successfully promoted research configuration for {active_pair} to SQLite Database!", icon="🚀")
        st.success(f"🚀 **Research Parameters for {active_pair} deployed to Production Database (`forex_params.db`)!** M1: `{res_selected_m1['filename']}` | M3: `{'Cutoff ' + str(res_m3_thresh) if res_use_m3 else 'OFF'}` | SL: `{res_sl_atr:.1f}x` | TP: `{res_tp_atr:.1f}x`.")

    # ── Research Performance Header ──
    c_perf1, c_perf2 = st.columns([3.2, 1.4])
    with c_perf1:
        st.markdown(f"""
        <div style="display:flex; align-items:center; gap:8px; margin-top:14px; margin-bottom:4px; flex-wrap:wrap;">
            <span style="font-size:1.15rem; font-weight:800; color:#f8fafc;">📈 Research Simulation Performance</span>
            <span class="badge-pill badge-research">{active_pair} ({res_tf_choice})</span>
            <span class="badge-pill badge-fuchsia">{res_selected_m1['filename']}</span>
            <span class="badge-pill badge-cyan-neon">{'M3: ' + res_selected_m3['filename'] if res_use_m3 else 'M3: Disabled'}</span>
            <span style="color:#a78bfa; font-size:0.8rem;">({len(df_res_candles):,} Bars | Slip: {res_slippage:.1f}p)</span>
        </div>
        """, unsafe_allow_html=True)
    with c_perf2:
        st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
        if st.button("🚀 Deploy to Live Database", key=f"res_{p_pref}_promote_mid_btn", use_container_width=True, help="Deploy research parameters directly to SQLite DB for live MT5 execution"):
            st.session_state[f"res_{p_pref}_do_save_db"] = True
            st.rerun()

    # ── Institutional Metric Cards (Research Lab Theme) ──
    wins = trades_df[trades_df["pnl"] > 0] if not trades_df.empty else pd.DataFrame()
    losses = trades_df[trades_df["pnl"] <= 0] if not trades_df.empty else pd.DataFrame()
    avg_win_pips = float(wins["pips"].mean()) if not wins.empty else 0.0
    avg_loss_pips = float(abs(losses["pips"].mean())) if not losses.empty else 0.0
    avg_win_dollar = float(metrics.get("avg_win_dollar", 0.0))
    avg_loss_dollar = float(metrics.get("avg_loss_dollar", 0.0))

    m_col1, m_col2, m_col3, m_col4, m_col5, m_col6, m_col7, m_col8 = st.columns(8)
    ret_color = "#34d399" if metrics["net_return_pct"] >= 0 else "#f43f5e"
    pip_color = "#34d399" if metrics["total_pips"] >= 0 else "#f43f5e"
    pf_color = "#34d399" if metrics["profit_factor"] >= 1.5 else ("#fbbf24" if metrics["profit_factor"] >= 1.0 else "#f43f5e")
    wr_color = "#34d399" if metrics["win_rate_pct"] >= 50 else "#fbbf24"
    sh_color = "#34d399" if metrics["sharpe"] >= 1.5 else ("#38bdf8" if metrics["sharpe"] >= 0 else "#f43f5e")

    with m_col1:
        st.markdown(f'<div class="research-card"><div class="research-title">Net Return</div><div class="research-value" style="color:{ret_color};">{metrics["net_return_pct"]:+.2f}%</div><div class="research-sub">${metrics["final_equity"] - res_capital:+,.2f} PnL</div></div>', unsafe_allow_html=True)
    with m_col2:
        st.markdown(f'<div class="research-card"><div class="research-title">Pip Gain / Loss</div><div class="research-value" style="color:{pip_color};">{metrics["total_pips"]:+.1f}</div><div class="research-sub">Net Pips</div></div>', unsafe_allow_html=True)
    with m_col3:
        st.markdown(f'<div class="research-card"><div class="research-title">Profit Factor</div><div class="research-value" style="color:{pf_color};">{metrics["profit_factor"]:.2f}</div><div class="research-sub">Payoff: {metrics["win_loss_payoff"]:.2f}x</div></div>', unsafe_allow_html=True)
    with m_col4:
        st.markdown(f'<div class="research-card"><div class="research-title">Win Rate</div><div class="research-value" style="color:{wr_color};">{metrics["win_rate_pct"]:.1f}%</div><div class="research-sub">{metrics["win_count"]}W / {metrics["loss_count"]}L</div></div>', unsafe_allow_html=True)
    with m_col5:
        st.markdown(f'<div class="research-card"><div class="research-title">Avg Winner</div><div class="research-value" style="color:#34d399;">+{avg_win_pips:.1f}p</div><div class="research-sub">+${avg_win_dollar:,.2f}</div></div>', unsafe_allow_html=True)
    with m_col6:
        st.markdown(f'<div class="research-card"><div class="research-title">Avg Loser</div><div class="research-value" style="color:#f43f5e;">-{avg_loss_pips:.1f}p</div><div class="research-sub">-${avg_loss_dollar:,.2f}</div></div>', unsafe_allow_html=True)
    with m_col7:
        st.markdown(f'<div class="research-card"><div class="research-title">Sharpe Ratio</div><div class="research-value" style="color:{sh_color};">{metrics["sharpe"]:.2f}</div><div class="research-sub">Annualized</div></div>', unsafe_allow_html=True)
    with m_col8:
        st.markdown(f'<div class="research-card"><div class="research-title">Max Drawdown</div><div class="research-value" style="color:#f43f5e;">{metrics["max_dd_pct"]:.2f}%</div><div class="research-sub">Peak to Valley</div></div>', unsafe_allow_html=True)

    # ── Dedicated Account Equity Curve (Electric Violet Theme) ──
    fig_res_equity = go.Figure()
    if not eq_series.empty:
        fig_res_equity.add_trace(
            go.Scatter(
                x=[eq_series.index[0], eq_series.index[-1]],
                y=[res_capital, res_capital],
                mode="lines",
                name=f"Starting Balance (${res_capital:,.0f})",
                line=dict(color="#64748b", width=1.5, dash="dash")
            )
        )
        fig_res_equity.add_trace(
            go.Scatter(
                x=eq_series.index,
                y=eq_series.values,
                mode="lines",
                name="Research Account Equity ($)",
                line=dict(color="#c084fc", width=2.5),
                fill="tozeroy",
                fillcolor="rgba(192, 132, 252, 0.12)",
                hovertemplate="<b>Date:</b> %{x|%Y-%m-%d %H:%M}<br><b>Equity:</b> $%{y:,.2f}<extra></extra>"
            )
        )

    fig_res_equity.update_layout(
        title=dict(
            text=f"📈 <b>Research Equity Curve ($)</b> — {active_pair} ({res_tf_choice}) | Starting: ${res_capital:,.0f} → Final: ${metrics['final_equity']:,.2f} ({metrics['net_return_pct']:+.2f}%)",
            font=dict(size=14, color="#f8fafc")
        ),
        template="plotly_dark",
        paper_bgcolor="#0c0a17",
        plot_bgcolor="#120e24",
        margin=dict(l=20, r=20, t=45, b=20),
        height=380,
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=11, color="#d8b4fe")),
        xaxis=dict(showgrid=True, gridcolor="#231942"),
        yaxis=dict(title="Account Equity ($)", showgrid=True, gridcolor="#231942", tickprefix="$")
    )
    st.plotly_chart(fig_res_equity, use_container_width=True)

    # ── Monthly Performance Breakdown & Donut Chart ──
    if not trades_df.empty:
        trades_df["month_period"] = pd.to_datetime(trades_df["exit_time"]).dt.to_period("M")
        monthly_stats = trades_df.groupby("month_period").agg(
            net_pnl=("pnl", "sum"),
            trades=("direction", "count"),
            wins=("pnl", lambda x: (x > 0).sum()),
            losses=("pnl", lambda x: (x <= 0).sum()),
            total_pips=("pips", "sum")
        ).reset_index()

        monthly_stats["month_str"] = monthly_stats["month_period"].astype(str)
        monthly_stats["return_pct"] = (monthly_stats["net_pnl"] / float(res_capital)) * 100.0
        monthly_stats["win_rate"] = (monthly_stats["wins"] / monthly_stats["trades"]) * 100.0

        c_m1, c_m2 = st.columns([2.2, 1.1])
        with c_m1:
            bar_colors = ["#d946ef" if r >= 0 else "#f43f5e" for r in monthly_stats["return_pct"]]
            fig_res_monthly = go.Figure()
            fig_res_monthly.add_trace(go.Bar(
                x=monthly_stats["month_str"],
                y=monthly_stats["return_pct"],
                marker_color=bar_colors,
                text=[f"{r:+.2f}%" for r in monthly_stats["return_pct"]],
                textposition="outside",
                name="Monthly Return (%)"
            ))
            fig_res_monthly.update_layout(
                title=dict(text="📅 Research Monthly Profit % Return", font=dict(size=14, color="#f8fafc")),
                template="plotly_dark",
                paper_bgcolor="#0c0a17",
                plot_bgcolor="#120e24",
                margin=dict(l=20, r=20, t=35, b=20),
                height=280,
                xaxis=dict(title="Month", showgrid=True, gridcolor="#231942"),
                yaxis=dict(title="Return (%)", showgrid=True, gridcolor="#231942", ticksuffix="%")
            )
            st.plotly_chart(fig_res_monthly, use_container_width=True)

        with c_m2:
            def map_to_three_exits_res(r):
                r_str = str(r).lower()
                if "take-profit" in r_str or "tp" in r_str:
                    return "TP"
                elif "stop-loss" in r_str or "sl" in r_str:
                    return "SL"
                else:
                    return "Rolling Conviction Exit"

            clean_reasons_res = trades_df["reason"].apply(map_to_three_exits_res)
            reason_counts_res = clean_reasons_res.value_counts()

            target_order_res = ["TP", "SL", "Rolling Conviction Exit"]
            plot_labels_res = [k for k in target_order_res if k in reason_counts_res and reason_counts_res[k] > 0]
            plot_values_res = [reason_counts_res[k] for k in plot_labels_res]

            color_palette_res = {
                "TP": "#10b981",                     # Emerald Green
                "SL": "#ef4444",                     # Coral Red
                "Rolling Conviction Exit": "#818cf8"  # Indigo Violet
            }
            plot_colors_res = [color_palette_res[k] for k in plot_labels_res]

            fig_res_reasons = go.Figure(data=[go.Pie(
                labels=plot_labels_res,
                values=plot_values_res,
                hole=0.55,
                marker=dict(colors=plot_colors_res),
                textinfo="percent",
                hovertemplate="<b>%{label}</b>: %{percent}<extra></extra>",
                sort=False
            )])
            fig_res_reasons.update_layout(
                title=dict(text="Exit Distribution", font=dict(size=14, color="#f8fafc")),
                template="plotly_dark",
                paper_bgcolor="#0c0a17",
                plot_bgcolor="#120e24",
                margin=dict(l=10, r=10, t=35, b=10),
                height=280,
                showlegend=True
            )
            st.plotly_chart(fig_res_reasons, use_container_width=True)

        # Monthly Tearsheet Breakdown Table
        with st.expander("📊 Research Monthly Tearsheet Breakdown Table", expanded=True):
            disp_monthly = monthly_stats.copy()
            disp_monthly["Month"] = disp_monthly["month_str"]
            disp_monthly["Win Rate (%)"] = disp_monthly["win_rate"]
            disp_monthly["Return (%)"] = disp_monthly["return_pct"]
            disp_monthly["Net PnL ($)"] = disp_monthly["net_pnl"]
            disp_monthly["Pips Acquired"] = disp_monthly["total_pips"]
            disp_monthly["Trades"] = disp_monthly["trades"]
            disp_monthly["Wins"] = disp_monthly["wins"]
            disp_monthly["Losses"] = disp_monthly["losses"]

            st.dataframe(
                disp_monthly[["Month", "Return (%)", "Net PnL ($)", "Pips Acquired", "Win Rate (%)", "Trades", "Wins", "Losses"]],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Month": st.column_config.TextColumn("📅 Calendar Month"),
                    "Return (%)": st.column_config.NumberColumn("📈 Return (%)", format="%+.2f%%"),
                    "Net PnL ($)": st.column_config.NumberColumn("💵 Net PnL ($)", format="$%+,d"),
                    "Pips Acquired": st.column_config.NumberColumn("🎯 Net Pips", format="%+.1f p"),
                    "Win Rate (%)": st.column_config.ProgressColumn("🏆 Win Rate", format="%.1f%%", min_value=0.0, max_value=100.0),
                    "Trades": st.column_config.NumberColumn("🔢 Trades", format="%d"),
                    "Wins": st.column_config.NumberColumn("🟢 Wins", format="%d"),
                    "Losses": st.column_config.NumberColumn("🔴 Losses", format="%d"),
                }
            )

        # High-Resolution Trade Execution Ledger Table
        with st.expander("📜 Research Trade Execution Ledger (Last 100 Closed Trades)", expanded=False):
            disp_trades = trades_df.tail(100).iloc[::-1].copy()
            disp_trades["Side"] = disp_trades["direction"].apply(lambda d: "🟢 BUY" if str(d).upper() in ("1", "BUY") else "🔴 SELL")
            disp_trades["Entry Time"] = pd.to_datetime(disp_trades["entry_time"]).dt.strftime("%Y-%m-%d %H:%M")
            disp_trades["Exit Time"] = pd.to_datetime(disp_trades["exit_time"]).dt.strftime("%Y-%m-%d %H:%M")
            price_fmt = "%.3f" if "JPY" in active_pair else ("%.2f" if "XAU" in active_pair else "%.5f")

            reason_map = {
                "Take-Profit": "🎯 Take-Profit",
                "Stop-Loss": "🛑 Stop-Loss",
                "Max-Hold Time": "⏳ Max-Hold Time",
                "Rolling-Alpha-Exit": "⚡ 5M Rolling Alpha Exit",
                "Midpoint-Alpha-Exit": "⏱️ Midpoint Alpha"
            }
            disp_trades["reason_display"] = disp_trades["reason"].apply(lambda r: reason_map.get(r, str(r)))

            st.dataframe(
                disp_trades[["Entry Time", "Exit Time", "Side", "entry_price", "exit_price", "bars_held", "pips", "pnl", "reason_display"]],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Entry Time": st.column_config.TextColumn("🕒 Entry UTC"),
                    "Exit Time": st.column_config.TextColumn("🕒 Exit UTC"),
                    "Side": st.column_config.TextColumn("Direction"),
                    "entry_price": st.column_config.NumberColumn("Entry Price", format=price_fmt),
                    "exit_price": st.column_config.NumberColumn("Exit Price", format=price_fmt),
                    "bars_held": st.column_config.NumberColumn("Bars Held", format="%d b"),
                    "pips": st.column_config.NumberColumn("Net Pips", format="%+.1f p"),
                    "pnl": st.column_config.NumberColumn("Net PnL ($)", format="$%+.2f"),
                    "reason_display": st.column_config.TextColumn("Exit Reason"),
                }
            )

            # CSV Download Button
            csv_data = trades_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label=f"📥 Download Full Research Trade Ledger ({len(trades_df):,} trades)",
                data=csv_data,
                file_name=f"research_trades_{active_pair}_{res_tf_choice}_{res_date_range_choice.replace(' ', '_').lower()}.csv",
                mime="text/csv",
                key=f"res_{p_pref}_download_csv_btn"
            )
    else:
        st.info("No trades executed with current research parameters.")


# ==============================================================================
# TAB 3: LIVE AUTONOMOUS TRADING DESK (MT5)
# ==============================================================================
with tab_live:
    @st.dialog("⚠️ Confirm Position Closure")
    def confirm_close_dialog(ticket_num: int):
        positions = get_mt5_open_positions()
        target_pos = next((p for p in positions if p["ticket"] == ticket_num), None)
        if not target_pos:
            st.warning(f"Position #{ticket_num} is no longer open in MT5.")
            if st.button("Close", use_container_width=True):
                st.rerun()
            return

        st.markdown(f"Are you sure you want to market close ticket **#{ticket_num}**?")
        pnl_col = "#10b981" if target_pos["profit"] >= 0 else "#ef4444"
        st.markdown(f"""
        <div style='background:#111827; border:1px solid #374151; border-radius:6px; padding:10px 14px; margin:10px 0; font-size:0.85rem;'>
            <div><b>Instrument:</b> <span style='color:#38bdf8;'>{target_pos['symbol']}</span></div>
            <div><b>Order Side:</b> <span style='font-weight:700;'>{target_pos['type']}</span></div>
            <div><b>Volume:</b> {target_pos['volume']:.2f} Lots</div>
            <div><b>Entry Price:</b> {target_pos['price_open']:.5f}</div>
            <div><b>Current Price:</b> {target_pos['price_current']:.5f}</div>
            <div><b>Floating PnL:</b> <b style='color:{pnl_col};'>{target_pos['pips']:+.1f} pips (${target_pos['profit']:+,.2f})</b></div>
        </div>
        """, unsafe_allow_html=True)

        c_yes, c_no = st.columns(2)
        with c_yes:
            if st.button("🚨 Yes, Close Position", type="primary", use_container_width=True, key=f"btn_confirm_close_{ticket_num}"):
                ok, c_msg = close_mt5_position(ticket_num)
                if ok:
                    st.success(c_msg)
                else:
                    st.error(c_msg)
                st.rerun()
        with c_no:
            if st.button("Cancel", use_container_width=True, key=f"btn_cancel_close_{ticket_num}"):
                st.rerun()

    @st.dialog("🚨 Confirm Emergency Flatten All")
    def confirm_flatten_all_dialog():
        positions = get_mt5_open_positions()
        st.warning("⚠️ **WARNING**: You are about to close ALL active open positions immediately at current market price!")
        if positions:
            st.markdown(f"**{len(positions)} Active Position(s) will be liquidated:**")
            for p in positions:
                pnl_col = "#10b981" if p["profit"] >= 0 else "#ef4444"
                st.markdown(f"- **Ticket #{p['ticket']}**: {p['symbol']} {p['type']} {p['volume']:.2f}L (<span style='color:{pnl_col};'>{p['pips']:+.1f}p | ${p['profit']:+,.2f}</span>)", unsafe_allow_html=True)
        else:
            st.info("No open positions found.")
        c_y, c_n = st.columns(2)
        with c_y:
            if st.button("🚨 Yes, Flatten All Now", type="primary", use_container_width=True, key="btn_confirm_flatten_all"):
                closed_cnt, msgs = emergency_flatten_all()
                if closed_cnt > 0:
                    st.warning(f"Flattened {closed_cnt} open positions!")
                else:
                    st.info("No open positions to close.")
                st.rerun()
        with c_n:
            if st.button("Cancel", use_container_width=True, key="btn_cancel_flatten_all"):
                st.rerun()

    c_live_h1, c_live_h2 = st.columns([3, 1])
    with c_live_h1:
        st.markdown("### 🤖 Live Autonomous Trading Desk (MetaTrader 5)")
        st.markdown("""
        <div style="display:flex; align-items:center; gap:8px; margin-bottom:4px; flex-wrap:wrap;">
            <span class="badge-pill badge-bull">⏱️ Execution Timeframe: M15</span>
            <span class="badge-pill badge-info">🤖 Stack: M15 LightGBM Directional + Model 3 Confluence Gate + 5M Rolling Alpha Exit</span>
        </div>
        """, unsafe_allow_html=True)
        st.caption("Real-time telemetry, model gating, and autonomous trade execution across all 8 currency pairs.")
    with c_live_h2:
        if bot_active:
            st.markdown('<div style="text-align:right;"><span class="badge-pill badge-bull">● BOT RUNNING (15M)</span></div>', unsafe_allow_html=True)
        else:
            st.markdown('<div style="text-align:right;"><span class="badge-pill badge-bear">○ BOT STOPPED</span></div>', unsafe_allow_html=True)
        if acct.get("connected"):
            if acct.get("trade_expert"):
                st.markdown('<div style="text-align:right; margin-top:4px;"><span class="badge-pill badge-bull" style="font-size:0.75rem;">⚡ MT5 ALGO: ACTIVE</span></div>', unsafe_allow_html=True)
            else:
                st.markdown('<div style="text-align:right; margin-top:4px;"><span class="badge-pill badge-bear" style="font-size:0.75rem; font-weight:700;">⚠️ MT5 ALGO: OFF (Ctrl+E)</span></div>', unsafe_allow_html=True)

    # ---------------- TELEMETRY & COMMAND MATRIX TABLE ----------------
    st.markdown("<div style='height:6px;'></div>", unsafe_allow_html=True)
    c_mat_title, c_mat_act = st.columns([3.2, 1.2])
    with c_mat_title:
        st.markdown("#### 🏛️ Multi-Asset Command & Telemetry Matrix")
        st.caption("Active strategy parameters, AI model registry, and real-time execution signals across all 8 currency pairs.")
    with c_mat_act:
        st.markdown("<div style='height:4px;'></div>", unsafe_allow_html=True)
        if st.button("🔄 Refresh Telemetry Matrix", key="refresh_desk_matrix_btn", use_container_width=True, help="Force refresh real-time market prices, Model 1 probabilities, and Model 3 confluence gates."):
            st.cache_data.clear()
            st.rerun()

    def format_compact_session(raw_sess: str) -> str:
        s = str(raw_sess)
        if "London & Post-Close" in s:
            return "Lon & NY Close"
        if "London & NY" in s:
            return "Lon & NY"
        if "Tokyo & NY" in s:
            return "Tok & NY"
        if "Tokyo & London" in s:
            return "Tok & Lon"
        if "Asian & London" in s:
            return "Asia & Lon"
        if "All Sessions" in s or "24/5" in s:
            return "24/5 Global"
        s_clean = re.sub(r'^[^\w]+', '', s).split('(')[0].strip()
        return s_clean[:14] + '..' if len(s_clean) > 16 else s_clean

    def fetch_matrix_telemetry(connected_mt5: bool):
        all_syms = [s for s in FOREX_PAIRS.keys() if s != "EURGBP"]
        data = {}

        # Pre-fetch live positions if MT5 is connected
        open_pos_map = {}
        if connected_mt5:
            try:
                raw_positions = mt5.positions_get()
                if raw_positions:
                    for p in raw_positions:
                        open_pos_map[p.symbol] = p
            except Exception:
                pass

        # Ingest live desk actions if available and fresh (<180s)
        live_desk_actions = {}
        try:
            desk_actions_file = PROJECT_ROOT / "logs" / "desk_actions.json"
            if desk_actions_file.exists():
                file_age = time.time() - desk_actions_file.stat().st_mtime
                if file_age < 180:
                    import json
                    with open(desk_actions_file, "r", encoding="utf-8") as f:
                        d = json.load(f)
                        live_desk_actions = d.get("symbols", {})
        except Exception:
            pass

        from config.sessions import is_in_session, get_current_ny_hour
        cur_ny_hour = get_current_ny_hour()

        for sym in all_syms:
            p_cfg = FOREX_PAIRS[sym]
            db_p = get_pair_parameters(sym)
            df = load_candles(sym, "M15", count=250, prefer_live=connected_mt5)

            # Parameters
            tf = db_p.get("timeframe", "M15")
            bar_min = 15 if "15" in tf else (5 if "5" in tf else 60)
            tp_mult = float(db_p.get("tp_atr_mult", 3.0))
            sl_mult = float(db_p.get("sl_atr_mult", 1.85))
            sl_buffer = float(db_p.get("sl_buffer_pips", 0.0))
            hold = int(db_p.get("max_hold_bars", 12))
            m3_cut = float(db_p.get("model3_threshold", 0.65))
            sess_raw = str(db_p.get("session_window", "All Sessions (24/5 Global)"))
            sess = sess_raw.split("(")[0].strip()
            in_session = is_in_session(cur_ny_hour, sess_raw)
            lot = float(db_p.get("lot_size", 0.20))
            roll_alpha_cfg = bool(db_p.get("enable_rolling_alpha_exit", True))
            roll_grace_cfg = bool(db_p.get("enable_rolling_grace_10m", True))
            alpha_exit_str = "5m (10m Grace)" if (roll_alpha_cfg and roll_grace_cfg) else ("5m Active" if roll_alpha_cfg else "Off")

            # Ensure analysis evaluates the latest fully closed (completed) candle bar:
            # If the last bar's close time has not arrived yet, it is still forming/unclosed.
            now_utc = pd.Timestamp.now(tz="UTC")
            if not df.empty and "time" in df.columns:
                last_bar_open_utc = pd.to_datetime(df["time"].iloc[-1], utc=True)
                last_bar_close_utc = last_bar_open_utc + pd.Timedelta(minutes=bar_min)
                if last_bar_close_utc > now_utc and len(df) > 1:
                    df = df.iloc[:-1].copy()

            # Models
            m1_model = get_lgbm_model(sym, timeframe="M15")
            m3_model = get_model3_model(sym, timeframe="M15")
            m1_str = "✅ LightGBM" if m1_model is not None else "⚠️ Default"
            m3_str = "✅ Model 3" if m3_model is not None else "⚠️ Default"
            stack_health = "● Active" if (m1_model is not None and m3_model is not None) else "○ Incomplete"

            # Quotes & ATR of analyzed closed candle
            last_close = float(df["close"].iloc[-1]) if not df.empty else 0.0
            atr_val = float(df["atr_14"].iloc[-1]) if "atr_14" in df.columns else 10.0
            tp_pips = tp_mult * atr_val
            sl_pips = sl_mult * atr_val + sl_buffer

            # Analyzed Candle Bar Timestamps (Open & Closed EST - No Date)
            if not df.empty and "time" in df.columns:
                analyzed_bar_open = pd.to_datetime(df["time"].iloc[-1], utc=True).tz_convert("America/New_York")
                analyzed_bar_close = analyzed_bar_open + pd.Timedelta(minutes=bar_min)
                candle_time = f"{analyzed_bar_open.strftime('%H:%M')}–{analyzed_bar_close.strftime('%H:%M')}"
            else:
                candle_time = "—"

            live_tick = get_live_tick(sym) if connected_mt5 else None
            if live_tick and live_tick.get("bid"):
                bid_val = float(live_tick["bid"])
                disp_price = f"{bid_val:.5f}" if "JPY" not in sym and "XAU" not in sym else (f"{bid_val:.3f}" if "JPY" in sym else f"{bid_val:.2f}")
            else:
                disp_price = f"{last_close:.5f}" if "JPY" not in sym and "XAU" not in sym else (f"{last_close:.3f}" if "JPY" in sym else f"{last_close:.2f}")

            # Signals
            p_m1_arr = compute_ml_probabilities(df, sym, timeframe="M15")
            p_m1 = float(p_m1_arr[-1]) if p_m1_arr is not None and len(p_m1_arr) > 0 else 0.50

            buy_th = float(db_p.get("long_thresh", 0.53))
            sell_th = float(db_p.get("short_thresh", 0.47))

            if p_m1 >= buy_th:
                sig_dir = 1
                sig_str = "🟢 BUY"
            elif p_m1 <= sell_th:
                sig_dir = -1
                sig_str = "🔴 SELL"
            else:
                sig_dir = 0
                sig_str = "⚪ FLAT"

            m3_p_arr = compute_model3_probabilities(df, sym, direction=sig_dir if sig_dir != 0 else 1, timeframe="M15")
            m3_p = float(m3_p_arr[-1]) if m3_p_arr is not None and len(m3_p_arr) > 0 else 0.50
            m3_pass = (m3_p >= m3_cut)

            # Check Active Position for sym
            pos = open_pos_map.get(sym)
            pos_active = (pos is not None)
            pos_pips = 0.0
            pos_side = ""
            if pos_active:
                pos_side = "BUY" if pos.type == mt5.ORDER_TYPE_BUY else "SELL"
                pip_mult = 100.0 if "JPY" in sym else (10.0 if "XAU" in sym else 10000.0)
                pos_pips = (pos.price_current - pos.price_open) * pip_mult if pos.type == mt5.ORDER_TYPE_BUY else (pos.price_open - pos.price_current) * pip_mult

            # Autonomous Desk Action with concise rationale
            if pos_active:
                badge_cls = "badge-bull" if pos_side == "BUY" else "badge-bear"
                action_badge = f'<span class="badge-pill {badge_cls}" style="padding:2px 5px; font-weight:700; font-size:0.70rem;">● HOLD {pos_side}</span><div style="font-size:0.67rem; color:#38bdf8; margin-top:2px;">In Trade ({pos_pips:+.1f}p)</div>'
                action_raw = f"HOLD {pos_side} ({pos_pips:+.1f}p)"
            elif sym in live_desk_actions:
                act = live_desk_actions[sym]
                badge = act.get("badge", "⏸️ IDLE")
                reason = act.get("reason", "")
                b_type = act.get("badge_type", "neutral")
                if b_type == "bull":
                    badge_cls = "badge-bull"
                    sub_color = "#34d399"
                elif b_type == "bear":
                    badge_cls = "badge-bear"
                    sub_color = "#ef4444"
                elif b_type == "shield":
                    badge_cls = "badge-bear"
                    sub_color = "#f87171"
                elif b_type == "warn":
                    badge_cls = "badge-warn"
                    sub_color = "#f59e0b"
                else:
                    badge_cls = ""
                    sub_color = "#94a3b8"

                pill_style = "" if badge_cls else 'background:#1e2638; color:#94a3b8; border:1px solid #334155;'
                action_badge = f'<span class="badge-pill {badge_cls}" style="padding:2px 5px; font-weight:700; font-size:0.70rem; {pill_style}">{badge}</span><div style="font-size:0.67rem; color:{sub_color}; margin-top:2px; font-weight:500;">{reason}</div>'
                action_raw = f"{badge} ({reason})"
            else:
                # Standalone fallback multi-gate calculation
                # Check 17:00 ET rollover window
                try:
                    from zoneinfo import ZoneInfo
                    now_ny = datetime.now(ZoneInfo("America/New_York"))
                    ny_min = now_ny.hour * 60 + now_ny.minute
                    is_rollover = (1005 <= ny_min <= 1050)
                except Exception:
                    is_rollover = False

                if not in_session:
                    if sig_dir != 0:
                        action_badge = '<span class="badge-pill badge-warn" style="padding:2px 5px; font-weight:700; font-size:0.70rem;">🛡️ SESSION VETO</span><div style="font-size:0.67rem; color:#f59e0b; margin-top:2px;">Outside Session</div>'
                        action_raw = "SESSION VETO (Outside Session)"
                    else:
                        action_badge = '<span class="badge-pill" style="padding:2px 5px; background:#1e2638; color:#94a3b8; font-weight:700; font-size:0.70rem;">⏸️ IDLE</span><div style="font-size:0.67rem; color:#64748b; margin-top:2px;">Outside Session</div>'
                        action_raw = "IDLE (Outside Session)"
                elif sig_dir != 0:
                    l_slope = str(db_p.get("long_slope_filter", "Off"))
                    s_slope = str(db_p.get("short_slope_filter", "Off"))
                    if is_rollover and bool(db_p.get("block_rollover", True)):
                        action_badge = '<span class="badge-pill badge-bear" style="padding:2px 5px; font-weight:700; font-size:0.70rem;">🛑 17:00 SHIELD</span><div style="font-size:0.67rem; color:#f87171; margin-top:2px;">Rollover Liquidity Freeze</div>'
                        action_raw = "17:00 SHIELD (Rollover Gap)"
                    elif not m3_pass:
                        action_badge = f'<span class="badge-pill badge-warn" style="padding:2px 5px; font-weight:700; font-size:0.70rem;">🛡️ M3 VETO</span><div style="font-size:0.67rem; color:#f87171; margin-top:2px;">M3 {m3_p:.0%} &lt; {m3_cut:.0%}</div>'
                        action_raw = f"M3 VETO ({m3_p:.0%} < {m3_cut:.0%})"
                    elif (sig_dir == 1 and l_slope != "Off") or (sig_dir == -1 and s_slope != "Off"):
                        slope_cfg = l_slope if sig_dir == 1 else s_slope
                        action_badge = f'<span class="badge-pill badge-warn" style="padding:2px 5px; font-weight:700; font-size:0.70rem;">🛡️ SLOPE VETO</span><div style="font-size:0.67rem; color:#f59e0b; margin-top:2px;">Slope Guard Active ({slope_cfg})</div>'
                        action_raw = f"SLOPE VETO ({slope_cfg})"
                    else:
                        sig_name = "BUY" if sig_dir == 1 else "SELL"
                        badge_cls = "badge-bull" if sig_dir == 1 else "badge-bear"
                        sub_color = "#34d399" if sig_dir == 1 else "#ef4444"
                        action_badge = f'<span class="badge-pill {badge_cls}" style="padding:2px 5px; font-weight:700; font-size:0.70rem;">🚀 {sig_name}</span><div style="font-size:0.67rem; color:{sub_color}; margin-top:2px;">All Gates Approved</div>'
                        action_raw = f"{sig_name} (Approved)"
                else:
                    action_badge = f'<span class="badge-pill" style="padding:2px 5px; background:#1e2638; color:#94a3b8; font-weight:700; font-size:0.70rem;">⏸️ IDLE</span><div style="font-size:0.67rem; color:#64748b; margin-top:2px;">M1 Neutral ({p_m1:.0%})</div>'
                    action_raw = f"IDLE (M1 Neutral {p_m1:.0%})"

            p_m1_color = "#34d399" if p_m1 >= buy_th else ("#f87171" if p_m1 <= sell_th else "#94a3b8")
            sig_badge = f'<span class="badge-pill badge-bull" style="padding:2px 5px; font-size:0.70rem;">{sig_str}</span>' if sig_dir == 1 else (f'<span class="badge-pill badge-bear" style="padding:2px 5px; font-size:0.70rem;">{sig_str}</span>' if sig_dir == -1 else f'<span class="badge-pill" style="padding:2px 5px; background:#1e2638; color:#94a3b8; font-size:0.70rem;">{sig_str}</span>')
            m3_badge = '<span class="badge-pill badge-bull" style="padding:2px 5px; font-size:0.70rem;">✅ PASS</span>' if m3_pass else '<span class="badge-pill badge-warn" style="padding:2px 5px; font-size:0.70rem;">🛡️ VETO</span>'

            sl_desc = f"{sl_mult:.2f}x (+{sl_buffer:.1f}p) ~{sl_pips:.0f}p" if sl_buffer > 0 else f"{sl_mult:.2f}x (~{sl_pips:.0f}p)"
            data[sym] = {
                "display_name": p_cfg["display_name"],
                "Timeframe": tf,
                "Take-Profit Target": f"{tp_mult:.1f}x (~{tp_pips:.0f}p)",
                "Stop-Loss Buffer": sl_desc,
                "Max Holding Horizon": f"{hold}b ({hold * 15 // 60}h)",
                "5M Rolling Alpha Exit": alpha_exit_str,
                "Model 1 Hurdle Threshold": f"<span style='color:#34d399; font-weight:600;'>≥{buy_th:.2f}</span> <span style='color:#64748b;'>/</span> <span style='color:#f87171; font-weight:600;'>≤{sell_th:.2f}</span>",
                "Model 3 Hurdle Cutoff": f"≥ {m3_cut:.2f}",
                "Trading Session Window": format_compact_session(sess),
                "Position Sizing Mode": f"{lot:.2f} Lots",
                "Directional Alpha (M1)": m1_str,
                "Confluence Gate (M3)": m3_str,
                "Model Stack Status": f'<span style="color:#10b981; font-weight:700;">{stack_health}</span>',
                "raw_health": stack_health,
                "candle_time": candle_time,
                "raw_candle_time": candle_time,
                "Latest Market Quote": f"<code style='color:#38bdf8; font-size:0.72rem;'>{disp_price}</code>",
                "raw_price": disp_price,
                "Active ATR(14) Volatility": f"{atr_val:.1f}p",
                "Model 1 Conviction P(Bull)": f'<b style="color:{p_m1_color};">{p_m1:.1%}</b>',
                "raw_m1_prob": f"{p_m1:.1%}",
                "Directional Signal": sig_badge,
                "raw_signal": sig_str,
                "Model 3 Confluence P(Win)": f"<b>{m3_p:.1%}</b>",
                "raw_m3_prob": f"{m3_p:.1%}",
                "Confluence Gate Decision": m3_badge,
                "raw_gate": "PASS" if m3_pass else "VETO",
                "Autonomous Desk Action": action_badge,
                "raw_action": action_raw
            }
        return data

    matrix_data = fetch_matrix_telemetry(bool(acct.get("connected")))
    all_syms = [s for s in FOREX_PAIRS.keys() if s != "EURGBP"]

    # Build High-End HTML Table
    headers_html = '<th class="matrix-attr-col"><div>Dimension / Attribute</div><div style="font-size:0.68rem; font-weight:normal; color:#64748b; margin-top:2px;">Candle Window (EST)</div></th>'
    for s in all_syms:
        t_range = matrix_data[s].get("candle_time", "—")
        headers_html += (
            f'<th class="matrix-pair-col">'
            f'<div>{FOREX_PAIRS[s]["display_name"]}</div>'
            f'<div style="font-size:0.70rem; font-weight:600; color:#38bdf8; font-family:monospace; margin-top:2px;">{t_range}</div>'
            f'</th>'
        )

    sections = [
        ("⚙️ STRATEGY PARAMETERS (SQLite Calibrated DB)", "#38bdf8", [
            ("Strategy Timeframe", "Timeframe"),
            ("Take-Profit Target", "Take-Profit Target"),
            ("Stop-Loss Buffer", "Stop-Loss Buffer"),
            ("Max Holding Horizon", "Max Holding Horizon"),
            ("5M Rolling Alpha Exit", "5M Rolling Alpha Exit"),
            ("Model 1 Threshold", "Model 1 Hurdle Threshold"),
            ("Model 3 Gate Cutoff", "Model 3 Hurdle Cutoff"),
            ("Trading Session Window", "Trading Session Window"),
            ("Position Sizing Mode", "Position Sizing Mode")
        ]),
        ("🧠 AI MODEL ARCHITECTURE & ARTIFACTS", "#a78bfa", [
            ("Directional Alpha (M1)", "Directional Alpha (M1)"),
            ("Confluence Gate (M3)", "Confluence Gate (M3)"),
            ("Model Stack Status", "Model Stack Status")
        ]),
        ("📡 REAL-TIME SIGNAL & AUTONOMOUS ACTION", "#34d399", [
            ("Latest Market Quote", "Latest Market Quote"),
            ("Active ATR(14) Volatility", "Active ATR(14) Volatility"),
            ("Model 1 Conviction P(Bull)", "Model 1 Conviction P(Bull)"),
            ("Primary Directional Signal", "Directional Signal"),
            ("Model 3 Confluence P(Win)", "Model 3 Confluence P(Win)"),
            ("Confluence Gate Decision", "Confluence Gate Decision"),
            ("Autonomous Desk Action", "Autonomous Desk Action")
        ])
    ]

    rows_html = ""
    for sec_title, sec_color, row_defs in sections:
        rows_html += f'<tr class="matrix-section-hdr"><td colspan="{len(all_syms) + 1}" style="color:{sec_color};">{sec_title}</td></tr>'
        for label, key in row_defs:
            cells = f'<td class="matrix-attr-label">{label}</td>'
            for s in all_syms:
                cells += f'<td>{matrix_data[s].get(key, "-")}</td>'
            rows_html += f'<tr>{cells}</tr>'

    matrix_html = f"""
    <div class="matrix-container">
        <table class="matrix-table">
            <thead>
                <tr>{headers_html}</tr>
            </thead>
            <tbody>
                {rows_html}
            </tbody>
        </table>
    </div>
    """
    st.markdown(matrix_html, unsafe_allow_html=True)

    st.markdown("---")

    # ---------------- 1, 2, 3. BROKER EXECUTION, STATS & PAIR BREAKDOWN ----------------
    def render_live_broker_metrics_and_stats():
        acct_live = get_mt5_account_info()
        positions = get_mt5_open_positions() if acct_live.get("connected") else []
        tot_floating_profit = sum(p["profit"] for p in positions)
        tot_volume = sum(p["volume"] for p in positions)
        acct_balance = acct_live.get("balance", sidebar_capital)
        acct_equity = acct_live.get("equity", sidebar_capital)
        acct_margin = acct_live.get("margin", 0.0)
        acct_free_margin = acct_live.get("free_margin", sidebar_capital)
        acct_margin_level = acct_live.get("margin_level", 100.0) if acct_live.get("margin_level") else 100.0
        
        pnl_badge_color = "#10b981" if tot_floating_profit >= 0 else "#ef4444"

        # ---------------- 1. REAL-TIME BROKER EXECUTION & POSITION MATRIX ----------------
        c_brk_h1, c_brk_h2 = st.columns([3.5, 1.2])
        with c_brk_h1:
            st.markdown("#### 💼 Real-Time Broker Execution & Position Matrix", unsafe_allow_html=True)
        with c_brk_h2:
            if st.button("🔄 Refresh Broker Metrics", key="btn_refresh_broker_metrics", use_container_width=True, help="Manually refresh open positions and broker metrics."):
                st.rerun()
        
        st.markdown(f"""
        <div style='background:#101625; border:1px solid #1e293b; border-radius:8px; padding:10px 16px; margin-bottom:12px; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; font-size:0.83rem;'>
            <div>
                <span style='color:#94a3b8;'>Broker Account:</span> <b style='color:#f8fafc;'>#{acct_live.get("login", "DEMO")}</b> 
                <span style='color:#64748b; margin:0 6px;'>|</span>
                <span style='color:#94a3b8;'>Balance:</span> <b style='color:#f8fafc;'>${acct_balance:,.2f}</b>
                <span style='color:#64748b; margin:0 6px;'>|</span>
                <span style='color:#94a3b8;'>Equity:</span> <b style='color:#38bdf8;'>${acct_equity:,.2f}</b>
                <span style='color:#64748b; margin:0 6px;'>|</span>
                <span style='color:#94a3b8;'>Margin Used:</span> <b style='color:#facc15;'>${acct_margin:,.2f}</b>
                <span style='color:#64748b; margin:0 6px;'>|</span>
                <span style='color:#94a3b8;'>Free Margin:</span> <b style='color:#34d399;'>${acct_free_margin:,.2f}</b>
                <span style='color:#64748b; margin:0 6px;'>|</span>
                <span style='color:#94a3b8;'>Margin Level:</span> <b style='color:#a78bfa;'>{acct_margin_level:.1f}%</b>
            </div>
            <div>
                <span class='badge-pill badge-info' style='margin-right:6px;'>Open Positions: {len(positions)} ({tot_volume:.2f} Lots)</span>
                <span class='badge-pill' style='background:rgba(56, 189, 248, 0.15); color:{pnl_badge_color}; border:1px solid {pnl_badge_color};'>
                    Floating PnL: ${tot_floating_profit:+,.2f}
                </span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        if positions:
            pos_df = pd.DataFrame(positions)
            pos_df["Pair"] = pos_df["symbol"].apply(lambda s: FOREX_PAIRS.get(s, {}).get("display_name", s))
            pos_df["Side"] = pos_df["type"].apply(lambda t: "🟢 BUY" if t == "BUY" else "🔴 SELL")
            pos_df["Lots"] = pos_df["volume"].apply(lambda v: f"{v:.2f}")
            pos_df["Pips"] = pos_df["pips"].apply(lambda p: f"{p:+.1f}p")
            pos_df["Floating PnL ($)"] = pos_df["profit"].apply(lambda pr: f"${pr:+,.2f}")
            
            st.dataframe(
                pos_df[["ticket", "Pair", "Side", "Lots", "price_open", "price_current", "sl", "tp", "Pips", "Floating PnL ($)", "time"]],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "ticket": st.column_config.NumberColumn("Ticket #", format="%d"),
                    "Pair": st.column_config.TextColumn("Instrument"),
                    "Side": st.column_config.TextColumn("Order Side"),
                    "Lots": st.column_config.TextColumn("Volume"),
                    "price_open": st.column_config.NumberColumn("Open Price", format="%.5f"),
                    "price_current": st.column_config.NumberColumn("Market Price", format="%.5f"),
                    "sl": st.column_config.NumberColumn("Stop-Loss", format="%.5f"),
                    "tp": st.column_config.NumberColumn("Take-Profit", format="%.5f"),
                    "Pips": st.column_config.TextColumn("Floating Pips"),
                    "Floating PnL ($)": st.column_config.TextColumn("Floating PnL"),
                    "time": st.column_config.TextColumn("Open Time (UTC)")
                }
            )
        else:
            st.markdown("""
            <div style='background:#0d121c; border:1px solid #1a2333; border-radius:6px; padding:12px 18px; display:flex; justify-content:space-between; align-items:center; font-size:0.83rem;'>
                <div>
                    <span style='color:#34d399; font-weight:700;'>🟢 ZERO OPEN EXPOSURE:</span> 
                    <span style='color:#94a3b8; margin-left:6px;'>All 8 pairs standing by for high-conviction Model 1 + Model 3 setup trigger alignment.</span>
                </div>
                <div>
                    <span class='badge-pill badge-bull'>NO DRAWDOWN RISK</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

        # ---------------- 2. TODAY'S TRADE STATS ----------------
        st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
        st.markdown("#### 📊 Today's Broker Trade Execution Statistics", unsafe_allow_html=True)
        
        today_deals = get_mt5_today_deals() if acct_live.get("connected") else []
        
        if today_deals:
            t_wins = [d for d in today_deals if d["profit"] > 0]
            t_losses = [d for d in today_deals if d["profit"] <= 0]
            t_cnt = len(today_deals)
            t_wr = (len(t_wins) / t_cnt * 100.0) if t_cnt > 0 else 0.0
            t_pnl = sum(d["profit"] for d in today_deals)
            t_avg_win = (sum(d["profit"] for d in t_wins) / len(t_wins)) if t_wins else 0.0
            t_avg_loss = (abs(sum(d["profit"] for d in t_losses)) / len(t_losses)) if t_losses else 0.0
            actual_slip = float(sidebar_slippage)
            calibrated_slip = 0.8
            slip_diff = actual_slip - calibrated_slip
        else:
            t_wins, t_losses = [], []
            t_cnt = 0
            t_wr = 0.0
            t_pnl = 0.0
            t_avg_win = 0.0
            t_avg_loss = 0.0
            actual_slip = float(sidebar_slippage)
            calibrated_slip = 0.8
            slip_diff = 0.0

        st_col1, st_col2, st_col3, st_col4, st_col5 = st.columns(5)
        
        pnl_clr = "#10b981" if t_pnl >= 0 else "#ef4444"
        with st_col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Realized P&L (Today)</div>
                <div class="metric-value" style="color:{pnl_clr};">${t_pnl:+,.2f}</div>
                <div class="metric-sub">Net closed PnL today</div>
            </div>
            """, unsafe_allow_html=True)

        with st_col2:
            wr_clr = "#10b981" if t_wr >= 50 else ("#f59e0b" if t_cnt > 0 else "#94a3b8")
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Win Rate (Today)</div>
                <div class="metric-value" style="color:{wr_clr};">{t_wr:.1f}%</div>
                <div class="metric-sub">{len(t_wins)}W / {len(t_losses)}L ({t_cnt} closed)</div>
            </div>
            """, unsafe_allow_html=True)

        with st_col3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Average Winner</div>
                <div class="metric-value" style="color:#10b981;">+${t_avg_win:,.2f}</div>
                <div class="metric-sub">Mean profit per win</div>
            </div>
            """, unsafe_allow_html=True)

        with st_col4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Average Loser</div>
                <div class="metric-value" style="color:#ef4444;">-${t_avg_loss:,.2f}</div>
                <div class="metric-sub">Mean loss per loss</div>
            </div>
            """, unsafe_allow_html=True)

        with st_col5:
            diff_clr = "#10b981" if slip_diff <= 0 else "#f59e0b"
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Slippage Friction</div>
                <div class="metric-value" style="color:#38bdf8;">{actual_slip:.2f}p <span style="font-size:0.85rem; color:#94a3b8;">vs {calibrated_slip:.2f}p</span></div>
                <div class="metric-sub" style="color:{diff_clr};">Execution Gap: {slip_diff:+.2f}p</div>
            </div>
            """, unsafe_allow_html=True)

        # ---------------- 3. LIVE EXECUTION PERFORMANCE BREAKDOWN PER INSTRUMENT PAIR ----------------
        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
        st.markdown("#### 📈 Live Execution Performance Breakdown Per Instrument Pair", unsafe_allow_html=True)
        
        breakdown_rows = []
        for sym, cfg in FOREX_PAIRS.items():
            disp_name = cfg["display_name"]
            sym_open = [p for p in positions if p["symbol"] == sym]
            sym_deals = [d for d in today_deals if d["symbol"] == sym]
            
            open_str = f"🟢 {len(sym_open)} Active ({sum(p['volume'] for p in sym_open):.2f} L)" if sym_open else "0 Open"
            closed_cnt = len(sym_deals)
            
            sym_wins = [d for d in sym_deals if d["profit"] > 0]
            sym_losses = [d for d in sym_deals if d["profit"] <= 0]
            sym_wr = f"{(len(sym_wins)/closed_cnt*100.0):.1f}%" if closed_cnt > 0 else "—"
            sym_pnl = sum(d["profit"] for d in sym_deals)
            sym_pnl_str = f"${sym_pnl:+,.2f}" if closed_cnt > 0 else "$0.00"
            
            sym_avg_w = f"+${(sum(d['profit'] for d in sym_wins)/len(sym_wins)):.2f}" if sym_wins else "—"
            sym_avg_l = f"-${(abs(sum(d['profit'] for d in sym_losses))/len(sym_losses)):.2f}" if sym_losses else "—"
            
            cal_slip = cfg.get("default_spread_pips", 1.0)
            
            tick_info = get_live_tick(sym) if acct_live.get("connected") else None
            actual_slip_val = tick_info["spread_pips"] if tick_info and "spread_pips" in tick_info else cal_slip
            
            breakdown_rows.append({
                "Pair": disp_name,
                "Open Exposure": open_str,
                "Today's Trades": closed_cnt,
                "Win Rate": sym_wr,
                "Realized PnL": sym_pnl_str,
                "Avg Winner": sym_avg_w,
                "Avg Loser": sym_avg_l,
                "Calibrated Slippage": f"{cal_slip:.1f}p",
                "Actual Spread": f"{actual_slip_val:.1f}p",
                "Execution Health": "● Active (<15ms)" if acct_live.get("connected") else "○ Standby"
            })
            
        breakdown_df = pd.DataFrame(breakdown_rows)
        st.dataframe(
            breakdown_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Pair": st.column_config.TextColumn("Instrument Pair"),
                "Open Exposure": st.column_config.TextColumn("Open Exposure"),
                "Today's Trades": st.column_config.NumberColumn("Today's Trades", format="%d"),
                "Win Rate": st.column_config.TextColumn("Win Rate (%)"),
                "Realized PnL": st.column_config.TextColumn("Realized PnL ($)"),
                "Avg Winner": st.column_config.TextColumn("Average Winner"),
                "Avg Loser": st.column_config.TextColumn("Average Loser"),
                "Calibrated Slippage": st.column_config.TextColumn("Calibrated Slippage"),
                "Actual Spread": st.column_config.TextColumn("Actual Spread"),
                "Execution Health": st.column_config.TextColumn("Execution Health")
            }
        )

    # Invoke the broker metrics renderer
    render_live_broker_metrics_and_stats()

    st.markdown("---")

    # ---------------- 4. SELECT ACTIVE TRADING UNIVERSE & LIVE QUOTES ----------------
    st.markdown("#### 1. Select Active Trading Universe & Live Quotes (15-Minute Execution)")
    st.caption("Select currency pairs to include in the autonomous execution loop.")
    chk_cols = st.columns(4)
    selected_live_pairs = []

    for idx, (sym, cfg) in enumerate(FOREX_PAIRS.items()):
        with chk_cols[idx % 4]:
            label = cfg["display_name"]
            state_key = f"live_trade_cb_{sym.lower()}"
            if sym.upper() in ("EURGBP",):
                st.session_state[state_key] = False
            elif state_key not in st.session_state:
                st.session_state[state_key] = True
            elif sym.upper() == "AUDNZD" and not st.session_state.get(f"{state_key}_promoted"):
                st.session_state[state_key] = True
                st.session_state[f"{state_key}_promoted"] = True
            checked = st.checkbox(label, key=state_key)
            if checked:
                selected_live_pairs.append(sym)

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    # ---------------- 5. AUTONOMOUS EXECUTION CONTROLS ----------------
    st.markdown("#### 🕹️ Autonomous Execution Controls & Emergency Halts")
    st.caption("🛡️ **Dynamic Multi-Pair Engine**: Each pair dynamically loads its calibrated ATR SL/TP multipliers, Model 3 gates, and EST trading sessions directly from the parameters database.")
    c_btn1, c_btn2, c_btn3, c_btn4 = st.columns([1.5, 1.5, 1.5, 1.5])
    with c_btn1:
        if not bot_active:
            if st.button("▶️ Launch Trading Bot (15M)", type="primary", use_container_width=True, disabled=len(selected_live_pairs) == 0):
                ok, msg = start_bot(
                    symbols=selected_live_pairs,
                    timeframe="M15",
                    sleep_sec=60
                )
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)
                st.rerun()
        else:
            if st.button("⏹️ Stop Trading Bot", type="secondary", use_container_width=True):
                ok, msg = stop_bot()
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)
                st.rerun()

    with c_btn2:
        if st.button("🚨 Emergency Flatten All", type="secondary", use_container_width=True):
            confirm_flatten_all_dialog()

    with c_btn3:
        if st.button("🔄 Refresh Desk Telemetry", use_container_width=True):
            st.rerun()

    # Close Specific Open Position Ticket (Bottom of Page with Confirmation Dialog)
    positions = get_mt5_open_positions() if acct.get("connected") else []
    if positions:
        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
        st.markdown("##### 🎯 Close Specific Open Position Ticket")
        st.caption("Select an active ticket to close it at market price. A confirmation prompt will ask for approval before closing.")
        c_sel_t, c_act_t = st.columns([3.2, 1.3])
        with c_sel_t:
            def fmt_ticket_opt(t):
                p_item = next((p for p in positions if p["ticket"] == t), None)
                if p_item:
                    return f"Ticket #{t} — {p_item['symbol']} {p_item['type']} {p_item['volume']:.2f}L (Floating: {p_item['pips']:+.1f}p | ${p_item['profit']:+,.2f})"
                return f"Ticket #{t}"
            t_sel = st.selectbox("Select Ticket to Close", options=[p["ticket"] for p in positions], format_func=fmt_ticket_opt, key="pos_close_ticket_bottom_sel")
        with c_act_t:
            st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
            if st.button(f"🚨 Close Ticket #{t_sel}", type="secondary", use_container_width=True, key="btn_close_matrix_ticket"):
                confirm_close_dialog(t_sel)

    st.markdown("---")

    # 5. Manual Order Execution Pad
    with st.expander("⚡ 5. Manual Order Execution Pad", expanded=False):
        c_ord1, c_ord2, c_ord3, c_ord4, c_ord5 = st.columns(5)
        with c_ord1:
            ord_sym = st.selectbox("Pair", options=all_pairs, key="manual_ord_sym")
        with c_ord2:
            ord_side = st.selectbox("Action", options=["BUY", "SELL"], key="manual_ord_side")
        with c_ord3:
            ord_vol = st.number_input("Volume (Lots)", min_value=0.01, max_value=5.0, value=0.10, step=0.01, key="manual_ord_vol")
        with c_ord4:
            ord_sl = st.number_input("SL (Pips)", min_value=5.0, max_value=150.0, value=20.0, step=1.0, key="manual_ord_sl")
        with c_ord5:
            ord_tp = st.number_input("TP (Pips)", min_value=10.0, max_value=300.0, value=40.0, step=1.0, key="manual_ord_tp")

        if st.button(f"🚀 Send {ord_side} Order for {ord_sym}", type="primary"):
            ok, ord_msg = place_manual_order(
                symbol=ord_sym,
                is_buy=(ord_side == "BUY"),
                volume=ord_vol,
                sl_pips=ord_sl,
                tp_pips=ord_tp
            )
            if ok:
                st.success(ord_msg)
            else:
                st.error(ord_msg)
            st.rerun()

    # 6. Live Execution Logs Terminal (Scrollable Window: Last 200 Lines)
    c_log_h1, c_log_h2 = st.columns([3, 1.2])
    with c_log_h1:
        st.markdown("#### 📜 6. Live Bot Telemetry & Execution Stream (Last 200 Lines)")
        st.caption("Scrollable terminal window. For multi-category filtering (Errors, Signals, Vetoes) and full history, open the **📜 Execution Logs & Trade Audit** tab.")
    with c_log_h2:
        st.markdown("<div style='height:4px;'></div>", unsafe_allow_html=True)
        if st.button("🔄 Refresh Stream", key="btn_refresh_tab2_stream", use_container_width=True):
            st.rerun()

    tab2_raw = get_recent_logs(lines=200)
    tab2_lines = tab2_raw.splitlines() if tab2_raw else []
    if tab2_lines:
        st.markdown(format_log_html(tab2_lines), unsafe_allow_html=True)
    else:
        st.info("Log file empty. Start bot to generate execution telemetry.")


# ==============================================================================
# TAB 3: BACKTEST VS. ACTUAL ANALYSIS
# ==============================================================================
with tab_analysis:
    st.markdown("""
    <div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:12px; flex-wrap:wrap; gap:10px;">
        <div>
            <div style="font-size:1.35rem; font-weight:800; color:#f8fafc; letter-spacing:-0.02em;">
                🔬 Backtest Simulation vs. Actual Live Execution Analysis
            </div>
            <div style="font-size:0.84rem; color:#94a3b8; margin-top:2px;">
                Direct comparative validation auditing simulated alpha model conviction against real MetaTrader 5 broker executions.
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Control Filter Ribbon ──
    if "an_selected_pairs" not in st.session_state:
        st.session_state["an_selected_pairs"] = [s for s in FOREX_PAIRS.keys() if s != "EURGBP"]

    with st.container():
        c_an_f1, c_an_f2, c_an_f3 = st.columns([1.5, 2.2, 1.3])
        with c_an_f1:
            an_horizon = st.selectbox(
                "📅 Analysis Horizon:",
                options=[
                    "Last 24 Hours (Today)",
                    "Last 3 Days",
                    "Last 1 Week (7 Days)",
                    "Last 2 Weeks",
                    "Last 1 Month (30 Days)",
                    "Last 3 Months",
                    "Year-to-Date (2026)",
                    "Custom Date Range..."
                ],
                index=2,
                key="an_horizon_choice",
                help="Select historical evaluation window for comparing simulated vs actual execution."
            )

        with c_an_f2:
            an_pairs = st.multiselect(
                "💱 Currency Pairs Universe:",
                options=list(FOREX_PAIRS.keys()),
                key="an_selected_pairs",
                format_func=lambda x: FOREX_PAIRS.get(x, {}).get("display_name", x),
                help="Select one, several, or all assets to audit in parallel."
            )

        with c_an_f3:
            an_capital = st.number_input(
                "💰 Evaluation Capital ($):",
                min_value=1000.0,
                max_value=1000000.0,
                value=float(acct.get("balance", 10000.0)) if float(acct.get("balance", 0.0)) > 0 else 10000.0,
                step=1000.0,
                key="an_baseline_capital",
                help="Baseline starting capital used to compute Return% for both Backtest and Actual trades."
            )

    # Custom Date Range inputs if selected
    an_now_utc = datetime.now(timezone.utc)
    if an_horizon == "Last 24 Hours (Today)":
        an_start_dt = an_now_utc - timedelta(days=1)
        an_end_dt = an_now_utc
    elif an_horizon == "Last 3 Days":
        an_start_dt = an_now_utc - timedelta(days=3)
        an_end_dt = an_now_utc
    elif an_horizon == "Last 1 Week (7 Days)":
        an_start_dt = an_now_utc - timedelta(days=7)
        an_end_dt = an_now_utc
    elif an_horizon == "Last 2 Weeks":
        an_start_dt = an_now_utc - timedelta(days=14)
        an_end_dt = an_now_utc
    elif an_horizon == "Last 1 Month (30 Days)":
        an_start_dt = an_now_utc - timedelta(days=30)
        an_end_dt = an_now_utc
    elif an_horizon == "Last 3 Months":
        an_start_dt = an_now_utc - timedelta(days=90)
        an_end_dt = an_now_utc
    elif an_horizon == "Year-to-Date (2026)":
        an_start_dt = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
        an_end_dt = an_now_utc
    else:  # Custom Date Range...
        c_an_d1, c_an_d2 = st.columns(2)
        with c_an_d1:
            c_s_date = st.date_input("Start Date", value=(an_now_utc - timedelta(days=7)).date(), key="an_custom_s_date")
        with c_an_d2:
            c_e_date = st.date_input("End Date", value=an_now_utc.date(), key="an_custom_e_date")
        an_start_dt = datetime.combine(c_s_date, datetime.min.time(), tzinfo=timezone.utc)
        an_end_dt = datetime.combine(c_e_date, datetime.max.time(), tzinfo=timezone.utc)

    # Quick Action Buttons
    c_btn1, c_btn2, c_btn3 = st.columns([1.2, 1.2, 2.6])
    with c_btn1:
        if st.button("🌐 Select All Assets", key="an_select_all_btn", use_container_width=True):
            st.session_state["an_selected_pairs"] = [s for s in FOREX_PAIRS.keys() if s != "EURGBP"]
            st.rerun()
    with c_btn2:
        if st.button("🧹 Clear Selection", key="an_clear_btn", use_container_width=True):
            st.session_state["an_selected_pairs"] = []
            st.rerun()
    with c_btn3:
        if st.button("⚡ Run Comparative Analysis", type="primary", key="an_run_analysis_btn", use_container_width=True):
            st.rerun()

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

    if not an_pairs:
        st.warning("⚠️ Please select at least one currency pair to run the comparative analysis.")
    else:
        with st.spinner(f"Auditing MT5 broker history and simulating backtest for {len(an_pairs)} asset(s)..."):
            actual_res = get_actual_trades(
                start_dt=an_start_dt,
                end_dt=an_end_dt,
                symbols=an_pairs,
                initial_capital=an_capital
            )
            backtest_res = get_backtest_trades(
                start_dt=an_start_dt,
                end_dt=an_end_dt,
                symbols=an_pairs,
                timeframe="M15",
                initial_capital=an_capital,
                lot_size=0.10
            )
            comp_df = build_comparison_summary(actual_res, backtest_res, an_pairs)

        act_m = actual_res["metrics"]
        bt_m = backtest_res["metrics"]

        # ── KPI METRICS CARDS ──
        st.markdown(f"""
        <div style="font-size:0.95rem; font-weight:700; color:#cbd5e1; margin-bottom:8px;">
            📊 Comparative Performance Scorecard ({an_start_dt.strftime('%b %d, %Y')} – {an_end_dt.strftime('%b %d, %Y')})
        </div>
        """, unsafe_allow_html=True)

        kpi_c1, kpi_c2, kpi_c3, kpi_c4, kpi_c5, kpi_c6 = st.columns(6)

        # 1. Win Rate (%)
        with kpi_c1:
            wr_diff = act_m["win_rate_pct"] - bt_m["win_rate_pct"] if (act_m["total_trades"] > 0 and bt_m["total_trades"] > 0) else 0.0
            st.metric(
                label="🎯 Win Rate (%)",
                value=f"{act_m['win_rate_pct']:.1f}%",
                delta=f"BT: {bt_m['win_rate_pct']:.1f}% ({wr_diff:+.1f}%)" if act_m["total_trades"] > 0 else f"BT: {bt_m['win_rate_pct']:.1f}%",
                delta_color="normal" if wr_diff >= 0 else "inverse",
                help="Actual Live Win% vs. Simulated Backtest Win%"
            )

        # 2. Return (%)
        with kpi_c2:
            ret_diff = act_m["return_pct"] - bt_m["return_pct"]
            st.metric(
                label="📈 Net Return (%)",
                value=f"{act_m['return_pct']:+.2f}%",
                delta=f"BT: {bt_m['return_pct']:+.2f}% ({ret_diff:+.2f}%)",
                delta_color="normal" if ret_diff >= 0 else "inverse",
                help=f"Actual Live Return% vs. Backtest Return% based on ${an_capital:,.0f} baseline"
            )

        # 3. Net PnL ($)
        with kpi_c3:
            st.metric(
                label="💵 Realized Net PnL",
                value=f"${act_m['net_pnl']:+,.2f}",
                delta=f"BT: ${bt_m['net_pnl']:+,.2f}",
                delta_color="normal" if act_m["net_pnl"] >= 0 else "inverse",
                help="Actual Live Realized PnL vs Backtest PnL"
            )

        # 4. Total Pips
        with kpi_c4:
            st.metric(
                label="📐 Total Net Pips",
                value=f"{act_m['total_pips']:+,.1f} p",
                delta=f"BT: {bt_m['total_pips']:+,.1f} p",
                delta_color="normal" if act_m["total_pips"] >= 0 else "inverse",
                help="Actual Live Pips captured vs Backtest Pips"
            )

        # 5. Total Trades
        with kpi_c5:
            st.metric(
                label="🔢 Trades Executed",
                value=f"{act_m['total_trades']}",
                delta=f"BT Simulated: {bt_m['total_trades']}",
                delta_color="off",
                help="Actual Live Closed Deals vs. Backtest Signals"
            )

        # 6. Profit Factor
        with kpi_c6:
            pf_diff = act_m["profit_factor"] - bt_m["profit_factor"]
            st.metric(
                label="⚖️ Profit Factor",
                value=f"{act_m['profit_factor']:.2f}",
                delta=f"BT: {bt_m['profit_factor']:.2f}",
                delta_color="normal" if pf_diff >= 0 else "inverse",
                help="Gross Win / Gross Loss ratio"
            )

        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

        # ── SIDE-BY-SIDE SUMMARY COMPARISON TABLE ──
        st.markdown(f"""
        <div style="font-size:0.95rem; font-weight:700; color:#cbd5e1; margin-bottom:6px;">
            📋 Side-by-Side Asset Matrix (Backtest vs. Actual)
        </div>
        """, unsafe_allow_html=True)

        if not comp_df.empty:
            st.dataframe(
                comp_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Pair": st.column_config.TextColumn("Currency Pair", width="medium"),
                    "Symbol": st.column_config.TextColumn("Symbol", width="small"),
                    "BT Trades": st.column_config.NumberColumn("BT Trades", format="%d"),
                    "Act Trades": st.column_config.NumberColumn("Act Trades", format="%d"),
                    "BT Win%": st.column_config.TextColumn("BT Win%"),
                    "Act Win%": st.column_config.TextColumn("Act Win%"),
                    "Win% Delta": st.column_config.TextColumn("Win% Δ"),
                    "BT Return%": st.column_config.TextColumn("BT Return%"),
                    "Act Return%": st.column_config.TextColumn("Act Return%"),
                    "Return% Delta": st.column_config.TextColumn("Return% Δ"),
                    "BT Pips": st.column_config.TextColumn("BT Pips"),
                    "Act Pips": st.column_config.TextColumn("Act Pips"),
                    "BT Net PnL ($)": st.column_config.TextColumn("BT PnL ($)"),
                    "Act Net PnL ($)": st.column_config.TextColumn("Act PnL ($)")
                }
            )

        st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

        # ── COMPARATIVE VISUAL CHARTS (PLOTLY) ──
        st.markdown(f"""
        <div style="font-size:0.95rem; font-weight:700; color:#cbd5e1; margin-bottom:6px;">
            📈 Visual Alignment Diagnostics: Win Rate (%) & Return (%)
        </div>
        """, unsafe_allow_html=True)

        c_chart1, c_chart2 = st.columns(2)

        # Chart 1: Win Rate Comparison Bar Chart
        with c_chart1:
            pair_labels = [FOREX_PAIRS.get(s, {}).get("display_name", s) for s in an_pairs]
            bt_wrs = [backtest_res["by_symbol"].get(s, {}).get("win_rate_pct", 0.0) for s in an_pairs]
            act_wrs = [actual_res["by_symbol"].get(s, {}).get("win_rate_pct", 0.0) for s in an_pairs]

            fig_wr = go.Figure()
            fig_wr.add_trace(go.Bar(
                x=pair_labels,
                y=bt_wrs,
                name="Backtest Win%",
                marker_color="#38bdf8",
                text=[f"{v:.1f}%" for v in bt_wrs],
                textposition="auto"
            ))
            fig_wr.add_trace(go.Bar(
                x=pair_labels,
                y=act_wrs,
                name="Actual Live Win%",
                marker_color="#10b981",
                text=[f"{v:.1f}%" if actual_res["by_symbol"].get(s, {}).get("trades", 0) > 0 else "No Tr" for s, v in zip(an_pairs, act_wrs)],
                textposition="auto"
            ))
            fig_wr.update_layout(
                title="🎯 Win Rate (%) Comparison by Asset",
                barmode="group",
                plot_bgcolor="#0e131d",
                paper_bgcolor="#0e131d",
                font=dict(color="#94a3b8", size=11),
                yaxis=dict(title="Win Rate (%)", range=[0, 110], gridcolor="#1e293b"),
                xaxis=dict(gridcolor="#1e293b"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                margin=dict(l=40, r=20, t=50, b=40),
                height=320
            )
            st.plotly_chart(fig_wr, use_container_width=True)

        # Chart 2: Net Return (%) Comparison Bar Chart
        with c_chart2:
            bt_rets = [backtest_res["by_symbol"].get(s, {}).get("return_pct", 0.0) for s in an_pairs]
            act_rets = [actual_res["by_symbol"].get(s, {}).get("return_pct", 0.0) for s in an_pairs]

            fig_ret = go.Figure()
            fig_ret.add_trace(go.Bar(
                x=pair_labels,
                y=bt_rets,
                name="Backtest Return%",
                marker_color="#818cf8",
                text=[f"{v:+.2f}%" for v in bt_rets],
                textposition="auto"
            ))
            fig_ret.add_trace(go.Bar(
                x=pair_labels,
                y=act_rets,
                name="Actual Live Return%",
                marker_color="#f59e0b",
                text=[f"{v:+.2f}%" for v in act_rets],
                textposition="auto"
            ))
            fig_ret.update_layout(
                title=f"💰 Net Return (%) Comparison by Asset (on ${an_capital:,.0f})",
                barmode="group",
                plot_bgcolor="#0e131d",
                paper_bgcolor="#0e131d",
                font=dict(color="#94a3b8", size=11),
                yaxis=dict(title="Return (%)", gridcolor="#1e293b"),
                xaxis=dict(gridcolor="#1e293b"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                margin=dict(l=40, r=20, t=50, b=40),
                height=320
            )
            st.plotly_chart(fig_ret, use_container_width=True)

        # Cumulative PnL Curve if trades exist
        if not actual_res["trades_df"].empty or not backtest_res["trades_df"].empty:
            st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
            fig_cum = go.Figure()
            if not backtest_res["trades_df"].empty:
                bt_sorted = backtest_res["trades_df"].sort_values("entry_time_utc").copy()
                bt_sorted["cum_pnl"] = bt_sorted["pnl"].cumsum()
                fig_cum.add_trace(go.Scatter(
                    x=bt_sorted["entry_time_utc"],
                    y=bt_sorted["cum_pnl"],
                    mode="lines+markers",
                    name="Simulated Backtest Cumulative PnL ($)",
                    line=dict(color="#38bdf8", width=2),
                    marker=dict(size=4)
                ))
            if not actual_res["trades_df"].empty:
                act_sorted = actual_res["trades_df"].sort_values("close_time").copy()
                act_sorted["cum_pnl"] = act_sorted["profit"].cumsum()
                fig_cum.add_trace(go.Scatter(
                    x=act_sorted["close_time"],
                    y=act_sorted["cum_pnl"],
                    mode="lines+markers",
                    name="Actual MT5 Broker Cumulative PnL ($)",
                    line=dict(color="#10b981", width=2.5),
                    marker=dict(size=6)
                ))
            fig_cum.update_layout(
                title="📈 Cumulative Realized Net PnL ($): Backtest vs. Actual Live Execution Timeline",
                plot_bgcolor="#0e131d",
                paper_bgcolor="#0e131d",
                font=dict(color="#94a3b8", size=11),
                yaxis=dict(title="Cumulative Net PnL ($)", gridcolor="#1e293b"),
                xaxis=dict(title="Execution Timestamp (UTC)", gridcolor="#1e293b"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                margin=dict(l=40, r=20, t=50, b=40),
                height=320
            )
            st.plotly_chart(fig_cum, use_container_width=True)

        st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

        # ── DETAILED TRADE LEDGERS (TABS) ──
        st.markdown(f"""
        <div style="font-size:0.95rem; font-weight:700; color:#cbd5e1; margin-bottom:6px;">
            📑 Granular Trade Records & Execution Ledgers
        </div>
        """, unsafe_allow_html=True)

        t_sub_act, t_sub_bt = st.tabs([
            f"📋 Actual MT5 Broker Trades ({len(actual_res['trades_df'])})",
            f"🤖 Simulated Backtest Trades ({len(backtest_res['trades_df'])})"
        ])

        with t_sub_act:
            df_act = actual_res["trades_df"].copy()
            if df_act.empty:
                st.info("ℹ️ No closed MT5 broker trades executed in this window for the selected pairs.")
            else:
                c_dl1, c_dl2 = st.columns([3.5, 1.5])
                with c_dl1:
                    st.caption(f"Showing {len(df_act)} closed deals reconstructed by MT5 position ID.")
                with c_dl2:
                    csv_act = df_act.to_csv(index=False).encode('utf-8')
                    st.download_button("📥 Export Actual Trades CSV", data=csv_act, file_name=f"actual_trades_{an_start_dt.strftime('%Y%m%d')}_{an_end_dt.strftime('%Y%m%d')}.csv", mime="text/csv", use_container_width=True)

                st.dataframe(
                    df_act[[
                        "position_id", "symbol", "type", "volume", "open_time", "close_time",
                        "open_price", "close_price", "pips", "profit", "swap", "commission", "comment"
                    ]],
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "position_id": st.column_config.NumberColumn("Ticket/Pos ID", format="%d"),
                        "symbol": st.column_config.TextColumn("Symbol"),
                        "type": st.column_config.TextColumn("Direction"),
                        "volume": st.column_config.NumberColumn("Volume (Lots)", format="%.2f"),
                        "open_time": st.column_config.DatetimeColumn("Open Time (UTC)", format="YYYY-MM-DD HH:mm:ss"),
                        "close_time": st.column_config.DatetimeColumn("Close Time (UTC)", format="YYYY-MM-DD HH:mm:ss"),
                        "open_price": st.column_config.NumberColumn("Open Price", format="%.5f"),
                        "close_price": st.column_config.NumberColumn("Close Price", format="%.5f"),
                        "pips": st.column_config.NumberColumn("Net Pips", format="%.1f"),
                        "profit": st.column_config.NumberColumn("Net Profit ($)", format="$%.2f"),
                        "swap": st.column_config.NumberColumn("Swap ($)", format="$%.2f"),
                        "commission": st.column_config.NumberColumn("Commission ($)", format="$%.2f"),
                        "comment": st.column_config.TextColumn("Comment / Exit Reason")
                    }
                )

        with t_sub_bt:
            df_bt = backtest_res["trades_df"].copy()
            if df_bt.empty:
                st.info("ℹ️ No simulated trades generated by the strategy engine in this window.")
            else:
                c_dl3, c_dl4 = st.columns([3.5, 1.5])
                with c_dl3:
                    st.caption(f"Showing {len(df_bt)} simulated backtest trades generated with live calibrated DB parameters.")
                with c_dl4:
                    csv_bt = df_bt.to_csv(index=False).encode('utf-8')
                    st.download_button("📥 Export Backtest Trades CSV", data=csv_bt, file_name=f"backtest_trades_{an_start_dt.strftime('%Y%m%d')}_{an_end_dt.strftime('%Y%m%d')}.csv", mime="text/csv", use_container_width=True)

                st.dataframe(
                    df_bt[[
                        "entry_time", "exit_time", "symbol", "direction",
                        "entry_price", "exit_price", "pips", "pnl", "reason", "bars_held"
                    ]],
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "entry_time": st.column_config.DatetimeColumn("Entry Time (UTC)", format="YYYY-MM-DD HH:mm:ss"),
                        "exit_time": st.column_config.DatetimeColumn("Exit Time (UTC)", format="YYYY-MM-DD HH:mm:ss"),
                        "symbol": st.column_config.TextColumn("Symbol"),
                        "direction": st.column_config.TextColumn("Direction"),
                        "entry_price": st.column_config.NumberColumn("Entry Price", format="%.5f"),
                        "exit_price": st.column_config.NumberColumn("Exit Price", format="%.5f"),
                        "pips": st.column_config.NumberColumn("Net Pips", format="%.1f"),
                        "pnl": st.column_config.NumberColumn("Simulated PnL ($)", format="$%.2f"),
                        "reason": st.column_config.TextColumn("Exit Trigger / Reason"),
                        "bars_held": st.column_config.NumberColumn("Bars Held", format="%d")
                    }
                )


# ==============================================================================
# TAB 4: MASTER UNIVERSE TRADING WINDOWS (NEW YORK LOCAL CLOCK)
# ==============================================================================
with tab_sessions:
    import zoneinfo
    NY_TZ = zoneinfo.ZoneInfo("America/New_York")
    now_ny = datetime.now(NY_TZ)
    now_utc = datetime.now(timezone.utc)
    cur_dec_h = now_ny.hour + (now_ny.minute / 60.0)

    c_sess_h1, c_sess_h2 = st.columns([3.2, 1.2])
    with c_sess_h1:
        st.markdown("### 🏛️ Master Universe Trading Windows (New York Local Clock)")
        st.caption(f"Real-time institutional execution windows calibrated strictly to New York local wall-clock time (`{now_ny.strftime('%Z')}`). All strategy gates dynamically synchronize with this timeline.")
    with c_sess_h2:
        st.markdown("<div style='height:4px;'></div>", unsafe_allow_html=True)
        if st.button("🔄 Refresh Session Telemetry", key="btn_refresh_session_matrix", use_container_width=True):
            st.rerun()

    from data.db_manager import get_pair_parameters
    from config.sessions import is_in_session, PAIR_SESSIONS_CONFIG

    universe_order = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "GBPJPY", "EURJPY", "USDCAD", "XAUUSD"]
    display_names = {
        "EURUSD": "EUR/USD", "GBPUSD": "GBP/USD", "USDJPY": "USD/JPY", "AUDUSD": "AUD/USD",
        "GBPJPY": "GBP/JPY", "EURJPY": "EUR/JPY", "USDCAD": "USD/CAD", "XAUUSD": "XAU/USD"
    }

    primary_map = {
        "EURUSD": "11:00 AM – 4:00 PM (NY Afternoon)",
        "GBPUSD": "11:00 AM – 4:00 PM (NY Afternoon)",
        "USDJPY": "11:00 AM – 4:00 PM (NY Afternoon)",
        "AUDUSD": "11:00 AM – 4:00 PM (NY Afternoon)",
        "GBPJPY": "11:00 AM – 5:00 PM (NY Drift)",
        "EURJPY": "4:00 PM – 10:00 PM (Tokyo Open/Fix)",
        "USDCAD": "7:00 AM – 1:00 PM (NA Morning)",
        "XAUUSD": "3:00 AM – 11:00 AM (London Cash)"
    }

    secondary_map = {
        "EURUSD": "2:00 AM – 6:00 AM (London Morning)",
        "GBPUSD": "2:00 AM – 5:00 AM (London Morning)",
        "USDJPY": "5:00 PM – 9:00 PM (Tokyo Pre-Fix)",
        "AUDUSD": "7:00 PM – 2:00 AM (Sydney/Tokyo)",
        "GBPJPY": "5:00 PM – 9:00 PM (Tokyo Fix)",
        "EURJPY": "3:00 AM – 7:00 AM (London Core)",
        "USDCAD": "2:00 PM – 4:00 PM (NY Afternoon)",
        "XAUUSD": "1:00 PM – 4:00 PM (NY Pit Cash)"
    }

    rationales = {
        "EURUSD": "Bypasses morning US data churn; captures post-London Fix trend drift.",
        "GBPUSD": "UK Gilt liquidity open + sustained late-day US trend continuation.",
        "USDJPY": "Captures commercial Tokyo fix flow while avoiding London overlap chop.",
        "AUDUSD": "Avoids London morning noise; captures commodity flows & Asian session open.",
        "GBPJPY": "Sustained 10-hour directional persistence into Asian session open.",
        "EURJPY": "Captures sovereign carry divergence during London and Asian session peaks.",
        "USDCAD": "Synchronized with 8:30 AM Canadian data & WTI Crude NY trading pit flows.",
        "XAUUSD": "Avoids 11:00 AM–1:00 PM European equity close churn; captures LBMA fixings."
    }

    active_count = 0
    sess_guide_rows = []
    for sym in universe_order:
        db_p = get_pair_parameters(sym)
        active_sw = str(db_p.get("session_window", "🌟 Best Combined"))
        in_sess = is_in_session(now_ny.hour, active_sw)
        cfg = PAIR_SESSIONS_CONFIG.get(sym, {})
        tuples = cfg.get("combined_tuples", [(0, 24)])
        
        # Calculate countdown
        if in_sess:
            active_count += 1
            active_tup = next(((s, e) for s, e in tuples if (s <= now_ny.hour < e) or (s > e and (now_ny.hour >= s or now_ny.hour < e))), None)
            if active_tup:
                close_h = active_tup[1]
                close_dist = (close_h - cur_dec_h + 24) % 24
                cm = int(close_dist * 60)
                ch, cm = divmod(cm, 60)
                ampm = "PM" if close_h >= 12 else "AM"
                h12 = 12 if close_h % 12 == 0 else close_h % 12
                status_str = f"🟢 ACTIVE (Closes in {ch}h {cm:02d}m @ {h12}:00 {ampm})"
            else:
                status_str = "🟢 ACTIVE NOW"
        else:
            future_starts = [((s - cur_dec_h + 24) % 24, s) for s, e in tuples]
            future_starts.sort()
            next_dist, next_start = future_starts[0]
            nm = int(next_dist * 60)
            nh, nm = divmod(nm, 60)
            open_h = next_start
            ampm = "PM" if open_h >= 12 else "AM"
            h12 = 12 if open_h % 12 == 0 else open_h % 12
            status_str = f"⏸️ STANDBY (Opens in {nh}h {nm:02d}m @ {h12}:00 {ampm})"
            
        sess_guide_rows.append({
            "Instrument Pair": display_names.get(sym, sym),
            "Current Status (NY Clock)": status_str,
            "Primary Window (NY Clock)": primary_map.get(sym, "24/5 Global"),
            "Secondary Window (NY Clock)": secondary_map.get(sym, "—"),
            "Institutional Market Rationale": rationales.get(sym, "")
        })

    # Summary Metrics Header Cards
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">New York Local Time</div>
            <div class="metric-value" style="color:#38bdf8; font-size:1.35rem;">{now_ny.strftime('%I:%M %p')}</div>
            <div class="metric-sub">{now_ny.strftime('%A, %b %d')} ({now_ny.strftime('%Z')})</div>
        </div>
        """, unsafe_allow_html=True)
    with m2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Active Trading Pairs</div>
            <div class="metric-value" style="color:#10b981; font-size:1.35rem;">{active_count} of 8 Pairs</div>
            <div class="metric-sub">Session Gates Open</div>
        </div>
        """, unsafe_allow_html=True)
    with m3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Standby Monitoring</div>
            <div class="metric-value" style="color:#f59e0b; font-size:1.35rem;">{8 - active_count} Pairs</div>
            <div class="metric-sub">Awaiting Session Open</div>
        </div>
        """, unsafe_allow_html=True)
    with m4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">UTC Time Reference</div>
            <div class="metric-value" style="color:#94a3b8; font-size:1.35rem;">{now_utc.strftime('%H:%M')} UTC</div>
            <div class="metric-sub">London / Broker Reference</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    st.dataframe(
        pd.DataFrame(sess_guide_rows),
        use_container_width=True,
        hide_index=True,
        column_config={
            "Instrument Pair": st.column_config.TextColumn("Instrument Pair", width="small"),
            "Current Status (NY Clock)": st.column_config.TextColumn("Current Status (NY Clock)", width="medium"),
            "Primary Window (NY Clock)": st.column_config.TextColumn("Primary Window (NY Clock)", width="medium"),
            "Secondary Window (NY Clock)": st.column_config.TextColumn("Secondary Window (NY Clock)", width="medium"),
            "Institutional Market Rationale": st.column_config.TextColumn("Institutional Market Rationale", width="large")
        }
    )

st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)


# ==============================================================================
# TAB 4: EXECUTION LOGS & TRADE AUDIT
# ==============================================================================
with tab_audit:
    c_aud_hdr, c_aud_btn = st.columns([3.2, 1.2])
    with c_aud_hdr:
        st.markdown("### 📜 Real-Time Execution Logs & Broker Diagnostics")
        st.caption("Live daemon activity feed, order lifecycle events, Model 3 macro vetoes, and error diagnostics.")
    with c_aud_btn:
        st.markdown("<div style='height:4px;'></div>", unsafe_allow_html=True)
        if st.button("🔄 Refresh Execution Logs", key="refresh_execution_logs_btn", use_container_width=True, type="primary"):
            st.rerun()

    # Read and parse logs from logs/execution.log
    log_file = PROJECT_ROOT / "logs" / "execution.log"
    if log_file.exists():
        try:
            with open(log_file, "r", encoding="utf-8", errors="replace") as f:
                all_raw_lines = f.readlines()
        except Exception:
            all_raw_lines = []
    else:
        all_raw_lines = []

    # Compute high-level statistics across all available logs
    tot_log_lines = len(all_raw_lines)
    sig_cnt = sum(1 for l in all_raw_lines if "[SIGNAL]" in l or "Order Approved" in l)
    veto_cnt = sum(1 for l in all_raw_lines if "[MODEL 3 VETO]" in l or "cancelled due to" in l)
    fail_cnt = sum(1 for l in all_raw_lines if "[FAIL]" in l or "[ERROR]" in l or "Order failed" in l)

    # Diagnostic Metric Cards
    c_m1, c_m2, c_m3, c_m4 = st.columns(4)
    with c_m1:
        daemon_status = '<span class="badge-pill badge-bull">● DAEMON ACTIVE</span>' if bot_active else '<span class="badge-pill badge-bear">○ DAEMON OFFLINE</span>'
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Daemon Engine</div>
            <div class="metric-value">{daemon_status}</div>
            <div class="metric-sub">{tot_log_lines:,} total telemetry events logged</div>
        </div>
        """, unsafe_allow_html=True)

    with c_m2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Approved Signals</div>
            <div class="metric-value" style="color:#10b981;">{sig_cnt:,}</div>
            <div class="metric-sub">Passed M1 + M3 meta-model gates</div>
        </div>
        """, unsafe_allow_html=True)

    with c_m3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Model 3 Macro Vetoes</div>
            <div class="metric-value" style="color:#f59e0b;">{veto_cnt:,}</div>
            <div class="metric-sub">Protected against DXY/cross contradiction</div>
        </div>
        """, unsafe_allow_html=True)

    with c_m4:
        err_clr = "#ef4444" if fail_cnt > 0 else "#10b981"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Broker Errors / Rejections</div>
            <div class="metric-value" style="color:{err_clr};">{fail_cnt:,}</div>
            <div class="metric-sub">Market closed / margin / auth blocks</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

    # Filtering Controls
    c_f1, c_f2, c_f3, c_f4 = st.columns([1.6, 1.2, 1.0, 1.8])
    with c_f1:
        log_filter_type = st.selectbox(
            "Event Filter",
            options=[
                "All Activity & Telemetry",
                "🔴 Errors & Rejections Only",
                "🟢 Approved Signals Only",
                "🛡️ Model 3 Vetoes Only",
                "⏱️ Position Exits & Closures Only"
            ],
            key="tab3_log_event_filter"
        )
    with c_f2:
        log_pair_choice = st.selectbox(
            "Currency Pair",
            options=["All Pairs"] + list(FOREX_PAIRS.keys()),
            key="tab3_log_pair_filter"
        )
    with c_f3:
        log_window_choice = st.selectbox(
            "Lines Window",
            options=["100 lines", "200 lines", "500 lines", "All lines"],
            index=1,
            key="tab3_log_window_choice"
        )
    with c_f4:
        log_search_text = st.text_input(
            "Search Telemetry",
            placeholder="e.g. Market closed, XAUUSD, BUY, SL...",
            key="tab3_log_search_input"
        )

    # Apply Filtering
    max_lines = 100 if "100" in log_window_choice else (200 if "200" in log_window_choice else (500 if "500" in log_window_choice else None))
    target_raw = all_raw_lines[-max_lines:] if max_lines else all_raw_lines

    filtered_lines = []
    for line in target_raw:
        l_str = line.strip()
        if not l_str:
            continue

        # Pair filter
        if log_pair_choice != "All Pairs" and log_pair_choice not in l_str:
            continue

        # Event category filter
        is_err = ("[FAIL]" in l_str or "[ERROR]" in l_str or "failed" in l_str.lower() or "error" in l_str.lower())
        is_sig = ("[SIGNAL]" in l_str or "Order Approved" in l_str or "[ORDER PLACED]" in l_str or "[SUCCESS]" in l_str)
        is_veto = ("[MODEL 3 VETO]" in l_str or "cancelled due to" in l_str or "[STACKING PREVENTED]" in l_str or "cooldown" in l_str.lower())
        is_exit = ("[MIDPOINT ALPHA" in l_str or "[MAX HOLD" in l_str or "Take-Profit" in l_str or "Stop-Loss" in l_str or "Flattened" in l_str)

        if log_filter_type == "🔴 Errors & Rejections Only" and not is_err:
            continue
        elif log_filter_type == "🟢 Approved Signals Only" and not is_sig:
            continue
        elif log_filter_type == "🛡️ Model 3 Vetoes Only" and not is_veto:
            continue
        elif log_filter_type == "⏱️ Position Exits & Closures Only" and not is_exit:
            continue

        # Search keyword filter
        if log_search_text and log_search_text.lower() not in l_str.lower():
            continue

        filtered_lines.append(l_str)

    # Render Log Terminal
    c_t1, c_t2 = st.columns([3.5, 1.1])
    with c_t1:
        st.caption(f"Showing **{len(filtered_lines):,}** matching events (most recent at bottom):")
    with c_t2:
        st.download_button(
            "📥 Export Log File",
            data="\n".join(filtered_lines) if filtered_lines else "No matching log entries.",
            file_name=f"ant_forex_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            mime="text/plain",
            use_container_width=True
        )

    if filtered_lines:
        st.markdown(format_log_html(filtered_lines), unsafe_allow_html=True)
    else:
        st.info(f"No log entries found matching filter '{log_filter_type}' for '{log_pair_choice}'.")

    st.markdown("---")

    # ---------------- 2. RECONCILIATION & COST AUDIT ----------------
    st.markdown("#### ⚖️ Execution Cost Reconciliation & Payoff Analysis")
    st.caption("Historical payoff distribution and broker spread/slippage friction impact.")

    c_aud1, c_aud2 = st.columns(2)
    with c_aud1:
        st.markdown("##### 📉 Win / Loss Payoff Distribution")
        if not trades_df.empty:
            wins = trades_df[trades_df["pnl"] > 0]["pnl"]
            losses = trades_df[trades_df["pnl"] <= 0]["pnl"]
            
            fig_hist = go.Figure()
            if not wins.empty:
                fig_hist.add_trace(go.Histogram(x=wins, name="Winning Trades ($)", marker_color="#10b981", opacity=0.8))
            if not losses.empty:
                fig_hist.add_trace(go.Histogram(x=losses, name="Losing Trades ($)", marker_color="#ef4444", opacity=0.8))
                
            fig_hist.update_layout(
                template="plotly_dark",
                paper_bgcolor="#0b0e14",
                plot_bgcolor="#111622",
                margin=dict(l=20, r=20, t=30, b=20),
                height=260,
                xaxis=dict(showgrid=True, gridcolor="#1e2638", tickprefix="$"),
                yaxis=dict(showgrid=True, gridcolor="#1e2638")
            )
            st.plotly_chart(fig_hist, use_container_width=True)
        else:
            st.info("No trade data to render payoff distribution.")

    with c_aud2:
        st.markdown("##### 💸 Friction & Slippage Cost Impact")
        tot_trades = len(trades_df)
        spread_cost = tot_trades * sidebar_slippage * (10.0 * sidebar_lot)
        gross_pnl = trades_df["pnl"].sum() + spread_cost if not trades_df.empty else 0.0
        
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Gross Theoretical Profit</div>
            <div class="metric-value">${gross_pnl:+,.2f}</div>
            <div class="metric-sub">Zero-friction baseline</div>
        </div>
        <div class="metric-card">
            <div class="metric-title">Total Spread & Slippage Paid</div>
            <div class="metric-value" style="color:#ef4444;">-${spread_cost:,.2f}</div>
            <div class="metric-sub">{tot_trades} round-trip executions @ {sidebar_slippage} pips</div>
        </div>
        <div class="metric-card">
            <div class="metric-title">Net Realized Profit</div>
            <div class="metric-value" style="color:{ret_color};">${metrics['final_equity'] - sidebar_capital:+,.2f}</div>
            <div class="metric-sub">Account net bottom line</div>
        </div>
        """, unsafe_allow_html=True)


# ==============================================================================
# TAB 4: AI MODEL INTELLIGENCE & FEATURE ATTRIBUTION (SHAP)
# ==============================================================================
with tab_shap:
    c_sh_top1, c_sh_top2 = st.columns([3.2, 1.2])
    with c_sh_top1:
        st.markdown("### 🧠 AI Model Intelligence & Feature Attribution (TreeSHAP)")
        st.caption("Mathematically exact Shapley value decomposition: why Model 1 and Model 3 fire, veto, or scale positions.")
    with c_sh_top2:
        st.markdown("<div style='height:4px;'></div>", unsafe_allow_html=True)
        if st.button("🔄 Recalculate Attribution", key="btn_refresh_shap_top", use_container_width=True, type="primary"):
            st.rerun()

    # Model & Pair Selector Bar
    c_s1, c_s2, c_s3 = st.columns([1.5, 2.2, 1.0])
    with c_s1:
        shap_pair = st.selectbox(
            "Select Currency Pair",
            options=all_pairs,
            index=all_pairs.index(active_pair) if active_pair in all_pairs else 0,
            format_func=lambda x: FOREX_PAIRS.get(x, {}).get("display_name", x),
            key="shap_pair_select"
        )
    with c_s2:
        shap_model_choice = st.radio(
            "Model Layer to Deconstruct",
            ["🧠 Model 1: Directional LightGBM Alpha", "🌐 Model 3: Macro Confluence Gate"],
            horizontal=True,
            key="shap_model_choice_radio"
        )
    with c_s3:
        shap_tf = st.selectbox("Timeframe", ["M15", "M5"], index=0, key="shap_tf_select")

    is_m1 = "Model 1" in shap_model_choice
    m_type_tag = "M1" if is_m1 else "M3"

    shap_df = load_candles(shap_pair, timeframe_str=shap_tf, count=120)
    meta = get_model_metadata(shap_pair, timeframe=shap_tf, model_type=m_type_tag)

    if is_m1:
        shap_res = compute_model1_shap(shap_df, shap_pair, timeframe=shap_tf)
    else:
        shap_res = compute_model3_shap(shap_df, shap_pair, direction=1, timeframe=shap_tf)

    if shap_res is None or not shap_res.get("breakdown"):
        st.warning(f"No trained {m_type_tag} model found for {FOREX_PAIRS[shap_pair]['display_name']} ({shap_tf}).")
    else:
        # Diagnostic Metric Cards
        prob_val = shap_res["predicted_prob"]
        bias_val = shap_res["bias"]
        margin_val = shap_res["total_margin"]

        if is_m1:
            prob_lbl = "Bullish Conviction P(Bull)"
            prob_clr = "#10b981" if prob_val >= 0.53 else ("#ef4444" if prob_val <= 0.47 else "#94a3b8")
            status_text = "🟢 BUY SIGNAL" if prob_val >= 0.53 else ("🔴 SELL SIGNAL" if prob_val <= 0.47 else "⚪ NEUTRAL")
        else:
            prob_lbl = "Confluence Score P(Win)"
            prob_clr = "#10b981" if prob_val >= 0.65 else "#f59e0b"
            status_text = "✅ CONFLUENCE PASS" if prob_val >= 0.65 else "🛡️ MACRO VETO"

        c_sc1, c_sc2, c_sc3, c_sc4 = st.columns(4)
        with c_sc1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Active Model Artifact</div>
                <div class="metric-value" style="font-size:1.15rem; color:#38bdf8; word-break:break-all;">{meta['filename']}</div>
                <div class="metric-sub">Decay Half-Life: <b>{meta['half_life']}</b></div>
            </div>
            """, unsafe_allow_html=True)

        with c_sc2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Live Candle {prob_lbl}</div>
                <div class="metric-value" style="color:{prob_clr};">{prob_val:.1%}</div>
                <div class="metric-sub">Decision: <b>{status_text}</b></div>
            </div>
            """, unsafe_allow_html=True)

        with c_sc3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">TreeSHAP Log-Odds Margin</div>
                <div class="metric-value" style="color:#e2e8f0;">{margin_val:+.3f}</div>
                <div class="metric-sub">Base Value (Bias): <b>{bias_val:+.3f}</b></div>
            </div>
            """, unsafe_allow_html=True)

        with c_sc4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Feature Dimensionality</div>
                <div class="metric-value">{shap_res['feature_count']} Inputs</div>
                <div class="metric-sub">High-Conviction Acc: <b>{meta['accuracy']}</b></div>
            </div>
            """, unsafe_allow_html=True)

        # ---------------- REGIME CONFLUENCE: HMM & QQQ/SPY MACRO BETA ----------------
        st.markdown("<div style='height:4px;'></div>", unsafe_allow_html=True)
        st.markdown("#### 🏛️ Market Regime & Macro Confluence (HMM & QQQ / SPY)")
        st.caption(f"Active localized volatility regime for {FOREX_PAIRS.get(shap_pair, {}).get('display_name', shap_pair)} paired with broader equity market risk sentiment driving cross-asset flows.")

        c_reg_left, c_reg_right = st.columns([1.1, 1.3])

        # Left Column: Dedicated Pair HMM Volatility Regime
        with c_reg_left:
            hmm_info = get_hmm_regime_summary(shap_df, shap_pair)
            st.markdown(f"""
            <div style="background:#0e131f; border:1px solid #1e2638; border-radius:8px; padding:14px 16px; margin-bottom:12px;">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px; flex-wrap:wrap; gap:6px;">
                    <span style="font-size:0.82rem; font-weight:700; color:#94a3b8; text-transform:uppercase; letter-spacing:0.04em;">
                        ⚡ 4-State Gaussian HMM ({shap_pair})
                    </span>
                    <span class="badge-pill {hmm_info['regime_badge_cls']}" style="font-weight:700; font-size:0.75rem;">
                        {hmm_info['current_regime']}
                    </span>
                </div>
                <div style="font-size:0.75rem; color:#64748b; margin-bottom:12px;">
                    Model: <code>{hmm_info['model_name']}</code> | Pip Volatility: <b style="color:#cbd5e1;">{hmm_info['volatility_pips']} pips</b> | Recent Bar: <b style="color:#cbd5e1;">{hmm_info['return_pips']:+0.1f} pips</b>
                </div>
            """, unsafe_allow_html=True)

            # State Probability Distribution mini-bars
            state_p_items = hmm_info.get("state_probs", {})
            for s_name, s_prob in state_p_items.items():
                p_pct = s_prob * 100.0
                bar_color = "#10b981" if "Bull" in s_name else ("#ef4444" if "Bear" in s_name else ("#f59e0b" if "Expansion" in s_name else "#38bdf8"))
                st.markdown(f"""
                <div style="display:flex; justify-content:space-between; font-size:0.75rem; margin-bottom:2px; color:#cbd5e1;">
                    <span>{s_name}</span>
                    <b style="color:{bar_color};">{p_pct:.1f}%</b>
                </div>
                <div style="background:#1a2233; border-radius:4px; height:6px; width:100%; margin-bottom:8px; overflow:hidden;">
                    <div style="background:{bar_color}; width:{p_pct:.1f}%; height:100%;"></div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("</div>", unsafe_allow_html=True)

        # Right Column: Global Equity & Macro Beta Regime (QQQ / SPY / VIX)
        with c_reg_right:
            eq_info = get_equity_macro_regime(shap_pair)
            st.markdown(f"""
            <div style="background:#0e131f; border:1px solid #1e2638; border-radius:8px; padding:14px 16px; margin-bottom:12px;">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px; flex-wrap:wrap; gap:6px;">
                    <span style="font-size:0.82rem; font-weight:700; color:#94a3b8; text-transform:uppercase; letter-spacing:0.04em;">
                        🌐 Global Equity & Macro Beta (QQQ / SPY / VIX)
                    </span>
                    <span class="badge-pill {eq_info['regime_badge_cls']}" style="font-weight:700; font-size:0.75rem;">
                        {eq_info['macro_regime']}
                    </span>
                </div>
                <div style="font-size:0.75rem; color:#94a3b8; margin-bottom:10px;">
                    {eq_info['macro_regime_desc']}
                </div>
                <div style="display:grid; grid-template-columns: 1fr 1fr 1fr 1fr; gap:8px; margin-bottom:10px;">
                    <div style="background:#111622; border:1px solid #1a2233; border-radius:6px; padding:8px 10px;">
                        <div style="font-size:0.68rem; color:#64748b; text-transform:uppercase;">SPY (S&P 500)</div>
                        <div style="font-size:0.88rem; font-weight:700; color:#f8fafc;">${eq_info['spy_price']:.2f}</div>
                        <div style="font-size:0.70rem; color:{'#10b981' if eq_info['spy_1d']>=0 else '#ef4444'};">
                            {eq_info['spy_1d']:+.2f}% (5D: {eq_info['spy_5d']:+.2f}%)
                        </div>
                    </div>
                    <div style="background:#111622; border:1px solid #1a2233; border-radius:6px; padding:8px 10px;">
                        <div style="font-size:0.68rem; color:#64748b; text-transform:uppercase;">QQQ (Nasdaq)</div>
                        <div style="font-size:0.88rem; font-weight:700; color:#f8fafc;">${eq_info['qqq_price']:.2f}</div>
                        <div style="font-size:0.70rem; color:{'#10b981' if eq_info['qqq_1d']>=0 else '#ef4444'};">
                            {eq_info['qqq_1d']:+.2f}% (5D: {eq_info['qqq_5d']:+.2f}%)
                        </div>
                    </div>
                    <div style="background:#111622; border:1px solid #1a2233; border-radius:6px; padding:8px 10px;">
                        <div style="font-size:0.68rem; color:#64748b; text-transform:uppercase;">QQQ / SPY Ratio</div>
                        <div style="font-size:0.88rem; font-weight:700; color:#38bdf8;">{eq_info['qqq_spy_ratio']:.4f}</div>
                        <div style="font-size:0.70rem; color:{'#10b981' if eq_info['qqq_spy_5d']>=0 else '#ef4444'};">
                            5D: {eq_info['qqq_spy_5d']:+.2f}%
                        </div>
                    </div>
                    <div style="background:#111622; border:1px solid #1a2233; border-radius:6px; padding:8px 10px;">
                        <div style="font-size:0.68rem; color:#64748b; text-transform:uppercase;">VIX & Sentiment</div>
                        <div style="font-size:0.88rem; font-weight:700; color:#f8fafc;">{eq_info['vix_price']:.2f}</div>
                        <div style="font-size:0.70rem; color:#94a3b8;">
                            Z: {eq_info['risk_sentiment_z']:+.2f}
                        </div>
                    </div>
                </div>
                <div style="background:#090d16; border-left:3px solid #38bdf8; padding:8px 12px; font-size:0.74rem; color:#cbd5e1; border-radius:0 4px 4px 0;">
                    <b>Impact on {FOREX_PAIRS.get(shap_pair, {}).get('display_name', shap_pair)}:</b> {eq_info['pair_impact']}
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

        # ---------------- 1. LIVE CANDLE SHAP WATERFALL / ATTRIBUTION CHART ----------------
        st.markdown("#### 🌊 1. Live Candle Feature Attribution Waterfall (All Features)")
        all_items = shap_res["breakdown"]
        st.caption(f"Exact TreeSHAP marginal attribution across all {len(all_items)} features on the latest closed candle (Positive Green = Bullish, Negative Red = Bearish/Veto).")

        f_names = [item["feature_name"] for item in reversed(all_items)]
        f_impacts = [item["shap_impact"] for item in reversed(all_items)]
        f_values = [item["actual_value"] for item in reversed(all_items)]
        f_colors = ["#10b981" if imp > 0 else "#ef4444" for imp in f_impacts]

        fig_waterfall = go.Figure()
        fig_waterfall.add_trace(go.Bar(
            y=f_names,
            x=f_impacts,
            orientation="h",
            marker=dict(color=f_colors, line=dict(color="#1e2638", width=1)),
            text=[f"{imp:+.3f}" for imp in f_impacts],
            textposition="outside",
            customdata=[f"{val:.4f}" for val in f_values],
            hovertemplate="<b>%{y}</b><br>Actual Value: %{customdata}<br>SHAP Impact: %{x:+.4f}<extra></extra>"
        ))

        fig_waterfall.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b0e14",
            plot_bgcolor="#111622",
            margin=dict(l=20, r=40, t=25, b=25),
            height=max(460, len(all_items) * 22),
            xaxis=dict(
                title="SHAP Contribution to Log-Odds (Positive = Bullish, Negative = Bearish/Veto)",
                showgrid=True,
                gridcolor="#1e2638",
                zeroline=True,
                zerolinecolor="#64748b",
                zerolinewidth=2
            ),
            yaxis=dict(showgrid=False)
        )
        st.plotly_chart(fig_waterfall, use_container_width=True)

        # ---------------- 2. COMPLETE SHAP FEATURE ATTRIBUTION TABLE (ALL FEATURES) ----------------
        st.markdown(f"#### 📋 2. Complete Feature SHAP Attribution Matrix ({len(all_items)} Features)")
        st.caption("Exact quantitative TreeSHAP values and log-odds contributions for every single model feature. Click any column header to sort.")

        if all_items:
            full_shap_df = pd.DataFrame([{
                "Feature": item["feature_name"],
                "Candle Value": f"{item['actual_value']:+.4f}" if abs(item['actual_value']) < 100 else f"{item['actual_value']:.2f}",
                "SHAP Impact (Log-Odds)": item["shap_impact"],
                "|SHAP| (Magnitude)": abs(item["shap_impact"]),
                "Directional Impact": "🟢 Bullish (+)" if item["shap_impact"] > 0 else ("🔴 Bearish / Veto (-)" if item["shap_impact"] < 0 else "⚪ Neutral (0.00)"),
                "Raw Identifier": item["feature_raw"]
            } for item in all_items])

            # Sort by absolute impact descending so the most influential drivers appear first
            full_shap_df = full_shap_df.sort_values(by="|SHAP| (Magnitude)", ascending=False)

            st.dataframe(
                full_shap_df[["Feature", "Candle Value", "SHAP Impact (Log-Odds)", "|SHAP| (Magnitude)", "Directional Impact", "Raw Identifier"]],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Feature": st.column_config.TextColumn("Feature Name", width="medium"),
                    "Candle Value": st.column_config.TextColumn("Candle Value", width="small"),
                    "SHAP Impact (Log-Odds)": st.column_config.NumberColumn("SHAP Impact (Log-Odds)", format="%+.4f", width="small"),
                    "|SHAP| (Magnitude)": st.column_config.NumberColumn("Absolute Impact |SHAP|", format="%.4f", width="small"),
                    "Directional Impact": st.column_config.TextColumn("Directional Effect", width="medium"),
                    "Raw Identifier": st.column_config.TextColumn("Model Feature Key", width="small")
                }
            )
        else:
            st.info("No feature breakdown available for this candle.")

        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

        # ---------------- 3. GLOBAL FEATURE IMPORTANCE (100-BAR WINDOW) ----------------
        st.markdown("#### 🏆 3. Global Feature Importance (Mean |SHAP| over 100 Candles)")
        st.caption("Which quantitative indicators and macro flows matter most overall for this specific currency pair.")

        glob_imp = compute_global_importance(shap_df, shap_pair, timeframe=shap_tf, sample_bars=100, model_type=m_type_tag)
        if glob_imp:
            top_glob = glob_imp[:12]
            g_names = [g["feature_name"] for g in reversed(top_glob)]
            g_vals = [g["mean_abs_shap"] for g in reversed(top_glob)]

            fig_glob = go.Figure()
            fig_glob.add_trace(go.Bar(
                y=g_names,
                x=g_vals,
                orientation="h",
                marker=dict(
                    color=g_vals,
                    colorscale="Tealgrn",
                    line=dict(color="#1e2638", width=1)
                ),
                text=[f"{v:.4f}" for v in g_vals],
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>Mean |SHAP|: %{x:.4f}<extra></extra>"
            ))

            fig_glob.update_layout(
                template="plotly_dark",
                paper_bgcolor="#0b0e14",
                plot_bgcolor="#111622",
                margin=dict(l=20, r=40, t=25, b=25),
                height=360,
                xaxis=dict(title="Mean Absolute SHAP Value (Overall Predictive Power)", showgrid=True, gridcolor="#1e2638"),
                yaxis=dict(showgrid=False)
            )
            st.plotly_chart(fig_glob, use_container_width=True)


# ==============================================================================
# TAB 5: PORTFOLIO RISK, NET CURRENCY EXPOSURE & CORRELATION HEATMAP
# ==============================================================================
with tab_risk:
    st.markdown("### 💼 Institutional Portfolio Risk & Cross-Asset Heatmap")
    st.markdown("""
    <div style="display:flex; align-items:center; gap:8px; margin-bottom:14px; flex-wrap:wrap;">
        <span class="badge-pill badge-bull">⚡ Multi-Asset Variance-Covariance (M15 / H1)</span>
        <span class="badge-pill badge-info">🛡️ Basel III Parametric VaR (95% & 99%)</span>
        <span class="badge-pill badge-warn">🌐 Net Sovereign Currency Exposure Decomposition</span>
    </div>
    """, unsafe_allow_html=True)
    st.caption("Quantitative cross-asset correlation monitoring, sovereign currency exposure deconstruction, and parametric tail risk analytics.")

    # ---------------- CONTROLS & BENCHMARK BAR ----------------
    c_rc1, c_rc2, c_rc3, c_rc4 = st.columns([2.0, 1.4, 1.2, 1.0])
    with c_rc1:
        st.markdown("<span style='font-size:0.80rem; font-weight:700; color:#cbd5e1;'>💼 Portfolio Position Source:</span>", unsafe_allow_html=True)
        pos_source = st.radio(
            "Portfolio Position Source",
            options=["💼 Live MT5 Positions", "📡 Active Matrix Signals (Simulated)"],
            horizontal=True,
            key="risk_pos_source_radio",
            label_visibility="collapsed"
        )
    with c_rc2:
        st.markdown("<span style='font-size:0.80rem; font-weight:700; color:#cbd5e1;'>⏱️ Correlation Horizon:</span>", unsafe_allow_html=True)
        corr_horizon = st.selectbox(
            "Correlation Horizon",
            options=["M15 (Intraday - 500 Bars)", "H1 (Multi-Day Macro - 500 Bars)"],
            index=0,
            key="risk_corr_horizon_select",
            label_visibility="collapsed"
        )
    with c_rc3:
        st.markdown("<span style='font-size:0.80rem; font-weight:700; color:#cbd5e1;'>💰 Capital Benchmark ($):</span>", unsafe_allow_html=True)
        default_cap = float(acct.get("equity", 100000.0)) if (acct and acct.get("connected") and float(acct.get("equity", 0)) > 0) else 100000.0
        bench_capital = st.number_input(
            "Capital Benchmark ($)",
            min_value=1000.0,
            value=default_cap,
            step=5000.0,
            format="%.2f",
            key="risk_bench_cap_input",
            label_visibility="collapsed"
        )
    with c_rc4:
        st.markdown("<span style='font-size:0.80rem; font-weight:700; color:#cbd5e1;'>🔄 Analytics:</span>", unsafe_allow_html=True)
        if st.button("🔄 Recalculate", key="recalc_risk_btn", use_container_width=True, help="Force refresh correlation matrix, currency decomposition, and Value-at-Risk calculations."):
            st.cache_data.clear()
            st.rerun()

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    # Resolve positions to evaluate
    tf_code = "M15" if "M15" in corr_horizon else "H1"
    positions_to_evaluate = []
    source_label = ""

    if "Live MT5" in pos_source:
        source_label = "Live MT5 Open Positions"
        positions_to_evaluate = get_mt5_open_positions()
        if not positions_to_evaluate:
            st.markdown("""
            <div style="background:#111622; border:1px solid #1e2638; border-radius:8px; padding:16px 20px; margin-bottom:16px;">
                <div style="font-size:0.95rem; font-weight:700; color:#38bdf8; margin-bottom:6px;">ℹ️ No Active Open Positions in MetaTrader 5</div>
                <div style="font-size:0.84rem; color:#94a3b8; line-height:1.5;">
                    The broker terminal reports 0 active trades. You can switch to <b>📡 Active Matrix Signals (Simulated)</b> to analyze live portfolio risk, currency exposures, and diversification benefit based on real-time desk signals across all 8 currency pairs.
                </div>
            </div>
            """, unsafe_allow_html=True)
    else:
        source_label = "Simulated Multi-Asset Desk Signals"
        positions_to_evaluate = get_simulated_positions(strict_gating=False)

    # ---------------- RUN RISK ENGINES ----------------
    corr_df, ret_df, high_corrs = compute_correlation_matrix(timeframe=tf_code, count=500)
    exp_res = compute_currency_exposures(positions_to_evaluate)
    var_res = compute_portfolio_var(
        positions_to_evaluate,
        capital=bench_capital,
        timeframe=tf_code,
        count=500
    )

    # ---------------- 4 EXECUTIVE METRIC CARDS ----------------
    m_col1, m_col2, m_col3, m_col4 = st.columns(4)

    with m_col1:
        var95_val = var_res["var_95_usd"]
        var95_pct = var_res["var_95_pct"]
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">🛡️ 1-Day 95% Parametric VaR</div>
            <div class="metric-value" style="color:#f87171;">${var95_val:,.2f}</div>
            <div style="font-size:0.80rem; color:#94a3b8; margin-top:2px;">
                <b style="color:#ef4444;">{var95_pct:.2f}%</b> of Account Capital
            </div>
            <div style="font-size:0.72rem; color:#64748b; margin-top:4px;">Theoretical max 24h loss at 95% confidence</div>
        </div>
        """, unsafe_allow_html=True)

    with m_col2:
        var99_val = var_res["var_99_usd"]
        var99_pct = var_res["var_99_pct"]
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">⚡ 1-Day 99% Tail VaR (Extreme)</div>
            <div class="metric-value" style="color:#fb923c;">${var99_val:,.2f}</div>
            <div style="font-size:0.80rem; color:#94a3b8; margin-top:2px;">
                <b style="color:#f97316;">{var99_pct:.2f}%</b> of Account Capital
            </div>
            <div style="font-size:0.72rem; color:#64748b; margin-top:4px;">Basel III extreme tail risk (2.326σ shock)</div>
        </div>
        """, unsafe_allow_html=True)

    with m_col3:
        div_pct = var_res["diversification_benefit_pct"]
        div_saved = var_res["diversification_savings_usd"]
        div_color = "#34d399" if div_pct > 0 else "#94a3b8"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">🌐 Diversification Risk Reduction</div>
            <div class="metric-value" style="color:{div_color};">+{div_pct:.1f}%</div>
            <div style="font-size:0.80rem; color:#94a3b8; margin-top:2px;">
                Saved <b style="color:#10b981;">${div_saved:,.2f}</b> vs Undiversified
            </div>
            <div style="font-size:0.72rem; color:#64748b; margin-top:4px;">Risk reduction via non-correlated pair basket</div>
        </div>
        """, unsafe_allow_html=True)

    with m_col4:
        usd_bias = exp_res["net_usd_bias"]
        is_heavy = exp_res["is_dollar_heavy"]
        bias_str = "USD SHORT" if usd_bias < -100 else ("USD LONG" if usd_bias > 100 else "USD NEUTRAL")
        bias_color = "#f87171" if usd_bias < -100 else ("#34d399" if usd_bias > 100 else "#94a3b8")
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">💵 Net US Dollar Directional Bias</div>
            <div class="metric-value" style="color:{bias_color};">${usd_bias:+,.2f}</div>
            <div style="font-size:0.80rem; color:#94a3b8; margin-top:2px;">
                <b style="color:{bias_color};">{bias_str}</b> {'<span class="badge-pill badge-warn" style="font-size:0.68rem; padding:1px 6px;">⚠️ HIGH CONCENTRATION</span>' if is_heavy else ''}
            </div>
            <div style="font-size:0.72rem; color:#64748b; margin-top:4px;">Total aggregate USD exposure across all legs</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    # ---------------- 1. 8x8 CORRELATION MATRIX & RISK CALLOUTS ----------------
    c_hm_head1, c_hm_head2 = st.columns([3, 1])
    with c_hm_head1:
        st.markdown(f"#### 🏛️ 1. Cross-Asset Return Correlation Matrix ({tf_code} Rolling 500 Bars)")
        st.caption("Pairwise Pearson correlation coefficients between returns. Co-movements near ±1.0 indicate redundant exposure or synthetic hedging.")
    with c_hm_head2:
        st.markdown(f'<div style="text-align:right;"><span class="badge-pill badge-info">Pairs Tracked: {len(corr_df)} Assets</span></div>', unsafe_allow_html=True)

    if not corr_df.empty:
        # Display formatted Plotly Heatmap
        text_matrix = [[f"{v:+.2f}" for v in row] for row in corr_df.values]
        fig_heat = go.Figure(data=go.Heatmap(
            z=corr_df.values,
            x=corr_df.columns,
            y=corr_df.index,
            colorscale="RdBu_r",
            zmin=-1.0,
            zmax=1.0,
            text=text_matrix,
            texttemplate="%{text}",
            textfont=dict(size=12, family="ui-monospace, monospace", color="#ffffff"),
            colorbar=dict(
                title=dict(text="Correlation (ρ)", font=dict(color="#cbd5e1", size=11)),
                tickfont=dict(color="#94a3b8", size=10),
                outlinecolor="#1e2638",
                bordercolor="#1e2638",
                thickness=14
            ),
            hovertemplate="<b>%{y} vs %{x}</b><br>Correlation: %{z:+.3f}<extra></extra>"
        ))

        fig_heat.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b0e14",
            plot_bgcolor="#111622",
            margin=dict(l=10, r=10, t=15, b=15),
            height=460,
            xaxis=dict(showgrid=False, tickfont=dict(color="#f8fafc", size=12, family="monospace")),
            yaxis=dict(showgrid=False, tickfont=dict(color="#f8fafc", size=12, family="monospace"), autorange="reversed")
        )
        st.plotly_chart(fig_heat, use_container_width=True)

        # High Correlation Risk Cluster Badges
        if high_corrs:
            st.markdown("##### ⚠️ Significant Cross-Asset Correlation Alerts (|ρ| ≥ 0.70)")
            c_badge_cols = st.columns(len(high_corrs) if len(high_corrs) <= 4 else 3)
            for idx, h in enumerate(high_corrs):
                col_target = c_badge_cols[idx % len(c_badge_cols)]
                with col_target:
                    h_type = h["type"]
                    rho_val = h["corr"]
                    badge_style = "badge-bull" if h_type == "POSITIVE" else "badge-bear"
                    border_color = "#ef4444" if abs(rho_val) >= 0.85 else "#f59e0b"
                    st.markdown(f"""
                    <div style="background:#0e131f; border:1px solid {border_color}; border-radius:6px; padding:8px 12px; margin-bottom:8px;">
                        <div style="display:flex; justify-content:space-between; align-items:center;">
                            <b style="color:#f8fafc; font-size:0.85rem;">{h['pair1']} ↔ {h['pair2']}</b>
                            <span class="badge-pill {badge_style}" style="font-size:0.75rem;">ρ = {rho_val:+.2f}</span>
                        </div>
                        <div style="font-size:0.72rem; color:#94a3b8; margin-top:4px;">
                            {'High co-movement risk: concurrent longs multiply drawdowns' if rho_val > 0 else 'Inverse correlation: long/short positions mirror each other'}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
    else:
        st.warning("Insufficient historical candle data to calculate correlation matrix.")

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    # ---------------- 2. NET SOVEREIGN CURRENCY EXPOSURE DECOMPOSITION ----------------
    st.markdown("#### 🌐 2. Net Sovereign Currency Exposure Decomposition")
    st.caption("Deconstructs all active multi-pair legs into true net sovereign currency notional in USD. Reveals concealed US Dollar or Yen over-concentration.")

    c_exp_chart, c_exp_tbl = st.columns([1.3, 1.0])

    exp_list = exp_res.get("net_exposures", [])
    if exp_list:
        with c_exp_chart:
            c_names = [e["currency"] for e in reversed(exp_list)]
            c_vals = [e["net_usd"] for e in reversed(exp_list)]
            c_colors = [e["bias_color"] for e in reversed(exp_list)]

            fig_exp = go.Figure()
            fig_exp.add_trace(go.Bar(
                y=c_names,
                x=c_vals,
                orientation="h",
                marker=dict(
                    color=c_colors,
                    line=dict(color="#1e2638", width=1)
                ),
                text=[f"${v:+,.0f}" if abs(v) > 0 else "$0" for v in c_vals],
                textposition="outside",
                textfont=dict(size=11, family="monospace", color="#f8fafc"),
                hovertemplate="<b>Currency: %{y}</b><br>Net USD Exposure: $%{x:+,.2f}<extra></extra>"
            ))

            # Add zero line
            fig_exp.add_vline(x=0, line_width=1.5, line_dash="solid", line_color="#475569")

            fig_exp.update_layout(
                template="plotly_dark",
                paper_bgcolor="#0b0e14",
                plot_bgcolor="#111622",
                margin=dict(l=10, r=40, t=20, b=20),
                height=340,
                xaxis=dict(
                    title="Net Exposure (USD Notional)",
                    showgrid=True,
                    gridcolor="#1e2638",
                    tickformat="$,.0f"
                ),
                yaxis=dict(showgrid=False, tickfont=dict(color="#f8fafc", size=12, family="monospace"))
            )
            st.plotly_chart(fig_exp, use_container_width=True)

        with c_exp_tbl:
            tbl_rows = []
            for e in exp_list:
                tbl_rows.append({
                    "Currency": f"<b>{e['currency']}</b>",
                    "Net USD ($)": f"${e['net_usd']:+,.2f}",
                    "Net Lots": f"{e['net_lots']:+.2f}",
                    "Direction": f'<span class="badge-pill" style="color:{e["bias_color"]}; background:#080c14; border:1px solid {e["bias_color"]};">{e["status"]}</span>',
                    "Weight (%)": f"{e['weight_pct']:.1f}%"
                })
            df_exp_display = pd.DataFrame(tbl_rows)
            st.markdown(df_exp_display.to_html(escape=False, index=False), unsafe_allow_html=True)
            st.markdown(f"""
            <div style="font-size:0.75rem; color:#64748b; margin-top:8px;">
                Total Gross Notional: <b style="color:#cbd5e1;">${exp_res.get('gross_exposure_usd', 0.0):,.2f}</b> | 
                Evaluated Basket: <b style="color:#38bdf8;">{source_label}</b>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    # ---------------- 3. POSITION RISK BREAKDOWN & MARGINAL VaR ----------------
    st.markdown("#### 📊 3. Position Risk Breakdown & Marginal VaR Contribution")
    st.caption("Component Value-at-Risk decomposition: measures how much each individual trade contributes to the portfolio's aggregate volatility after cross-pair diversification.")

    pos_risks = var_res.get("position_risks", [])
    if pos_risks:
        p_table_rows = []
        for p in pos_risks:
            d_type = p["type"]
            badge_cls = "badge-bull" if "BUY" in d_type else "badge-bear"
            p_table_rows.append({
                "Asset / Pair": f"<b>{p['symbol']}</b> ({p['display_name']})",
                "Direction": f'<span class="badge-pill {badge_cls}">{d_type}</span>',
                "Volume (Lots)": f"{p['volume']:.2f}",
                "USD Notional": f"${p['notional_usd']:,.2f}",
                "Daily Vol (σ)": f"{p['daily_asset_vol_pct']:.2f}%",
                "Standalone VaR (95%)": f"${p['standalone_var_95']:,.2f}",
                "Marginal VaR (95%)": f"<b style='color:#38bdf8;'>${p['marginal_var_95']:,.2f}</b>",
                "Share of Risk": f"<b style='color:#f87171;'>{p['pct_of_var']:.1f}%</b>"
            })
        df_p_risk = pd.DataFrame(p_table_rows)
        st.markdown(df_p_risk.to_html(escape=False, index=False), unsafe_allow_html=True)

        st.markdown("""
        <div style="background:#090d16; border:1px solid #1a2233; border-radius:6px; padding:10px 14px; margin-top:10px; font-size:0.75rem; color:#94a3b8;">
            💡 <b>Institutional Quant Note:</b> <i>Marginal VaR</i> represents Euler's homogeneous risk decomposition (Euler Allocation). The sum of all Marginal VaRs identically equals the Total Portfolio VaR. A position with negative or near-zero Marginal VaR serves as a portfolio hedge, reducing overall desk drawdown risk.
        </div>
        """, unsafe_allow_html=True)
    else:
        st.info("No active positions currently loaded to generate position-level marginal risk breakdown.")


# ==============================================================================
# TAB 7: SENTINEL RADAR & RETRAINING ALERTS
# ==============================================================================
with tab_sentinel:
    from analysis.sentinel_alerts import get_sentinel_dashboard_summary
    
    st.markdown("""
    <div style='display:flex; justify-content:space-between; align-items:center; border-bottom:1px solid #1e293b; padding-bottom:8px; margin-bottom:14px;'>
        <div>
            <h3 style='margin:0; color:#f8fafc; font-weight:800; font-size:1.3rem;'>🚨 Sentinel Radar & Automated Retraining Monitor</h3>
            <p style='margin:2px 0 0 0; color:#94a3b8; font-size:0.8rem;'>Continuous monitoring of Central Bank Policy Pivots, Canary Win Rate Drift (&lt;72%), and Volatility Regime Expansion (&gt;50%)</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    c_btn_l, c_btn_r = st.columns([4, 1])
    with c_btn_r:
        if st.button("🔄 Scan Sentinels Now", key="btn_refresh_sentinels", use_container_width=True):
            st.rerun()

    report = get_sentinel_dashboard_summary()
    tot_alerts = report["total_alerts"]
    macro = report["macro"]
    canary = report["canary"]
    vol = report["volatility"]

    # Master Sentinel Alert Banner
    if tot_alerts == 0:
        st.markdown(f"""
        <div style="background:#064e3b22; border:1px solid #059669; border-radius:8px; padding:12px 18px; margin-bottom:18px;">
            <div style="display:flex; align-items:center; justify-content:space-between;">
                <div style="display:flex; align-items:center; gap:10px;">
                    <span style="font-size:1.4rem;">🟢</span>
                    <div>
                        <b style="color:#10b981; font-size:1.0rem;">ALL QUANTITATIVE SENTINELS NOMINAL</b>
                        <div style="color:#94a3b8; font-size:0.8rem;">All 8 pairs are operating within calibrated statistical envelopes. No model retraining required.</div>
                    </div>
                </div>
                <span class="badge-pill badge-bull" style="font-size:0.75rem;">Verified {report['timestamp']}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div style="background:#7f1d1d22; border:1px solid #dc2626; border-radius:8px; padding:12px 18px; margin-bottom:18px;">
            <div style="display:flex; align-items:center; justify-content:space-between;">
                <div style="display:flex; align-items:center; gap:10px;">
                    <span style="font-size:1.4rem;">🚨</span>
                    <div>
                        <b style="color:#f87171; font-size:1.0rem;">{report['overall_status']}</b>
                        <div style="color:#cbd5e1; font-size:0.8rem;">{report['overall_message']}</div>
                    </div>
                </div>
                <span class="badge-pill badge-bear" style="font-size:0.75rem;">Active Trigger {report['timestamp']}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # 3 High-Level Metric Tiles
    m_col1, m_col2, m_col3 = st.columns(3)
    with m_col1:
        m_cls = "badge-bear" if macro["pivot_alert"] else "badge-bull"
        st.markdown(f"""
        <div style="background:#0f172a; border:1px solid #1e293b; border-radius:8px; padding:14px; text-align:center;">
            <div style="font-size:0.75rem; color:#94a3b8; text-transform:uppercase; letter-spacing:0.05em;">🏛️ Central Bank & Macro Pivot</div>
            <div style="font-size:1.25rem; font-weight:800; color:#f8fafc; margin:4px 0;">{macro['status']}</div>
            <div style="font-size:0.75rem; color:#64748b;">US 10Y: <b style="color:#cbd5e1;">{macro['us10y_yield']}%</b> ({macro['us10y_1m_bps']:+.1f} bps / 30d)</div>
        </div>
        """, unsafe_allow_html=True)

    with m_col2:
        canary_alert_count = sum(1 for c in canary if c["canary_triggered"])
        c_cls = "badge-bear" if canary_alert_count > 0 else "badge-bull"
        c_stat = f"🚨 {canary_alert_count} Pair(s) Drifted" if canary_alert_count > 0 else "🟢 All 8 Pairs Nominal"
        st.markdown(f"""
        <div style="background:#0f172a; border:1px solid #1e293b; border-radius:8px; padding:14px; text-align:center;">
            <div style="font-size:0.75rem; color:#94a3b8; text-transform:uppercase; letter-spacing:0.05em;">🐥 Canary Threshold (WR &lt; 72% | PF &lt; 3.0)</div>
            <div style="font-size:1.25rem; font-weight:800; color:#f8fafc; margin:4px 0;">{c_stat}</div>
            <div style="font-size:0.75rem; color:#64748b;">30-Day Walk-Forward Synthetic Stress Envelope</div>
        </div>
        """, unsafe_allow_html=True)

    with m_col3:
        vol_alert_count = sum(1 for v in vol if v["alert_triggered"])
        v_cls = "badge-bear" if vol_alert_count > 0 else "badge-bull"
        v_stat = f"🚨 {vol_alert_count} Pair(s) Shifted" if vol_alert_count > 0 else "🟢 All ATRs Within Bounds"
        st.markdown(f"""
        <div style="background:#0f172a; border:1px solid #1e293b; border-radius:8px; padding:14px; text-align:center;">
            <div style="font-size:0.75rem; color:#94a3b8; text-transform:uppercase; letter-spacing:0.05em;">⚡ Volatility Regime Shift (&gt; 50% ATR)</div>
            <div style="font-size:1.25rem; font-weight:800; color:#f8fafc; margin:4px 0;">{v_stat}</div>
            <div style="font-size:0.75rem; color:#64748b;">Current 24h ATR vs. 5-Year Baseline ATR</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height:16px;'></div>", unsafe_allow_html=True)

    # ---------------- SECTION 1: CENTRAL BANK & MACRO PIVOT ----------------
    st.markdown("#### 🏛️ 1. Central Bank & Macro Yield Curve Monitor")
    st.caption("Monitors shifts in the US Dollar Index (DXY / UUP), US 10-Year Treasury Yields, and VIX market shock indicators to identify macroeconomic regime pivots.")
    
    cb_col_l, cb_col_r = st.columns([2, 3])
    with cb_col_l:
        st.markdown(f"""
        <div style="background:#090d16; border:1px solid #1a2233; border-radius:6px; padding:12px 16px;">
            <div style="display:flex; justify-content:space-between; margin-bottom:6px;">
                <span style="color:#94a3b8; font-size:0.8rem;">US Dollar Trend:</span>
                <b style="color:#38bdf8; font-size:0.8rem;">{macro['dxy_trend']}</b>
            </div>
            <div style="display:flex; justify-content:space-between; margin-bottom:6px;">
                <span style="color:#94a3b8; font-size:0.8rem;">US 10Y Yield Level:</span>
                <b style="color:#f8fafc; font-size:0.8rem;">{macro['us10y_yield']}%</b>
            </div>
            <div style="display:flex; justify-content:space-between; margin-bottom:6px;">
                <span style="color:#94a3b8; font-size:0.8rem;">US 10Y 30-Day Change:</span>
                <b style="color:{'#f87171' if abs(macro['us10y_1m_bps']) >= 40 else '#34d399'}; font-size:0.8rem;">{macro['us10y_1m_bps']:+.1f} bps</b>
            </div>
            <div style="display:flex; justify-content:space-between; margin-bottom:6px;">
                <span style="color:#94a3b8; font-size:0.8rem;">US 10Y 90-Day Change:</span>
                <b style="color:#cbd5e1; font-size:0.8rem;">{macro['us10y_3m_bps']:+.1f} bps</b>
            </div>
            <div style="display:flex; justify-content:space-between;">
                <span style="color:#94a3b8; font-size:0.8rem;">VIX Shock Level:</span>
                <b style="color:{'#f87171' if macro['vix_shock'] else '#34d399'}; font-size:0.8rem;">{macro['vix']:.1f} ({'SHOCK' if macro['vix_shock'] else 'NORMAL'})</b>
            </div>
        </div>
        """, unsafe_allow_html=True)
    with cb_col_r:
        st.markdown(f"""
        <div style="background:#090d16; border:1px solid #1a2233; border-radius:6px; padding:12px 16px; height:100%;">
            <b style="color:#f8fafc; font-size:0.85rem;">Desk Policy & Action Guidance:</b>
            <p style="color:#cbd5e1; font-size:0.8rem; margin:6px 0 8px 0;">{macro['alert_message']}</p>
            <div style="font-size:0.75rem; color:#94a3b8;">
                💡 <b>Institutional Rule:</b> When the 10-Year yield shifts by &gt; 40 bps or DXY breaks its 50-day moving average by &gt; 2.5%, cross-asset correlation matrices invert. Model 3 Confluence Gates automatically absorb these changes, but retraining Model 1 every 30–60 days ensures momentum splits stay calibrated to modern interest rate differentials.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    # ---------------- SECTION 2: CANARY THRESHOLD RADAR ----------------
    st.markdown("#### 🐥 2. The Canary Threshold: Post-Retrain Performance & Drift Radar")
    st.caption("Monitors performance drift strictly on out-of-sample data generated AFTER each pair's last model training timestamp. Prevents false positive alerts on pre-retraining historical data.")

    c_table_rows = []
    for c in canary:
        if "RECENTLY RETRAINED" in c["status"]:
            status_html = f'<span class="badge-btn-green">🟢 RECENTLY RETRAINED</span>'
        elif "NOMINAL" in c["status"]:
            status_html = f'<span class="badge-btn-green">{c["status"]}</span>'
        elif "WATCHLIST" in c["status"] or "AGED" in c["status"]:
            status_html = f'<span class="badge-btn-yellow">{c["status"]}</span>'
        else:
            status_html = f'<span class="badge-btn-red">{c["status"]}</span>'
        
        if c["post_trades"] > 0:
            post_display = f"<b style='color:#f8fafc;'>{c['post_trades']} trds</b><br><span style='font-size:0.75rem; color:#cbd5e1;'>WR {c['post_win_rate']:.1f}% | PF {c['post_pf']:.2f} ({c['post_pips']:+.1f}p)</span>"
        else:
            post_display = "<span style='color:#94a3b8; font-size:0.8rem;'>0 trades (calibrating)</span>"

        c_table_rows.append({
            "Currency Pair": f"<b>{c['symbol']}</b>",
            "Last Trained": f"<b style='color:#38bdf8;'>{c['time_ago_str']}</b><br><span style='font-size:0.7rem; color:#64748b;'>{c['last_trained_str']}</span>",
            "Post-Retrain Trades": post_display,
            "30d Pre-Retrain Context": f"<span style='color:#cbd5e1; font-size:0.8rem;'>{c['trades_30d']} trds ({c['win_rate_30d']:.1f}% WR | PF {c['pf_30d']:.2f})</span>",
            "Sentinel Status": status_html,
            "Diagnostic / Reason": c["reason"]
        })
    df_canary_display = pd.DataFrame(c_table_rows)
    st.markdown(df_canary_display.to_html(escape=False, index=False), unsafe_allow_html=True)

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    # ---------------- SECTION 3: VOLATILITY REGIME EXPANSION ----------------
    st.markdown("#### ⚡ 3. Volatility Regime Expansion / Contraction (> 50%)")
    st.caption("Compares each pair's 24-hour rolling ATR against its 5-year model calibration baseline. Pairs retrained within the last 7 days automatically reflect current volatility in tree split geometry.")

    v_table_rows = []
    for v in vol:
        if "RECENTLY CALIBRATED" in v["status"]:
            v_badge_html = f'<span class="badge-btn-green">🟢 RECENTLY CALIBRATED</span>'
        elif "NORMAL" in v["status"]:
            v_badge_html = f'<span class="badge-btn-green">{v["status"]}</span>'
        elif "MODERATE" in v["status"]:
            v_badge_html = f'<span class="badge-btn-yellow">{v["status"]}</span>'
        else:
            v_badge_html = f'<span class="badge-btn-red">{v["status"]}</span>'

        v_table_rows.append({
            "Currency Pair": f"<b>{v['symbol']}</b>",
            "Last Trained": f"<b style='color:#38bdf8;'>{v['time_ago_str']}</b><br><span style='font-size:0.7rem; color:#64748b;'>{v['last_trained_str']}</span>",
            "5-Year Baseline ATR": f"{v['baseline_atr']:.1f} pips",
            "Current 24h ATR": f"<b>{v['current_atr']:.1f} pips</b>",
            "Volatility Shift (Δ%)": f"<b>{v['pct_change']:+.1f}%</b>",
            "Regime State": v_badge_html,
            "Action Guidance": v["action"]
        })
    df_vol_display = pd.DataFrame(v_table_rows)
    st.markdown(df_vol_display.to_html(escape=False, index=False), unsafe_allow_html=True)

    st.markdown("<div style='height:16px;'></div>", unsafe_allow_html=True)

    # ---------------- SECTION 4: ACTIONABLE RETRAINING PROTOCOL ----------------
    st.markdown("#### 🛠️ 4. Actionable Retraining Protocol & Commands")
    st.caption("When a Canary Drift or Volatility Expansion alert triggers, run the following fast CLI commands from your terminal to recalibrate the pair's LightGBM trees:")

    st.markdown("""
    <div style="background:#090d16; border:1px solid #1a2233; border-radius:6px; padding:14px;">
        <b style="color:#f8fafc; font-size:0.85rem;">Step-by-Step Retraining Execution:</b>
        <ol style="color:#cbd5e1; font-size:0.8rem; margin:8px 0 0 16px; padding:0;">
            <li><b>Download Fresh Completed History</b> (Appends the latest candles from MT5):<br>
                <code style="color:#38bdf8;">python data/download_5y_history.py --symbols [SYMBOL]</code>
            </li>
            <li style="margin-top:8px;"><b>Retrain Model 1 & Model 3</b> (Optimizes exponential decay & feature splits in ~15 seconds):<br>
                <code style="color:#38bdf8;">python models/train_pair_ecosystem.py --symbol [SYMBOL]</code>
            </li>
            <li style="margin-top:8px;"><b>Full Portfolio Maintenance (Monthly Protocol)</b>:<br>
                <code style="color:#38bdf8;">python models/train_pair_ecosystem.py</code>
            </li>
        </ol>
    </div>
    """, unsafe_allow_html=True)


