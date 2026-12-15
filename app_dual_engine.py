import streamlit as st
import json
import os
import psutil
import pandas as pd
import sqlite3
from datetime import datetime, timezone
import MetaTrader5 as mt5
from streamlit_autorefresh import st_autorefresh
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

from data.db_manager import get_pair_parameters, save_pair_parameters
from trading.market_hours import get_market_status_digest, get_pair_schedule_and_blackout_matrix, check_pair_blackout
from data.autopsy_db import (
    get_pending_recommendations,
    approve_recommendation,
    reject_recommendation,
    get_recent_autopsies,
    get_autopsy_summary_stats,
    get_failure_clusters
)
try:
    from trading.autopsy_engine import run_loss_autopsy, run_trade_loss_autopsies
except ImportError:
    from trading.autopsy_engine import run_trade_loss_autopsies
    run_loss_autopsy = run_trade_loss_autopsies

from data.feature_lab_db import (
    get_pending_feature_proposals,
    approve_feature_proposal,
    reject_feature_proposal,
    get_feature_experiments,
    get_feature_lab_summary
)
from trading.feature_research_engine import (
    run_feature_research_pipeline,
    CANDIDATE_HYPOTHESES
)

st.set_page_config(page_title="Dual AI Engine - Control & Telemetry", layout="wide", initial_sidebar_state="expanded")

CONFIG_PATH = str(PROJECT_ROOT / "trading" / "dual_config.json")
LOG_PATH = str(PROJECT_ROOT / "trading" / "live_engine.log")
DB_PATH = str(PROJECT_ROOT / "data" / "forex_params.db")

def load_config():
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "r") as f:
            return json.load(f)
    return {
        "GBPUSD": {
            "M1_ALPHA_THR": 0.45,
            "M1_GATE_THR": 0.40,
            "SM1_ALPHA_THR": 0.43,
            "SM1_GATE_THR": 0.40,
            "VWAP_DISCOUNT": 0.20,
            "RISK_M1": 2.0,
            "RISK_SM1": 1.0,
            "M1_ACTIVE": True,
            "SM1_ACTIVE": True,
            "SESSION_START_UTC": 6,
            "SESSION_END_UTC": 14,
            "ASIAN_BUFFER_ATR": 1.8,
            "MIN_REJECTION_WICK_RATIO": 0.30,
            "ENABLE_ROLLING_ALPHA_EXIT": True,
            "TP_ATR_MULT": 3.0,
            "SL_ATR_MULT": 1.0,
            "MAX_HOLD_BARS": 80
        },
        "XAUUSD": {
            "M1_ALPHA_THR": 0.38,
            "M1_GATE_THR": 0.45,
            "SM1_ALPHA_THR": 0.33,
            "SM1_GATE_THR": 0.15,
            "VWAP_DISCOUNT": 0.30,
            "RISK_M1": 2.0,
            "RISK_SM1": 1.0,
            "M1_ACTIVE": True,
            "SM1_ACTIVE": True,
            "SESSION_START_UTC": 1,
            "SESSION_END_UTC": 23,
            "ASIAN_BUFFER_ATR": 0.0,
            "MIN_REJECTION_WICK_RATIO": 0.0,
            "ENABLE_ROLLING_ALPHA_EXIT": True,
            "TP_ATR_MULT": 2.5,
            "SL_ATR_MULT": 1.2,
            "MAX_HOLD_BARS": 24
        }
    }

def save_config(data):
    with open(CONFIG_PATH, "w") as f:
        json.dump(data, f, indent=4)

def check_if_running(script_name):
    for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
        try:
            cmd = proc.info.get('cmdline')
            if cmd and script_name in ' '.join(cmd) and 'streamlit' not in ' '.join(cmd):
                return True
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            pass
    return False

def get_live_mt5_telemetry():
    if not mt5.initialize():
        return None
    
    positions = mt5.positions_get()
    pos_map = {p.symbol: p for p in (positions or [])}
    
    telemetry = []
    assets = ["USDCAD", "EURUSD", "GBPUSD", "USDJPY", "GBPJPY", "EURJPY", "XAUUSD", "AUDUSD"]
    for asset in assets:
        sym_info = mt5.symbol_info(asset)
        current_price = sym_info.bid if sym_info else 0.0
        
        pos = pos_map.get(asset)
        if pos:
            side = "BUY" if pos.type == mt5.ORDER_TYPE_BUY else "SELL"
            pnl = pos.profit
            vol = pos.volume
            status_str = f"ACTIVE {side} ({vol} Lots)"
        else:
            pnl = 0.0
            status_str = "IDLE (Watching)"
            
        price_str = f"{current_price:.3f}" if "JPY" in asset else (f"{current_price:.2f}" if "XAU" in asset else f"{current_price:.5f}")
        telemetry.append({
            "Asset": asset,
            "Live Bid": price_str,
            "Position State": status_str,
            "Floating PnL": f"${pnl:+.2f}"
        })
        
    return pd.DataFrame(telemetry)

config = load_config()

st.title("Dual Architecture Control & Telemetry Panel")
st.markdown("**Real-Time Orchestration:** Hot-swapping parameters, gate thresholds, and risk rules across SQLite database (`forex_params.db`) and MT5 live execution engines.")

# Global Market Schedule Status Banner
mkt_status = get_market_status_digest("EURUSD")
gold_status = get_market_status_digest("XAUUSD")
if not mkt_status["is_open"]:
    st.markdown(f"""
    <div style="background: rgba(239, 68, 68, 0.10); border: 1px solid rgba(239, 68, 68, 0.35); border-radius: 8px; padding: 10px 16px; margin: 8px 0 16px 0; display: flex; justify-content: space-between; align-items: center;">
        <div>
            <span style="font-weight: 700; color: #f87171; font-size: 1.05rem;">🔴 GLOBAL FOREX MARKET IS CLOSED</span>
            <span style="color: #cbd5e1; font-size: 0.92rem; margin-left: 12px;">Currencies Open: <b>{mkt_status['next_open_str']}</b> (in {mkt_status['time_until_open']}) · Gold Opens: <b>{gold_status['next_open_str']}</b> (in {gold_status['time_until_open']})</span>
        </div>
        <div style="font-size: 0.82rem; color: #94a3b8; text-align: right;">
            {mkt_status['schedule']}
        </div>
    </div>
    """, unsafe_allow_html=True)
else:
    st.markdown(f"""
    <div style="background: rgba(34, 197, 94, 0.10); border: 1px solid rgba(34, 197, 94, 0.35); border-radius: 8px; padding: 10px 16px; margin: 8px 0 16px 0; display: flex; justify-content: space-between; align-items: center;">
        <div>
            <span style="font-weight: 700; color: #4ade80; font-size: 1.05rem;">🟢 GLOBAL FOREX MARKET IS OPEN</span>
            <span style="color: #cbd5e1; font-size: 0.92rem; margin-left: 12px;">Continuous 24/5 Live Execution Active</span>
        </div>
        <div style="font-size: 0.82rem; color: #94a3b8; text-align: right;">
            {mkt_status['schedule']}
        </div>
    </div>
    """, unsafe_allow_html=True)

# Pair-Specific Blackout Shields & Schedule Matrix Expander
blk_matrix = get_pair_schedule_and_blackout_matrix()
with st.expander("🛡️ View Pair-Specific Blackout Shields, News Pauses & Session Schedule Matrix", expanded=False):
    st.markdown("""
    <style>
    .blk-table { width: 100%; border-collapse: collapse; margin-top: 4px; font-size: 0.82rem; }
    .blk-table th { background: #1e293b; color: #94a3b8; text-transform: uppercase; font-size: 0.70rem; padding: 6px 10px; text-align: left; }
    .blk-table td { padding: 8px 10px; border-bottom: 1px solid rgba(255, 255, 255, 0.05); vertical-align: middle; }
    .blk-badge-closed { background: rgba(239, 68, 68, 0.2); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.5); padding: 2px 7px; border-radius: 4px; font-weight: 700; font-size: 0.72rem; }
    .blk-badge-clear { background: rgba(34, 197, 94, 0.2); color: #4ade80; border: 1px solid rgba(34, 197, 94, 0.5); padding: 2px 7px; border-radius: 4px; font-weight: 700; font-size: 0.72rem; }
    .blk-badge-shield { background: rgba(245, 158, 11, 0.2); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.5); padding: 2px 7px; border-radius: 4px; font-weight: 700; font-size: 0.72rem; }
    </style>
    """, unsafe_allow_html=True)
    rows_html = []
    for item in blk_matrix:
        badge_cls = "blk-badge-closed" if not item["is_open"] else ("blk-badge-shield" if item["is_blackout"] else "blk-badge-clear")
        shield_items_html = "<br>".join([f"• <b>{s[0]}</b> <code>({s[1]})</code>: {s[2]}" for s in item["configured_shields"]])
        rows_html.append(f"""
        <tr>
            <td style="width: 14%; font-weight: 700; color: #f8fafc;">{item['flag']} {item['name']}</td>
            <td style="width: 12%;"><span class="{badge_cls}">{item['status_badge']}</span></td>
            <td style="width: 34%; color: #cbd5e1;"><div style="font-weight: 600;">{item['current_detail']}</div><div style="font-size: 0.72rem; color: #94a3b8; margin-top: 2px;">Session: {item['default_session']}</div></td>
            <td style="width: 40%; font-size: 0.75rem; color: #94a3b8;">{shield_items_html}</td>
        </tr>
        """)
    tbody = "".join(rows_html)
    st.html(f"""
    <table class="blk-table">
        <thead>
            <tr>
                <th>Currency Pair</th>
                <th>Live Status</th>
                <th>Current Live Blocker / Window State</th>
                <th>Calibrated Blackout Shields & Noise Protections</th>
            </tr>
        </thead>
        <tbody>
            {tbody}
        </tbody>
    </table>
    """)

tab_live, tab_status, tab_tester, tab_forensics, tab_feature_lab = st.tabs([
    "Live Trading Panel & Active Gates",
    "Live Autonomous Trading Desk",
    "Advanced Strategy Tester",
    "🔬 Trade Loss Autopsies & Forensic Memory",
    "🧪 Autonomous Feature Lab & SHAP Intelligence"
])

with tab_live:
    # -------------------------------------------------------------------------
    # Custom CSS for Neat, Professional Typography & Well-Proportioned Fonts
    # -------------------------------------------------------------------------
    st.markdown("""
    <style>
    .inst-card {
        background-color: #0f172a;
        border: 1px solid #1e293b;
        border-radius: 10px;
        padding: 12px 14px;
        margin-bottom: 14px;
    }
    .inst-pair-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        border-bottom: 1px solid #1e293b;
        padding-bottom: 6px;
        margin-bottom: 6px;
    }
    .inst-pair-title {
        font-size: 1.15rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0;
        letter-spacing: -0.01em;
    }
    .inst-pair-desc {
        font-size: 0.74rem;
        color: #94a3b8;
        margin-bottom: 6px;
    }
    .inst-quote-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.76rem;
        color: #cbd5e1;
        font-family: 'JetBrains Mono', monospace;
        background: rgba(30, 41, 59, 0.5);
        padding: 4px 8px;
        border-radius: 6px;
        margin-bottom: 6px;
    }
    .inst-pos-state {
        font-size: 0.74rem;
        font-weight: 600;
        margin-bottom: 6px;
    }
    .inst-directive-pill {
        display: inline-block;
        background: rgba(239, 68, 68, 0.12);
        color: #f87171;
        border: 1px solid rgba(239, 68, 68, 0.35);
        padding: 2px 7px;
        border-radius: 4px;
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.03em;
        margin-bottom: 8px;
    }
    .inst-badge-active {
        background: rgba(16, 185, 129, 0.15);
        color: #10b981;
        border: 1px solid rgba(16, 185, 129, 0.4);
        padding: 2px 7px;
        border-radius: 9999px;
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.04em;
    }
    .inst-badge-standby {
        background: rgba(100, 116, 139, 0.15);
        color: #94a3b8;
        border: 1px solid rgba(100, 116, 139, 0.4);
        padding: 2px 7px;
        border-radius: 9999px;
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.04em;
    }
    .inst-section-hdr {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #38bdf8;
        margin-top: 8px;
        margin-bottom: 4px;
        border-bottom: 1px dashed rgba(56, 189, 248, 0.25);
        padding-bottom: 2px;
    }
    .inst-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 2px 0;
        font-size: 0.78rem;
        border-bottom: 1px solid rgba(255, 255, 255, 0.03);
    }
    .inst-lbl {
        color: #94a3b8;
        font-weight: 400;
    }
    .inst-val {
        color: #f8fafc;
        font-weight: 600;
        font-family: 'JetBrains Mono', monospace;
    }
    .inst-perf-box {
        background: rgba(15, 23, 42, 0.7);
        border: 1px solid #1e293b;
        border-radius: 6px;
        padding: 5px 8px;
        margin-top: 6px;
        font-size: 0.74rem;
    }

    /* Outer Currency Pair Box */
    div[class*="st-key-pair_box_"] {
        background-color: #0b1120 !important;
        border: 2px solid #223249 !important;
        border-radius: 14px !important;
        padding: 12px 14px !important;
        margin-bottom: 20px !important;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.5) !important;
    }

    .inst-pair-header-card {
        padding: 2px 2px 6px 2px;
    }

    .inst-strat-section-tag {
        font-size: 0.68rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #94a3b8;
        margin-top: 8px;
        margin-bottom: 10px;
        border-top: 1px solid rgba(255, 255, 255, 0.08);
        padding-top: 8px;
    }

    /* Wrapper container resets for strategy sub-boxes */
    div[class*="st-key-strat_box_m1_"],
    div[class*="st-key-strat_box_sniper_"],
    div[class*="st-key-strat_box_sm1_"] {
        background: transparent !important;
        border: none !important;
        padding: 0 !important;
        margin-top: 4px !important;
        margin-bottom: 6px !important;
        box-shadow: none !important;
    }

    /* System 1: M1+M3 Core Momentum Sub-Box (Cyan Accent & Deep Shade) */
    div[class*="st-key-strat_box_m1_"] details[data-testid="stExpander"] {
        background: linear-gradient(135deg, rgba(14, 165, 233, 0.16) 0%, #0d1726 100%) !important;
        border: 1px solid rgba(14, 165, 233, 0.45) !important;
        border-left: 5px solid #0ea5e9 !important;
        border-radius: 8px !important;
        box-shadow: 0 4px 12px rgba(14, 165, 233, 0.12) !important;
        margin-top: 4px !important;
        margin-bottom: 6px !important;
    }

    /* System 2: M15 Sniper Pullback Sub-Box (Purple / Violet Accent & Deep Shade) */
    div[class*="st-key-strat_box_sniper_"] details[data-testid="stExpander"] {
        background: linear-gradient(135deg, rgba(168, 85, 247, 0.16) 0%, #170f26 100%) !important;
        border: 1px solid rgba(168, 85, 247, 0.45) !important;
        border-left: 5px solid #a855f7 !important;
        border-radius: 8px !important;
        box-shadow: 0 4px 12px rgba(168, 85, 247, 0.12) !important;
        margin-top: 4px !important;
        margin-bottom: 6px !important;
    }

    /* System 3: SM1 Swing Alpha Sub-Box (Emerald / Mint Green Accent & Deep Shade) */
    div[class*="st-key-strat_box_sm1_"] details[data-testid="stExpander"] {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.16) 0%, #0c1a17 100%) !important;
        border: 1px solid rgba(16, 185, 129, 0.45) !important;
        border-left: 5px solid #10b981 !important;
        border-radius: 8px !important;
        box-shadow: 0 4px 12px rgba(16, 185, 129, 0.12) !important;
        margin-top: 4px !important;
        margin-bottom: 6px !important;
    }

    .inst-strat-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 4px;
    }

    .inst-strat-name {
        font-size: 0.88rem;
        font-weight: 700;
        color: #f8fafc;
        letter-spacing: -0.01em;
    }

    .inst-strat-pill {
        font-size: 0.62rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        padding: 2px 7px;
        border-radius: 4px;
        text-transform: uppercase;
        white-space: nowrap;
    }

    .pill-m1 {
        background: rgba(14, 165, 233, 0.25);
        color: #38bdf8;
        border: 1px solid rgba(14, 165, 233, 0.5);
    }

    .pill-sniper {
        background: rgba(168, 85, 247, 0.25);
        color: #c084fc;
        border: 1px solid rgba(168, 85, 247, 0.5);
    }

    .pill-sm1 {
        background: rgba(16, 185, 129, 0.25);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.5);
    }

    .inst-strat-geom {
        font-size: 0.74rem;
        color: #cbd5e1;
        font-family: 'JetBrains Mono', monospace;
        font-weight: 600;
        margin-bottom: 4px;
    }

    /* Expander styling inside strategy sub-boxes */
    div[class*="st-key-strat_box_"] details[data-testid="stExpander"] summary {
        font-size: 0.78rem !important;
        font-weight: 600 !important;
        color: #f8fafc !important;
        padding: 6px 10px !important;
    }
    div[class*="st-key-strat_box_"] details[data-testid="stExpander"] summary:hover {
        color: #38bdf8 !important;
    }
    div[class*="st-key-strat_box_"] div[data-testid="stExpanderDetails"] {
        padding: 4px 10px 10px 10px !important;
        border-top: 1px solid rgba(255, 255, 255, 0.08) !important;
        background: rgba(11, 17, 32, 0.85) !important;
    }

    /* ------------------------------------------------------------- */
    /* Telemetry Matrix: Collapsible Pair Boxes                      */
    /* ------------------------------------------------------------- */
    div[class*="st-key-diag_pair_box_"] {
        background: transparent !important;
        border: none !important;
        padding: 0 !important;
        margin-bottom: 8px !important;
    }
    div[class*="st-key-diag_pair_box_"] details[data-testid="stExpander"] {
        background-color: #0b1120 !important;
        border: 2px solid #223249 !important;
        border-radius: 10px !important;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.4) !important;
        margin-bottom: 8px !important;
    }
    div[class*="st-key-diag_pair_box_"] details[data-testid="stExpander"]:hover {
        border-color: #334e68 !important;
    }
    div[class*="st-key-diag_pair_box_"] details[data-testid="stExpander"] summary {
        font-size: 0.84rem !important;
        font-weight: 600 !important;
        color: #f8fafc !important;
        padding: 8px 12px !important;
    }
    div[class*="st-key-diag_pair_box_"] details[data-testid="stExpander"] summary:hover {
        color: #38bdf8 !important;
    }
    div[class*="st-key-diag_pair_box_"] div[data-testid="stExpanderDetails"] {
        padding: 8px 12px 12px 12px !important;
        border-top: 1px solid rgba(255, 255, 255, 0.08) !important;
        background: #090e1a !important;
    }
    /* ------------------------------------------------------------- */
    /* Telemetry Matrix: Pair Box & Shaded Strategy Sub-Boxes        */
    /* ------------------------------------------------------------- */
    .diag-pair-card {
        background-color: #0b1120;
        border: 2px solid #223249;
        border-radius: 12px;
        padding: 12px 16px;
        margin-bottom: 16px;
        box-shadow: 0 4px 18px rgba(0, 0, 0, 0.45);
    }
    .diag-pair-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        border-bottom: 1px solid rgba(255, 255, 255, 0.08);
        padding-bottom: 8px;
        margin-bottom: 8px;
    }
    .diag-pair-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #f8fafc;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .diag-pair-desc {
        font-size: 0.75rem;
        color: #94a3b8;
        font-weight: 400;
    }
    .diag-pair-meta {
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .diag-pair-quote {
        font-size: 0.76rem;
        font-family: 'JetBrains Mono', monospace;
        color: #cbd5e1;
        background: rgba(30, 41, 59, 0.6);
        padding: 2px 8px;
        border-radius: 5px;
        border: 1px solid rgba(255, 255, 255, 0.06);
    }
    .diag-pair-mtf {
        font-size: 0.70rem;
        font-family: 'JetBrains Mono', monospace;
        font-weight: 700;
        color: #38bdf8;
        background: rgba(14, 165, 233, 0.12);
        padding: 2px 7px;
        border-radius: 4px;
        border: 1px solid rgba(14, 165, 233, 0.3);
    }
    .diag-table {
        width: 100%;
        border-collapse: separate;
        border-spacing: 0 6px;
    }
    .diag-table th {
        font-size: 0.68rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #64748b;
        padding: 4px 10px;
        text-align: left;
    }
    .diag-subbox-row {
        border-radius: 8px;
    }
    .diag-subbox-row td {
        padding: 8px 10px;
        font-size: 0.78rem;
        vertical-align: middle;
    }
    /* Strategy Sub-Box Shades in Matrix Table */
    .diag-row-m1 {
        background: linear-gradient(90deg, rgba(14, 165, 233, 0.18) 0%, rgba(15, 23, 42, 0.95) 100%);
        border-left: 5px solid #0ea5e9;
        border-top: 1px solid rgba(14, 165, 233, 0.35);
        border-right: 1px solid rgba(14, 165, 233, 0.2);
        border-bottom: 1px solid rgba(14, 165, 233, 0.2);
    }
    .diag-row-sniper {
        background: linear-gradient(90deg, rgba(168, 85, 247, 0.18) 0%, rgba(15, 23, 42, 0.95) 100%);
        border-left: 5px solid #a855f7;
        border-top: 1px solid rgba(168, 85, 247, 0.35);
        border-right: 1px solid rgba(168, 85, 247, 0.2);
        border-bottom: 1px solid rgba(168, 85, 247, 0.2);
    }
    .diag-row-sm1 {
        background: linear-gradient(90deg, rgba(16, 185, 129, 0.18) 0%, rgba(15, 23, 42, 0.95) 100%);
        border-left: 5px solid #10b981;
        border-top: 1px solid rgba(16, 185, 129, 0.35);
        border-right: 1px solid rgba(16, 185, 129, 0.2);
        border-bottom: 1px solid rgba(16, 185, 129, 0.2);
    }
    .diag-strat-title {
        font-weight: 700;
        color: #f8fafc;
        font-size: 0.82rem;
    }
    .diag-strat-sub {
        font-size: 0.68rem;
        color: #94a3b8;
        font-family: 'JetBrains Mono', monospace;
    }
    .diag-blocker {
        color: #f1f5f9;
        font-size: 0.78rem;
    }
    .diag-prob {
        font-family: 'JetBrains Mono', monospace;
        font-weight: 700;
        font-size: 0.80rem;
    }
    .diag-gates {
        font-size: 0.72rem;
        color: #cbd5e1;
    }
    </style>
    """, unsafe_allow_html=True)

    PAIR_METADATA = {
        "USDCAD": {"name": "USD/CAD", "flag": "🇨🇦", "desc": "Petrocurrency Macro Portfolio", "bot": "usdcad_bot.py"},
        "EURUSD": {"name": "EUR/USD", "flag": "🇪🇺", "desc": "Triple-Engine Macro Portfolio", "bot": "eurusd_bot.py"},
        "GBPUSD": {"name": "GBP/USD", "flag": "🇬🇧", "desc": "Triple-Engine Cross Alpha", "bot": "gbpusd_bot.py"},
        "USDJPY": {"name": "USD/JPY", "flag": "🇯🇵", "desc": "Yield Divergence Portfolio", "bot": "usdjpy_bot.py"},
        "GBPJPY": {"name": "GBP/JPY", "flag": "🇬🇧🇯🇵", "desc": "Dragon Cross Volatility Portfolio", "bot": "gbpjpy_bot.py"},
        "EURJPY": {"name": "EUR/JPY", "flag": "🇪🇺🇯🇵", "desc": "Dual-Engine Momentum & Sniper Portfolio", "bot": "eurjpy_bot.py"},
        "XAUUSD": {"name": "XAU/USD", "flag": "🥇", "desc": "Precious Metals Breakout & Swing", "bot": "xauusd_bot.py"},
        "AUDUSD": {"name": "AUD/USD", "flag": "🇦🇺", "desc": "Commodity Currency Portfolio", "bot": "audusd_bot.py"}
    }

    ENGINE_TITLES = {
        "M1_M3": ("System 1: M1/M3 Core Momentum", "🚀"),
        "M15_SNIPER": ("System 2: M15 Sniper Pullback", "🎯"),
        "SM1": ("System 3: SM1 Swing Alpha", "🌊"),
        "SM1_SM3": ("System 3: SM1/SM3 Swing Expansion", "🌊")
    }

    def get_market_quote(symbol):
        try:
            if not mt5.initialize():
                return None
            tick = mt5.symbol_info_tick(symbol)
            positions = mt5.positions_get(symbol=symbol)
            pip_mult = 1.0 if ("XAU" in symbol or "GOLD" in symbol) else (100.0 if "JPY" in symbol else 10000.0)
            
            bid = tick.bid if tick else 0.0
            ask = tick.ask if tick else 0.0
            spread = (ask - bid) * pip_mult if (tick and bid > 0) else 0.0
            
            pos_info = None
            if positions:
                p = positions[0]
                side = "BUY" if p.type == mt5.ORDER_TYPE_BUY else "SELL"
                cur_p = bid if side == "BUY" else ask
                gain_pips = (cur_p - p.price_open) * pip_mult if side == "BUY" else (p.price_open - cur_p) * pip_mult
                pos_info = {
                    "ticket": p.ticket,
                    "side": side,
                    "lots": p.volume,
                    "pips": gain_pips,
                    "pnl": p.profit
                }
            return {"bid": bid, "ask": ask, "spread": spread, "position": pos_info}
        except Exception:
            return None

    def get_engine_label(pair, eng_key, ecfg):
        title, icon = ENGINE_TITLES.get(eng_key, (eng_key, "⚙️"))
        enabled = ecfg.get("ENABLED", True)
        status_icon = "🟢" if enabled else "⚪"
        
        is_dynamic = (ecfg.get("TARGET_MODE") == "DYNAMIC_ATR" or "SL_ATR_MULT" in ecfg)
        sl_str = ""
        tp_str = ""
        
        if is_dynamic:
            if "SL_ATR_MULT" in ecfg:
                buf = f" (+{ecfg['SL_BUFFER_PIPS']}p)" if ecfg.get("SL_BUFFER_PIPS") else ""
                sl_str = f"SL: {ecfg['SL_ATR_MULT']}x ATR{buf}"
            if "TP_ATR_MULT" in ecfg:
                tp_str = f"TP: {ecfg['TP_ATR_MULT']}x ATR"
        elif "SL_PIPS_MKT" in ecfg:
            sl_str = f"SL: {ecfg['SL_PIPS_MKT']}p/{ecfg.get('SL_PIPS_LMT')}p"
            if "TP_PIPS_MKT" in ecfg:
                tp_str = f"TP: {ecfg['TP_PIPS_MKT']}p/{ecfg.get('TP_PIPS_LMT')}p"
        else:
            if "SL_PIPS" in ecfg:
                sl_str = f"SL: {ecfg['SL_PIPS']}p"
            if "TP_PIPS" in ecfg:
                tp_str = f"TP: {ecfg['TP_PIPS']}p"
            
        delay_str = ""
        if ecfg.get("ENTRY_DELAY_BARS"):
            delay_str = f" | {ecfg['ENTRY_DELAY_BARS']}-Bar Delay"
            
        bracket = f"[{sl_str} | {tp_str}{delay_str}]" if (sl_str and tp_str) else ""
        return f"{status_icon} {icon} {title} {bracket}"

    def render_engine_parameters(pair, eng_key, ecfg):
        # 1. Target Geometry
        is_dynamic = (ecfg.get("TARGET_MODE") == "DYNAMIC_ATR" or "SL_ATR_MULT" in ecfg)
        t_mode = "Dynamic ATR" if is_dynamic else "Fixed Pips"
        sl_str = "N/A"
        tp_str = "N/A"
        rr_str = "N/A"
        lmt_disc_str = ""
        
        if is_dynamic:
            if "SL_ATR_MULT" in ecfg:
                buf = f" (+{ecfg.get('SL_BUFFER_PIPS')}p buffer)" if ecfg.get('SL_BUFFER_PIPS') else ""
                sl_str = f"{ecfg['SL_ATR_MULT']}x ATR{buf}"
            if "TP_ATR_MULT" in ecfg:
                tp_str = f"{ecfg['TP_ATR_MULT']}x ATR"
            if "SL_ATR_MULT" in ecfg and "TP_ATR_MULT" in ecfg and float(ecfg["SL_ATR_MULT"]) > 0:
                rr_str = f"1 : {float(ecfg['TP_ATR_MULT']) / float(ecfg['SL_ATR_MULT']):.2f}"
            if "LIMIT_ATR_MULT" in ecfg:
                lmt_disc_str = f"-{ecfg['LIMIT_ATR_MULT']}x ATR"
            elif "LIMIT_OFFSET_ATR" in ecfg:
                lmt_disc_str = f"-{ecfg['LIMIT_OFFSET_ATR']}x ATR"
        elif "SL_PIPS_MKT" in ecfg:
            sl_str = f"{ecfg['SL_PIPS_MKT']}p Mkt / {ecfg.get('SL_PIPS_LMT')}p Lmt"
            if "TP_PIPS_MKT" in ecfg:
                tp_str = f"{ecfg['TP_PIPS_MKT']}p Mkt / {ecfg.get('TP_PIPS_LMT')}p Lmt"
            if float(ecfg.get("SL_PIPS_MKT", 0)) > 0:
                rr_str = f"1 : {float(ecfg['TP_PIPS_MKT']) / float(ecfg['SL_PIPS_MKT']):.2f}"
        else:
            if "SL_PIPS" in ecfg:
                sl_str = f"{ecfg['SL_PIPS']} pips"
            if "TP_PIPS" in ecfg:
                tp_str = f"{ecfg['TP_PIPS']} pips"
            if "SL_PIPS" in ecfg and "TP_PIPS" in ecfg and float(ecfg["SL_PIPS"]) > 0:
                rr_str = f"1 : {float(ecfg['TP_PIPS']) / float(ecfg['SL_PIPS']):.2f}"

        max_h = ecfg.get("MAX_HOLD_BARS", 32)
        hold_str = f"{max_h} bars (~{int(max_h)*15/60:.1f}h)"
        cd_str = f"{ecfg.get('POST_EXIT_COOLDOWN_BARS', 1)} bar (15m)"

        # 2. Execution Architecture
        strat = ecfg.get("STRATEGY", ecfg.get("DESCRIPTION", "Standard ML Conviction"))
        if ecfg.get("ENTRY_DELAY_BARS"):
            exec_str = f"Bar i+{ecfg['ENTRY_DELAY_BARS']} Open ({ecfg['ENTRY_DELAY_BARS']}-Candle Confirmation)"
        elif "SPLIT" in str(strat) or "SPLIT" in str(ecfg.get("EXECUTION_MODE", "")):
            if "LIMIT_ATR_MULT" in ecfg:
                exec_str = f"Split (50% Market + 50% Limit -{ecfg['LIMIT_ATR_MULT']}x ATR)"
            elif "LIMIT_OFFSET_ATR" in ecfg:
                exec_str = f"Split (50% Market + 50% Limit -{ecfg['LIMIT_OFFSET_ATR']}x ATR)"
            else:
                offset = ecfg.get("LIMIT_OFFSET_PIPS", 5.0)
                exec_str = f"Split (50% Market + 50% Limit -{offset}p)"
        else:
            exec_str = "Bar i+1 Open (Immediate Next Bar)"

        session_str = f"{ecfg.get('SESSION_START_UTC', 6)}:00 - {ecfg.get('SESSION_END_UTC', 18)}:00 UTC" if "SESSION_START_UTC" in ecfg else "Non-Asia Liquid Hours"
        magic_str = str(ecfg.get("MAGIC", ecfg.get("MAGIC_MKT", "N/A")))

        # 3. ML & Confluence Gates
        if "LONG_THRESH" in ecfg:
            m1_str = f"Long >= {ecfg['LONG_THRESH']} | Short <= {ecfg.get('SHORT_THRESH', 1.0 - ecfg['LONG_THRESH'])}"
        elif "SM1_THRESH" in ecfg:
            m1_str = f"SM1 Alpha >= {ecfg['SM1_THRESH']}"
        elif "SM1_ALPHA_THR" in ecfg:
            m1_str = f"SM1 Alpha >= {ecfg['SM1_ALPHA_THR']}"
        else:
            m1_str = "Model 1 Active"

        m3_gate = ecfg.get("M3_GATE_THRESH", ecfg.get("M3_GATE_THR", 0.45))
        m3_str = f">= {m3_gate:.2f}" if isinstance(m3_gate, (int, float)) else str(m3_gate)

        htf_items = []
        if ecfg.get("ENABLE_D1_MACRO_GATE"): htf_items.append("D1 Macro")
        if ecfg.get("ENABLE_H4_SNIPER_OVERLAY") or ecfg.get("ENABLE_H4_SWING_TIDE"): htf_items.append("H4 Tide")
        if ecfg.get("REQUIRE_H1_PULLBACK"): htf_items.append("H1 Pullback")
        htf_str = " + ".join(htf_items) if htf_items else "Standard M15 Alignment"

        # 4. Structural Guards
        guards = []
        if ecfg.get("ENABLE_OIL_TAILWIND_GATE"): guards.append("Oil Tailwind Gate")
        if ecfg.get("REQUIRE_M15_CANDLE_IN_DIR") or ecfg.get("REQUIRE_M15_CANDLE_TURN"): guards.append("M15 Turn Enforced")
        if ecfg.get("VETO_TRIPLE_TREND_CHASE"): guards.append("Triple-Trend Veto")
        if ecfg.get("ENABLE_DELAY_INVALIDATION_CHECK"): guards.append("Delay Invalidation Guard")
        guard_str = ", ".join(guards) if guards else "Standard Risk Envelope"

        lmt_row = f'<div class="inst-row"><span class="inst-lbl">Limit Pullback:</span><span class="inst-val">{lmt_disc_str} Discount</span></div>' if lmt_disc_str else ""

        # Render HTML blocks
        st.markdown(f"""
        <div class="inst-section-hdr">🎯 Target Geometry & Risk Rules</div>
        <div class="inst-row"><span class="inst-lbl">Target Mode:</span><span class="inst-val">{t_mode}</span></div>
        <div class="inst-row"><span class="inst-lbl">Stop Loss:</span><span class="inst-val">{sl_str}</span></div>
        <div class="inst-row"><span class="inst-lbl">Take Profit:</span><span class="inst-val">{tp_str}</span></div>
        <div class="inst-row"><span class="inst-lbl">Risk : Reward:</span><span class="inst-val">{rr_str}</span></div>
        {lmt_row}
        <div class="inst-row"><span class="inst-lbl">Max-Hold Horizon:</span><span class="inst-val">{hold_str}</span></div>
        <div class="inst-row"><span class="inst-lbl">Cooldown Period:</span><span class="inst-val">{cd_str}</span></div>
        <div class="inst-row"><span class="inst-lbl">Breakeven Protection:</span><span class="inst-val" style="color: #ef4444;">LOCKED OFF (Directive)</span></div>

        <div class="inst-section-hdr">⚡ Execution & Session Windows</div>
        <div class="inst-row"><span class="inst-lbl">Execution Bar:</span><span class="inst-val">{exec_str}</span></div>
        <div class="inst-row"><span class="inst-lbl">Trading Window:</span><span class="inst-val">{session_str}</span></div>
        <div class="inst-row"><span class="inst-lbl">MT5 Magic Ticket:</span><span class="inst-val">{magic_str}</span></div>

        <div class="inst-section-hdr">🧠 Alpha Conviction & Macro Gates</div>
        <div class="inst-row"><span class="inst-lbl">Alpha Hurdle:</span><span class="inst-val">{m1_str}</span></div>
        <div class="inst-row"><span class="inst-lbl">M3 Confluence Gate:</span><span class="inst-val">{m3_str}</span></div>
        <div class="inst-row"><span class="inst-lbl">TrendNet Overlay:</span><span class="inst-val">{htf_str}</span></div>
        <div class="inst-row"><span class="inst-lbl">Active Safeguards:</span><span class="inst-val">{guard_str}</span></div>
        """, unsafe_allow_html=True)

        # Performance summary if present
        perf_obj = ecfg.get("PERFORMANCE_4YEAR_TOTAL") if isinstance(ecfg.get("PERFORMANCE_4YEAR_TOTAL"), dict) else ecfg.get("PERFORMANCE_OOS_1Y")
        if isinstance(perf_obj, dict):
            p_wr = perf_obj.get("WIN_RATE", "N/A")
            p_pf = perf_obj.get("PROFIT_FACTOR", "N/A")
            p_net = perf_obj.get("NET_RETURN_R", "N/A")
            p_dd = perf_obj.get("MAX_DRAWDOWN_R", "N/A")
            tag = "4Y Total" if isinstance(ecfg.get("PERFORMANCE_4YEAR_TOTAL"), dict) else "1Y OOS"
            st.markdown(f"""
            <div class="inst-perf-box">
                <span style="color: #38bdf8; font-weight: 700;">📊 Verified Benchmark ({tag}):</span> Win Rate: <b>{p_wr}</b> | PF: <b>{p_pf}</b> | Net: <b>{p_net}</b> | Max DD: <b>-{p_dd}R</b>
            </div>
            """, unsafe_allow_html=True)

    # Top Control Bar (3 Pairs Side-by-Side in Grid)
    top_c1, top_c2 = st.columns([3, 1])
    with top_c1:
        st.markdown("#### Institutional Live Trading Matrix & Active System Governance")
        st.caption("Active quantitative systems, risk boundaries, model hurdles, and institutional gates. (Formatted 3 Pairs Side-by-Side | Read-Only Live Telemetry)")
    with top_c2:
        st.metric("Active Portfolio Scope", f"{len(PAIR_METADATA)} Pairs", help="All active pairs running multi-system portfolios.")

    all_pairs_list = list(PAIR_METADATA.keys())
    
    # Filter / Selector (Defaults to ALL 7 active portfolio pairs)
    selected_pairs = st.multiselect(
        "Active Pairs Filter (Arranged 3 Side-by-Side):",
        options=all_pairs_list,
        default=all_pairs_list,
        help="All active pairs are displayed 3 side-by-side by default. You can deselect or isolate specific pairs anytime."
    )
    display_pairs = selected_pairs if selected_pairs else all_pairs_list

    # Auto-refresh disabled per user configuration

    # Dedicated Diagnostics Table (Pair, Strategy, Status, Explanation / Primary Blocker, Model Scores, Gate Details)
    st.markdown("#### 🚦 Institutional Live AI Telemetry & Gate Diagnostics Matrix")
    st.caption("Real-time live status, primary blockers, model convictions, and gate checks across all active systems.")

    diag_rows = []
    
    for pair in display_pairs:
        meta = PAIR_METADATA.get(pair, {"name": pair, "flag": "🌐", "desc": "Institutional Engine"})
        pcfg = config.get(pair, {})
        t_path = PROJECT_ROOT / "trading" / f"telemetry_{pair}.json"
        data = {}
        if t_path.exists():
            try:
                with open(t_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception:
                pass
        
        engines = data.get("engines", {})
        mtf_state = data.get("mtf_state", "N/A")
        
        # Live quote
        mkt = get_market_quote(pair)
        if mkt and mkt["bid"] > 0:
            quote_txt = f"Bid: {mkt['bid']:.5f} | Ask: {mkt['ask']:.5f} | Spread: {mkt['spread']:.1f}p"
        else:
            quote_txt = "Quote: Connecting MT5..."
            
        strat_rows_html = []
        for ek, ed in engines.items():
            name = ed.get("name", f"{pair} {ek}")
            status = ed.get("status", "SCANNING")
            blocker = ed.get("primary_blocker", "Scanning M15 Closes")
            probs = ed.get("probabilities", {})
            gates = ed.get("gates", {})
            ecfg = pcfg.get(ek, {})
            
            # Target geometry string
            geom_parts = []
            if isinstance(ecfg, dict):
                is_dyn = (ecfg.get("TARGET_MODE") == "DYNAMIC_ATR" or "SL_ATR_MULT" in ecfg)
                if is_dyn:
                    if "SL_ATR_MULT" in ecfg:
                        geom_parts.append(f"SL: {ecfg['SL_ATR_MULT']}x ATR")
                    if "TP_ATR_MULT" in ecfg:
                        geom_parts.append(f"TP: {ecfg['TP_ATR_MULT']}x ATR")
                elif "SL_PIPS" in ecfg:
                    geom_parts.append(f"SL: {ecfg['SL_PIPS']}p")
                    if "TP_PIPS" in ecfg:
                        geom_parts.append(f"TP: {ecfg['TP_PIPS']}p")
            geom_str = " | ".join(geom_parts) if geom_parts else "Dynamic ATR"

            # Style & Icon per strategy
            if "M1_M3" in ek:
                row_cls = "diag-row-m1"
                pill_cls = "pill-m1"
                strat_title = "System 1: M1/M3 Core Momentum"
                strat_icon = "🚀"
                accent_color = "#38bdf8"
            elif "SNIPER" in ek:
                row_cls = "diag-row-sniper"
                pill_cls = "pill-sniper"
                strat_title = "System 2: M15 Sniper Pullback"
                strat_icon = "🎯"
                accent_color = "#c084fc"
            elif "EEI" in ek:
                row_cls = "diag-row-sm1"
                pill_cls = "pill-m1"
                strat_title = "System 4: EEI Early Ignition"
                strat_icon = "🔥"
                accent_color = "#f59e0b"
            else:
                row_cls = "diag-row-sm1"
                pill_cls = "pill-sm1"
                strat_title = "System 3: SM1 Swing Alpha" if ek == "SM1" else "System 3: SM1/SM3 Swing Expansion"
                strat_icon = "🌊"
                accent_color = "#34d399"

            # Status badge
            if status == "IN_POSITION":
                st_badge = "🟢 IN POSITION"
            elif status == "READY":
                st_badge = "🟢 READY"
            elif status in ["ARMED", "DELAYED_CONFIRMATION"]:
                st_badge = "🟡 ARMED"
            elif status == "PENDING_LIMIT":
                st_badge = "🔵 PENDING LIMIT"
            elif status == "COOLDOWN":
                st_badge = "🟠 COOLDOWN"
            elif status == "DISABLED":
                st_badge = "🔴 DISABLED"
            else:
                st_badge = "⚪ SCANNING"

            p_m1 = probs.get("p_m1", probs.get("p_m1_momentum", probs.get("p_m1_bull", "-")))
            p_m3 = probs.get("p_m3", probs.get("p_m3_macro_gate", probs.get("p_sm3", "-")))
            m1_txt = f"{p_m1:.3f}" if isinstance(p_m1, (int, float)) else str(p_m1)
            m3_txt = f"{p_m3:.3f}" if isinstance(p_m3, (int, float)) else str(p_m3)

            # Gate summary tags
            g_tags = []
            for gk, gv in gates.items():
                if isinstance(gv, dict):
                    gst = gv.get("status", "")
                    icon = "✅" if gst == "PASS" else ("❌" if gst == "FAIL" else "ℹ️")
                    clean_k = gk.replace("_", " ").title()
                    g_tags.append(f"{icon} {clean_k}")
            gates_txt = " · ".join(g_tags) if g_tags else f"MTF: {mtf_state}"

            strat_rows_html.append(f"""
            <tr class="diag-subbox-row {row_cls}">
                <td style="width: 25%;">
                    <div class="diag-strat-title">{strat_icon} {strat_title}</div>
                    <div class="diag-strat-sub">📐 {geom_str}</div>
                </td>
                <td style="width: 14%;"><span class="inst-strat-pill {pill_cls}">{st_badge}</span></td>
                <td style="width: 33%;"><div class="diag-blocker">{blocker}</div></td>
                <td style="width: 8%; text-align: center;"><span class="diag-prob" style="color: {accent_color};">{m1_txt}</span></td>
                <td style="width: 8%; text-align: center;"><span class="diag-prob" style="color: {accent_color};">{m3_txt}</span></td>
                <td style="width: 12%;"><div class="diag-gates">{gates_txt}</div></td>
            </tr>
            """)

            diag_rows.append({
                "Pair": f"{meta['flag']} {pair}",
                "Strategy / Engine": name,
                "Status": st_badge,
                "Explanation / Primary Blocker": blocker,
                "M1 Alpha": m1_txt,
                "M3 Gate": m3_txt,
                "Gate Checks": gates_txt
            })

        table_body = "".join(strat_rows_html)

        # Aggregate status summary for collapsed pair bar
        num_pos = sum(1 for ed in engines.values() if ed.get("status") == "IN_POSITION")
        if mkt and mkt.get("position"):
            num_pos = max(num_pos, 1)
        num_ready = sum(1 for ed in engines.values() if ed.get("status") == "READY")
        num_armed = sum(1 for ed in engines.values() if ed.get("status") in ["ARMED", "DELAYED_CONFIRMATION"])
        
        if num_pos > 0:
            summary_badge = f"🟢 {num_pos} IN POSITION"
        elif num_ready > 0:
            summary_badge = f"🟢 {num_ready} READY"
        elif num_armed > 0:
            summary_badge = f"🟡 {num_armed} ARMED"
        else:
            summary_badge = f"⚪ {len(engines)} SCANNING"

        now_dt = datetime.now(timezone.utc)
        is_blk, shield_id, blk_reason = check_pair_blackout(pair, engine_key="M1_M3", now_utc=now_dt)
        if not mkt_status["is_open"]:
            blk_tag = "🔴 Mkt Closed"
        elif is_blk:
            blk_tag = f"🔴 Shield: {shield_id}"
        else:
            blk_tag = "🟢 Shields Clear"

        pair_exp_label = f"{meta['flag']} {meta['name']} ({pair}) · {meta['desc']}  |  {summary_badge}  |  {blk_tag}  |  {quote_txt}  |  MTF: {mtf_state}"

        with st.container(key=f"diag_pair_box_{pair}"):
            with st.expander(pair_exp_label, expanded=False, key=f"diag_exp_{pair}"):
                st.html(f"""
                <table class="diag-table">
                    <thead>
                        <tr>
                            <th style="width: 25%;">Strategy / Engine</th>
                            <th style="width: 14%;">Live Status</th>
                            <th style="width: 33%;">Explanation / Primary Blocker</th>
                            <th style="width: 8%; text-align: center;">M1 Alpha</th>
                            <th style="width: 8%; text-align: center;">M3 Gate</th>
                            <th style="width: 12%;">Gate Checks</th>
                        </tr>
                    </thead>
                    <tbody>
                        {table_body}
                    </tbody>
                </table>
                """)

    # Collapsible Flat Table View for raw filtering & data export
    if diag_rows:
        with st.expander("📊 View Diagnostics as Flat Data Table", expanded=False):
            df_diag = pd.DataFrame(diag_rows)
            st.dataframe(
                df_diag,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Pair": st.column_config.TextColumn("Pair", width="small"),
                    "Strategy / Engine": st.column_config.TextColumn("Strategy / Engine", width="medium"),
                    "Status": st.column_config.TextColumn("Status", width="small"),
                    "Explanation / Primary Blocker": st.column_config.TextColumn("Explanation / Primary Blocker", width="large"),
                    "M1 Alpha": st.column_config.TextColumn("M1 Alpha", width="small"),
                    "M3 Gate": st.column_config.TextColumn("M3 Gate", width="small"),
                    "Gate Checks": st.column_config.TextColumn("Gate Checks", width="medium"),
                }
            )
    st.markdown("---")

    # Render 3 Pairs Side-by-Side in Grid
    for r_idx in range(0, len(display_pairs), 3):
        chunk = display_pairs[r_idx:r_idx + 3]
        cols = st.columns(3)
        for c_idx, pair in enumerate(chunk):
            with cols[c_idx]:
                with st.container(key=f"pair_box_{pair}", border=True):
                    meta = PAIR_METADATA.get(pair, {"name": pair, "flag": "🌐", "desc": "Institutional Engine", "bot": f"{pair.lower()}_bot.py"})
                    pcfg = config.get(pair, {})
                    
                    # Bot execution status
                    is_running = check_if_running(meta["bot"]) or check_if_running("master_watchdog.py")
                    badge_html = '<span class="inst-badge-active">● LIVE ACTIVE</span>' if is_running else '<span class="inst-badge-standby">○ STANDBY</span>'
                    
                    # Live Market Data
                    mkt = get_market_quote(pair)
                    if mkt and mkt["bid"] > 0:
                        quote_txt = f"Bid: {mkt['bid']:.5f} | Ask: {mkt['ask']:.5f} | Spread: {mkt['spread']:.1f}p"
                    else:
                        quote_txt = "Market Quote: Connecting MT5..."
                        
                    if mkt and mkt["position"]:
                        pos = mkt["position"]
                        pos_html = f'<div class="inst-pos-state" style="color: #60a5fa;">● {pos["side"]} #{pos["ticket"]} ({pos["lots"]} lots) | {pos["pips"]:+.1f}p (${pos["pnl"]:+.2f})</div>'
                    else:
                        pos_html = '<div class="inst-pos-state" style="color: #64748b;">○ IDLE (Scanning M15 Closes)</div>'
                    
                    now_dt = datetime.now(timezone.utc)
                    is_blk, shield_id, blk_reason = check_pair_blackout(pair, engine_key="M1_M3", now_utc=now_dt)
                    if not mkt_status["is_open"]:
                        blk_card_badge = '<div class="inst-directive-pill" style="background: rgba(239, 68, 68, 0.15); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.35); margin-bottom: 0;">🛡️ Market Closed</div>'
                    elif is_blk:
                        blk_card_badge = f'<div class="inst-directive-pill" style="background: rgba(245, 158, 11, 0.15); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.35); margin-bottom: 0;">🛡️ Shield: {shield_id}</div>'
                    else:
                        blk_card_badge = '<div class="inst-directive-pill" style="background: rgba(34, 197, 94, 0.12); color: #4ade80; border: 1px solid rgba(34, 197, 94, 0.35); margin-bottom: 0;">🛡️ Blackouts: Clear</div>'

                    st.html(f"""
                    <div class="inst-pair-header-card">
                        <div class="inst-pair-header">
                            <div class="inst-pair-title">{meta['flag']} {meta['name']}</div>
                            <div>{badge_html}</div>
                        </div>
                        <div class="inst-pair-desc">{meta['desc']}</div>
                        <div class="inst-quote-row">{quote_txt}</div>
                        {pos_html}
                        <div style="display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 8px;">
                            <div class="inst-directive-pill" style="margin-bottom: 0;">Breakeven: LOCKED OFF (Directive)</div>
                            {blk_card_badge}
                        </div>
                        <div class="inst-strat-section-tag">Active Execution Strategies (Dynamic ATR)</div>
                    </div>
                    """)
                    
                    # Active Systems on this pair
                    engine_keys = [k for k in ["M1_M3", "M15_SNIPER", "SM1", "SM1_SM3", "EEI", "EEI_EARLY_IGNITION"] if k in pcfg]
                    
                    for ek in engine_keys:
                        ecfg = pcfg[ek]
                        if not isinstance(ecfg, dict):
                            continue
                        
                        # Strategy styling & metadata
                        if ek == "M1_M3":
                            strat_key_id = f"strat_box_m1_{pair}"
                            pill_cls = "pill-m1"
                            strat_badge = "System 1"
                            strat_title = "M1/M3 Core Momentum"
                            strat_icon = "🚀"
                        elif ek == "M15_SNIPER":
                            strat_key_id = f"strat_box_sniper_{pair}"
                            pill_cls = "pill-sniper"
                            strat_badge = "System 2"
                            strat_title = "M15 Sniper Pullback"
                            strat_icon = "🎯"
                        elif "EEI" in ek:
                            strat_key_id = f"strat_box_eei_{pair}"
                            pill_cls = "pill-m1"
                            strat_badge = "System 4"
                            strat_title = "EEI Early Ignition"
                            strat_icon = "🔥"
                        else:
                            strat_key_id = f"strat_box_sm1_{pair}"
                            pill_cls = "pill-sm1"
                            strat_badge = "System 3"
                            strat_title = "SM1 Swing Alpha" if ek == "SM1" else "SM1/SM3 Swing Expansion"
                            strat_icon = "🌊"
                        
                        is_dynamic = (ecfg.get("TARGET_MODE") == "DYNAMIC_ATR" or "SL_ATR_MULT" in ecfg)
                        geom_parts = []
                        if is_dynamic:
                            if "SL_ATR_MULT" in ecfg:
                                buf = f" (+{ecfg['SL_BUFFER_PIPS']}p)" if ecfg.get("SL_BUFFER_PIPS") else ""
                                geom_parts.append(f"SL: {ecfg['SL_ATR_MULT']}x ATR{buf}")
                            if "TP_ATR_MULT" in ecfg:
                                geom_parts.append(f"TP: {ecfg['TP_ATR_MULT']}x ATR")
                            if "SL_ATR_MULT" in ecfg and "TP_ATR_MULT" in ecfg and float(ecfg["SL_ATR_MULT"]) > 0:
                                geom_parts.append(f"1:{float(ecfg['TP_ATR_MULT']) / float(ecfg['SL_ATR_MULT']):.1f} R:R")
                        elif "SL_PIPS_MKT" in ecfg:
                            geom_parts.append(f"SL: {ecfg['SL_PIPS_MKT']}p")
                            if "TP_PIPS_MKT" in ecfg:
                                geom_parts.append(f"TP: {ecfg['TP_PIPS_MKT']}p")
                        else:
                            if "SL_PIPS" in ecfg:
                                geom_parts.append(f"SL: {ecfg['SL_PIPS']}p")
                            if "TP_PIPS" in ecfg:
                                geom_parts.append(f"TP: {ecfg['TP_PIPS']}p")
                        
                        if ecfg.get("ENTRY_DELAY_BARS"):
                            geom_parts.append(f"{ecfg['ENTRY_DELAY_BARS']}-Bar Delay")
                        
                        geom_str = " | ".join(geom_parts) if geom_parts else "Default Risk Rules"
                        enabled_dot = "🟢" if ecfg.get("ENABLED", True) else "⚪"
                        
                        strat_label = f"{strat_icon} {strat_title} [{enabled_dot} {strat_badge}] · 📐 {geom_str}"
                        with st.container(key=strat_key_id):
                            with st.expander(strat_label, expanded=False, key=f"strat_exp_{pair}_{ek}"):
                                render_engine_parameters(pair, ek, ecfg)

with tab_status:
    # Auto-refresh disabled per user configuration
        
    st.markdown("### Live MT5 Telemetry Matrix")
    df_telemetry = get_live_mt5_telemetry()
    if df_telemetry is not None:
        st.dataframe(df_telemetry, use_container_width=True, hide_index=True)
    else:
        st.error("Could not connect to MetaTrader 5 Terminal.")
        
    st.markdown("### Live Bot Execution Stream")
    if os.path.exists(LOG_PATH):
        with open(LOG_PATH, 'r', errors='ignore') as f:
            lines = f.readlines()
        
        # Display the last 30 lines
        log_text = "".join(lines[-30:])
        st.code(log_text, language="log")
    else:
        st.warning("Live engine log not found. Ensure `master_watchdog.py` is running.")

with tab_tester:
    st.markdown("### Dual Engine Strategy Tester")
    st.info("The vector engine is currently isolated in the CLI for maximum processing speed. To run backtests of the Dual Architecture, use the `calc_monthly.py` or `find_swing.py` backend tools.")
    
    st.markdown('''
    **To test Gold (XAUUSD):**
    ```bash
    python find_swing.py
    ```
    ''')

with tab_forensics:
    st.markdown("### 🔬 Automated Trade Loss Autopsies & Forensic Anomaly Memory")
    st.caption("Post-mortem analytics on closed MT5 losing trades. Correlating stop-outs with rollover spread blowouts, macroeconomic data pauses, and continuous alpha conviction flips.")

    st.markdown("""
    <div style="background: rgba(14, 165, 233, 0.12); border-left: 5px solid #0ea5e9; border-radius: 6px; padding: 12px 16px; margin: 10px 0 18px 0;">
        <span style="font-weight: 700; color: #38bdf8; font-size: 0.95rem;">🛡️ STRICT HUMAN-IN-THE-LOOP GOVERNANCE DIRECTIVE</span><br>
        <span style="font-size: 0.84rem; color: #cbd5e1;">All systemic forensic recommendations remain in <code>PENDING_APPROVAL</code> status. Zero trading policies, model hurdles, or risk parameters will ever be modified autonomously without your explicit approval.</span>
    </div>
    """, unsafe_allow_html=True)

    col_f_hdr, col_f_btn = st.columns([3, 1])
    with col_f_hdr:
        st.markdown("#### ⚖️ Governance Action Queue: Policy Recommendations Awaiting Approval")
        st.caption("Inspect and approve or reject proposed risk mitigations and blackout shields before they are applied to live trading.")
    with col_f_btn:
        if st.button("⚡ Run Loss Autopsy Now", use_container_width=True, help="Scan MT5 deal history (last 14 days) and compute forensics."):
            with st.spinner("Analyzing closed losing trades from MT5 deal history..."):
                res = run_loss_autopsy(days_back=14)
                st.success(f"Autopsy complete! Analyzed {res.get('total_analyzed', 0)} losing trades.")
                st.rerun()

    pending_recs = get_pending_recommendations()
    if not pending_recs:
        st.success("✅ **Zero Pending Recommendations**: All active models, blackout shields, and risk envelopes are in approved states.")
    else:
        st.info(f"📋 **{len(pending_recs)} Policy Modification Proposals Pending Review**: Examine the empirical rationale and side-by-side diff below.")
        for rec in pending_recs:
            r_id = rec["rec_id"]
            sym = rec["symbol"]
            engine_lbl = rec["engine"]
            title = rec["title"]
            issue = rec["issue_detected"]
            rationale = rec["rationale"]
            
            try:
                prop_data = json.loads(rec["proposed_change_json"])
            except Exception:
                prop_data = rec["proposed_change_json"]
            try:
                curr_data = json.loads(rec["current_value_json"])
            except Exception:
                curr_data = rec["current_value_json"]

            with st.container(border=True):
                c_top1, c_top2 = st.columns([3, 1])
                with c_top1:
                    st.markdown(f"##### 🛡️ {title}")
                    st.caption(f"**Target Desk:** `{sym}` ({engine_lbl}) | **ID:** `{r_id}` | **Detected:** {rec['created_at']}")
                with c_top2:
                    st.markdown('<div style="text-align: right;"><span style="background: rgba(245, 158, 11, 0.2); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.5); padding: 4px 10px; border-radius: 6px; font-weight: 700; font-size: 0.78rem;">⏳ PENDING APPROVAL</span></div>', unsafe_allow_html=True)

                st.markdown(f"**⚠️ Issue Detected:** {issue}")
                st.markdown(f"**🧠 Empirical Rationale:** {rationale}")

                diff_col1, diff_col2 = st.columns(2)
                with diff_col1:
                    st.markdown("**Current Configuration:**")
                    st.json(curr_data)
                with diff_col2:
                    st.markdown("**Proposed Adjustment:**")
                    st.json(prop_data)

                st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)
                btn_col1, btn_col2, btn_spacer = st.columns([1.5, 1.5, 4])
                with btn_col1:
                    if st.button("✅ Approve & Apply", key=f"app_{r_id}", use_container_width=True, type="primary"):
                        if approve_recommendation(r_id, reviewed_by="USER"):
                            st.success(f"Policy `{r_id}` approved and synchronized to forex_params.db and dual_config.json!")
                            st.rerun()
                        else:
                            st.error(f"Failed to approve {r_id}.")
                with btn_col2:
                    if st.button("❌ Reject / Dismiss", key=f"rej_{r_id}", use_container_width=True):
                        if reject_recommendation(r_id, reviewed_by="USER"):
                            st.info(f"Recommendation `{r_id}` rejected and dismissed.")
                            st.rerun()
                        else:
                            st.error(f"Failed to reject {r_id}.")

    st.markdown("---")
    st.markdown("#### 📊 Forensic Aggregate Metrics & Root-Cause Distribution")
    stats = get_autopsy_summary_stats()
    
    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    m_col1.metric("Analyzed Losing Trades", f"{stats['total_autopsies']} Trades", help="Round-trip losses in the 14-day autopsy window.")
    m_col2.metric("Cumulative Loss", f"${stats['total_loss_usd']:,.2f}", delta=f"{stats['total_loss_r']:+.2f}R", delta_color="inverse")
    m_col3.metric("Avg Slippage / Adverse Fill", f"{stats['avg_slippage_pips']:.2f} pips", help="Mean difference between trigger and execution price.")
    m_col4.metric("Pending Governance Proposals", f"{len(pending_recs)} Active", help="Proposals awaiting human sign-off.")

    tab_col1, tab_col2 = st.columns(2)
    with tab_col1:
        st.markdown("##### 🔍 Failure Root-Cause Classification")
        if stats["failure_breakdown"]:
            df_fb = pd.DataFrame(stats["failure_breakdown"])
            df_fb["% of Total"] = (df_fb["count"] / max(stats["total_autopsies"], 1) * 100.0).round(1).astype(str) + "%"
            df_fb.rename(columns={"cause": "Failure Classification", "count": "Trades", "loss_r": "Total R Loss"}, inplace=True)
            st.dataframe(df_fb, use_container_width=True, hide_index=True)
        else:
            st.caption("No autopsy data available.")

    with tab_col2:
        st.markdown("##### 🕒 Trading Session Distribution")
        if stats["session_breakdown"]:
            df_sb = pd.DataFrame(stats["session_breakdown"])
            df_sb["% of Total"] = (df_sb["count"] / max(stats["total_autopsies"], 1) * 100.0).round(1).astype(str) + "%"
            df_sb.rename(columns={"session": "Market Session", "count": "Trades", "loss_r": "Total R Loss"}, inplace=True)
            st.dataframe(df_sb, use_container_width=True, hide_index=True)
        else:
            st.caption("No session data available.")

    st.markdown("---")
    st.markdown("#### 🧩 Persistent Failure Pattern Clusters & Recurrence Ledger")
    st.caption("Aggregated pattern clusters tracking recurring market regimes that damage equity curves.")
    clusters = get_failure_clusters()
    if clusters:
        df_clust = pd.DataFrame(clusters)
        df_clust = df_clust[["symbol", "pattern_name", "frequency_count", "total_loss_r", "mitigation_status", "first_detected", "last_detected"]]
        df_clust.rename(columns={
            "symbol": "Scope",
            "pattern_name": "Pattern Cluster Name",
            "frequency_count": "Incidents",
            "total_loss_r": "Cumulative Loss (R)",
            "mitigation_status": "Mitigation Status",
            "first_detected": "First Occurrence",
            "last_detected": "Latest Occurrence"
        }, inplace=True)
        st.dataframe(df_clust, use_container_width=True, hide_index=True)
    else:
        st.caption("No systemic failure pattern clusters currently registered.")

    st.markdown("---")
    st.markdown("#### 📜 Granular Trade Loss Autopsy Ledger")
    
    filter_col1, filter_col2 = st.columns([1, 2])
    with filter_col1:
        sym_opts = ["ALL"] + [s["symbol"] for s in stats.get("symbol_breakdown", [])]
        sel_sym = st.selectbox("Filter Ledger by Symbol:", options=sym_opts, index=0)
    
    chosen_sym = None if sel_sym == "ALL" else sel_sym
    autopsy_list = get_recent_autopsies(limit=50, symbol=chosen_sym)
    
    if autopsy_list:
        st.caption(f"Showing {len(autopsy_list)} most recent autopsied stop-outs:")
        for a in autopsy_list:
            t_title = f"{a['symbol']} {a['side']} #{a['ticket']} | {a['pnl_pips']:+.1f}p (${a['pnl_usd']:+.2f} / {a['r_multiple']:+.2f}R) | {a['failure_classification']} | {a['close_time'][:16]}"
            with st.expander(t_title, expanded=False):
                a_c1, a_c2, a_c3 = st.columns(3)
                a_c1.markdown(f"**Engine:** `{a['engine']}`")
                a_c1.markdown(f"**Open Time:** `{a['open_time']}`")
                a_c1.markdown(f"**Close Time:** `{a['close_time']}`")
                a_c1.markdown(f"**Volume:** `{a['volume']} Lots`")
                
                a_c2.markdown(f"**Entry Price:** `{a['entry_price']}`")
                a_c2.markdown(f"**Exit Price:** `{a['exit_price']}`")
                a_c2.markdown(f"**Stop Loss:** `{a['sl_price']}`")
                a_c2.markdown(f"**Bars Held:** `{a['bars_held']}`")
                
                a_c3.markdown(f"**Session:** `{a['session']}` (Hour {a['hour_utc']} UTC)")
                a_c3.markdown(f"**Exit Reason:** `{a['exit_reason']}`")
                a_c3.markdown(f"**Fill Slippage:** `{a['slippage_pips']:+.1f} pips`")
                a_c3.markdown(f"**Cluster ID:** `{a['pattern_cluster']}`")

                st.markdown(f"**Diagnostic Summary:** {a['diagnostic_summary']}")
                if a.get('external_context'):
                    st.caption(f"Context: {a['external_context']}")
    else:
        st.info("No trade autopsies found matching the current filter.")
        
    st.caption("Archived forensic Markdown reports are persisted under `research/autopsies/` and conversation artifacts.")

with tab_feature_lab:
    st.markdown("### 🧪 Autonomous Feature Lab & Dynamic SHAP Intelligence")
    st.caption("Self-directed quant research agent: formulating macro hypotheses, synthesizing zero-leakage causal features, executing purged walk-forward backtests, and analyzing TreeSHAP regime dynamics.")

    st.markdown("""
    <div style="background: rgba(147, 51, 234, 0.12); border-left: 5px solid #a855f7; border-radius: 6px; padding: 12px 16px; margin: 10px 0 18px 0;">
        <span style="font-weight: 700; color: #c084fc; font-size: 0.95rem;">🛡️ STRICT HUMAN-IN-THE-LOOP GOVERNANCE DIRECTIVE</span><br>
        <span style="font-size: 0.84rem; color: #cbd5e1;">All newly engineered alpha features sit in <code>PENDING_APPROVAL</code> staging. Zero production databases, models, or trading parameters will ever be modified autonomously without your explicit approval.</span>
    </div>
    """, unsafe_allow_html=True)

    with st.expander("🚀 Run Autonomous Feature Research Agent (Hypothesis Pipeline)", expanded=True):
        c_hyp1, c_hyp2 = st.columns([3, 1])
        with c_hyp1:
            hyp_keys = list(CANDIDATE_HYPOTHESES.keys())
            sel_hyp_key = st.selectbox(
                "Select Quantitative Hypothesis to Formulate & Test:",
                options=hyp_keys,
                format_func=lambda k: f"{CANDIDATE_HYPOTHESES[k]['symbol']}: {CANDIDATE_HYPOTHESES[k]['title']} [{CANDIDATE_HYPOTHESES[k]['category']}]"
            )
            hyp_spec = CANDIDATE_HYPOTHESES[sel_hyp_key]
            st.caption(f"**Mathematical Formula:** `{hyp_spec['formula']}` | **Target:** `{hyp_spec['symbol']}` ({hyp_spec['target_model']})")
            st.caption(f"**Economic Rationale:** {hyp_spec['rationale']}")
        with c_hyp2:
            st.write("<div style='height: 18px;'></div>", unsafe_allow_html=True)
            if st.button("⚡ Test Hypothesis Now", use_container_width=True, type="primary"):
                with st.spinner(f"Running zero-leakage purged walk-forward pipeline for {sel_hyp_key}..."):
                    res = run_feature_research_pipeline(sel_hyp_key)
                    st.success(f"Hypothesis evaluated! AUC Lift: {res['auc_lift']:+.4f} | SHAP Rank: #{res['shap_rank']} ({res['regime_stability']})")
                    st.rerun()

    st.markdown("#### ⚖️ Governance Action Queue: Staged Feature Proposals")
    st.caption("Review empirical walk-forward metrics, TreeSHAP importance rank, and formula code before approving for production staging.")

    pending_props = get_pending_feature_proposals()
    if not pending_props:
        st.success("✅ **Zero Pending Feature Proposals**: All current model feature matrices operate with approved configurations.")
    else:
        st.info(f"📋 **{len(pending_props)} New Alpha Feature(s) Awaiting Review**: Inspect the lift metrics and approve or reject below.")
        for p in pending_props:
            p_id = p["proposal_id"]
            sym = p["symbol"]
            t_model = p["target_model"]
            f_name = p["feature_name"]
            title = p["title"]
            auc_lift = p["expected_auc_lift"]
            mean_shap = p["mean_shap_attribution"]
            formula = p["formula_code"]
            rationale = p["empirical_rationale"]

            with st.container(border=True):
                c_p1, c_p2 = st.columns([3, 1])
                with c_p1:
                    st.markdown(f"##### 🌟 {title}")
                    st.caption(f"**Target Desk:** `{sym}` ({t_model}) | **Proposal ID:** `{p_id}` | **Staged:** {p['created_at']}")
                with c_p2:
                    st.markdown('<div style="text-align: right;"><span style="background: rgba(147, 51, 234, 0.2); color: #c084fc; border: 1px solid rgba(147, 51, 234, 0.5); padding: 4px 10px; border-radius: 6px; font-weight: 700; font-size: 0.78rem;">⏳ STAGED FOR APPROVAL</span></div>', unsafe_allow_html=True)

                c_m1, c_m2, c_m3 = st.columns(3)
                c_m1.metric("Out-of-Sample AUC Lift", f"{auc_lift:+.4f}", delta=f"{auc_lift*100:+.2f}%")
                c_m2.metric("Mean TreeSHAP Attribution", f"{mean_shap:.4f}", help="Marginal log-odds push on trade probabilities.")
                c_m3.metric("Zero-Leakage Audit", "PASSED", delta="Strict Shift(1)", delta_color="normal")

                st.markdown(f"**📐 Mathematical Formula:** `{formula}`")
                st.markdown(f"**🧠 Empirical Validation Findings:** {rationale}")

                p_btn1, p_btn2, p_spacer = st.columns([1.5, 1.5, 4])
                with p_btn1:
                    if st.button("✅ Approve for Staging", key=f"app_prop_{p_id}", use_container_width=True, type="primary"):
                        if approve_feature_proposal(p_id, reviewed_by="USER"):
                            st.success(f"Feature `{f_name}` approved and staged for next scheduled model retrain cycle!")
                            st.rerun()
                        else:
                            st.error(f"Failed to approve {p_id}.")
                with p_btn2:
                    if st.button("❌ Reject / Shelve", key=f"rej_prop_{p_id}", use_container_width=True):
                        if reject_feature_proposal(p_id, reviewed_by="USER"):
                            st.info(f"Feature proposal `{p_id}` rejected and permanently archived.")
                            st.rerun()
                        else:
                            st.error(f"Failed to reject {p_id}.")

    st.markdown("---")
    st.markdown("#### 📊 Research Metrics & TreeSHAP Attribution Intelligence")
    lab_stats = get_feature_lab_summary()

    fl_c1, fl_c2, fl_c3, fl_c4 = st.columns(4)
    fl_c1.metric("Total Hypotheses Evaluated", f"{lab_stats['total_experiments']} Tests", help="Walk-forward backtests executed.")
    fl_c2.metric("Max OOS AUC Lift", f"{lab_stats['max_auc_lift']:+.4f}", help="Highest alpha gain observed.")
    fl_c3.metric("Approved Staged Features", f"{lab_stats['staged_features']} Staged", help="Features approved by user for next training cycle.")
    fl_c4.metric("Pending Proposals", f"{lab_stats['pending_proposals']} Proposals", help="Proposals awaiting human sign-off.")

    st.markdown("---")
    st.markdown("#### 📜 Autonomous Feature Experiments Registry")
    experiments = get_feature_experiments()
    if experiments:
        df_exp = pd.DataFrame(experiments)
        df_exp_display = df_exp[[
            "symbol", "feature_name", "target_model", "auc_lift", "mean_shap_value",
            "shap_rank", "shap_regime_stability", "directional_correlation", "leakage_audit", "created_at"
        ]].copy()
        df_exp_display.rename(columns={
            "symbol": "Pair",
            "feature_name": "Feature Name",
            "target_model": "Target Model",
            "auc_lift": "OOS AUC Lift",
            "mean_shap_value": "Mean SHAP (|phi|)",
            "shap_rank": "SHAP Rank",
            "shap_regime_stability": "Regime Drift Stability",
            "directional_correlation": "Directional Corr",
            "leakage_audit": "Causal Audit",
            "created_at": "Timestamp"
        }, inplace=True)
        st.dataframe(df_exp_display, use_container_width=True, hide_index=True)
    else:
        st.caption("No feature experiments registered yet.")

    st.caption("Detailed research reports are persisted under `research/features/` and brain artifacts.")


