import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from pathlib import Path

st.set_page_config(page_title="M1/M3 Advanced Tester", layout="wide", initial_sidebar_state="expanded")

st.markdown("<h2 style='text-align: center; color: #34d399;'>M1/M3 Advanced Strategy Tester</h2>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #94a3b8;'>Instant vector-based backtesting for the 99,000-bar GBPUSD Live Pipeline.</p>", unsafe_allow_html=True)

@st.cache_data
def load_parquet():
    p = Path("15m_system/data/gbpusd_m1m3_matrix.parquet")
    if p.exists():
        return pd.read_parquet(p)
    return pd.DataFrame()

p_df = load_parquet()

if p_df.empty:
    st.error("Could not find the pre-computed M1/M3 Parquet matrix in 15m_system/data/.")
    st.stop()

# Sidebar Sliders
st.sidebar.header("🎯 Execution Thresholds")
m1_up = st.sidebar.slider("M1 Long Probability Required", 0.10, 0.90, 0.40, 0.01)
m1_dn = st.sidebar.slider("M1 Short Probability Required", 0.10, 0.90, 0.40, 0.01)
m3_gate = st.sidebar.slider("M3 Gate (Success) Required", 0.10, 0.90, 0.35, 0.01)

st.sidebar.header("🛡️ Hardcoded Live Rules")
st.sidebar.info("✅ NY Overlap Mean Reversion Blocked\n\n✅ Asian Range Compression Blocked\n\n✅ FVG Micro-structure Confirmed\n\n✅ Dynamic TP (0.8 In / 1.2 Out)")

# Vectorized Filter
valid_longs = (p_df['m1_prob_up'] >= m1_up) & (p_df['gate_success_prob'] >= m3_gate)
valid_shorts = (p_df['m1_prob_dn'] >= m1_dn) & (p_df['gate_success_prob'] >= m3_gate)

ny_chop_mask = (p_df['session'] == 'NY_Overlap') & (p_df['london_break_state'] == 0)
compressed_mask = (p_df['asian_range_z'] < 0) & (p_df['london_break_state'] == 0)
long_fvg_miss = (p_df['london_break_state'] == 0) & (p_df['fvg_up'] != 1)
short_fvg_miss = (p_df['london_break_state'] == 0) & (p_df['fvg_dn'] != 1)

valid_longs = valid_longs & ~ny_chop_mask & ~compressed_mask & ~long_fvg_miss
valid_shorts = valid_shorts & ~ny_chop_mask & ~compressed_mask & ~short_fvg_miss

p_df['ui_trade'] = 0
p_df.loc[valid_longs, 'ui_trade'] = 1
p_df.loc[valid_shorts, 'ui_trade'] = -1

exec_df = p_df[p_df['ui_trade'] != 0].copy()

# Fast PnL Calc
trades = []
pip_mult = 10000.0
dollar_per_pip = 3.82 * 10.0 # Standard lot sizing

# Vectorized simulation
if not exec_df.empty:
    exec_df['is_buy'] = exec_df['ui_trade'] == 1
    
    # Calculate base R multiple
    exec_df['pnl_r'] = 0.0
    
    # Buy outcomes
    buy_tp = exec_df['is_buy'] & (exec_df['gate_label_long'] == 1)
    buy_sl = exec_df['is_buy'] & (exec_df['gate_label_long'] == -1)
    buy_time = exec_df['is_buy'] & (exec_df['gate_label_long'] == 0)
    
    exec_df.loc[buy_tp, 'pnl_r'] = exec_df.loc[buy_tp, 'dynamic_tp_mult']
    exec_df.loc[buy_sl, 'pnl_r'] = -1.0
    exec_df.loc[buy_time, 'pnl_r'] = exec_df.loc[buy_time, 'target_ret_16b'] * (exec_df.loc[buy_time, 'Close'] / exec_df.loc[buy_time, 'atr_15'])
    
    # Sell outcomes
    sell_tp = (~exec_df['is_buy']) & (exec_df['gate_label_short'] == 1)
    sell_sl = (~exec_df['is_buy']) & (exec_df['gate_label_short'] == -1)
    sell_time = (~exec_df['is_buy']) & (exec_df['gate_label_short'] == 0)
    
    exec_df.loc[sell_tp, 'pnl_r'] = exec_df.loc[sell_tp, 'dynamic_tp_mult']
    exec_df.loc[sell_sl, 'pnl_r'] = -1.0
    exec_df.loc[sell_time, 'pnl_r'] = -exec_df.loc[sell_time, 'target_ret_16b'] * (exec_df.loc[sell_time, 'Close'] / exec_df.loc[sell_time, 'atr_15'])
    
    # Spread subtraction
    exec_df['pnl_r'] -= (exec_df['sim_spread'] / exec_df['atr_15'])
    
    # Dollar conversion
    exec_df['trade_pnl'] = exec_df['pnl_r'] * exec_df['atr_15'] * pip_mult * dollar_per_pip
    exec_df['cum_pnl'] = exec_df['trade_pnl'].cumsum()
    exec_df['equity'] = 100000.0 + exec_df['cum_pnl']
    
    # Metrics
    win_rate = (exec_df['pnl_r'] > 0).mean() * 100
    total_trades = len(exec_df)
    net_profit = exec_df['trade_pnl'].sum()
    pf = abs(exec_df.loc[exec_df['pnl_r'] > 0, 'trade_pnl'].sum() / exec_df.loc[exec_df['pnl_r'] < 0, 'trade_pnl'].sum()) if len(exec_df.loc[exec_df['pnl_r'] < 0]) > 0 else 99.9
    
    # Layout
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Trades", total_trades)
    c2.metric("Win Rate", f"{win_rate:.1f}%")
    c3.metric("Profit Factor", f"{pf:.2f}")
    c4.metric("Net Profit", f"${net_profit:,.2f}")
    
    # Plotly Equity Curve
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=exec_df.index, y=exec_df['equity'], mode='lines', fill='tozeroy', name='Equity', line=dict(color='#10b981', width=2)))
    fig.update_layout(title="Simulated Portfolio Equity (100k Base)", template="plotly_dark", height=500, margin=dict(l=0, r=0, t=40, b=0))
    st.plotly_chart(fig, use_container_width=True)
    
    # Dataframe
    st.dataframe(exec_df[['ui_trade', 'Close', 'pnl_r', 'trade_pnl', 'equity']].tail(50))
    
else:
    st.warning("No trades match these strict parameters.")
