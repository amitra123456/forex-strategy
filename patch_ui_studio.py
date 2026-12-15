with open('app.py', 'r', encoding='utf-8') as f:
    lines = f.readlines()

new_lines = []
in_tab_studio = False
tab_studio_start = 0

for i, line in enumerate(lines):
    if 'with tab_studio:' in line:
        in_tab_studio = True
        tab_studio_start = i
        new_lines.append(line)
        
        # INJECT MINIMALIST UI
        new_lines.append('''
    st.markdown("<h3 style='color: #34d399;'>⚡ M1/M3 Advanced Strategy Tester</h3>", unsafe_allow_html=True)
    st.markdown("Instant vector-based backtesting for the 99,000-bar GBPUSD Live Pipeline.")
    
    import pandas as pd
    import numpy as np
    import plotly.graph_objects as go
    from pathlib import Path
    
    @st.cache_data
    def load_parquet():
        p = Path("15m_system/data/gbpusd_m1m3_matrix.parquet")
        if p.exists():
            return pd.read_parquet(p)
        return pd.DataFrame()
        
    p_df = load_parquet()
    if p_df.empty:
        st.error("Matrix not found in 15m_system/data/")
    else:
        c1, c2, c3 = st.columns(3)
        m1_up = c1.slider("M1 Long Probability Required", 0.10, 0.90, 0.40, 0.01)
        m1_dn = c2.slider("M1 Short Probability Required", 0.10, 0.90, 0.40, 0.01)
        m3_gate = c3.slider("M3 Gate (Success) Required", 0.10, 0.90, 0.35, 0.01)
        
        st.info("🛡️ NY Overlap Mean Reversion, Asian Compression, and FVG rules are permanently enforced in this dashboard.")
        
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
        
        if not exec_df.empty:
            exec_df['is_buy'] = exec_df['ui_trade'] == 1
            exec_df['pnl_r'] = 0.0
            
            buy_tp = exec_df['is_buy'] & (exec_df['gate_label_long'] == 1)
            buy_sl = exec_df['is_buy'] & (exec_df['gate_label_long'] == -1)
            buy_time = exec_df['is_buy'] & (exec_df['gate_label_long'] == 0)
            exec_df.loc[buy_tp, 'pnl_r'] = exec_df.loc[buy_tp, 'dynamic_tp_mult']
            exec_df.loc[buy_sl, 'pnl_r'] = -1.0
            exec_df.loc[buy_time, 'pnl_r'] = exec_df.loc[buy_time, 'target_ret_16b'] * (exec_df.loc[buy_time, 'Close'] / exec_df.loc[buy_time, 'atr_15'])
            
            sell_tp = (~exec_df['is_buy']) & (exec_df['gate_label_short'] == 1)
            sell_sl = (~exec_df['is_buy']) & (exec_df['gate_label_short'] == -1)
            sell_time = (~exec_df['is_buy']) & (exec_df['gate_label_short'] == 0)
            exec_df.loc[sell_tp, 'pnl_r'] = exec_df.loc[sell_tp, 'dynamic_tp_mult']
            exec_df.loc[sell_sl, 'pnl_r'] = -1.0
            exec_df.loc[sell_time, 'pnl_r'] = -exec_df.loc[sell_time, 'target_ret_16b'] * (exec_df.loc[sell_time, 'Close'] / exec_df.loc[sell_time, 'atr_15'])
            
            exec_df['pnl_r'] -= (exec_df['sim_spread'] / exec_df['atr_15'])
            exec_df['trade_pnl'] = exec_df['pnl_r'] * exec_df['atr_15'] * 10000.0 * 38.2
            exec_df['equity'] = 100000.0 + exec_df['trade_pnl'].cumsum()
            
            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("Total Trades", len(exec_df))
            mc2.metric("Win Rate", f"{(exec_df['pnl_r'] > 0).mean() * 100:.1f}%")
            mc3.metric("Net Profit", f"${exec_df['trade_pnl'].sum():,.2f}")
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=exec_df.index, y=exec_df['equity'], mode='lines', fill='tozeroy', line=dict(color='#34d399', width=2)))
            fig.update_layout(template="plotly_dark", height=400, margin=dict(l=0, r=0, t=30, b=0))
            st.plotly_chart(fig, use_container_width=True)
            
''')
        continue
        
    if in_tab_studio:
        if 'with tab_research:' in line:
            in_tab_studio = False
            new_lines.append(line)
        else:
            continue
    else:
        new_lines.append(line)

with open('app.py', 'w', encoding='utf-8') as f:
    f.writelines(new_lines)
