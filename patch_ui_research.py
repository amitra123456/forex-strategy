with open('app.py', 'r', encoding='utf-8') as f:
    lines = f.readlines()

new_lines = []
in_tab_studio = False

for line in lines:
    if 'with tab_studio:' in line:
        in_tab_studio = True
        new_lines.append(line)
        
        # INJECT MINIMALIST UI WITH RESEARCH FEATURES
        new_lines.append('''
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
        
        c1, c2, c3 = st.columns(3)
        m1_up = c1.slider("M1 Long Probability Required", 0.10, 0.90, 0.40, 0.01)
        m1_dn = c2.slider("M1 Short Probability Required", 0.10, 0.90, 0.40, 0.01)
        m3_gate = c3.slider("M3 Gate (Success) Required", 0.10, 0.90, 0.35, 0.01)
        
        st.info("🛡️ NY Overlap Mean Reversion, Asian Compression, and FVG rules are permanently enforced.")
        
        # Filter interactively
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
            exec_df.loc[buy_sl, 'pnl_r'] = -1.0
            exec_df.loc[buy_time, 'pnl_r'] = exec_df.loc[buy_time, 'target_ret_16b'] * (exec_df.loc[buy_time, 'Close'] / exec_df.loc[buy_time, 'atr_15'])
            
            sell_tp = (~exec_df['is_buy']) & (exec_df['gate_label_short'] == 1)
            sell_sl = (~exec_df['is_buy']) & (exec_df['gate_label_short'] == -1)
            sell_time = (~exec_df['is_buy']) & (exec_df['gate_label_short'] == 0)
            exec_df.loc[sell_tp, 'pnl_r'] = exec_df.loc[sell_tp, 'dynamic_tp_mult']
            exec_df.loc[sell_sl, 'pnl_r'] = -1.0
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
            monthly_returns = exec_df.resample('M')['pnl_r'].sum()
            fig_bar = go.Figure()
            colors = ['#10b981' if val >= 0 else '#ef4444' for val in monthly_returns]
            fig_bar.add_trace(go.Bar(x=monthly_returns.index.strftime('%Y-%b'), y=monthly_returns.values, marker_color=colors))
            fig_bar.update_layout(template="plotly_dark", height=300, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig_bar, use_container_width=True)
            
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
