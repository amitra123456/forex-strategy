with open('15m_system/eval_hybrid.py', 'r') as f:
    content = f.read()

patch = """    long_ext = (core_6m['dist_ema_200'] > 3.0) | (core_6m['rsi_14'] > 70)
    short_ext = (core_6m['dist_ema_200'] < -3.0) | (core_6m['rsi_14'] < 30)
    
    # Deep Discount Filter (Force Swing Model to buy deep dips and sell extreme rips)
    long_discount = (core_6m['dist_daily_vwap'] < -0.5) & (core_6m['rsi_14'] < 48)
    short_discount = (core_6m['dist_daily_vwap'] > 0.5) & (core_6m['rsi_14'] > 52)
    
    valid_macro_long = (cost_ratio <= cost_limit) & ~ny_chop & ~asia_chop & ~comp & ~lf & ~long_ext & long_discount
    valid_macro_short = (cost_ratio <= cost_limit) & ~ny_chop & ~asia_chop & ~comp & ~sf & ~short_ext & short_discount"""

content = content.replace("""    long_ext = (core_6m['dist_ema_200'] > 3.0) | (core_6m['rsi_14'] > 70)
    short_ext = (core_6m['dist_ema_200'] < -3.0) | (core_6m['rsi_14'] < 30)
    
    valid_macro_long = (cost_ratio <= cost_limit) & ~ny_chop & ~asia_chop & ~comp & ~lf & ~long_ext
    valid_macro_short = (cost_ratio <= cost_limit) & ~ny_chop & ~asia_chop & ~comp & ~sf & ~short_ext""", patch)

# Add monthly breakdown to end of file
monthly = """    cols_to_export = ['is_buy', 'pnl']
    ex[cols_to_export].to_csv('hybrid_trades_discount_6m.csv')
    
    print("\\nMonthly Breakdown:")
    monthly = []
    for month, group in ex.groupby(pd.Grouper(freq='ME')):
        trades = len(group)
        if trades == 0: continue
        wins = group[group['pnl'] > 0]
        losses = group[group['pnl'] < 0]
        wr = len(wins) / trades * 100
        net = group['pnl'].sum()
        win_sum = wins['pnl'].sum()
        loss_sum = abs(losses['pnl'].sum())
        pf = win_sum / loss_sum if loss_sum > 0 else 99.0
        monthly.append({
            'Month': month.strftime('%B %Y'), 'Trades': trades, 'WR': f'{wr:.1f}%', 'Net': f'{net:+.2f}', 'PF': f'{pf:.2f}'
        })
    print(pd.DataFrame(monthly).to_markdown(index=False))
"""

content = content.replace("if __name__ == '__main__':", monthly + "\nif __name__ == '__main__':")

with open('15m_system/eval_hybrid_discount.py', 'w') as f:
    f.write(content)
