with open('find_swing.py', 'r') as f:
    content = f.read()

old = "print(f'Alpha: {alpha:.2f} | Gate: {gate:.2f} | VWAP: {vwap_dist:.1f} ATR | Trades: {len(ex):3} | WR: {wr:.1f}%')"

new = """wins = ex[ex['pnl'] > 0]
            losses = ex[ex['pnl'] < 0]
            pf = abs(wins['pnl'].sum() / losses['pnl'].sum()) if len(losses) > 0 else 99
            net = ex['pnl'].sum()
            print(f'Alpha: {alpha:.2f} | Gate: {gate:.2f} | VWAP: {vwap_dist:.1f} ATR | Trades: {len(ex):3} | WR: {wr:.1f}% | PF: {pf:.2f} | Net: {net:+.2f} R')"""

content = content.replace(old, new)

with open('find_swing.py', 'w') as f:
    f.write(content)
