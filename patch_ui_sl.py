with open('app.py', 'r', encoding='utf-8') as f:
    content = f.read()

content = content.replace("exec_df.loc[buy_sl, 'pnl_r'] = -1.0", "exec_df.loc[buy_sl, 'pnl_r'] = -1.2")
content = content.replace("exec_df.loc[sell_sl, 'pnl_r'] = -1.0", "exec_df.loc[sell_sl, 'pnl_r'] = -1.2")

with open('app.py', 'w', encoding='utf-8') as f:
    f.write(content)
