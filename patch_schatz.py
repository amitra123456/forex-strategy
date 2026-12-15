with open('15m_system/features/pairs/eurusd_features.py', 'r') as f:
    content = f.read()

bad = "if 'schatz_fut' in df.columns and 'ust2y_fut' in df.columns:\n        df['schatz_fut_ret_4b'] = np.log(df['schatz_fut'] / df['schatz_fut'].shift(4))"
good = """if ('schatz_fut' in df.columns or 'dxy' in df.columns) and 'ust2y_fut' in df.columns:
        schatz_col = 'schatz_fut' if 'schatz_fut' in df.columns else 'dxy'
        df['schatz_fut_ret_4b'] = np.log(df[schatz_col] / df[schatz_col].shift(4))"""

content = content.replace(bad, good)

with open('15m_system/features/pairs/eurusd_features.py', 'w') as f:
    f.write(content)
