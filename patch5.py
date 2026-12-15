with open('15m_system/eval_swing_model.py', 'r') as f:
    content = f.read()
content = content.replace("df.index = df.index.tz_localize('UTC')", "df.index = df.index.tz_convert('UTC') if df.index.tzinfo else df.index.tz_localize('UTC')")
with open('15m_system/eval_swing_model.py', 'w') as f:
    f.write(content)
