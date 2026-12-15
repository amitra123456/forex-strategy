with open('15m_system/eval_swing_model.py', 'r') as f:
    content = f.read()

content = content.replace("df['atr_15'] = calculate_atr(df)", "df.rename(columns={'open':'Open', 'high':'High', 'low':'Low', 'close':'Close', 'volume':'Volume'}, inplace=True)\n    df['atr_15'] = calculate_atr(df)")

with open('15m_system/eval_swing_model.py', 'w') as f:
    f.write(content)
