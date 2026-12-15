with open('15m_system/eval_sm1_gbpusd.py', 'r') as f:
    lines = f.readlines()

new_lines = []
for line in lines:
    if "df = add_swing_capture_features(df)" in line:
        new_lines.append("    from features.common.price_volatility import calculate_atr\n")
        new_lines.append("    df['atr_15'] = calculate_atr(df)\n")
        new_lines.append(line)
    else:
        new_lines.append(line)

with open('15m_system/eval_sm1_gbpusd.py', 'w') as f:
    f.writelines(new_lines)
