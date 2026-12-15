with open('15m_system/train_gbpusd_model.py', 'r') as f:
    lines = f.readlines()

new_lines = []
for line in lines:
    if "df['atr_15'] = calculate_atr(df)" in line:
        new_lines.append("    df.rename(columns={'open':'Open', 'high':'High', 'low':'Low', 'close':'Close', 'volume':'Volume'}, inplace=True)\n")
        new_lines.append(line)
    elif "df.rename(" in line:
        pass
    else:
        new_lines.append(line)

with open('15m_system/train_gbpusd_model.py', 'w') as f:
    f.writelines(new_lines)
