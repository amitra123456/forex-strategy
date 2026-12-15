with open('app.py', 'r', encoding='utf-8') as f:
    lines = f.readlines()

new_lines = []
for line in lines:
    if 'time_span = st.selectbox("Select Time Span"' in line:
        new_lines.append(line)
        new_lines.append('        trading_window = st.selectbox("Trading Session Window", ["Global (24H Continuous)", "London (03:00 - 11:30)", "NY Overlap (08:00 - 11:30)", "NY Afternoon (11:30 - 17:00)", "Asia (18:00 - 03:00)"], index=0)\n')
        continue
        
    if 'p_df[\'ui_trade\'] = 0' in line:
        new_lines.append('        if trading_window == "London (03:00 - 11:30)":\n')
        new_lines.append('            valid_longs = valid_longs & (p_df[\'session\'] == \'London\')\n')
        new_lines.append('            valid_shorts = valid_shorts & (p_df[\'session\'] == \'London\')\n')
        new_lines.append('        elif trading_window == "NY Overlap (08:00 - 11:30)":\n')
        new_lines.append('            valid_longs = valid_longs & (p_df[\'session\'] == \'NY_Overlap\')\n')
        new_lines.append('            valid_shorts = valid_shorts & (p_df[\'session\'] == \'NY_Overlap\')\n')
        new_lines.append('        elif trading_window == "NY Afternoon (11:30 - 17:00)":\n')
        new_lines.append('            valid_longs = valid_longs & (p_df[\'session\'] == \'NY_Afternoon\')\n')
        new_lines.append('            valid_shorts = valid_shorts & (p_df[\'session\'] == \'NY_Afternoon\')\n')
        new_lines.append('        elif trading_window == "Asia (18:00 - 03:00)":\n')
        new_lines.append('            valid_longs = valid_longs & (p_df[\'session\'] == \'Asia\')\n')
        new_lines.append('            valid_shorts = valid_shorts & (p_df[\'session\'] == \'Asia\')\n')
        new_lines.append(line)
        continue
        
    new_lines.append(line)

with open('app.py', 'w', encoding='utf-8') as f:
    f.writelines(new_lines)
