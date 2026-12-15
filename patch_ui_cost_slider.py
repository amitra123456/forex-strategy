with open('app.py', 'r', encoding='utf-8') as f:
    lines = f.readlines()

new_lines = []
for line in lines:
    if 'c1, c2, c3 = st.columns(3)' in line:
        new_lines.append('        c1, c2, c3, c4 = st.columns(4)\n')
        continue
    
    if 'm3_gate = c3.slider("M3 Gate (Success) Required"' in line:
        new_lines.append(line)
        new_lines.append('        cost_limit = c4.slider("Max Cost Limit (Spread/Target)", 0.05, 0.50, 0.20, 0.01)\n')
        continue
        
    if "p_df = p_df[cost_ratio <= 0.20]" in line:
        new_lines.append("        p_df = p_df[cost_ratio <= cost_limit]\n")
        continue

    new_lines.append(line)

with open('app.py', 'w', encoding='utf-8') as f:
    f.writelines(new_lines)
