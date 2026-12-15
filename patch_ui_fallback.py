with open('app.py', 'r', encoding='utf-8') as f:
    lines = f.readlines()

new_lines = []
for line in lines:
    new_lines.append(line)
    if "st.info(\"🛡️ NY Overlap" in line:
        new_lines.append("        if 'm1_prob_up' not in p_df.columns:\n")
        new_lines.append("            p_df['m1_prob_up'] = (p_df['alpha_oos_prediction'] == 1).astype(float)\n")
        new_lines.append("            p_df['m1_prob_dn'] = (p_df['alpha_oos_prediction'] == -1).astype(float)\n")

with open('app.py', 'w', encoding='utf-8') as f:
    f.writelines(new_lines)
