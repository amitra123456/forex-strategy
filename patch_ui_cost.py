with open('app.py', 'r', encoding='utf-8') as f:
    lines = f.readlines()

new_lines = []
for line in lines:
    new_lines.append(line)
    if 'NY Overlap Mean Reversion, Asian Compression, and FVG rules are permanently enforced' in line:
        new_lines.append("        # Apply optimal cost ratio limit natively\n")
        new_lines.append("        cost_ratio = p_df['sim_spread'] / (p_df['atr_15'] * p_df['dynamic_tp_mult'])\n")
        new_lines.append("        p_df = p_df[cost_ratio <= 0.20]\n")

with open('app.py', 'w', encoding='utf-8') as f:
    f.writelines(new_lines)
