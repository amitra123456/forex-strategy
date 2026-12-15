with open('15m_system/tune_swing_model.py', 'r') as f:
    content = f.read()

content = content.replace("y_alpha = df_clean['target_thr']", "y_alpha = df_clean['target_alpha']")
content = content.replace("subset=['gate_label_long', 'target_thr']", "subset=['gate_label_long', 'target_alpha']")

with open('15m_system/tune_swing_model.py', 'w') as f:
    f.write(content)
