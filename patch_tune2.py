with open('15m_system/tune_swing_model.py', 'r') as f:
    content = f.read()

content = content.replace("target_alpha", "target_class")

with open('15m_system/tune_swing_model.py', 'w') as f:
    f.write(content)
