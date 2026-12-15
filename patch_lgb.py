with open('15m_system/audit_sm1_losses.py', 'r') as f:
    text = f.read()

text = "import lightgbm as lgb\n" + text

with open('15m_system/audit_sm1_losses.py', 'w') as f:
    f.write(text)
