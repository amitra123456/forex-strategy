with open('15m_system/train_eurusd_model.py', 'r') as f:
    content = f.read()

content = content.replace('"data/raw/', '"15m_system/data/raw/')
content = content.replace("'models/live", "'15m_system/models/live")

with open('15m_system/train_eurusd_model.py', 'w') as f:
    f.write(content)
