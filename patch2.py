with open('15m_system/train_gbpusd_model.py', 'r') as f:
    content = f.read()
content = content.replace("df['close'].rolling(32)", "df['Close'].rolling(32)")
with open('15m_system/train_gbpusd_model.py', 'w') as f:
    f.write(content)
