with open('15m_system/train_gbpusd_model.py', 'r') as f:
    content = f.read()
content = content.replace("'mins_to_ny_cut', 'expiry_dist_1'", "'mins_to_ny_cut'")
with open('15m_system/train_gbpusd_model.py', 'w') as f:
    f.write(content)
