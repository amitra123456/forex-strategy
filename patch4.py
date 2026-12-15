with open('15m_system/eval_swing_model.py', 'r') as f:
    content = f.read()

content = content.replace('"data/raw/gbpusd_15m_4yr.csv"', '"gbpusd_15m_mt5.csv"')

slice_code = """
    df = add_swing_capture_features(df)
    
    # 1-YEAR SLICE
    df = df.loc['2025-10-01':].copy()
"""
content = content.replace("    df = add_swing_capture_features(df)", slice_code)

with open('15m_system/eval_swing_model.py', 'w') as f:
    f.write(content)
