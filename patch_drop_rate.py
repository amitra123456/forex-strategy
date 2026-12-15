for file in ['15m_system/train_eurusd_model.py', '15m_system/tune_eurusd.py', '15m_system/eval_eurusd_model.py']:
    with open(file, 'r') as f:
        content = f.read()
    content = content.replace("'rate_diff_chg_4b', ", "")
    with open(file, 'w') as f:
        f.write(content)
