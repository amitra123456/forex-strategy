with open('15m_system/eval_hybrid_discount.py', 'r') as f:
    content = f.read()

content = content.replace("test_preds = test_df[['m1_swing_up', 'm1_swing_dn']]", "test_preds = test_df[['m1_swing_up', 'm1_swing_dn', 'dist_daily_vwap']]")

with open('15m_system/eval_hybrid_discount.py', 'w') as f:
    f.write(content)
