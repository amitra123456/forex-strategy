with open('15m_system/eval_sm1_gbpusd.py', 'r') as f:
    content = f.read()

content = content.replace("preds = model.predict_proba(df_clean[sm1_feats])", "preds = model.predict(df_clean[sm1_feats])")

with open('15m_system/eval_sm1_gbpusd.py', 'w') as f:
    f.write(content)
