with open('build_xauusd.py', 'r') as f:
    content = f.read()

content = content.replace("from features.common.momentum import add_momentum_features\n", "")
content = content.replace("    df = add_momentum_features(df)\n", "")

with open('build_xauusd.py', 'w') as f:
    f.write(content)
