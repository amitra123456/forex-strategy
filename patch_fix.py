with open('build_xauusd.py', 'r') as f:
    content = f.read()

content = content.replace("df = add_new_features(df)\\n    df = add_swing_capture_features(df)", "df = add_new_features(df)\n    df = add_swing_capture_features(df)")

with open('build_xauusd.py', 'w') as f:
    f.write(content)
