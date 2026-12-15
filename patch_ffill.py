with open('download_xauusd_macro.py', 'r') as f:
    content = f.read()

content = content.replace("df_macro.fillna(method='ffill')", "df_macro.ffill()")

with open('download_xauusd_macro.py', 'w') as f:
    f.write(content)
