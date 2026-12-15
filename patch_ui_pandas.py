with open('app.py', 'r', encoding='utf-8') as f:
    content = f.read()

content = content.replace("resample('M')", "resample('ME')")

with open('app.py', 'w', encoding='utf-8') as f:
    f.write(content)
