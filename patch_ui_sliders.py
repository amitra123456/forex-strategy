with open('app.py', 'r', encoding='utf-8') as f:
    content = f.read()

content = content.replace('disabled=("LightGBM" not in engine_choice),', 'disabled=("LightGBM" not in engine_choice and "Advanced" not in engine_choice),')

with open('app.py', 'w', encoding='utf-8') as f:
    f.write(content)
