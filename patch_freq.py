with open('calc_monthly.py', 'r') as f:
    content = f.read()
content = content.replace("freq='M'", "freq='ME'")
with open('calc_monthly.py', 'w') as f:
    f.write(content)
