with open('trading/xauusd_bot.py', 'r') as f:
    content = f.read()

bad_logic = "    m3_success = m3_probs[2] if hasattr(m3_probs, '__getitem__') and len(np.atleast_1d(m3_probs)) > 2 else float(np.atleast_1d(m3_probs)[-1])"

good_logic = '''    try:
        m3_success = m3_probs[2]
    except Exception:
        m3_success = float(np.atleast_1d(m3_probs)[-1])'''

content = content.replace(bad_logic, good_logic)

with open('trading/xauusd_bot.py', 'w') as f:
    f.write(content)
