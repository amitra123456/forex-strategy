with open('trading/xauusd_bot.py', 'r') as f:
    content = f.read()

content = content.replace("m3_success = m3_probs[2] # Probability of hitting 2.5R", "m3_success = m3_probs[2] if hasattr(m3_probs, '__getitem__') and len(np.atleast_1d(m3_probs)) > 2 else float(np.atleast_1d(m3_probs)[-1])")

with open('trading/xauusd_bot.py', 'w') as f:
    f.write(content)
