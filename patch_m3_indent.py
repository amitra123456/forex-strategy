with open('trading/xauusd_bot.py', 'r') as f:
    content = f.read()

import re
content = re.sub(r"    try:\n        m3_success = m3_probs\[2\]\n    except Exception:\n        m3_success = float\(np\.atleast_1d\(m3_probs\)\[-1\]\)", "            try:\n                m3_success = m3_probs[2]\n            except Exception:\n                m3_success = float(np.atleast_1d(m3_probs)[-1])", content)

with open('trading/xauusd_bot.py', 'w') as f:
    f.write(content)
