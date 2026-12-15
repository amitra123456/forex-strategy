with open('15m_system/test_sm1_sweetspot.py', 'r') as f:
    text = f.read()

text = text.replace('⭐⭐⭐ TARGET HIT!', '[*** TARGET HIT ***]')
text = text.replace('⭐ HIT PF>=1.8', '[PF >= 1.8]')

with open('15m_system/test_sm1_sweetspot.py', 'w') as f:
    f.write(text)
