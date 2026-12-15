with open('app.py', 'r', encoding='utf-8') as f:
    content = f.read()

content = content.replace("@st.cache_data\ndef load_data():", "@st.cache_data(show_spinner=False, ttl=1)\ndef load_data():")

with open('app.py', 'w', encoding='utf-8') as f:
    f.write(content)
