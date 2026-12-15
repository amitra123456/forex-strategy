import sqlite3

conn = sqlite3.connect(r'C:\Users\amitr\.gemini\antigravity\conversation_summaries.db')
c = conn.cursor()
c.execute("SELECT conversation_id, title, preview FROM conversation_summaries WHERE preview LIKE '%skill%' OR title LIKE '%skill%' OR preview LIKE '%quant%' OR title LIKE '%quant%'")
rows = c.fetchall()
print(f"Total rows matching skill/quant: {len(rows)}")
for r in rows:
    print(r[0], "|", r[1], "|", r[2][:80])
