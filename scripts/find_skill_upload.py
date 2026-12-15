import json
from pathlib import Path

# 1. Search transcript
tpath = Path(r"C:\Users\amitr\.gemini\antigravity\brain\bf7ead83-9c87-4737-bef2-f7f3e2aee963\.system_generated\logs\transcript.jsonl")
if tpath.exists():
    with open(tpath, "r", encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
                if d.get("type") == "USER_INPUT":
                    c = str(d.get("content", ""))
                    if "skill" in c.lower() or "quant" in c.lower() or "backtest" in c.lower():
                        print(f"User Input #{d.get('step_index')}: {c[:120]}")
                    media = d.get("media", [])
                    if media:
                        print(f"Media attached in #{d.get('step_index')}: {media}")
            except Exception:
                pass

# 2. Search .gemini/antigravity for custom skills
gpath = Path(r"C:\Users\amitr\.gemini\antigravity")
print("\nSearching .gemini/antigravity for skills...")
for p in gpath.glob("**/*skill*"):
    if "builtin" not in str(p) and "node_modules" not in str(p) and "logs" not in str(p):
        print(" ", p)

# 3. Search Desktop and Downloads specifically for skills.md or quant
for sp in [Path(r"C:\Users\amitr\Desktop"), Path(r"C:\Users\amitr\Downloads"), Path(r"C:\Users\amitr\OneDrive\Documents")]:
    if sp.exists():
        for f in sp.glob("*skill*.md"):
            print("Found in", sp.name, ":", f)
        for f in sp.glob("*quant*.md"):
            print("Found in", sp.name, ":", f)
        for f in sp.glob("*backtest*.md"):
            print("Found in", sp.name, ":", f)
