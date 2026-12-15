import glob

bot_files = glob.glob('trading/*_bot.py')

for bf in bot_files:
    with open(bf, 'r', encoding='utf-8') as f:
        content = f.read()
        
    if "if bars is None or len(df) < 150:" in content:
        content = content.replace("if bars is None or len(df) < 150:", "if bars is None or len(bars) < 150:")
        with open(bf, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"Fixed UnboundLocalError in {bf}")
    elif "if bars is None or len(df_live) < 150:" in content:
        content = content.replace("if bars is None or len(df_live) < 150:", "if bars is None or len(bars) < 150:")
        with open(bf, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"Fixed UnboundLocalError in {bf}")

