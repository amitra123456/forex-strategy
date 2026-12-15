import os, glob, re

bot_files = glob.glob('trading/*_bot.py')

for bf in bot_files:
    with open(bf, 'r', encoding='utf-8') as f:
        content = f.read()
        
    # First, let's find the signature of evaluate_eei to know the dataframe arg name
    match = re.search(r'def evaluate_eei\(self,\s*([a-zA-Z0-9_]+)', content)
    if not match:
        continue
    
    df_name = match.group(1)
    
    # Now replace "bars" with df_name inside the injected block
    # Actually, it's safer to just regex replace 'bars' where we injected it
    # We injected: "if len(bars) > 50:" and "bars['close']" etc.
    # But ONLY if the file actually crashed. Let's just fix the specific block.
    
    # We can match the block:
    # if len(bars) > 50:
    #     import numpy as np
    #     last_c = float(bars['close']...
    
    if "if len(bars) > 50:" in content:
        content = content.replace("len(bars)", f"len({df_name})")
        content = content.replace("bars['close']", f"{df_name}['close']")
        content = content.replace("bars['high']", f"{df_name}['high']")
        content = content.replace("bars['low']", f"{df_name}['low']")
        
        with open(bf, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"Fixed {bf} -> used {df_name}")
    elif "if len(df_live) > 50:" in content and df_name != 'df_live':
        content = content.replace("len(df_live)", f"len({df_name})")
        content = content.replace("df_live['close']", f"{df_name}['close']")
        content = content.replace("df_live['high']", f"{df_name}['high']")
        content = content.replace("df_live['low']", f"{df_name}['low']")
        with open(bf, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"Fixed {bf} -> used {df_name}")
    else:
        print(f"Skipped {bf} -> already uses {df_name}")

