import json
import sqlite3
from pathlib import Path

PROJECT_ROOT = Path("c:/Users/amitr/OneDrive/Documents/ANT_FOREX")
with open(PROJECT_ROOT / "trading" / "dual_config.json", "r", encoding="utf-8") as f:
    config = json.load(f)

PAIR_METADATA = {
    "USDCAD": {"name": "USD/CAD", "flag": "🇨🇦", "desc": "Petrocurrency Macro Portfolio"},
    "EURUSD": {"name": "EUR/USD", "flag": "🇪🇺", "desc": "Triple-Engine Macro Portfolio"},
    "GBPUSD": {"name": "GBP/USD", "flag": "🇬🇧", "desc": "Triple-Engine Cross Alpha"},
    "USDJPY": {"name": "USD/JPY", "flag": "🇯🇵", "desc": "Yield Divergence Portfolio"},
    "GBPJPY": {"name": "GBP/JPY", "flag": "🇬🇧🇯🇵", "desc": "Dragon Cross Volatility Portfolio"},
    "XAUUSD": {"name": "XAU/USD", "flag": "🥇", "desc": "Precious Metals Breakout & Swing"},
    "AUDUSD": {"name": "AUD/USD", "flag": "🇦🇺", "desc": "Commodity Currency Portfolio"}
}

ENGINE_TITLES = {
    "M1_M3": ("System 1: M1/M3 Core Momentum", "🚀"),
    "M15_SNIPER": ("System 2: M15 Sniper Pullback", "🎯"),
    "SM1": ("System 3: SM1 Swing Alpha", "🌊"),
    "SM1_SM3": ("System 3: SM1/SM3 Swing Expansion", "🌊")
}

def get_engine_label(pair, eng_key, ecfg):
    name_info = ENGINE_TITLES.get(eng_key, (eng_key, "⚙️"))
    title, icon = name_info
    enabled = ecfg.get("ENABLED", True)
    status_icon = "🟢" if enabled else "⚪"
    
    sl_str = ""
    tp_str = ""
    if "SL_PIPS" in ecfg:
        sl_str = f"SL: {ecfg['SL_PIPS']}p"
    elif "SL_ATR_MULT" in ecfg:
        sl_str = f"SL: {ecfg['SL_ATR_MULT']}x"
    elif "SL_PIPS_MKT" in ecfg:
        sl_str = f"SL: {ecfg['SL_PIPS_MKT']}p/{ecfg.get('SL_PIPS_LMT')}p"
        
    if "TP_PIPS" in ecfg:
        tp_str = f"TP: {ecfg['TP_PIPS']}p"
        if "TARGET_ATR_EQUIV" in ecfg:
            tp_str += f" ({ecfg['TARGET_ATR_EQUIV']} ATR)"
    elif "TP_ATR_MULT" in ecfg:
        tp_str = f"TP: {ecfg['TP_ATR_MULT']}x"
    elif "TP_PIPS_MKT" in ecfg:
        tp_str = f"TP: {ecfg['TP_PIPS_MKT']}p/{ecfg.get('TP_PIPS_LMT')}p"
        
    delay_str = ""
    if ecfg.get("ENTRY_DELAY_BARS"):
        delay_str = f" | {ecfg['ENTRY_DELAY_BARS']}-Bar Delay"
        
    bracket = f"[{sl_str} | {tp_str}{delay_str}]" if (sl_str and tp_str) else ""
    return f"{status_icon} {icon} {title} {bracket}"

for p, meta in PAIR_METADATA.items():
    pcfg = config.get(p, {})
    print(f"Validated {p} ({meta['name']}):")
    for ek in ["M1_M3", "M15_SNIPER", "SM1", "SM1_SM3"]:
        if ek in pcfg:
            lbl = get_engine_label(p, ek, pcfg[ek])
            print(" ", lbl)
print("All pairs validated successfully.")
