import json
from pathlib import Path

PROJECT_ROOT = Path("c:/Users/amitr/OneDrive/Documents/ANT_FOREX")
with open(PROJECT_ROOT / "trading" / "dual_config.json", "r", encoding="utf-8") as f:
    config = json.load(f)

def render_engine_html(pair, eng_key, ecfg):
    rows = []
    
    # Target Mode
    t_mode = ecfg.get("TARGET_MODE", "Dynamic ATR" if "SL_ATR_MULT" in ecfg else "Fixed Pips")
    rows.append(("Target Mode", t_mode))
    
    # SL & TP
    if "SL_PIPS" in ecfg:
        rows.append(("Stop Loss", f"{ecfg['SL_PIPS']} pips"))
    elif "SL_ATR_MULT" in ecfg:
        buf = f" (+{ecfg.get('SL_BUFFER_PIPS')}p buf)" if ecfg.get('SL_BUFFER_PIPS') else ""
        rows.append(("Stop Loss", f"{ecfg['SL_ATR_MULT']}x ATR{buf}"))
    elif "SL_PIPS_MKT" in ecfg:
        rows.append(("Stop Loss", f"{ecfg['SL_PIPS_MKT']}p Mkt / {ecfg.get('SL_PIPS_LMT')}p Lmt"))
        
    if "TP_PIPS" in ecfg:
        atr_eq = f" ({ecfg['TARGET_ATR_EQUIV']} ATR)" if "TARGET_ATR_EQUIV" in ecfg else ""
        rows.append(("Take Profit", f"{ecfg['TP_PIPS']} pips{atr_eq}"))
    elif "TP_ATR_MULT" in ecfg:
        rows.append(("Take Profit", f"{ecfg['TP_ATR_MULT']}x ATR"))
    elif "TP_PIPS_MKT" in ecfg:
        rows.append(("Take Profit", f"{ecfg['TP_PIPS_MKT']}p Mkt / {ecfg.get('TP_PIPS_LMT')}p Lmt"))
        
    # Max hold & Cooldown
    max_h = ecfg.get("MAX_HOLD_BARS", 32)
    rows.append(("Max-Hold Horizon", f"{max_h} bars (~{max_h*15/60:.1f}h)"))
    rows.append(("Cooldown Period", f"{ecfg.get('POST_EXIT_COOLDOWN_BARS', 1)} bar (15m)"))
    rows.append(("Breakeven Shield", "LOCKED OFF (Directive)"))
    
    # Execution
    if ecfg.get("ENTRY_DELAY_BARS"):
        rows.append(("Entry Execution", f"Bar i+{ecfg['ENTRY_DELAY_BARS']} Open ({ecfg['ENTRY_DELAY_BARS']}-Bar Delay)"))
    elif "SPLIT" in str(ecfg.get("STRATEGY", "")):
        rows.append(("Entry Execution", "Split (50% Mkt + 50% Limit)"))
    else:
        rows.append(("Entry Execution", "Bar i+1 Open (Immediate Next Bar)"))
        
    # Magic
    magic = ecfg.get("MAGIC", ecfg.get("MAGIC_MKT", "N/A"))
    rows.append(("MT5 Magic Ticket", str(magic)))
    
    return rows

print("USDCAD SM1 rows:")
for l, v in render_engine_html("USDCAD", "SM1", config["USDCAD"]["SM1"]):
    print(f"  {l:<22}: {v}")
