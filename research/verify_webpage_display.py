import json

with open("trading/dual_config.json", "r", encoding="utf-8") as f:
    cfg = json.load(f)

active_pairs = ["USDCAD", "EURUSD", "GBPUSD", "USDJPY", "GBPJPY", "XAUUSD", "AUDUSD"]

print(f"{'PAIR':<8} | {'ENGINE':<12} | {'LABEL (WEBPAGE HEADER)':<45} | {'TARGET MODE':<12} | {'R:R':<8}")
print("-" * 95)

for p in active_pairs:
    pcfg = cfg.get(p, {})
    for eng, ecfg in pcfg.items():
        if not isinstance(ecfg, dict): continue
        is_dynamic = (ecfg.get("TARGET_MODE") == "DYNAMIC_ATR" or "SL_ATR_MULT" in ecfg)
        t_mode = "Dynamic ATR" if is_dynamic else "Fixed Pips"
        sl_str = ""
        tp_str = ""
        if is_dynamic:
            if "SL_ATR_MULT" in ecfg:
                buf = f" (+{ecfg['SL_BUFFER_PIPS']}p)" if ecfg.get("SL_BUFFER_PIPS") else ""
                sl_str = f"SL: {ecfg['SL_ATR_MULT']}x ATR{buf}"
            if "TP_ATR_MULT" in ecfg:
                tp_str = f"TP: {ecfg['TP_ATR_MULT']}x ATR"
        delay_str = f" | {ecfg['ENTRY_DELAY_BARS']}-Bar Delay" if ecfg.get("ENTRY_DELAY_BARS") else ""
        bracket = f"[{sl_str} | {tp_str}{delay_str}]" if (sl_str and tp_str) else ""
        rr = f"1 : {float(ecfg['TP_ATR_MULT'])/float(ecfg['SL_ATR_MULT']):.2f}" if ("SL_ATR_MULT" in ecfg and "TP_ATR_MULT" in ecfg) else "N/A"
        print(f"{p:<8} | {eng:<12} | {bracket:<45} | {t_mode:<12} | {rr:<8}")
