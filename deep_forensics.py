import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from datetime import datetime, timezone, timedelta

mt5.initialize()

trades_info = [
    {"ticket": 58859397737, "symbol": "XAUUSD", "side": "BUY", "open": datetime(2026, 10, 12, 17, 1, 22, tzinfo=timezone.utc), "close": datetime(2026, 10, 12, 17, 18, 10, tzinfo=timezone.utc), "entry_p": 4172.52, "sl": 4158.63, "tp": 4184.39, "pip_mult": 1.0},
    {"ticket": 58867825140, "symbol": "USDJPY", "side": "BUY", "open": datetime(2026, 10, 13, 7, 15, 17, tzinfo=timezone.utc), "close": datetime(2026, 10, 13, 11, 15, 22, tzinfo=timezone.utc), "entry_p": 158.27, "sl": 157.696, "tp": 159.052, "pip_mult": 100.0},
    {"ticket": 58870759834, "symbol": "GBPUSD", "side": "SELL", "open": datetime(2026, 10, 13, 11, 15, 8, tzinfo=timezone.utc), "close": datetime(2026, 10, 13, 13, 9, 12, tzinfo=timezone.utc), "entry_p": 1.32346, "sl": 1.32421, "tp": 1.32181, "pip_mult": 10000.0},
    {"ticket": 58870759851, "symbol": "GBPUSD", "side": "SELL", "open": datetime(2026, 10, 13, 11, 30, 7, tzinfo=timezone.utc), "close": datetime(2026, 10, 13, 13, 9, 12, tzinfo=timezone.utc), "entry_p": 1.32381, "sl": 1.32421, "tp": 1.32181, "pip_mult": 10000.0},
]

print("=== DEEP TRAJECTORY & MFE/MAE ANALYSIS ===")
for t in trades_info:
    # Fetch M1 rates during trade
    rates = mt5.copy_rates_range(t["symbol"], mt5.TIMEFRAME_M1, t["open"], t["close"])
    post_rates = mt5.copy_rates_range(t["symbol"], mt5.TIMEFRAME_M1, t["close"], t["close"] + timedelta(hours=2))
    
    if rates is None or len(rates) == 0:
        print("No rates for", t["ticket"])
        continue
        
    df = pd.DataFrame(rates)
    m = t["pip_mult"]
    
    if t["side"] == "BUY":
        highest = df["high"].max()
        lowest = df["low"].min()
        mfe_pips = (highest - t["entry_p"]) * m
        mae_pips = (t["entry_p"] - lowest) * m
    else:
        highest = df["high"].max()
        lowest = df["low"].min()
        mfe_pips = (t["entry_p"] - lowest) * m
        mae_pips = (highest - t["entry_p"]) * m
        
    sl_dist_pips = abs(t["entry_p"] - t["sl"]) * m
    tp_dist_pips = abs(t["entry_p"] - t["tp"]) * m
    
    # What happened after exit?
    post_favorable = 0.0
    post_adverse = 0.0
    hit_tp_after = False
    if post_rates is not None and len(post_rates) > 0:
        pdf = pd.DataFrame(post_rates)
        if t["side"] == "BUY":
            post_favorable = (pdf["high"].max() - t["entry_p"]) * m
            post_adverse = (t["entry_p"] - pdf["low"].min()) * m
            if t["tp"] > 0 and pdf["high"].max() >= t["tp"]: hit_tp_after = True
        else:
            post_favorable = (t["entry_p"] - pdf["low"].min()) * m
            post_adverse = (pdf["high"].max() - t["entry_p"]) * m
            if t["tp"] > 0 and pdf["low"].min() <= t["tp"]: hit_tp_after = True

    print("----------------------------------------------------------------------")
    print(t["symbol"] + " " + t["side"] + " [#" + str(t["ticket"]) + "]")
    print("  SL Dist: " + str(round(sl_dist_pips, 1)) + "p | TP Dist: " + str(round(tp_dist_pips, 1)) + "p")
    print("  MFE (Max profit reached during trade): +" + str(round(mfe_pips, 1)) + " pips (" + str(round(mfe_pips/sl_dist_pips, 2)) + " R)")
    print("  MAE (Max drawdown during trade): -" + str(round(mae_pips, 1)) + " pips")
    print("  After exit (next 2 hours):")
    print("    Went in favor: +" + str(round(post_favorable, 1)) + " pips | Went further adverse: -" + str(round(post_adverse, 1)) + " pips")
    print("    Did it eventually hit original TP? " + ("YES" if hit_tp_after else "NO"))

mt5.shutdown()
