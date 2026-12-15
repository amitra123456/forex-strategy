"""
USD/CAD: Dynamic 3.0 ATR Target Simulation for SM System
=========================================================
Compares:
1. Target: 3.0 ATR Take Profit
2. Stop Loss: 1.5 ATR (1:2.0 R:R) vs 2.0 ATR (1:1.5 R:R)
3. Evaluated with:
   - Raw SM1
   - SM1 + H4 Swing Tide + M15 Candle Turn
   - SM1 + H4 Swing Tide + Oil Tailwind + M15 Candle Turn
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))
from research.evaluate_usdcad_sm_system_all_data import fast_simulate_sm_trades

df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "usdcad_model_ready_features.parquet")
test_mask = (df["split_set"] == "TEST_30")

opens = df["open"].values
highs = df["high"].values
lows = df["low"].values
closes = df["close"].values
atrs = df["atr_15"].values

l_sw = (df["is_long_sweep"] == 1).values
s_sw = (df["is_short_sweep"] == 1).values
p_sm1 = df["p_sm1"].values
p_m3 = df["p_m3"].values
p_h4 = df["p_h4"].values
oil_tw = df["oil_tailwind"].values
session = (~df["is_asia"]) & (~df["is_blackout"]) & (~df["is_ny_deadzone_18utc"])

prev_c = df["close"].shift(1).values
cur_c = df["close"].values
prev_o = df["open"].shift(1).values
cur_o = df["open"].values
m15_green = (cur_c > cur_o)
m15_red = (cur_c < cur_o)

atr_targets = [
    ("1. Raw SM1 (SM1>=0.38) | SL 1.5x / TP 3.0x ATR (1:2.0 R:R)",
     l_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & session,
     s_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & session,
     1.5, 3.0, 32),

    ("2. Raw SM1 (SM1>=0.38) | SL 2.0x / TP 3.0x ATR (1:1.5 R:R)",
     l_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & session,
     s_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & session,
     2.0, 3.0, 32),

    ("3. SM1 + H4 Tide + M15 Turn | SL 1.5x / TP 3.0x ATR (1:2.0 R:R)",
     l_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & (p_h4 >= 0.50) & m15_green & session,
     s_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & (p_h4 <= 0.50) & m15_red & session,
     1.5, 3.0, 32),

    ("4. SM1 + H4 Tide + M15 Turn | SL 2.0x / TP 3.0x ATR (1:1.5 R:R)",
     l_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & (p_h4 >= 0.50) & m15_green & session,
     s_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & (p_h4 <= 0.50) & m15_red & session,
     2.0, 3.0, 32),

    ("5. SM1 + H4 Tide + Oil + M15 Turn | SL 1.5x / TP 3.0x ATR (1:2.0 R:R)",
     l_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & (p_h4 >= 0.50) & (oil_tw >= 0.0) & m15_green & session,
     s_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & (p_h4 <= 0.50) & (oil_tw >= 0.001) & m15_red & session,
     1.5, 3.0, 32),

    ("6. SM1 + H4 Tide + Oil + M15 Turn | SL 2.0x / TP 3.0x ATR (1:1.5 R:R)",
     l_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & (p_h4 >= 0.50) & (oil_tw >= 0.0) & m15_green & session,
     s_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & (p_h4 <= 0.50) & (oil_tw >= 0.001) & m15_red & session,
     2.0, 3.0, 32),
]

records = []
for label, b_sig, s_sig, sl_a, tp_a, hld in atr_targets:
    sig = np.zeros(len(df), dtype=int)
    sig[b_sig] = 1
    sig[s_sig] = -1
    res_all = fast_simulate_sm_trades(opens, highs, lows, closes, atrs, sig, sl_mode="ATR", sl_val=sl_a, tp_val=tp_a, max_hold_bars=hld)

    # OOS
    sub_oos = df[test_mask].copy().reset_index(drop=True)
    sig_oos = np.zeros(len(sub_oos), dtype=int)
    sig_oos[b_sig[test_mask]] = 1
    sig_oos[s_sig[test_mask]] = -1
    res_oos = fast_simulate_sm_trades(
        sub_oos["open"].values, sub_oos["high"].values, sub_oos["low"].values, sub_oos["close"].values, sub_oos["atr_15"].values,
        sig_oos, sl_mode="ATR", sl_val=sl_a, tp_val=tp_a, max_hold_bars=hld
    )

    records.append({
        "Configuration": label,
        "All Trades": res_all["trades"],
        "All WR": f"{res_all['wr']}%",
        "All PF": res_all["pf"],
        "All Net R": f"{res_all['net_r']:+.2f}R",
        "All Pips": f"{res_all['net_pips']:+.1f}p",
        "All Max DD": f"-{res_all['max_dd']}R",
        "OOS Trades": res_oos["trades"],
        "OOS WR": f"{res_oos['wr']}%",
        "OOS PF": res_oos["pf"],
        "OOS Net R": f"{res_oos['net_r']:+.2f}R",
        "OOS Max DD": f"-{res_oos['max_dd']}R"
    })

res_df = pd.DataFrame(records)
print("=" * 130)
print("USD/CAD SM SYSTEM: 3.0 ATR TARGET PERFORMANCE MATRIX (ALL DATA VS OUT-OF-SAMPLE)")
print("=" * 130)
print(res_df.to_string(index=False))
