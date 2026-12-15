"""
USD/CAD: 2.5 ATR Target Grid Simulation
========================================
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
session = (~df["is_asia"]) & (~df["is_blackout"]) & (~df["is_ny_deadzone_18utc"])

prev_c = df["close"].shift(1).values
cur_c = df["close"].values
prev_o = df["open"].shift(1).values
cur_o = df["open"].values
m15_green = (cur_c > cur_o)
m15_red = (cur_c < cur_o)

b_sig = l_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & (p_h4 >= 0.50) & m15_green & session
s_sig = s_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & (p_h4 <= 0.50) & m15_red & session

sig = np.zeros(len(df), dtype=int)
sig[b_sig] = 1
sig[s_sig] = -1

tests = [
    ("1. Target 2.5 ATR (~17.5p) | SL 14p (1:1.25 R:R)", "PIPS", 14.0, 17.5),
    ("2. Target 2.5 ATR (~17.5p) | SL 12p (1:1.46 R:R)", "PIPS", 12.0, 17.5),
    ("3. Target 2.5 ATR (~17.5p) | SL 16p (1:1.09 R:R)", "PIPS", 16.0, 17.5),
    ("4. Target 3.0 ATR (~21.0p) | SL 14p (1:1.50 R:R)", "PIPS", 14.0, 21.0),
    ("5. Target 3.0 ATR (~21.0p) | SL 16p (1:1.31 R:R)", "PIPS", 16.0, 21.0),
    ("6. Target 3.5 ATR (~24.0p) | SL 16p (1:1.50 R:R)", "PIPS", 16.0, 24.0),
    ("7. Target 3.0 ATR (~21.0p) | SL 10.5p (1:2.0 R:R)", "PIPS", 10.5, 21.0),
]

records = []
for label, mode, sl_v, tp_v in tests:
    res_all = fast_simulate_sm_trades(opens, highs, lows, closes, atrs, sig, sl_mode=mode, sl_val=sl_v, tp_val=tp_v, max_hold_bars=32)
    sub_oos = df[test_mask].copy().reset_index(drop=True)
    sig_oos = np.zeros(len(sub_oos), dtype=int)
    sig_oos[b_sig[test_mask]] = 1
    sig_oos[s_sig[test_mask]] = -1
    res_oos = fast_simulate_sm_trades(
        sub_oos["open"].values, sub_oos["high"].values, sub_oos["low"].values, sub_oos["close"].values, sub_oos["atr_15"].values,
        sig_oos, sl_mode=mode, sl_val=sl_v, tp_val=tp_v, max_hold_bars=32
    )

    tdf = res_all["df"]
    tp_hits = (tdf["exit_reason"] == "TP").sum() if len(tdf) > 0 else 0
    records.append({
        "Setup": label,
        "All Trades": res_all["trades"],
        "All WR": f"{res_all['wr']}%",
        "All PF": res_all["pf"],
        "All Net R": f"{res_all['net_r']:+.2f}R",
        "All Pips": f"{res_all['net_pips']:+.1f}p",
        "All Max DD": f"-{res_all['max_dd']}R",
        "TP Fill Rate": f"{tp_hits}/{res_all['trades']} ({tp_hits/res_all['trades']*100:.1f}%)" if len(tdf) > 0 else "0%",
        "OOS WR": f"{res_oos['wr']}%",
        "OOS PF": res_oos["pf"],
        "OOS Net R": f"{res_oos['net_r']:+.2f}R",
        "OOS Max DD": f"-{res_oos['max_dd']}R"
    })

res_df = pd.DataFrame(records)
print("=" * 140)
print("USD/CAD SM SYSTEM: 2.5 - 3.0 ATR TARGET RELIABILITY MATRIX")
print("=" * 140)
print(res_df.to_string(index=False))
