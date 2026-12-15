"""
USD/CAD SM1 System: Deep Grid & Performance Analysis across All Data
=====================================================================
Analyzes:
1. Baseline vs Multi-Timeframe Enhanced SM1
2. Dynamic ATR vs Fixed Pips
3. Longs vs Shorts asymmetry
4. Maximum hold duration analysis
5. All 101,463 bars (4.08 Years) + OOS Holdout (1.22 Years)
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
p_d1 = df["p_d1"].values
oil_tw = df["oil_tailwind"].values
session = (~df["is_asia"]) & (~df["is_blackout"]) & (~df["is_ny_deadzone_18utc"])

prev_c = df["close"].shift(1).values
cur_c = df["close"].values
prev_o = df["open"].shift(1).values
cur_o = df["open"].values
m15_green = (cur_c > cur_o)
m15_red = (cur_c < cur_o)

combos = [
    ("1. Baseline: SM1 >= 0.38 + M3 >= 0.45 (Fixed 18p/36p)",
     l_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & session,
     s_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & session,
     "PIPS", 18.0, 36.0, 32),

    ("2. SM1 Hurdle Lift: SM1 >= 0.40 + M3 >= 0.45 (Fixed 18p/36p)",
     l_sw & (p_sm1 >= 0.40) & (p_m3 >= 0.45) & session,
     s_sw & (p_sm1 >= 0.40) & (p_m3 >= 0.45) & session,
     "PIPS", 18.0, 36.0, 32),

    ("3. H4 Swing Tide: SM1 >= 0.38 + H4 Tide (Fixed 18p/36p)",
     l_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & (p_h4 >= 0.50) & session,
     s_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & (p_h4 <= 0.50) & session,
     "PIPS", 18.0, 36.0, 32),

    ("4. H4 Swing Tide + M15 Candle Turn (Fixed 18p/36p)",
     l_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & (p_h4 >= 0.50) & m15_green & session,
     s_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & (p_h4 <= 0.50) & m15_red & session,
     "PIPS", 18.0, 36.0, 32),

    ("5. H4 Swing Tide + Oil Tailwind + M15 Turn (Fixed 18p/36p)",
     l_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & (p_h4 >= 0.50) & (oil_tw >= 0.0) & m15_green & session,
     s_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & (p_h4 <= 0.50) & (oil_tw >= 0.001) & m15_red & session,
     "PIPS", 18.0, 36.0, 32),

    ("6. Dual MTF (D1 + H4) + M15 Turn (Fixed 18p/36p)",
     l_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & (p_d1 >= 0.50) & (p_h4 >= 0.50) & m15_green & session,
     s_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & (p_d1 <= 0.50) & (p_h4 <= 0.50) & m15_red & session,
     "PIPS", 18.0, 36.0, 32),

    ("7. Dynamic ATR: H4 Swing Tide + Oil + M15 Turn (SL 2.0x / TP 4.0x)",
     l_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & (p_h4 >= 0.50) & (oil_tw >= 0.0) & m15_green & session,
     s_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & (p_h4 <= 0.50) & (oil_tw >= 0.001) & m15_red & session,
     "ATR", 2.0, 4.0, 32),

    ("8. Dynamic ATR: Dual MTF (D1+H4) + M15 Turn (SL 2.0x / TP 4.0x)",
     l_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & (p_d1 >= 0.50) & (p_h4 >= 0.50) & m15_green & session,
     s_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & (p_d1 <= 0.50) & (p_h4 <= 0.50) & m15_red & session,
     "ATR", 2.0, 4.0, 32),
]

records = []
for label, b_sig, s_sig, mode, sl_v, tp_v, hld in combos:
    sig = np.zeros(len(df), dtype=int)
    sig[b_sig] = 1
    sig[s_sig] = -1
    res_all = fast_simulate_sm_trades(opens, highs, lows, closes, atrs, sig, sl_mode=mode, sl_val=sl_v, tp_val=tp_v, max_hold_bars=hld)

    # OOS
    sub_oos = df[test_mask].copy().reset_index(drop=True)
    sig_oos = np.zeros(len(sub_oos), dtype=int)
    sig_oos[b_sig[test_mask]] = 1
    sig_oos[s_sig[test_mask]] = -1
    res_oos = fast_simulate_sm_trades(
        sub_oos["open"].values, sub_oos["high"].values, sub_oos["low"].values, sub_oos["close"].values, sub_oos["atr_15"].values,
        sig_oos, sl_mode=mode, sl_val=sl_v, tp_val=tp_v, max_hold_bars=hld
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
print("=" * 125)
print("USD/CAD SM SYSTEM: ADVANCED ENHANCEMENT MATRIX (ALL DATA VS OUT-OF-SAMPLE)")
print("=" * 125)
print(res_df.to_string(index=False))

res_df.to_csv(PROJECT_ROOT / "research" / "usdcad_sm_advanced_matrix.csv", index=False)
