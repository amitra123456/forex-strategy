"""
EUR/USD: Forensic Benchmark of All Bull-Bear-Bull Permutations
=============================================================
Evaluates all permutations of 'Bull-Bear-Bull':
1. 4-TF: D1 Bull, H4 Bear, H1 Bull, M15 Bull Turn (Harmonic Wave)
2. 4-TF: D1 Bull, H4 Bull, H1 Bear, M15 Bull Turn (Classic Trend Pullback)
3. 3-TF: H4 Bull, H1 Bear, M15 Bull Turn (H4 Pro-Trend H1 Dip)
4. 3-TF: D1 Bull, H4 Bear, M15 Bull Turn (D1 Pro-Trend H4 Dip)
5. 3-TF: D1 Bull, H1 Bear, M15 Bull Turn (D1 Pro-Trend H1 Dip)
6. 4-TF: D1 Bull, H4 Bear, H1 Bear, M15 Bull Turn (Deep Value Dip)
7. Full Trend: D1 Bull, H4 Bull, H1 Bull, M15 Bull Turn (Momentum Alignment)
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from analyze_4atr_moves_and_sniper_combos import load_data_and_features, simulate_trades

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def main():
    df = load_data_and_features()
    n = len(df)
    oos_start = 70500

    d1_bull = (df['p_d1'].values >= 0.50).astype(bool)
    h4_bull = (df['p_h4'].values >= 0.50).astype(bool)
    h1_bull = (df['p_h1'].values >= 0.50).astype(bool)
    m15_bull = (df['p_m15'].values >= 0.50).astype(bool)

    prev_m15 = np.zeros(n, dtype=bool)
    prev_m15[1:] = m15_bull[:-1]

    turn_l = (~prev_m15) & m15_bull
    turn_s = prev_m15 & (~m15_bull)

    hours = df['time'].dt.hour.values
    active = (hours >= 6) & (hours < 18)

    opens = df['open'].values
    highs = df['high'].values
    lows = df['low'].values
    closes = df['close'].values
    atrs = df['atr_15'].values

    interpretations = [
        # (Name, Long Signal, Short Signal)
        ("1. 4-TF Harmonic (D1+ H4- H1+ -> M15 Turn)",
         d1_bull & (~h4_bull) & h1_bull & turn_l & active,
         (~d1_bull) & h4_bull & (~h1_bull) & turn_s & active),

        ("2. 4-TF Classic Pullback (D1+ H4+ H1- -> M15 Turn)",
         d1_bull & h4_bull & (~h1_bull) & turn_l & active,
         (~d1_bull) & (~h4_bull) & h1_bull & turn_s & active),

        ("2b. 4-TF Classic Pullback + Candle Conf",
         d1_bull & h4_bull & (~h1_bull) & turn_l & (closes > opens) & active,
         (~d1_bull) & (~h4_bull) & h1_bull & turn_s & (closes < opens) & active),

        ("3. 3-TF Pro-H4 Dip (H4+ H1- -> M15 Turn)",
         h4_bull & (~h1_bull) & turn_l & active,
         (~h4_bull) & h1_bull & turn_s & active),

        ("3b. 3-TF Pro-H4 Dip + Candle Conf",
         h4_bull & (~h1_bull) & turn_l & (closes > opens) & active,
         (~h4_bull) & h1_bull & turn_s & (closes < opens) & active),

        ("4. 3-TF Pro-D1 H4-Dip (D1+ H4- -> M15 Turn)",
         d1_bull & (~h4_bull) & turn_l & active,
         (~d1_bull) & h4_bull & turn_s & active),

        ("5. 3-TF Pro-D1 H1-Dip (D1+ H1- -> M15 Turn)",
         d1_bull & (~h1_bull) & turn_l & active,
         (~d1_bull) & h1_bull & turn_s & active),

        ("5b. 3-TF Pro-D1 H1-Dip + Candle Conf",
         d1_bull & (~h1_bull) & turn_l & (closes > opens) & active,
         (~d1_bull) & h1_bull & turn_s & (closes < opens) & active),

        ("6. 4-TF Deep Value (D1+ H4- H1- -> M15 Turn)",
         d1_bull & (~h4_bull) & (~h1_bull) & turn_l & active,
         (~d1_bull) & h4_bull & h1_bull & turn_s & active),

        ("7. 4-TF Full Trend (D1+ H4+ H1+ -> M15 Turn)",
         d1_bull & h4_bull & h1_bull & turn_l & active,
         (~d1_bull) & (~h4_bull) & (~h1_bull) & turn_s & active),
    ]

    print("\n" + "=" * 120)
    print("EUR/USD: ALL 'BULL-BEAR-BULL' PERMUTATIONS BENCHMARKED (SL 1.8x ATR / TP 2.5x ATR / HOLD 32 BARS)")
    print("=" * 120)
    print(f"{'Setup Configuration':<48} | {'OOS N':<6} | {'OOS WR':<7} | {'OOS PF':<7} | {'OOS Net R':<10} | {'OOS DD':<7} | {'ALL PF':<7} | {'ALL Net R':<10}")
    print("-" * 120)

    records = []
    for name, l_sig, s_sig in interpretations:
        sig = np.zeros(n, dtype=int)
        sig[l_sig] = 1
        sig[s_sig] = -1

        r_oos = simulate_trades(opens[oos_start:], highs[oos_start:], lows[oos_start:], closes[oos_start:], atrs[oos_start:], sig[oos_start:], sl_mult=1.8, tp_mult=2.5, max_hold_bars=32)
        r_all = simulate_trades(opens, highs, lows, closes, atrs, sig, sl_mult=1.8, tp_mult=2.5, max_hold_bars=32)

        print(f"{name:<48} | {r_oos['trades']:>6} | {r_oos['wr']:>6.1f}% | {r_oos['pf']:>7.2f} | {r_oos['net_r']:>+9.2f}R | {r_oos['max_dd']:>6.2f}R | {r_all['pf']:>7.2f} | {r_all['net_r']:>+9.2f}R")
        records.append({
            "setup": name,
            "oos_trades": r_oos["trades"],
            "oos_wr": r_oos["wr"],
            "oos_pf": r_oos["pf"],
            "oos_net_r": r_oos["net_r"],
            "oos_max_dd": r_oos["max_dd"],
            "all_pf": r_all["pf"],
            "all_net_r": r_all["net_r"]
        })

    # Save to json
    res_df = pd.DataFrame(records)
    res_df.to_json(PROJECT_ROOT / "research" / "features" / "eurusd_bull_bear_bull_permutations.json", indent=2, orient="records")
    print(f"\nSaved results to: research/features/eurusd_bull_bear_bull_permutations.json")

if __name__ == "__main__":
    main()
