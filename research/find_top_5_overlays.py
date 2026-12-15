import pandas as pd
from pathlib import Path

csv_path = Path("research/eurjpy/eurjpy_sniper_m1_m3_overlay_results.csv")
df = pd.read_csv(csv_path)

# Filter for IS PF > 1.75 and OOS PF > 1.75 with minimum OOS trades >= 20
v = df[(df["is_pf"] > 1.75) & (df["oos_pf"] > 1.75) & (df["oos_tr"] >= 20)].copy()

print(f"Total configurations meeting criteria (IS > 1.75, OOS > 1.75, OOS trades >= 20): {len(v)}")

# Compute composite ranking metrics:
# 1. Total Net R
# 2. Return-to-Drawdown Ratio (Full Pips / Max DD)
# 3. Full Profit Factor
# 4. OOS Profit Factor

v["ret_dd"] = v["full_pips"] / (v["max_dd"] + 1e-5)

print("\n" + "=" * 90)
print("TOP 10 BY FULL 4-YEAR PROFIT FACTOR:")
print("=" * 90)
for idx, r in v.sort_values(by="full_pf", ascending=False).head(10).reset_index().iterrows():
    print(f"#{idx+1}: {r['combo']} | {r['timing']} | {r['overlay']}")
    print(f"    IS:   {int(r['is_tr']):3d} tr | {r['is_wr']:.1f}% WR | PF {r['is_pf']:.2f} | Net: {r['is_pips']:+8.1f}p | R: {r['is_r']:+6.1f}R")
    print(f"    OOS:  {int(r['oos_tr']):3d} tr | {r['oos_wr']:.1f}% WR | PF {r['oos_pf']:.2f} | Net: {r['oos_pips']:+8.1f}p | R: {r['oos_r']:+6.1f}R")
    print(f"    Full: {int(r['full_tr']):3d} tr | {r['full_wr']:.1f}% WR | PF {r['full_pf']:.2f} | Net: {r['full_pips']:+8.1f}p | R: {r['full_r']:+6.1f}R | MaxDD: {r['max_dd']:.1f}p | Ret/DD: {r['ret_dd']:.1f}x\n")

print("\n" + "=" * 90)
print("TOP 10 BY TOTAL NET R (VOLUME & PROFIT):")
print("=" * 90)
for idx, r in v.sort_values(by="full_r", ascending=False).head(10).reset_index().iterrows():
    print(f"#{idx+1}: {r['combo']} | {r['timing']} | {r['overlay']}")
    print(f"    IS:   {int(r['is_tr']):3d} tr | {r['is_wr']:.1f}% WR | PF {r['is_pf']:.2f} | Net: {r['is_pips']:+8.1f}p | R: {r['is_r']:+6.1f}R")
    print(f"    OOS:  {int(r['oos_tr']):3d} tr | {r['oos_wr']:.1f}% WR | PF {r['oos_pf']:.2f} | Net: {r['oos_pips']:+8.1f}p | R: {r['oos_r']:+6.1f}R")
    print(f"    Full: {int(r['full_tr']):3d} tr | {r['full_wr']:.1f}% WR | PF {r['full_pf']:.2f} | Net: {r['full_pips']:+8.1f}p | R: {r['full_r']:+6.1f}R | MaxDD: {r['max_dd']:.1f}p | Ret/DD: {r['ret_dd']:.1f}x\n")

print("\n" + "=" * 90)
print("TOP 10 BY OUT-OF-SAMPLE PROFIT FACTOR:")
print("=" * 90)
for idx, r in v.sort_values(by="oos_pf", ascending=False).head(10).reset_index().iterrows():
    print(f"#{idx+1}: {r['combo']} | {r['timing']} | {r['overlay']}")
    print(f"    IS:   {int(r['is_tr']):3d} tr | {r['is_wr']:.1f}% WR | PF {r['is_pf']:.2f} | Net: {r['is_pips']:+8.1f}p | R: {r['is_r']:+6.1f}R")
    print(f"    OOS:  {int(r['oos_tr']):3d} tr | {r['oos_wr']:.1f}% WR | PF {r['oos_pf']:.2f} | Net: {r['oos_pips']:+8.1f}p | R: {r['oos_r']:+6.1f}R")
    print(f"    Full: {int(r['full_tr']):3d} tr | {r['full_wr']:.1f}% WR | PF {r['full_pf']:.2f} | Net: {r['full_pips']:+8.1f}p | R: {r['full_r']:+6.1f}R | MaxDD: {r['max_dd']:.1f}p | Ret/DD: {r['ret_dd']:.1f}x\n")
