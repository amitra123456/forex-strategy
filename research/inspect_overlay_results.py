import pandas as pd
from pathlib import Path

csv_path = Path("research/eurjpy/eurjpy_sniper_m1_m3_overlay_results.csv")
df = pd.read_csv(csv_path)

print(f"Total experiment rows: {len(df)}")
combos = ["C1: Bu-Bu-Br (Classic Pullback)", "C2: Bu-Br-Br (Deep Pullback)", "C3: Bu-Bu-Bu (Triple Momentum)"]

for c in combos:
    sub = df[df["combo"] == c]
    valid = sub[(sub["is_pf"] > 1.75) & (sub["oos_pf"] > 1.75) & (sub["oos_tr"] >= 10)]
    print("=" * 100)
    print(f"COMBO: {c}")
    print(f"Configurations tested: {len(sub)} | Meeting IS & OOS PF > 1.75 (OOS tr >= 10): {len(valid)}")
    print("-" * 100)
    if len(valid) > 0:
        top = valid.sort_values(by="full_pf", ascending=False).head(5)
        for _, r in top.iterrows():
            print(f"  [{r['timing']}] Overlay: {r['overlay']}")
            print(f"    In-Sample:  {int(r['is_tr']):4d} trades | {r['is_wr']:.1f}% WR | PF {r['is_pf']:.2f} | Net: {r['is_pips']:+8.1f}p | R: {r['is_r']:+6.1f}R")
            print(f"    Out-Sample: {int(r['oos_tr']):4d} trades | {r['oos_wr']:.1f}% WR | PF {r['oos_pf']:.2f} | Net: {r['oos_pips']:+8.1f}p | R: {r['oos_r']:+6.1f}R")
            print(f"    Full 4Y:    {int(r['full_tr']):4d} trades | {r['full_wr']:.1f}% WR | PF {r['full_pf']:.2f} | Net: {r['full_pips']:+8.1f}p | R: {r['full_r']:+6.1f}R | MaxDD: {r['max_dd']:.1f}p")
            print()
    else:
        # Show best achievable attempts
        best_oos = sub[sub["oos_tr"] >= 5].sort_values(by="oos_pf", ascending=False).head(3)
        print("  >> No configuration met BOTH IS & OOS PF > 1.75 with >= 10 OOS trades.")
        print("  Top achievable configurations by OOS PF:")
        for _, r in best_oos.iterrows():
            print(f"  [{r['timing']}] Overlay: {r['overlay']}")
            print(f"    IS: PF {r['is_pf']:.2f} ({int(r['is_tr'])} tr, {r['is_pips']:+.1f}p) | OOS: PF {r['oos_pf']:.2f} ({int(r['oos_tr'])} tr, {r['oos_pips']:+.1f}p) | Full: PF {r['full_pf']:.2f} ({r['full_pips']:+.1f}p)")
        print()
