import pandas as pd
from pathlib import Path

csv_path = Path("research/eurjpy/eurjpy_sm_optimization_results.csv")
df = pd.read_csv(csv_path)

print(f"Total rows: {len(df)}")
print(f"Max IS PF: {df['is_pf'].max()} | Max OOS PF: {df['oos_pf'].max()} | Max Full PF: {df['full_pf'].max()}")

print("\n" + "=" * 95)
print("TOP 10 BY OUT-OF-SAMPLE PROFIT FACTOR (min 10 OOS trades):")
print("=" * 95)
top_oos = df[df["oos_tr"] >= 10].sort_values(by="oos_pf", ascending=False).head(10)
for idx, r in top_oos.reset_index().iterrows():
    print(f"#{idx+1}: [{r['paradigm']}] | SM1>={r['sm1_thr']} | Gate: {r['sm3_gate']} | SL={r['sl_mult']}x, TP={r['tp_mult']}x, MH={int(r['max_hold'])}b")
    print(f"    IS:   {int(r['is_tr']):3d} tr | {r['is_wr']:.1f}% WR | PF {r['is_pf']:.2f} | Net: {r['is_pips']:+8.1f}p | R: {r['is_r']:+6.1f}R")
    print(f"    OOS:  {int(r['oos_tr']):3d} tr | {r['oos_wr']:.1f}% WR | PF {r['oos_pf']:.2f} | Net: {r['oos_pips']:+8.1f}p | R: {r['oos_r']:+6.1f}R")
    print(f"    Full: {int(r['full_tr']):3d} tr | {r['full_wr']:.1f}% WR | PF {r['full_pf']:.2f} | Net: {r['full_pips']:+8.1f}p | R: {r['full_r']:+6.1f}R | MaxDD: {r['max_dd']:.1f}p\n")

print("\n" + "=" * 95)
print("TOP 10 BY IN-SAMPLE PROFIT FACTOR (min 20 IS trades):")
print("=" * 95)
top_is = df[df["is_tr"] >= 20].sort_values(by="is_pf", ascending=False).head(10)
for idx, r in top_is.reset_index().iterrows():
    print(f"#{idx+1}: [{r['paradigm']}] | SM1>={r['sm1_thr']} | Gate: {r['sm3_gate']} | SL={r['sl_mult']}x, TP={r['tp_mult']}x, MH={int(r['max_hold'])}b")
    print(f"    IS:   {int(r['is_tr']):3d} tr | {r['is_wr']:.1f}% WR | PF {r['is_pf']:.2f} | Net: {r['is_pips']:+8.1f}p | R: {r['is_r']:+6.1f}R")
    print(f"    OOS:  {int(r['oos_tr']):3d} tr | {r['oos_wr']:.1f}% WR | PF {r['oos_pf']:.2f} | Net: {r['oos_pips']:+8.1f}p | R: {r['oos_r']:+6.1f}R")
    print(f"    Full: {int(r['full_tr']):3d} tr | {r['full_wr']:.1f}% WR | PF {r['full_pf']:.2f} | Net: {r['full_pips']:+8.1f}p | R: {r['full_r']:+6.1f}R | MaxDD: {r['max_dd']:.1f}p\n")

print("\n" + "=" * 95)
print("CHECKING ANY OVERALL HIGH-PF CANDIDATES (Relaxing OOS threshold to 5 or inspecting why PF didn't cross 1.75):")
print("=" * 95)
cand = df[(df["oos_pf"] >= 1.5) & (df["is_pf"] >= 1.2)]
print(f"Candidates with OOS PF >= 1.5 and IS PF >= 1.2: {len(cand)}")
for idx, r in cand.sort_values(by="oos_pf", ascending=False).head(10).reset_index().iterrows():
    print(f"#{idx+1}: [{r['paradigm']}] | SM1>={r['sm1_thr']} | Gate: {r['sm3_gate']} | SL={r['sl_mult']}x, TP={r['tp_mult']}x, MH={int(r['max_hold'])}b")
    print(f"    IS:   {int(r['is_tr']):3d} tr | {r['is_wr']:.1f}% WR | PF {r['is_pf']:.2f} | Net: {r['is_pips']:+8.1f}p")
    print(f"    OOS:  {int(r['oos_tr']):3d} tr | {r['oos_wr']:.1f}% WR | PF {r['oos_pf']:.2f} | Net: {r['oos_pips']:+8.1f}p")
    print(f"    Full: {int(r['full_tr']):3d} tr | {r['full_wr']:.1f}% WR | PF {r['full_pf']:.2f} | Net: {r['full_pips']:+8.1f}p\n")
