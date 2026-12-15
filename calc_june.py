import pandas as pd
df = pd.read_parquet('15m_system/data/gbpusd_m1m3_matrix.parquet').sort_index()
june = df[(df.index.year == 2026) & (df.index.month == 6)].copy()

print(f"Total 15m bars in June: {len(june)}")
print(f"Base Alpha Signals in June: {len(june[june['alpha_oos_prediction'] != 0])}")

cost_ratio = june['sim_spread'] / (june['atr_15'] * 2.5)
print(f"Bars passing Cost Ratio (<=0.20): {len(june[cost_ratio <= 0.20])}")

print(f"Max M1 Long: {june['m1_prob_up'].max():.3f}")
print(f"Max M1 Short: {june['m1_prob_dn'].max():.3f}")
print(f"Max M3 Gate: {june['gate_success_prob'].max():.3f}")

# Filter for the UI conditions:
m1 = 0.38
m3 = 0.30
vl = (june['m1_prob_up'] >= m1) & (june['gate_success_prob'] >= m3)
vs = (june['m1_prob_dn'] >= m1) & (june['gate_success_prob'] >= m3)
ny_chop = (june['session'] == 'NY_Overlap') & (june['london_break_state'] == 0)
asia_chop = (june['session'] == 'Asia') & (june['london_break_state'] == 0)
comp = (june['asian_range_z'] < 0) & (june['london_break_state'] == 0)
lf = (june['london_break_state'] == 0) & (june['fvg_up'] != 1)
sf = (june['london_break_state'] == 0) & (june['fvg_dn'] != 1)

vl = vl & ~ny_chop & ~asia_chop & ~comp & ~lf
vs = vs & ~ny_chop & ~asia_chop & ~comp & ~sf

print(f"Longs passing UI Filters: {len(june[vl])}")
print(f"Shorts passing UI Filters: {len(june[vs])}")
