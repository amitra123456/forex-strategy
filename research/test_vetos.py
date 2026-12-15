import sys, pandas as pd
from pathlib import Path
PROJECT_ROOT = Path(r'c:\Users\amitr\OneDrive\Documents\ANT_FOREX')
sys.path.insert(0, str(PROJECT_ROOT))
from research.eurjpy_pipeline import build_eurjpy_dataset, extract_eurjpy_features, train_m1_model, train_m3_gate_model, simulate_m1_m3, IS_SPLIT_DATE

df = build_eurjpy_dataset()
df, feat_cols = extract_eurjpy_features(df)
m1_model, p_m1 = train_m1_model(df, feat_cols)
m3_model, m3_feat_cols, p_m3_bull, p_m3_bear = train_m3_gate_model(df, p_m1)

for cid, cfg in [
    ("Opt6 (M1 0.42/0.58, M3 0.48, 1.6x/2.6x)", {'M1_BULL_THR': 0.58, 'M1_BEAR_THR': 0.42, 'M3_THR': 0.48, 'SL_ATR_MULT': 1.6, 'TP_ATR_MULT': 2.6, 'MAX_HOLD_BARS': 16, 'SPREAD_PIPS': 1.2}),
    ("Opt7 (M1 0.40/0.60, M3 0.50, 1.8x/2.5x)", {'M1_BULL_THR': 0.60, 'M1_BEAR_THR': 0.40, 'M3_THR': 0.50, 'SL_ATR_MULT': 1.8, 'TP_ATR_MULT': 2.5, 'MAX_HOLD_BARS': 16, 'SPREAD_PIPS': 1.2})
]:
    print(f"\nEvaluating {cid}:")
    veto_1 = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
    veto_2 = [1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
    veto_3 = [1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]

    for name, v in [('Veto [4-13]', veto_1), ('Veto [1, 4-13]', veto_2), ('Veto [1, 4-15]', veto_3)]:
        is_res = simulate_m1_m3(df, p_m1, p_m3_bull, p_m3_bear, cfg, end_date=IS_SPLIT_DATE, hour_veto_list=v)
        oos_res = simulate_m1_m3(df, p_m1, p_m3_bull, p_m3_bear, cfg, start_date=IS_SPLIT_DATE, hour_veto_list=v)
        full_res = simulate_m1_m3(df, p_m1, p_m3_bull, p_m3_bear, cfg, hour_veto_list=v)
        print(f"  {name:15}: IS PF={is_res['profit_factor']:.2f} (+{is_res['net_pips']:.0f}p, {is_res['total_trades']}tr) | OOS PF={oos_res['profit_factor']:.2f} (WR={oos_res['win_rate']}%, +{oos_res['net_pips']:.0f}p, {oos_res['total_trades']}tr) | Full PF={full_res['profit_factor']:.2f} (+{full_res['net_pips']:.0f}p, {full_res['total_trades']}tr)")
