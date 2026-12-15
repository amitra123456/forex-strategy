import sys
import pandas as pd
import numpy as np
import lightgbm as lgb
from pathlib import Path

# Add project root
PROJECT_ROOT = Path(r"c:\Users\amitr\OneDrive\Documents\ANT_FOREX")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.eurjpy_pipeline import (
    build_eurjpy_dataset,
    extract_eurjpy_features,
    train_m1_model,
    train_m3_gate_model,
    simulate_m1_m3,
    analyze_hourly_forensics,
    IS_SPLIT_DATE
)

def run_diagnostics():
    df = build_eurjpy_dataset()
    df, feat_cols = extract_eurjpy_features(df)
    
    print("\n--- Training Models ---")
    m1_model, p_m1 = train_m1_model(df, feat_cols)
    m3_model, m3_feat_cols, p_m3_bull, p_m3_bear = train_m3_gate_model(df, p_m1)
    
    # Feature importances
    imp_m1 = pd.DataFrame({
        "feature": feat_cols,
        "importance": m1_model.feature_importance(importance_type="gain")
    }).sort_values("importance", ascending=False)
    print("\nTop 15 M1 Features by Gain:")
    print(imp_m1.head(15).to_string(index=False))

    imp_m3 = pd.DataFrame({
        "feature": m3_feat_cols,
        "importance": m3_model.feature_importance(importance_type="gain")
    }).sort_values("importance", ascending=False)
    print("\nTop 15 M3 Features by Gain:")
    print(imp_m3.head(15).to_string(index=False))

    # Test all 5 options on In-Sample AND Out-of-Sample
    grid = [
        {"id": 1, "M1_BULL_THR": 0.54, "M1_BEAR_THR": 0.46, "M3_THR": 0.38, "SL_ATR_MULT": 1.5, "TP_ATR_MULT": 2.2, "MAX_HOLD_BARS": 16},
        {"id": 2, "M1_BULL_THR": 0.55, "M1_BEAR_THR": 0.45, "M3_THR": 0.40, "SL_ATR_MULT": 1.6, "TP_ATR_MULT": 2.5, "MAX_HOLD_BARS": 16},
        {"id": 3, "M1_BULL_THR": 0.56, "M1_BEAR_THR": 0.44, "M3_THR": 0.42, "SL_ATR_MULT": 1.8, "TP_ATR_MULT": 2.8, "MAX_HOLD_BARS": 16},
        {"id": 4, "M1_BULL_THR": 0.55, "M1_BEAR_THR": 0.45, "M3_THR": 0.45, "SL_ATR_MULT": 1.5, "TP_ATR_MULT": 2.5, "MAX_HOLD_BARS": 20},
        {"id": 5, "M1_BULL_THR": 0.57, "M1_BEAR_THR": 0.43, "M3_THR": 0.45, "SL_ATR_MULT": 1.5, "TP_ATR_MULT": 2.5, "MAX_HOLD_BARS": 16},
        {"id": 6, "M1_BULL_THR": 0.58, "M1_BEAR_THR": 0.42, "M3_THR": 0.48, "SL_ATR_MULT": 1.6, "TP_ATR_MULT": 2.6, "MAX_HOLD_BARS": 16},
        {"id": 7, "M1_BULL_THR": 0.60, "M1_BEAR_THR": 0.40, "M3_THR": 0.50, "SL_ATR_MULT": 1.8, "TP_ATR_MULT": 2.5, "MAX_HOLD_BARS": 16},
    ]

    print("\n--- IN-SAMPLE vs OUT-OF-SAMPLE COMPARISON ACROSS CONFIGURATIONS ---")
    results = []
    for gcfg in grid:
        gcfg["SPREAD_PIPS"] = 1.2
        is_res = simulate_m1_m3(df, p_m1, p_m3_bull, p_m3_bear, gcfg, end_date=IS_SPLIT_DATE)
        oos_res = simulate_m1_m3(df, p_m1, p_m3_bull, p_m3_bear, gcfg, start_date=IS_SPLIT_DATE)
        full_res = simulate_m1_m3(df, p_m1, p_m3_bull, p_m3_bear, gcfg)
        
        results.append({
            "id": gcfg["id"],
            "m1": f"{gcfg['M1_BEAR_THR']:.2f}/{gcfg['M1_BULL_THR']:.2f}",
            "m3": gcfg["M3_THR"],
            "sl_tp": f"{gcfg['SL_ATR_MULT']}x/{gcfg['TP_ATR_MULT']}x",
            "is_trades": is_res["total_trades"],
            "is_wr": is_res["win_rate"],
            "is_pf": is_res["profit_factor"],
            "is_pips": is_res["net_pips"],
            "oos_trades": oos_res["total_trades"],
            "oos_wr": oos_res["win_rate"],
            "oos_pf": oos_res["profit_factor"],
            "oos_pips": oos_res["net_pips"],
            "full_pf": full_res["profit_factor"],
            "full_pips": full_res["net_pips"],
        })
    res_df = pd.DataFrame(results)
    print(res_df.to_string(index=False))

    # Examine OOS hourly forensics on Option 5 and Option 7
    print("\n--- OOS HOURLY FORENSICS (OPTION 5) ---")
    opt5_cfg = grid[4]
    opt5_oos = simulate_m1_m3(df, p_m1, p_m3_bull, p_m3_bear, opt5_cfg, start_date=IS_SPLIT_DATE)
    oos_hourly = analyze_hourly_forensics(opt5_oos["trades_df"])
    print(oos_hourly.to_string(index=False))

    # Directional Breakdown on OOS
    tdf = opt5_oos["trades_df"]
    longs = tdf[tdf["side"] == "BUY"]
    shorts = tdf[tdf["side"] == "SELL"]
    print(f"\nOOS Longs: {len(longs)} trades | WR: {(longs['net_pips']>0).mean()*100:.1f}% | Net: {longs['net_pips'].sum():+.1f}p | PF: {abs(longs[longs['net_pips']>0]['net_pips'].sum() / (longs[longs['net_pips']<0]['net_pips'].sum()+1e-9)):.2f}")
    print(f"OOS Shorts: {len(shorts)} trades | WR: {(shorts['net_pips']>0).mean()*100:.1f}% | Net: {shorts['net_pips'].sum():+.1f}p | PF: {abs(shorts[shorts['net_pips']>0]['net_pips'].sum() / (shorts[shorts['net_pips']<0]['net_pips'].sum()+1e-9)):.2f}")

    # Session filter experiments: Veto European chop [4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
    veto_list = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
    print(f"\n--- TESTING WITH EUROPEAN CHOP VETOED {veto_list} ---")
    veto_results = []
    for gcfg in grid:
        gcfg["SPREAD_PIPS"] = 1.2
        is_res = simulate_m1_m3(df, p_m1, p_m3_bull, p_m3_bear, gcfg, end_date=IS_SPLIT_DATE, hour_veto_list=veto_list)
        oos_res = simulate_m1_m3(df, p_m1, p_m3_bull, p_m3_bear, gcfg, start_date=IS_SPLIT_DATE, hour_veto_list=veto_list)
        full_res = simulate_m1_m3(df, p_m1, p_m3_bull, p_m3_bear, gcfg, hour_veto_list=veto_list)
        
        veto_results.append({
            "id": gcfg["id"],
            "m1": f"{gcfg['M1_BEAR_THR']:.2f}/{gcfg['M1_BULL_THR']:.2f}",
            "m3": gcfg["M3_THR"],
            "sl_tp": f"{gcfg['SL_ATR_MULT']}x/{gcfg['TP_ATR_MULT']}x",
            "is_trades": is_res["total_trades"],
            "is_wr": is_res["win_rate"],
            "is_pf": is_res["profit_factor"],
            "is_pips": is_res["net_pips"],
            "oos_trades": oos_res["total_trades"],
            "oos_wr": oos_res["win_rate"],
            "oos_pf": oos_res["profit_factor"],
            "oos_pips": oos_res["net_pips"],
            "full_pf": full_res["profit_factor"],
            "full_pips": full_res["net_pips"],
        })
    print(pd.DataFrame(veto_results).to_string(index=False))

if __name__ == "__main__":
    run_diagnostics()
