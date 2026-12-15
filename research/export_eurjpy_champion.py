import sys
import json
import pandas as pd
import numpy as np
import lightgbm as lgb
from pathlib import Path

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

def export_champion_pipeline():
    df = build_eurjpy_dataset()
    df, feat_cols = extract_eurjpy_features(df)
    
    m1_model, p_m1 = train_m1_model(df, feat_cols)
    m3_model, m3_feat_cols, p_m3_bull, p_m3_bear = train_m3_gate_model(df, p_m1)
    
    # Feature importances
    imp_m1 = pd.DataFrame({
        "feature": feat_cols,
        "importance": m1_model.feature_importance(importance_type="gain")
    }).sort_values("importance", ascending=False)

    imp_m3 = pd.DataFrame({
        "feature": m3_feat_cols,
        "importance": m3_model.feature_importance(importance_type="gain")
    }).sort_values("importance", ascending=False)
    
    # Champion Config: Unfiltered (All 24 Hours / No Hour Vetoes)
    champ_cfg = {
        "M1_BULL_THR": 0.60,
        "M1_BEAR_THR": 0.40,
        "M3_THR": 0.50,
        "SL_ATR_MULT": 1.8,
        "TP_ATR_MULT": 2.5,
        "MAX_HOLD_BARS": 16,
        "SPREAD_PIPS": 1.2
    }
    veto_hours = [] # No filter - 24/7 trading
    
    # Simulations
    is_res = simulate_m1_m3(df, p_m1, p_m3_bull, p_m3_bear, champ_cfg, end_date=IS_SPLIT_DATE, hour_veto_list=veto_hours)
    oos_res = simulate_m1_m3(df, p_m1, p_m3_bull, p_m3_bear, champ_cfg, start_date=IS_SPLIT_DATE, hour_veto_list=veto_hours)
    full_res = simulate_m1_m3(df, p_m1, p_m3_bull, p_m3_bear, champ_cfg, hour_veto_list=veto_hours)
    
    # Save models
    out_dir = PROJECT_ROOT / "research" / "eurjpy"
    out_dir.mkdir(parents=True, exist_ok=True)
    m1_model.save_model(str(out_dir / "eurjpy_m1.booster"))
    m3_model.save_model(str(out_dir / "eurjpy_m3.booster"))
    
    def calc_max_dd(tdf):
        if len(tdf) == 0: return 0.0
        cum = tdf["net_pips"].cumsum()
        peak = cum.cummax()
        return round(float((peak - cum).max()), 1)

    tdf_f = full_res["trades_df"].copy()
    tdf_f["entry_time"] = pd.to_datetime(tdf_f["entry_time"])
    tdf_f["year"] = tdf_f["entry_time"].dt.year
    yearly = {}
    for y in sorted(tdf_f["year"].unique()):
        sub_y = tdf_f[tdf_f["year"] == y]
        gw = sub_y[sub_y["net_pips"] > 0]["net_pips"].sum()
        gl = abs(sub_y[sub_y["net_pips"] < 0]["net_pips"].sum())
        yearly[int(y)] = {
            "trades": len(sub_y),
            "win_rate": round(float((sub_y["win"]).mean() * 100), 1),
            "net_pips": round(float(sub_y["net_pips"].sum()), 1),
            "total_r": round(float(sub_y["r_mult"].sum()), 1),
            "profit_factor": round(float(gw / (gl + 1e-9)), 2)
        }

    summary = {
        "pair": "EURJPY",
        "timeframe": "M15",
        "spread_pips": 1.2,
        "champion_cfg": champ_cfg,
        "filter": "NONE (All 24 Hours / 24/7 trading)",
        "veto_hours_utc": [],
        "active_trading_hours_utc": list(range(24)),
        "top_m1_features": imp_m1.head(10).to_dict(orient="records"),
        "top_m3_features": imp_m3.head(10).to_dict(orient="records"),
        "in_sample": {
            "period": "2022-09-23 to 2025-05-31",
            "trades": is_res["total_trades"],
            "win_rate": is_res["win_rate"],
            "net_pips": is_res["net_pips"],
            "total_r": is_res["total_r"],
            "profit_factor": is_res["profit_factor"],
            "max_dd_pips": calc_max_dd(is_res["trades_df"])
        },
        "out_of_sample": {
            "period": "2025-06-01 to 2026-10-01",
            "trades": oos_res["total_trades"],
            "win_rate": oos_res["win_rate"],
            "net_pips": oos_res["net_pips"],
            "total_r": oos_res["total_r"],
            "profit_factor": oos_res["profit_factor"],
            "max_dd_pips": calc_max_dd(oos_res["trades_df"])
        },
        "full_4y": {
            "period": "2022-09-23 to 2026-10-01",
            "trades": full_res["total_trades"],
            "win_rate": full_res["win_rate"],
            "net_pips": full_res["net_pips"],
            "total_r": full_res["total_r"],
            "profit_factor": full_res["profit_factor"],
            "max_dd_pips": calc_max_dd(full_res["trades_df"])
        },
        "yearly_breakdown": yearly
    }
    
    with open(out_dir / "eurjpy_m1_m3_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
        
    print("EURJPY Champion Pipeline exported successfully!")
    print(f"In-Sample: {is_res['total_trades']} trades | WR: {is_res['win_rate']}% | Net: {is_res['net_pips']:+.1f}p | PF: {is_res['profit_factor']:.2f}")
    print(f"Out-of-Sample: {oos_res['total_trades']} trades | WR: {oos_res['win_rate']}% | Net: {oos_res['net_pips']:+.1f}p | PF: {oos_res['profit_factor']:.2f}")
    print(f"Full 4-Year: {full_res['total_trades']} trades | WR: {full_res['win_rate']}% | Net: {full_res['net_pips']:+.1f}p | PF: {full_res['profit_factor']:.2f}")

if __name__ == "__main__":
    export_champion_pipeline()
