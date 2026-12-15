"""
GBP/USD: Multi-Timeframe (D1, H4, H1, M15) Sniper Overlay Grid Backtest (1-Year Holdout & 4-Year Full History)
===============================================================================================================
Audits the impact of individual and grouped MTF Sniper Overlays on Engine 1 (M1/M3 Fast Momentum):
  - D1 Alone (Match 0.50, Conservative 0.52, Strict 0.55)
  - H4 Alone (Match 0.50, Conservative 0.52, Strict 0.55)
  - H1 Alone (Match 0.50, Conservative 0.52, Strict 0.55)
  - M15 Alone (Match 0.50, Conservative 0.52, Strict 0.55)
  - Dual: H1+H4, D1+H4, D1+H1
  - Triple: D1+H4+H1, H4+H1+M15
  - Quad: Full MTF Alignment (D1+H4+H1+M15)
Outputs complete 1-Year Holdout (Oct 2025 - Oct 2026) and 4-Year Full History grids.
"""

import sys
import os
import joblib
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from analysis.simulation_engine import compute_ml_probabilities, compute_model3_probabilities

FEAT_PATH = PROJECT_ROOT / "data" / "processed" / "gbpusd_mtf_features.parquet"
BUNDLE_PATH = PROJECT_ROOT / "models" / "live" / "GBPUSD_MTF_models.joblib"
OUT_CSV = PROJECT_ROOT / "research" / "gbpusd_mtf_overlay_grid_results.csv"

def simulate_engine1(clean_df, overlay_fn, name, sl_mult=1.85, tp_mult=2.85, max_hold=16, spread_pips=1.5):
    """
    Simulates single-position discipline execution for Engine 1 on M15 bars.
    Entry on open of bar t+1 after valid signal on bar t.
    """
    N = len(clean_df)
    times = clean_df["time"].values
    opens = clean_df["open"].values
    highs = clean_df["high"].values
    lows = clean_df["low"].values
    closes = clean_df["close"].values
    atrs = clean_df["atr_15"].values
    hours = clean_df["hour"].values
    p_m1 = clean_df["p_m1"].values
    p_m3_buy = clean_df["p_m3_buy"].values
    p_m3_sell = clean_df["p_m3_sell"].values
    
    trades = []
    in_pos = False
    pos_dir = 0
    pos_entry = 0.0
    pos_sl = 0.0
    pos_tp = 0.0
    pos_sl_pips = 0.0
    pos_tp_pips = 0.0
    pos_entry_bar = 0
    pos_time = None
    
    # 1-year holdout threshold
    t_1y = pd.to_datetime("2025-10-01", utc=True)
    clean_df["time"] = pd.to_datetime(clean_df["time"], utc=True)
    times = clean_df["time"].values
    
    i = 0
    while i < N - 1:
        # If in position, check for exit
        if in_pos:
            bars_held = i - pos_entry_bar
            curr_h = highs[i]
            curr_l = lows[i]
            curr_c = closes[i]
            
            hit_tp = False
            hit_sl = False
            exit_price = curr_c
            exit_reason = "EXPIRY"
            
            if pos_dir == 1:
                # Long
                if curr_h >= pos_tp:
                    hit_tp = True
                    exit_price = pos_tp
                    exit_reason = "TP"
                elif curr_l <= pos_sl:
                    hit_sl = True
                    exit_price = pos_sl
                    exit_reason = "SL"
            else:
                # Short
                if curr_l <= pos_tp:
                    hit_tp = True
                    exit_price = pos_tp
                    exit_reason = "TP"
                elif curr_h >= pos_sl:
                    hit_sl = True
                    exit_price = pos_sl
                    exit_reason = "SL"
                    
            if hit_tp or hit_sl or bars_held >= max_hold:
                if pos_dir == 1:
                    pips = (exit_price - pos_entry) * 10000.0 - spread_pips
                else:
                    pips = (pos_entry - exit_price) * 10000.0 - spread_pips
                    
                r_mult = pips / (pos_sl_pips + 1e-6)
                win = 1 if pips > 0 else 0
                
                trades.append({
                    "entry_time": pos_time,
                    "exit_time": times[i],
                    "dir": "BUY" if pos_dir == 1 else "SELL",
                    "pips": pips,
                    "r_mult": r_mult,
                    "win": win,
                    "exit_reason": exit_reason,
                    "bars_held": bars_held,
                    "is_1y": pos_time >= t_1y
                })
                in_pos = False
                pos_dir = 0
                
        # If not in position, evaluate signal on bar i
        if not in_pos and i < N - 1:
            h = hours[i]
            # Session gate: 09:00 - 15:00 UTC
            if 9 <= h < 15:
                m1_val = p_m1[i]
                is_long_cand = m1_val >= 0.55
                is_short_cand = m1_val <= 0.45
                
                sig_dir = 0
                if is_long_cand and p_m3_buy[i] >= 0.40:
                    sig_dir = 1
                elif is_short_cand and p_m3_sell[i] >= 0.40:
                    sig_dir = -1
                    
                if sig_dir != 0:
                    # Apply overlay function
                    allowed = overlay_fn(clean_df, i, sig_dir)
                    if allowed:
                        # Enter on bar i+1 Open
                        in_pos = True
                        pos_dir = sig_dir
                        pos_entry_bar = i + 1
                        pos_entry = opens[i + 1]
                        t_val = pd.Timestamp(times[i + 1])
                        pos_time = t_val.tz_localize('UTC') if t_val.tzinfo is None else t_val
                        atr = max(atrs[i], 0.0005)
                        
                        pos_sl_pips = max(5.0, round(atr * 10000.0 * sl_mult, 1))
                        pos_tp_pips = max(8.0, round(atr * 10000.0 * tp_mult, 1))
                        
                        if pos_dir == 1:
                            pos_sl = pos_entry - (pos_sl_pips / 10000.0)
                            pos_tp = pos_entry + (pos_tp_pips / 10000.0)
                        else:
                            pos_sl = pos_entry + (pos_sl_pips / 10000.0)
                            pos_tp = pos_entry - (pos_tp_pips / 10000.0)
                            
        i += 1
        
    df_t = pd.DataFrame(trades)
    return df_t

def compute_metrics(df_t):
    if len(df_t) == 0:
        return {
            "trades": 0, "wr": 0.0, "pf": 0.0, "net_r": 0.0, "net_pips": 0.0,
            "max_dd_r": 0.0, "exp_r": 0.0, "long_wr": 0.0, "short_wr": 0.0
        }
    trades = len(df_t)
    wins = df_t[df_t["win"] == 1]
    losses = df_t[df_t["win"] == 0]
    wr = len(wins) / trades * 100.0
    
    gross_win_r = wins["r_mult"].sum() if len(wins) > 0 else 0.0
    gross_loss_r = abs(losses["r_mult"].sum()) if len(losses) > 0 else 1e-6
    pf = gross_win_r / gross_loss_r if gross_loss_r > 0 else 99.0
    
    net_r = df_t["r_mult"].sum()
    net_pips = df_t["pips"].sum()
    exp_r = net_r / trades
    
    # Max DD in R
    cum_r = df_t["r_mult"].cumsum()
    peak = cum_r.cummax()
    dd = peak - cum_r
    max_dd_r = dd.max() if len(dd) > 0 else 0.0
    
    long_t = df_t[df_t["dir"] == "BUY"]
    short_t = df_t[df_t["dir"] == "SELL"]
    long_wr = (long_t["win"].sum() / len(long_t) * 100.0) if len(long_t) > 0 else 0.0
    short_wr = (short_t["win"].sum() / len(short_t) * 100.0) if len(short_t) > 0 else 0.0
    
    return {
        "trades": trades,
        "wr": round(wr, 1),
        "pf": round(pf, 2),
        "net_r": round(net_r, 1),
        "net_pips": round(net_pips, 1),
        "max_dd_r": round(max_dd_r, 1),
        "exp_r": round(exp_r, 3),
        "long_wr": round(long_wr, 1),
        "short_wr": round(short_wr, 1)
    }

def main():
    print("=" * 115)
    print("🔬 GBP/USD: MULTI-TIMEFRAME (D1, H4, H1, M15) SNIPER OVERLAY AUDIT & GRID EVALUATION")
    print("=" * 115)
    
    print("\n[Step 1] Loading feature matrix and MTF model bundle...")
    df = pd.read_parquet(FEAT_PATH)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)
    
    bundle = joblib.load(BUNDLE_PATH)
    clf_d1 = bundle["clf_d1"]
    clf_h4 = bundle["clf_h4"]
    clf_h1 = bundle["clf_h1"]
    clf_m15 = bundle["clf_m15"]
    
    d1_feats = bundle["d1_features"]
    h4_feats = bundle["h4_features"]
    h1_feats = bundle["h1_features"]
    m15_feats = bundle["m15_features"]
    
    valid_mask = df["d1_ema200"].notna() & df["us_uk_2y_spread"].notna()
    clean_df = df[valid_mask].copy().reset_index(drop=True)
    print(f"Total dataset: {len(clean_df):,} bars ({clean_df['time'].iloc[0]} to {clean_df['time'].iloc[-1]})")
    
    print("\n[Step 2] Inferring MTF LightGBM Sniper probabilities across all bars...")
    clean_df["p_d1"] = clf_d1.predict_proba(clean_df[d1_feats].values)[:, 1]
    clean_df["p_h4"] = clf_h4.predict_proba(clean_df[h4_feats].values)[:, 1]
    clean_df["p_h1"] = clf_h1.predict_proba(clean_df[h1_feats].values)[:, 1]
    clean_df["p_m15"] = clf_m15.predict_proba(clean_df[m15_feats].values)[:, 1]
    clean_df["hour"] = clean_df["time"].dt.hour
    
    print("\n[Step 3] Computing M1 & M3 probabilities...")
    raw_cols = ["time", "open", "high", "low", "close", "tick_volume"]
    if "tick_volume" not in clean_df.columns and "volume" in clean_df.columns:
        clean_df["tick_volume"] = clean_df["volume"]
    df_raw = clean_df[["time", "open", "high", "low", "close", "tick_volume"]].rename(columns={"tick_volume": "volume"})
    
    p_m1 = compute_ml_probabilities(df_raw, "GBPUSD", "M15")
    p_m3_buy = compute_model3_probabilities(df_raw, "GBPUSD", direction=1, timeframe="M15")
    p_m3_sell = compute_model3_probabilities(df_raw, "GBPUSD", direction=-1, timeframe="M15")
    
    clean_df["p_m1"] = p_m1
    clean_df["p_m3_buy"] = p_m3_buy
    clean_df["p_m3_sell"] = p_m3_sell
    
    print("\n[Step 4] Running Backtest Simulation Across Overlay Grid...")
    
    # Define Overlay Grid
    def make_single_overlay(col, bull_th, bear_th):
        def overlay(df, idx, dir_val):
            val = df[col].values[idx]
            if dir_val == 1:
                return val >= bull_th
            else:
                return val <= bear_th
        return overlay

    def make_dual_overlay(col1, th1_bull, th1_bear, col2, th2_bull, th2_bear):
        def overlay(df, idx, dir_val):
            v1 = df[col1].values[idx]
            v2 = df[col2].values[idx]
            if dir_val == 1:
                return (v1 >= th1_bull) and (v2 >= th2_bull)
            else:
                return (v1 <= th1_bear) and (v2 <= th2_bear)
        return overlay

    def make_triple_overlay(c1, b1, s1, c2, b2, s2, c3, b3, s3):
        def overlay(df, idx, dir_val):
            v1 = df[c1].values[idx]
            v2 = df[c2].values[idx]
            v3 = df[c3].values[idx]
            if dir_val == 1:
                return (v1 >= b1) and (v2 >= b2) and (v3 >= b3)
            else:
                return (v1 <= s1) and (v2 <= s2) and (v3 <= s3)
        return overlay

    def make_quad_overlay(b_th, s_th):
        def overlay(df, idx, dir_val):
            vd = df["p_d1"].values[idx]
            vh4 = df["p_h4"].values[idx]
            vh1 = df["p_h1"].values[idx]
            vm15 = df["p_m15"].values[idx]
            if dir_val == 1:
                return (vd >= b_th) and (vh4 >= b_th) and (vh1 >= b_th) and (vm15 >= b_th)
            else:
                return (vd <= s_th) and (vh4 <= s_th) and (vh1 <= s_th) and (vm15 <= s_th)
        return overlay

    grid = [
        # Baseline
        ("1. Baseline (No Overlay)", lambda df, idx, d: True),
        
        # D1 Alone
        ("2. D1 Alone (Match >= 0.50)", make_single_overlay("p_d1", 0.50, 0.50)),
        ("3. D1 Alone (Conservative >= 0.52)", make_single_overlay("p_d1", 0.52, 0.48)),
        ("4. D1 Alone (Strict >= 0.55)", make_single_overlay("p_d1", 0.55, 0.45)),
        
        # H4 Alone
        ("5. H4 Alone (Match >= 0.50)", make_single_overlay("p_h4", 0.50, 0.50)),
        ("6. H4 Alone (Conservative >= 0.52)", make_single_overlay("p_h4", 0.52, 0.48)),
        ("7. H4 Alone (Strict >= 0.55)", make_single_overlay("p_h4", 0.55, 0.45)),
        
        # H1 Alone
        ("8. H1 Alone (Match >= 0.50)", make_single_overlay("p_h1", 0.50, 0.50)),
        ("9. 🏆 H1 Alone (Conservative >= 0.52)", make_single_overlay("p_h1", 0.52, 0.48)),
        ("10. H1 Alone (Strict >= 0.55)", make_single_overlay("p_h1", 0.55, 0.45)),
        
        # M15 Alone
        ("11. M15 Alone (Match >= 0.50)", make_single_overlay("p_m15", 0.50, 0.50)),
        ("12. M15 Alone (Conservative >= 0.52)", make_single_overlay("p_m15", 0.52, 0.48)),
        ("13. M15 Alone (Strict >= 0.55)", make_single_overlay("p_m15", 0.55, 0.45)),
        
        # Dual Group Overlays
        ("14. Dual: H1 + H4 Match (Both >= 0.50)", make_dual_overlay("p_h1", 0.50, 0.50, "p_h4", 0.50, 0.50)),
        ("15. 🛡️ Dual: H1 + H4 Conservative (Both >= 0.52)", make_dual_overlay("p_h1", 0.52, 0.48, "p_h4", 0.52, 0.48)),
        ("16. Dual: D1 + H4 Match (Both >= 0.50)", make_dual_overlay("p_d1", 0.50, 0.50, "p_h4", 0.50, 0.50)),
        ("17. Dual: D1 + H1 Match (Both >= 0.50)", make_dual_overlay("p_d1", 0.50, 0.50, "p_h1", 0.50, 0.50)),
        ("18. Dual: H1 + M15 Match (Both >= 0.50)", make_dual_overlay("p_h1", 0.50, 0.50, "p_m15", 0.50, 0.50)),
        
        # Triple Group Overlays
        ("19. Triple: D1 + H4 + H1 (All >= 0.50)", make_triple_overlay("p_d1", 0.50, 0.50, "p_h4", 0.50, 0.50, "p_h1", 0.50, 0.50)),
        ("20. 🌟 Triple: D1 + H4 + H1 Conservative (All >= 0.52)", make_triple_overlay("p_d1", 0.52, 0.48, "p_h4", 0.52, 0.48, "p_h1", 0.52, 0.48)),
        ("21. Triple: H4 + H1 + M15 Match (All >= 0.50)", make_triple_overlay("p_h4", 0.50, 0.50, "p_h1", 0.50, 0.50, "p_m15", 0.50, 0.50)),
        
        # Quad Group Overlays (Full 4-Way MTF Regime)
        ("22. Full Quad MTF: D1+H4+H1+M15 Match (All >= 0.50)", make_quad_overlay(0.50, 0.50)),
        ("23. 👑 Full Quad MTF: Conservative (All >= 0.52)", make_quad_overlay(0.52, 0.48)),
        ("24. Full Quad MTF: Strict (All >= 0.55)", make_quad_overlay(0.55, 0.45)),
    ]
    
    results = []
    
    for name, fn in grid:
        df_trades = simulate_engine1(clean_df, fn, name)
        
        # 4-Year Full
        m_4y = compute_metrics(df_trades)
        
        # 1-Year Holdout (pos_time >= 2025-10-01)
        df_1y = df_trades[df_trades["is_1y"] == True].copy()
        m_1y = compute_metrics(df_1y)
        
        results.append({
            "Config": name,
            "1Y_Trades": m_1y["trades"],
            "1Y_WR": f"{m_1y['wr']}%",
            "1Y_PF": m_1y["pf"],
            "1Y_Net_R": m_1y["net_r"],
            "1Y_Net_Pips": m_1y["net_pips"],
            "1Y_Max_DD": m_1y["max_dd_r"],
            "1Y_Exp": m_1y["exp_r"],
            "1Y_Long_WR": f"{m_1y['long_wr']}%",
            "1Y_Short_WR": f"{m_1y['short_wr']}%",
            "4Y_Trades": m_4y["trades"],
            "4Y_WR": f"{m_4y['wr']}%",
            "4Y_PF": m_4y["pf"],
            "4Y_Net_R": m_4y["net_r"],
            "4Y_Net_Pips": m_4y["net_pips"],
            "4Y_Max_DD": m_4y["max_dd_r"],
            "4Y_Exp": m_4y["exp_r"]
        })
        print(f"-> Evaluated {name:50s} | 1Y Trades: {m_1y['trades']:3d} | 1Y WR: {m_1y['wr']:4.1f}% | 1Y PF: {m_1y['pf']:4.2f} | 1Y Net R: {m_1y['net_r']:+6.1f}R | 1Y Max DD: {m_1y['max_dd_r']:4.1f}R")
        
    df_res = pd.DataFrame(results)
    df_res.to_csv(OUT_CSV, index=False)
    print(f"\n[Done] Results successfully exported to {OUT_CSV}")

if __name__ == "__main__":
    main()
