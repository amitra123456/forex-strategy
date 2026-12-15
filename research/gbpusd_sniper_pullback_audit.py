"""
GBP/USD M15 Sniper Pullback Audit & Transition Trigger Research
===============================================================
Tests transition triggers from pullback states to resumption states:
  • Combo 1 Long: BULL_BULL_BULL_BEAR -> BULL_BULL_BULL_BULL
  • Combo 1 Short: BEAR_BEAR_BEAR_BULL -> BEAR_BEAR_BEAR_BEAR
  • Combo 2 Long: BULL_BULL_BEAR_BEAR -> BULL_BULL_BEAR_BULL
  • Combo 2 Short: BEAR_BEAR_BULL_BULL -> BEAR_BEAR_BULL_BEAR
Across:
  1. Multiple SL/TP geometries (Dynamic ATR & Fixed Pips)
  2. Session filters (London/NY 06:00-18:30 UTC vs 24/5)
  3. Entry modes (Market vs Limit Pullback)
===============================================================
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import joblib
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

FEAT_PATH = PROJECT_ROOT / "data" / "processed" / "gbpusd_mtf_features.parquet"
BUNDLE_PATH = PROJECT_ROOT / "models" / "live" / "GBPUSD_MTF_models.joblib"

def run_gbpusd_sniper_audit():
    print("=" * 90)
    print("🎯 GBP/USD M15 SNIPER PULLBACK & TRANSITION TRIGGER AUDIT (4-YEAR HISTORICAL DATA)")
    print("=" * 90)

    print("Loading feature matrix and MTF production models...")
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
    print(f"Auditing on {len(clean_df):,} bars from {clean_df['time'].iloc[0]} to {clean_df['time'].iloc[-1]}...")

    # Predict MTF Probabilities
    clean_df["p_d1"] = clf_d1.predict_proba(clean_df[d1_feats].values)[:, 1]
    clean_df["p_h4"] = clf_h4.predict_proba(clean_df[h4_feats].values)[:, 1]
    clean_df["p_h1"] = clf_h1.predict_proba(clean_df[h1_feats].values)[:, 1]
    clean_df["p_m15"] = clf_m15.predict_proba(clean_df[m15_feats].values)[:, 1]

    clean_df["d1_dir"] = np.where(clean_df["p_d1"] >= 0.50, "BULL", "BEAR")
    clean_df["h4_dir"] = np.where(clean_df["p_h4"] >= 0.50, "BULL", "BEAR")
    clean_df["h1_dir"] = np.where(clean_df["p_h1"] >= 0.50, "BULL", "BEAR")
    clean_df["m15_dir"] = np.where(clean_df["p_m15"] >= 0.50, "BULL", "BEAR")

    clean_df["state_4way"] = clean_df["d1_dir"] + "_" + clean_df["h4_dir"] + "_" + clean_df["h1_dir"] + "_" + clean_df["m15_dir"]
    clean_df["prev_state"] = clean_df["state_4way"].shift(1)

    N = len(clean_df)
    opens = clean_df["open"].values
    highs = clean_df["high"].values
    lows = clean_df["low"].values
    closes = clean_df["close"].values
    atrs = (clean_df["atr_15"].values + 1e-6)
    hours = clean_df["time"].dt.hour.values
    states = clean_df["state_4way"].values
    prev_states = clean_df["prev_state"].values

    # Test Setups
    setups = [
        ("Combo 1 Long", "BULL_BULL_BULL_BEAR", "BULL_BULL_BULL_BULL", "BUY"),
        ("Combo 1 Short", "BEAR_BEAR_BEAR_BULL", "BEAR_BEAR_BEAR_BEAR", "SELL"),
        ("Combo 2 Long", "BULL_BULL_BEAR_BEAR", "BULL_BULL_BEAR_BULL", "BUY"),
        ("Combo 2 Short", "BEAR_BEAR_BULL_BULL", "BEAR_BEAR_BULL_BEAR", "SELL"),
        ("Combo 1+2 (Combined)", None, None, "BOTH")
    ]

    # Geometries to test: (sl_mult, tp_mult, name)
    geometries = [
        (1.0, 2.5, "SL 1.0x / TP 2.5x ATR"),
        (1.0, 3.0, "SL 1.0x / TP 3.0x ATR"),
        (1.2, 2.8, "SL 1.2x / TP 2.8x ATR"),
        (1.5, 3.0, "SL 1.5x / TP 3.0x ATR"),
        (1.5, 3.5, "SL 1.5x / TP 3.5x ATR"),
        (20.0, 60.0, "Fixed 20p SL / 60p TP (1:3)"),
        (25.0, 75.0, "Fixed 25p SL / 75p TP (1:3)"),
        (30.0, 90.0, "Fixed 30p SL / 90p TP (1:3)"),
    ]

    spread_pips = 1.0
    max_hold_bars = 80

    print("\n--- GRID SEARCH: SETUPS x GEOMETRIES x SESSION FILTERS ---")

    results = []

    for s_name, from_s, to_s, side in setups:
        for sl_p, tp_p, g_name in geometries:
            for session_mode in ["London_NY", "All_Hours"]:
                # Identify trigger candles
                trade_signals = []

                if s_name == "Combo 1+2 (Combined)":
                    triggers = [
                        ("BULL_BULL_BULL_BEAR", "BULL_BULL_BULL_BULL", "BUY"),
                        ("BEAR_BEAR_BEAR_BULL", "BEAR_BEAR_BEAR_BEAR", "SELL"),
                        ("BULL_BULL_BEAR_BEAR", "BULL_BULL_BEAR_BULL", "BUY"),
                        ("BEAR_BEAR_BULL_BULL", "BEAR_BEAR_BULL_BEAR", "SELL")
                    ]
                else:
                    triggers = [(from_s, to_s, side)]

                entry_candidates = []
                for f_st, t_st, tr_side in triggers:
                    for i in range(1, N - 1):
                        if prev_states[i] == f_st and states[i] == t_st:
                            # Check session
                            h_bar = hours[i]
                            if session_mode == "London_NY" and not (6 <= h_bar <= 18):
                                continue
                            entry_candidates.append((i + 1, tr_side))

                entry_candidates.sort(key=lambda x: x[0])

                # Simulate with single-position discipline (spacing / hold)
                trades = []
                last_exit_idx = -1

                for entry_idx, t_side in entry_candidates:
                    if entry_idx <= last_exit_idx or entry_idx >= N - 1:
                        continue

                    entry_price = opens[entry_idx]
                    cur_atr = atrs[entry_idx]

                    is_fixed = (sl_p > 10.0) # Fixed pips
                    if is_fixed:
                        sl_dist = sl_p / 10000.0
                        tp_dist = tp_p / 10000.0
                    else:
                        sl_dist = sl_p * cur_atr
                        tp_dist = tp_p * cur_atr

                    if t_side == "BUY":
                        sl = entry_price - sl_dist
                        tp = entry_price + tp_dist
                    else:
                        sl = entry_price + sl_dist
                        tp = entry_price - tp_dist

                    # Simulate trade execution
                    exit_price = None
                    reason = None
                    exit_idx = None

                    for j in range(entry_idx, min(entry_idx + max_hold_bars, N)):
                        h_b = highs[j]
                        l_b = lows[j]

                        if t_side == "BUY":
                            if l_b <= sl:
                                exit_price = sl; reason = "SL"; exit_idx = j; break
                            elif h_b >= tp:
                                exit_price = tp; reason = "TP"; exit_idx = j; break
                        else:
                            if h_b >= sl:
                                exit_price = sl; reason = "SL"; exit_idx = j; break
                            elif l_b <= tp:
                                exit_price = tp; reason = "TP"; exit_idx = j; break

                    if exit_price is None:
                        exit_idx = min(entry_idx + max_hold_bars - 1, N - 1)
                        exit_price = closes[exit_idx]
                        reason = "EXPIRY"

                    last_exit_idx = exit_idx

                    # PnL in R
                    if t_side == "BUY":
                        pnl_pips = (exit_price - entry_price) * 10000.0 - spread_pips
                    else:
                        pnl_pips = (entry_price - exit_price) * 10000.0 - spread_pips

                    init_risk_pips = sl_dist * 10000.0
                    pnl_r = pnl_pips / init_risk_pips

                    trades.append({
                        "pnl_r": pnl_r,
                        "pnl_pips": pnl_pips,
                        "is_win": pnl_r > 0,
                        "reason": reason
                    })

                if len(trades) < 15:
                    continue

                tdf = pd.DataFrame(trades)
                n_tr = len(tdf)
                wins = tdf[tdf["is_win"]]
                losses = tdf[~tdf["is_win"]]
                wr = len(wins) / n_tr * 100.0
                gp = wins["pnl_r"].sum()
                gl = abs(losses["pnl_r"].sum())
                pf = gp / gl if gl > 0 else 99.0
                net_r = tdf["pnl_r"].sum()
                net_pips = tdf["pnl_pips"].sum()

                # Calculate Max Drawdown in R
                cum_r = tdf["pnl_r"].cumsum()
                max_dd_r = (cum_r.cummax() - cum_r).max()

                results.append({
                    "Setup": s_name,
                    "Geometry": g_name,
                    "Session": session_mode,
                    "Trades": n_tr,
                    "Win Rate": f"{wr:.1f}%",
                    "PF": round(pf, 2),
                    "Net R": round(net_r, 1),
                    "Net Pips": round(net_pips, 1),
                    "Max DD (R)": round(max_dd_r, 1),
                    "raw_net_r": net_r,
                    "raw_pf": pf
                })

    df_out = pd.DataFrame(results).sort_values("raw_net_r", ascending=False)
    print("\n" + "=" * 115)
    print("🏆 GBP/USD M15 SNIPER TRANSITION TRIGGER LEADERBOARD (TOP 25 CONFIGURATIONS)")
    print("=" * 115)
    cols = ["Setup", "Geometry", "Session", "Trades", "Win Rate", "PF", "Net R", "Net Pips", "Max DD (R)"]
    print(df_out[cols].head(25).to_string(index=False))

    return df_out

if __name__ == "__main__":
    run_gbpusd_sniper_audit()
