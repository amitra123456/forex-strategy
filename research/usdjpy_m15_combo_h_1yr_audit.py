"""
RESEARCH: USD/JPY M15 Combo H (Grand Champion) 1-Year Holdout Audit (Oct 1, 2025 - Oct 1, 2026)
Settings:
  - Macro Pullback Regimes: Combo 1 & Combo 2
  - Trigger: 1st Bull 15m Candle Reversal
  - Execution: Buy Limit Order (-5 pips below signal close, valid 16 bars / 4 hours)
  - Primary Overlays:
      * M1 Directional Momentum: P(M1) >= 0.55
      * SM1 Swing Price Action: P(SM1) >= 0.50
  - Shields:
      * London WMR Fix Shield: Ban BUY 14:00 - 16:45 UTC
      * Friday De-Risk Shield: Ban BUY Friday >= 12:00 UTC
  - Risk Boundaries: Fixed SL = 35 pips | Fixed TP = 120 pips (R:R 1:3.43)
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import joblib
import pickle
import numpy as np
import pandas as pd
import lightgbm as lgb
import warnings
warnings.filterwarnings("ignore")

from research.usdjpy_mtf_trend_model import build_mtf_features

def run_combo_h_1yr_audit():
    print("=" * 115)
    print("🏆 RESEARCH: USD/JPY M15 COMBO H (GRAND CHAMPION) - 1-YEAR DEEP AUDIT")
    print("   Holdout Period: October 1, 2025 - October 1, 2026 (24,821 M15 bars)")
    print("=" * 115)

    df = build_mtf_features()

    macro_features = [
        "us_10y", "us_2y", "us10y_diff_1d", "us2y_diff_1d", "yield_curve_2_10", "yield_curve_diff_1d",
        "vix", "vix_diff_1d", "dxy", "dxy_diff_1d", "sofr_12m", "us_surprise",
        "jpy_broad_ret_4b", "dxy_ex_jpy_ret_4b", "usd_vs_jpy_driver",
        "mins_to_tokyo_fix", "gotobi_day", "dist_to_zone", "zone_regime"
    ]
    d1_features = macro_features + [
        "dist_d1_ema50_atr", "dist_d1_ema200_atr", "d1_ema_spread_20_50", "d1_ema_spread_50_200",
        "d1_rsi14", "d1_macd_hist", "d1_ret_5d", "d1_ret_20d",
        "dist_h4_ema50_atr", "h4_macd_hist"
    ]
    h4_features = macro_features + [
        "dist_h4_ema50_atr", "dist_h4_ema200_atr", "h4_ema_spread_20_50",
        "h4_rsi14", "h4_macd_hist", "h4_ret_6b",
        "dist_d1_ema50_atr", "d1_rsi14",
        "dist_h1_ema50_atr", "h1_macd_hist"
    ]
    h1_features = macro_features + [
        "dist_h1_ema50_atr", "dist_h1_ema200_atr", "h1_ema_spread_20_50",
        "h1_rsi14", "h1_macd_hist", "h1_ret_4b",
        "dist_h4_ema50_atr", "h4_rsi14",
        "dist_ema200_atr", "rsi_14", "atr_ratio"
    ]
    m15_features = macro_features + [
        "dist_ema20_atr", "dist_ema50_atr", "dist_ema200_atr", "ema_spread_20_50",
        "rsi_14", "atr_ratio", "candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_loc",
        "ret_1", "ret_3", "ret_5", "ret_8",
        "dist_h1_ema50_atr", "h1_rsi14", "h1_macd_hist",
        "dist_h4_ema50_atr"
    ]
    df["target_m15"] = (df["close"].shift(-8) > df["close"]).astype(int)

    split_date = "2025-10-01"
    train_mask = (df["time"] < split_date) & df["target_d1"].notna() & df["target_m15"].notna() & df["d1_ema200"].notna()
    test_mask = (df["time"] >= split_date) & (df["time"] <= "2026-10-01") & df["target_d1"].notna() & df["target_m15"].notna()

    train_df = df[train_mask].copy().reset_index(drop=True)
    test_df = df[test_mask].copy().reset_index(drop=True)

    print("\n[Phase 1] Training Multi-Timeframe Classifiers on Pre-2025 Data...")
    clf_d1 = lgb.LGBMClassifier(n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1).fit(train_df[d1_features].values, train_df["target_d1"].values)
    clf_h4 = lgb.LGBMClassifier(n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1).fit(train_df[h4_features].values, train_df["target_h4"].values)
    clf_h1 = lgb.LGBMClassifier(n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1).fit(train_df[h1_features].values, train_df["target_h1"].values)
    clf_m15 = lgb.LGBMClassifier(n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1).fit(train_df[m15_features].values, train_df["target_m15"].values)

    test_df["p_d1"] = clf_d1.predict_proba(test_df[d1_features].values)[:, 1]
    test_df["p_h4"] = clf_h4.predict_proba(test_df[h4_features].values)[:, 1]
    test_df["p_h1"] = clf_h1.predict_proba(test_df[h1_features].values)[:, 1]
    test_df["p_m15"] = clf_m15.predict_proba(test_df[m15_features].values)[:, 1]

    test_df["d1_dir"] = np.where(test_df["p_d1"] >= 0.50, "BULL", "BEAR")
    test_df["h4_dir"] = np.where(test_df["p_h4"] >= 0.50, "BULL", "BEAR")
    test_df["h1_dir"] = np.where(test_df["p_h1"] >= 0.50, "BULL", "BEAR")
    test_df["m15_dir"] = np.where(test_df["p_m15"] >= 0.50, "BULL", "BEAR")
    test_df["state_4way"] = test_df["d1_dir"] + "_" + test_df["h4_dir"] + "_" + test_df["h1_dir"] + "_" + test_df["m15_dir"]
    test_df["prev_state"] = test_df["state_4way"].shift(1)

    # Load M1 and SM1 models
    print("\n[Phase 2] Loading M1 & SM1 Models for Overlay Filtering...")
    m1_dict = joblib.load("models/live/USDJPY_M1.joblib")
    sm1_long = joblib.load("models/live/USDJPY_SM1_LONG.pkl")
    with open("models/live/USDJPY_SM1_config.pkl", "rb") as f:
        sm1_cfg = pickle.load(f)

    test_df["p_m1"] = m1_dict["model"].predict_proba(test_df[m1_dict["feature_cols"]].values)[:, 1]
    test_df["p_sm1"] = sm1_long.predict_proba(test_df[sm1_cfg["features"]].values)[:, 1]

    # Session Shields
    test_df["hour"] = test_df["time"].dt.hour
    test_df["minute"] = test_df["time"].dt.minute
    test_df["weekday"] = test_df["time"].dt.weekday
    test_df["shield_london_fix"] = (test_df["hour"] == 14) | (test_df["hour"] == 15) | ((test_df["hour"] == 16) & (test_df["minute"] < 45))
    test_df["shield_friday"] = (test_df["weekday"] == 4) & (test_df["hour"] >= 12)

    # Overlay Filter Mask
    test_df["pass_combo_h"] = (
        (test_df["p_m1"] >= 0.55) &
        (test_df["p_sm1"] >= 0.50) &
        (~test_df["shield_london_fix"]) &
        (~test_df["shield_friday"])
    )

    N = len(test_df)
    times = test_df["time"].values
    opens = test_df["open"].values
    highs = test_df["high"].values
    lows = test_df["low"].values
    closes = test_df["close"].values
    prev_states = test_df["prev_state"].values
    states = test_df["state_4way"].values
    pass_filter = test_df["pass_combo_h"].values

    combos = [
        ("Combo 1 (Trend Dip)", "BULL_BULL_BULL_BEAR", "BULL_BULL_BULL_BULL"),
        ("Combo 2 (Deep H1 Dip)", "BULL_BULL_BEAR_BEAR", "BULL_BULL_BEAR_BULL")
    ]

    raw_signals = []
    for combo_name, from_st, to_st in combos:
        indices = [i for i in range(N - 1) if prev_states[i] == from_st and states[i] == to_st]
        for idx in indices:
            raw_signals.append((idx, combo_name))
    raw_signals = sorted(raw_signals, key=lambda x: x[0])

    print(f"\n[Phase 3] Total 1st Bull Candle Signals in Holdout Year: {len(raw_signals)}")

    # Simulation with -5 pip Limit Order (valid 16 bars / 4 hours)
    offset_pips = 5.0
    max_wait_bars = 16
    sl_pips = 35.0
    tp_pips = 120.0
    max_hold = 96

    trades = []
    last_exit_idx = -1
    vetoed_count = 0
    missed_limit_count = 0

    for sig_idx, c_name in raw_signals:
        if sig_idx <= last_exit_idx:
            continue

        # Check Combo H Overlay Gate
        if not pass_filter[sig_idx]:
            vetoed_count += 1
            continue

        signal_close = closes[sig_idx]
        limit_price = signal_close - (offset_pips / 100.0)

        # Check limit fill within max_wait_bars
        fill_idx = None
        for j in range(sig_idx + 1, min(sig_idx + 1 + max_wait_bars, N)):
            if lows[j] <= limit_price:
                fill_idx = j
                break
            if highs[j] >= signal_close + (40.0 / 100.0):
                break

        if fill_idx is None:
            missed_limit_count += 1
            continue

        entry_p = limit_price
        sl_p = entry_p - (sl_pips / 100.0)
        tp_p = entry_p + (tp_pips / 100.0)

        exit_p = None
        reason = None
        exit_idx = None

        for k in range(fill_idx, min(fill_idx + max_hold, N)):
            h = highs[k]; l = lows[k]
            if l <= sl_p and h >= tp_p:
                exit_p = sl_p; reason = "SL"; exit_idx = k; break
            elif l <= sl_p:
                exit_p = sl_p; reason = "SL"; exit_idx = k; break
            elif h >= tp_p:
                exit_p = tp_p; reason = "TP"; exit_idx = k; break

        if exit_p is None:
            exit_idx = min(fill_idx + max_hold - 1, N - 1)
            exit_p = closes[exit_idx]; reason = "EXPIRY"

        pnl = (exit_p - entry_p) * 100.0
        trade_lows = lows[fill_idx:exit_idx+1]
        pullback_after_fill = max(0.0, (entry_p - np.min(trade_lows)) * 100.0)

        trades.append({
            "sig_time": pd.to_datetime(times[sig_idx]),
            "fill_time": pd.to_datetime(times[fill_idx]),
            "exit_time": pd.to_datetime(times[exit_idx]),
            "combo": c_name,
            "entry_price": entry_p,
            "exit_price": exit_p,
            "pnl_pips": pnl,
            "reason": reason,
            "pullback_pips": pullback_after_fill,
            "bars_held": exit_idx - fill_idx + 1,
            "p_m1": test_df["p_m1"].iloc[sig_idx],
            "p_sm1": test_df["p_sm1"].iloc[sig_idx]
        })

        last_exit_idx = exit_idx

    tdf = pd.DataFrame(trades)
    print(f"   • Vetoed by Combo H Overlay : {vetoed_count} signals (Bad/Weak Signals Filtered)")
    print(f"   • Missed by Limit Order (-5p): {missed_limit_count} signals")
    print(f"   • Successfully Filled Trades: {len(tdf)} trades")

    # Metrics
    wins = tdf[tdf["pnl_pips"] > 0]
    losses = tdf[tdf["pnl_pips"] < 0]
    n_trades = len(tdf)
    win_rate = len(wins) / n_trades * 100
    tot_pnl = tdf["pnl_pips"].sum()
    gp = wins["pnl_pips"].sum()
    gl = abs(losses["pnl_pips"].sum())
    pf = gp / gl if gl > 0 else np.nan
    equity = tdf["pnl_pips"].cumsum()
    max_dd = (equity - equity.cummax()).min()

    print("\n" + "=" * 115)
    print("🏆 USD/JPY M15 COMBO H (GRAND CHAMPION) - 1-YEAR HOLDOUT METRICS (2025-2026)")
    print("=" * 115)
    print(f"   • Total Trades Executed : {n_trades} trades")
    print(f"   • Winning Trades        : {len(wins)} ({win_rate:.1f}%)")
    print(f"   • Losing Trades         : {len(losses)} ({100-win_rate:.1f}%)")
    print(f"   • Total Net Return      : {tot_pnl:+.1f} pips")
    print(f"   • Profit Factor         : {pf:.2f}")
    print(f"   • Maximum Drawdown      : {max_dd:.1f} pips")
    print(f"   • Average Trade PnL     : {tot_pnl/n_trades:+.1f} pips / trade")
    print(f"   • Risk:Reward Ratio     : 1:{tp_pips/sl_pips:.2f}")
    print(f"   • Average Pullback After Fill (Winners): {wins['pullback_pips'].mean():.2f} pips")
    print(f"   • Average Trade Duration: {tdf['bars_held'].mean():.1f} bars ({tdf['bars_held'].mean()*15/60:.1f} hours)")

    # Monthly Breakdown
    tdf["month"] = tdf["fill_time"].dt.to_period("M").astype(str)
    print("\n" + "=" * 115)
    print("📅 MONTH-BY-MONTH BREAKDOWN (OCT 2025 - OCT 2026)")
    print("=" * 115)
    print(f"{'Month':<10} | {'Trades':<7} | {'Wins':<6} | {'Losses':<7} | {'Win%':<7} | {'Net Pips':<11} | {'Profit Factor':<14} | {'Monthly Return'}")
    print("-" * 95)

    for m_str, grp in tdf.groupby("month"):
        m_wins = grp[grp["pnl_pips"] > 0]
        m_losses = grp[grp["pnl_pips"] < 0]
        m_pnl = grp["pnl_pips"].sum()
        m_wr = len(m_wins) / len(grp) * 100
        m_gp = m_wins["pnl_pips"].sum()
        m_gl = abs(m_losses["pnl_pips"].sum())
        m_pf = m_gp / m_gl if m_gl > 0 else np.nan
        bar_visual = "🟩" * int(max(0, m_pnl // 50)) if m_pnl > 0 else "🟥" * int(abs(m_pnl) // 35)
        print(f"{m_str:<10} | {len(grp):<7d} | {len(m_wins):<6d} | {len(m_losses):<7d} | {m_wr:>5.1f}% | {m_pnl:>+9.1f}p | {m_pf:>13.2f} | {bar_visual}")

    # Complete Trade-by-Trade Log
    print("\n" + "=" * 115)
    print("📝 COMPLETE TRADE-BY-TRADE EXECUTION LOG (ALL TRADES IN LAST 1 YEAR)")
    print("=" * 115)
    print(f"{'#':<3} | {'Entry Date & Time':<17} | {'Exit Date & Time':<17} | {'Combo':<20} | {'Fill Price':<10} | {'Exit Price':<10} | {'Result':<6} | {'PnL (pips)':<10} | {'Pullback':<9} | {'P(M1)':<6} | {'P(SM1)'}")
    print("-" * 135)

    for idx, row in tdf.iterrows():
        res_str = "WIN 🎯" if row["pnl_pips"] > 0 else "LOSS 🛑"
        print(f"{idx+1:<3d} | {str(row['fill_time'])[:16]:<17} | {str(row['exit_time'])[:16]:<17} | {row['combo']:<20} | {row['entry_price']:<10.3f} | {row['exit_price']:<10.3f} | {res_str:<6} | {row['pnl_pips']:>+8.1f}p | {row['pullback_pips']:>6.1f}p   | {row['p_m1']:>5.2f}  | {row['p_sm1']:>5.2f}")

if __name__ == "__main__":
    run_combo_h_1yr_audit()
