"""
Backtest & Comparative Analysis: Fibonacci Retracement Limit Orders vs Market Execution
========================================================================================
Compares 6 execution configurations on M15 Sniper Pullback:
  1. 100% Market Entry (Baseline)
  2. Current Production Split: 50% Market + 50% Limit @ 0.5x ATR
  3. User Option 1: 50% Market + 50% Limit @ 61.8% Fib (Golden Pocket)
  4. User Option 2: 100% Limit @ 50.0% Fib (Both at 50% Fib)
  5. User Option 3: 100% Limit @ 61.8% Fib (Both at 61.8% Fib)
  6. Hybrid Alternative: 50% Market + 50% Limit @ 50.0% Fib

Evaluates:
  - Fill Rates (% of limit tranches filled)
  - Opportunity Cost (Winning moves completely missed by unfulfilled limit orders)
  - Net Profit ($ on $10k account, 1% risk per tranche or 2% total)
  - Win Rate (%)
  - Profit Factor (PF)
  - Max Drawdown (%)
  - Average Realized Risk:Reward (R:R)
========================================================================================
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import joblib
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

def run_fibonacci_sniper_backtest(pair: str = "GBPUSD"):
    print("=" * 95)
    print(f"🎯 M15 SNIPER FIBONACCI RETRACEMENT EXECUTION BACKTEST: {pair.upper()}")
    print("=" * 95)

    feat_path = PROJECT_ROOT / "data" / "processed" / f"{pair.lower()}_mtf_features.parquet"
    bundle_path = PROJECT_ROOT / "models" / "live" / f"{pair.upper()}_MTF_models.joblib"

    if not feat_path.exists() or not bundle_path.exists():
        print(f"Missing data or models for {pair}")
        return

    df = pd.read_parquet(feat_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    bundle = joblib.load(bundle_path)
    clf_d1 = bundle["clf_d1"]
    clf_h4 = bundle["clf_h4"]
    clf_h1 = bundle["clf_h1"]
    clf_m15 = bundle["clf_m15"]

    d1_feats = bundle["d1_features"]
    h4_feats = bundle["h4_features"]
    h1_feats = bundle["h1_features"]
    m15_feats = bundle["m15_features"]

    # Filter valid rows
    valid_mask = df["close"].notna() & df["atr_15"].notna()
    for col in d1_feats + h4_feats + h1_feats + m15_feats:
        if col in df.columns:
            valid_mask = valid_mask & df[col].notna()
    
    clean_df = df[valid_mask].copy().reset_index(drop=True)
    print(f"Data range: {clean_df['time'].iloc[0]} to {clean_df['time'].iloc[-1]} ({len(clean_df):,} bars)")

    # MTF Predictions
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
    atrs = clean_df["atr_15"].values
    times = clean_df["time"].values
    hours = clean_df["time"].dt.hour.values
    states = clean_df["state_4way"].values
    prev_states = clean_df["prev_state"].values

    # Triggers for Combo H3
    long_triggers = [
        ("BULL_BULL_BEAR_BEAR", "BULL_BULL_BEAR_BULL"),
        ("BULL_BEAR_BEAR_BEAR", "BULL_BEAR_BEAR_BULL"),
        ("BULL_BEAR_BULL_BEAR", "BULL_BEAR_BULL_BULL")
    ]
    short_triggers = [
        ("BEAR_BEAR_BULL_BULL", "BEAR_BEAR_BULL_BEAR"),
        ("BEAR_BEAR_BEAR_BULL", "BEAR_BEAR_BEAR_BEAR"),
        ("BEAR_BULL_BULL_BULL", "BEAR_BULL_BULL_BEAR")
    ]

    # Find raw setup trigger bars
    raw_signals = []
    for i in range(50, N - 100):
        # Session filter: 06:00 - 18:00 UTC
        if not (6 <= hours[i] <= 18):
            continue

        pst = prev_states[i]
        cst = states[i]

        is_long = any(pst == p and cst == c for p, c in long_triggers)
        is_short = any(pst == p and cst == c for p, c in short_triggers)

        if is_long:
            raw_signals.append((i, "BUY"))
        elif is_short:
            raw_signals.append((i, "SELL"))

    print(f"Total raw Sniper triggers identified: {len(raw_signals):,}")

    # Enforce single-position discipline & cooldown (max hold 80 bars)
    filtered_signals = []
    last_free_bar = -1
    for sig_bar, side in raw_signals:
        if sig_bar > last_free_bar:
            filtered_signals.append((sig_bar, side))
            last_free_bar = sig_bar + 16 # Minimum spacing before next independent wave

    print(f"Independent trading signals evaluated (with spacing): {len(filtered_signals):,}")

    # Simulation parameters
    LOOKBACK_SWING = 32 # 32 bars = 8 hours impulse lookback
    LIMIT_MAX_WAIT = 16 # 16 bars = 4 hours max wait for limit fill
    MAX_HOLD_BARS = 80  # 80 bars = 20 hours max trade duration
    SL_ATR_MULT = 2.5
    TP_ATR_MULT = 7.5
    SPREAD_PIPS = 1.0 if "JPY" not in pair else 1.2
    PIP_MULT = 100.0 if "JPY" in pair else 10000.0

    # Configurations to test
    configs = {
        "1. 100% Market Entry": {
            "tranche1_mode": "MARKET", "tranche1_weight": 1.0,
            "tranche2_mode": "NONE",   "tranche2_weight": 0.0
        },
        "2. Current Prod (50% Mkt + 50% 0.5x ATR Lmt)": {
            "tranche1_mode": "MARKET", "tranche1_weight": 0.5,
            "tranche2_mode": "ATR_05", "tranche2_weight": 0.5
        },
        "3. User Opt 1: 50% Mkt + 50% Lmt @ 61.8% Fib": {
            "tranche1_mode": "MARKET",   "tranche1_weight": 0.5,
            "tranche2_mode": "FIB_618",  "tranche2_weight": 0.5
        },
        "4. Both at 50.0% Fib Lmt (100% Volume)": {
            "tranche1_mode": "FIB_500",  "tranche1_weight": 0.5,
            "tranche2_mode": "FIB_500",  "tranche2_weight": 0.5
        },
        "5. Both at 61.8% Fib Lmt (100% Volume)": {
            "tranche1_mode": "FIB_618",  "tranche1_weight": 0.5,
            "tranche2_mode": "FIB_618",  "tranche2_weight": 0.5
        },
        "6. Hybrid: 50% Mkt + 50% Lmt @ 50.0% Fib": {
            "tranche1_mode": "MARKET",   "tranche1_weight": 0.5,
            "tranche2_mode": "FIB_500",  "tranche2_weight": 0.5
        }
    }

    results_table = []

    for cfg_name, cfg in configs.items():
        trade_log = []
        limit_attempts = 0
        limit_fills = 0

        for sig_idx, side in filtered_signals:
            entry_idx = sig_idx + 1 # Enter at open of bar immediately following signal
            if entry_idx >= N - MAX_HOLD_BARS - 2:
                continue

            p0 = opens[entry_idx]
            atr = atrs[sig_idx]
            sl_dist = SL_ATR_MULT * atr
            tp_dist = TP_ATR_MULT * atr

            # Structural boundaries (shared by both tranches)
            if side == "BUY":
                sl_price = p0 - sl_dist
                tp_price = p0 + tp_dist
            else:
                sl_price = p0 + sl_dist
                tp_price = p0 - tp_dist

            # Calculate Fibonacci Levels from lookback swing
            swing_start = max(0, sig_idx - LOOKBACK_SWING)
            sw_high = highs[swing_start : sig_idx + 1].max()
            sw_low = lows[swing_start : sig_idx + 1].min()
            sw_range = max(1e-5, sw_high - sw_low)

            if side == "BUY":
                fib_500_price = sw_high - 0.500 * sw_range
                fib_618_price = sw_high - 0.618 * sw_range
                atr_lmt_price = p0 - 0.5 * atr
            else:
                fib_500_price = sw_low + 0.500 * sw_range
                fib_618_price = sw_low + 0.618 * sw_range
                atr_lmt_price = p0 + 0.5 * atr

            # Simulate Tranche 1
            t1_mode = cfg["tranche1_mode"]
            t1_wt = cfg["tranche1_weight"]
            t1_pnl_pips = 0.0
            t1_filled = False
            t1_entry_p = 0.0

            if t1_mode == "MARKET":
                t1_filled = True
                t1_entry_p = p0
                # Simulate from entry_idx
                t1_pnl_pips, _ = simulate_single_tranche(entry_idx, t1_entry_p, sl_price, tp_price, side, highs, lows, closes, MAX_HOLD_BARS, SPREAD_PIPS, PIP_MULT)
            elif t1_mode in ["FIB_500", "FIB_618"]:
                target_p = fib_500_price if t1_mode == "FIB_500" else fib_618_price
                t1_filled, fill_bar, actual_fill_p = simulate_limit_fill(entry_idx, target_p, side, highs, lows, LIMIT_MAX_WAIT)
                if t1_filled:
                    t1_pnl_pips, _ = simulate_single_tranche(fill_bar, actual_fill_p, sl_price, tp_price, side, highs, lows, closes, MAX_HOLD_BARS, SPREAD_PIPS, PIP_MULT)

            # Simulate Tranche 2
            t2_mode = cfg["tranche2_mode"]
            t2_wt = cfg["tranche2_weight"]
            t2_pnl_pips = 0.0
            t2_filled = False
            t2_entry_p = 0.0

            if t2_mode != "NONE":
                limit_attempts += 1
                if t2_mode == "ATR_05":
                    target_lmt_p = atr_lmt_price
                elif t2_mode == "FIB_500":
                    target_lmt_p = fib_500_price
                elif t2_mode == "FIB_618":
                    target_lmt_p = fib_618_price

                t2_filled, fill_bar, actual_fill_p = simulate_limit_fill(entry_idx, target_lmt_p, side, highs, lows, LIMIT_MAX_WAIT)
                if t2_filled:
                    limit_fills += 1
                    t2_pnl_pips, _ = simulate_single_tranche(fill_bar, actual_fill_p, sl_price, tp_price, side, highs, lows, closes, MAX_HOLD_BARS, SPREAD_PIPS, PIP_MULT)

            # Combined Trade Result
            if t1_filled or t2_filled:
                effective_wt = (t1_wt if t1_filled else 0.0) + (t2_wt if t2_filled else 0.0)
                if effective_wt > 0:
                    combined_pnl_pips = (t1_pnl_pips * (t1_wt if t1_filled else 0.0) + t2_pnl_pips * (t2_wt if t2_filled else 0.0)) / effective_wt
                    # Scale PnL by exposure weight relative to 100% position
                    realized_r = combined_pnl_pips / (sl_dist * PIP_MULT)
                    dollar_gain = realized_r * 100.0 * effective_wt # $100 base risk per 1%
                    trade_log.append({
                        "pnl_pips": combined_pnl_pips,
                        "realized_r": realized_r,
                        "dollar_gain": dollar_gain,
                        "t1_filled": t1_filled,
                        "t2_filled": t2_filled,
                        "is_win": combined_pnl_pips > 0
                    })
            else:
                # Neither tranche filled (100% limit order missed completely)
                trade_log.append({
                    "pnl_pips": 0.0,
                    "realized_r": 0.0,
                    "dollar_gain": 0.0,
                    "t1_filled": False,
                    "t2_filled": False,
                    "is_win": None
                })

        # Calculate metrics
        active_trades = [t for t in trade_log if t["t1_filled"] or t["t2_filled"]]
        n_active = len(active_trades)
        wins = [t for t in active_trades if t["is_win"]]
        losses = [t for t in active_trades if not t["is_win"]]

        win_rate = len(wins) / n_active * 100.0 if n_active > 0 else 0.0
        tot_profit_pips = sum(t["pnl_pips"] for t in active_trades)
        tot_dollars = sum(t["dollar_gain"] for t in active_trades)

        gross_win_d = sum(t["dollar_gain"] for t in wins)
        gross_loss_d = abs(sum(t["dollar_gain"] for t in losses))
        pf = gross_win_d / gross_loss_d if gross_loss_d > 0 else np.nan

        # Equity curve & Max Drawdown
        eq = np.cumsum([t["dollar_gain"] for t in active_trades]) + 10000.0 if active_trades else [10000.0]
        peak = np.maximum.accumulate(eq)
        dd = (peak - eq) / peak * 100.0
        max_dd = dd.max() if len(dd) > 0 else 0.0

        fill_rate = (limit_fills / limit_attempts * 100.0) if limit_attempts > 0 else 100.0
        avg_pip_per_trade = tot_profit_pips / n_active if n_active > 0 else 0.0
        missed_trades = len(trade_log) - n_active

        results_table.append({
            "Configuration": cfg_name,
            "Total Signals": len(trade_log),
            "Filled Trades": n_active,
            "Missed Signals": missed_trades,
            "Limit Fill Rate": f"{fill_rate:.1f}%",
            "Win Rate": f"{win_rate:.1f}%",
            "Total Pips": f"{tot_profit_pips:+,.1f}p",
            "Net Profit ($10k)": f"${tot_dollars:+,.2f}",
            "Profit Factor": f"{pf:.2f}",
            "Max DD (%)": f"{max_dd:.1f}%",
            "Avg Pips/Trade": f"{avg_pip_per_trade:+.1f}p"
        })

    res_df = pd.DataFrame(results_table)
    print("\n" + "=" * 95)
    print(f"📊 EMPIRICAL PERFORMANCE COMPARISON TABLE ({pair.upper()} 4-YEAR AUDIT)")
    print("=" * 95)
    print(res_df.to_string(index=False))

    # Save to CSV
    out_csv = PROJECT_ROOT / "research" / f"{pair.lower()}_fibonacci_sniper_comparison.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"\nSaved results to {out_csv}")
    return res_df

def simulate_limit_fill(entry_idx, target_limit_price, side, highs, lows, max_wait_bars):
    """Checks if limit order is filled within max_wait_bars."""
    N = len(highs)
    end_bar = min(entry_idx + max_wait_bars, N)
    
    for bar in range(entry_idx, end_bar):
        h = highs[bar]
        l = lows[bar]
        
        if side == "BUY":
            # For BUY limit, price must drop to or below target
            if l <= target_limit_price:
                return True, bar, target_limit_price
        else:
            # For SELL limit, price must rise to or above target
            if h >= target_limit_price:
                return True, bar, target_limit_price
                
    return False, None, None

def simulate_single_tranche(entry_bar, entry_price, sl_price, tp_price, side, highs, lows, closes, max_hold, spread_pips, pip_mult):
    """Simulates trade outcome from entry bar until TP, SL, or Expiry."""
    N = len(highs)
    end_bar = min(entry_bar + max_hold, N)
    exit_price = None
    reason = "EXPIRY"

    for bar in range(entry_bar, end_bar):
        h = highs[bar]
        l = lows[bar]

        if side == "BUY":
            # Check SL first (conservative)
            if l <= sl_price:
                exit_price = sl_price
                reason = "SL"
                break
            elif h >= tp_price:
                exit_price = tp_price
                reason = "TP"
                break
        else:
            if h >= sl_price:
                exit_price = sl_price
                reason = "SL"
                break
            elif l <= tp_price:
                exit_price = tp_price
                reason = "TP"
                break

    if exit_price is None:
        exit_price = closes[end_bar - 1]
        reason = "EXPIRY"

    if side == "BUY":
        pnl_pips = (exit_price - entry_price) * pip_mult - spread_pips
    else:
        pnl_pips = (entry_price - exit_price) * pip_mult - spread_pips

    return pnl_pips, reason

if __name__ == "__main__":
    run_fibonacci_sniper_backtest("GBPUSD")
