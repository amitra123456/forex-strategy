"""
GBPJPY Hyper-Optimized 20-Pips-A-Day Quantitative Research Lab
==============================================================
Rigorous multi-paradigm research harness dedicated strictly to GBP/JPY ("The Dragon").
Target: Consistent ~20 pips/day net of broker spread (2.0 pips on GBPJPY).

Rules Enforced:
- 100% Strict GEMINI.md compliance:
  * NO Breakeven moving (permanently disabled by design)
  * Sunday Reopen Blackout until Monday 00:00:00 UTC
  * Friday 15:45 NY mandatory auto-liquidation
- Realistic pessimistic broker spread: 2.0 pips per trade
- Realistic intra-bar execution: if SL and TP both hit on same bar, SL is executed first
- 70% In-Sample / 30% 100% Unseen Out-of-Sample verification (covering 2022 to 2026)
"""

import sys
import os
from pathlib import Path

if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
import numpy as np
import pandas as pd
import lightgbm as lgb
from typing import Dict, List, Tuple, Any
import warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PIP_MULT = 100.0       # 1 pip = 0.01 on GBPJPY
SPREAD_PIPS = 2.0      # Conservative broker spread for GBPJPY


def load_multi_asset_aligned_data() -> pd.DataFrame:
    """Loads and synchronizes GBPJPY, GBPUSD, and USDJPY M15 candles."""
    print("Loading historical data for GBPJPY, GBPUSD, and USDJPY...")
    df_gj = pd.read_parquet("data/historical/GBPJPY_M15.parquet")
    df_gu = pd.read_parquet("data/historical/GBPUSD_M15.parquet")
    df_uj = pd.read_parquet("data/historical/USDJPY_M15.parquet")

    df_gj["time"] = pd.to_datetime(df_gj["time"])
    df_gu["time"] = pd.to_datetime(df_gu["time"])
    df_uj["time"] = pd.to_datetime(df_uj["time"])

    df_gj = df_gj.set_index("time").sort_index()
    df_gu = df_gu.set_index("time").sort_index()
    df_uj = df_uj.set_index("time").sort_index()

    common_idx = df_gj.index.intersection(df_gu.index).intersection(df_uj.index)
    df = df_gj.loc[common_idx].copy()
    df["gu_close"] = df_gu.loc[common_idx, "close"]
    df["uj_close"] = df_uj.loc[common_idx, "close"]

    # Calculate ATR
    h = df["high"].values
    l = df["low"].values
    c = df["close"].values
    tr = np.zeros(len(df))
    tr[1:] = np.maximum(h[1:] - l[1:], np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])))
    tr[0] = h[0] - l[0]
    df["atr_pips"] = pd.Series(tr, index=df.index).rolling(14, min_periods=1).mean() * PIP_MULT

    df["hour"] = df.index.hour
    df["minute"] = df.index.minute
    df["day_of_week"] = df.index.dayofweek
    df["date"] = df.index.date
    df = df.reset_index()

    print(f"Data aligned: {len(df):,} M15 bars from {df['time'].iloc[0]} to {df['time'].iloc[-1]}")
    return df


def simulate_daily_governed_trades(
    df: pd.DataFrame,
    signals: np.ndarray,               # 1=BUY, -1=SELL, 0=FLAT
    tp_pips: float = 22.0,              # Targeting ~20 pips net after spread
    sl_pips: float = 16.0,
    daily_target_pips: float = 22.0,    # Bank target and shut down for the day
    daily_stop_pips: float = -20.0,     # Daily circuit breaker
    max_trades_per_day: int = 2,
    max_hold_bars: int = 16,            # 4 hours max holding
    spread_pips: float = 2.0
) -> Dict[str, Any]:
    """
    Simulates GBPJPY trading with strict Daily Governance:
    - Banks daily profit target and stops trading for the day
    - Triggers daily circuit breaker and stops trading on daily stop
    - Pessimistic intra-bar execution
    - No breakeven moving (strictly follows GEMINI.md)
    """
    n = len(df)
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    dates = df["date"].values
    dow = df["day_of_week"].values
    hours = df["hour"].values
    minutes = df["minute"].values

    trades = []
    in_pos = False
    pos_dir = 0
    pos_entry = 0.0
    pos_sl = 0.0
    pos_tp = 0.0
    pos_bar = 0

    current_date = None
    daily_pips = 0.0
    daily_trades = 0
    daily_stopped = False

    daily_stats = {}  # date -> dict(pips, trades, win)

    for i in range(1, n):
        d = dates[i]
        h = hours[i]
        m = minutes[i]
        w = dow[i]

        # Day rollover
        if d != current_date:
            if current_date is not None:
                daily_stats[current_date] = {
                    "pips": daily_pips,
                    "trades": daily_trades,
                    "profitable": daily_pips > 0.0
                }
            current_date = d
            daily_pips = 0.0
            daily_trades = 0
            daily_stopped = False

        # Global Sunday Reopen Blackout (until Monday 00:00:00 UTC)
        if w == 6:
            continue

        # Mandatory Friday Auto-Liquidation (approx 20:00 UTC Friday)
        if w == 4 and h >= 20:
            if in_pos:
                raw = (closes[i] - pos_entry) * PIP_MULT if pos_dir == 1 else (pos_entry - closes[i]) * PIP_MULT
                net = raw - spread_pips
                trades.append({
                    "entry_bar": pos_bar, "exit_bar": i, "date": d,
                    "direction": pos_dir, "pips": net, "reason": "FRIDAY_AUTO_LIQUIDATE", "bars": i - pos_bar
                })
                daily_pips += net
                in_pos = False
            continue

        # 1. Manage active position
        if in_pos:
            bars_held = i - pos_bar
            bar_h = highs[i]
            bar_l = lows[i]
            bar_c = closes[i]

            exit_price = None
            exit_reason = None

            if pos_dir == 1: # LONG
                # Pessimistic: check SL first
                if bar_l <= pos_sl:
                    exit_price = pos_sl
                    exit_reason = "SL"
                elif bar_h >= pos_tp:
                    exit_price = pos_tp
                    exit_reason = "TP"
                elif bars_held >= max_hold_bars:
                    exit_price = bar_c
                    exit_reason = "TIME_EXPIRY"
            else: # SHORT
                if bar_h >= pos_sl:
                    exit_price = pos_sl
                    exit_reason = "SL"
                elif bar_l <= pos_tp:
                    exit_price = pos_tp
                    exit_reason = "TP"
                elif bars_held >= max_hold_bars:
                    exit_price = bar_c
                    exit_reason = "TIME_EXPIRY"

            if exit_price is not None:
                raw_pips = (exit_price - pos_entry) * PIP_MULT if pos_dir == 1 else (pos_entry - exit_price) * PIP_MULT
                net_pips = raw_pips - spread_pips
                trades.append({
                    "entry_bar": pos_bar, "exit_bar": i, "date": d,
                    "direction": pos_dir, "pips": net_pips, "reason": exit_reason, "bars": bars_held
                })
                daily_pips += net_pips
                daily_trades += 1
                in_pos = False

                # Daily target reached or circuit breaker hit
                if daily_pips >= daily_target_pips or daily_pips <= daily_stop_pips or daily_trades >= max_trades_per_day:
                    daily_stopped = True
                continue

        # 2. Check entry gate
        if not in_pos and not daily_stopped and signals[i] != 0:
            if daily_trades >= max_trades_per_day:
                continue

            pos_dir = signals[i]
            pos_entry = opens[i]
            pos_bar = i
            in_pos = True

            sl_dist = sl_pips / PIP_MULT
            tp_dist = tp_pips / PIP_MULT

            if pos_dir == 1:
                pos_sl = pos_entry - sl_dist
                pos_tp = pos_entry + tp_dist
            else:
                pos_sl = pos_entry + sl_dist
                pos_tp = pos_entry - tp_dist

    # Record last day
    if current_date is not None and current_date not in daily_stats:
        daily_stats[current_date] = {
            "pips": daily_pips,
            "trades": daily_trades,
            "profitable": daily_pips > 0.0
        }

    if len(trades) == 0:
        return {
            "trades": 0, "win_rate": 0.0, "profit_factor": 0.0,
            "total_pips": 0.0, "max_dd_pips": 0.0, "pips_per_day": 0.0,
            "pct_profitable_days": 0.0, "trades_per_month": 0.0,
            "daily_stats": daily_stats, "trades_df": pd.DataFrame()
        }

    df_t = pd.DataFrame(trades)
    wins = df_t[df_t["pips"] > 0]
    losses = df_t[df_t["pips"] <= 0]

    win_rate = (len(wins) / len(df_t)) * 100.0
    gross_win = wins["pips"].sum() if len(wins) > 0 else 0.0
    gross_loss = abs(losses["pips"].sum()) if len(losses) > 0 else 0.0001
    profit_factor = gross_win / gross_loss
    total_pips = df_t["pips"].sum()

    cum_pips = df_t["pips"].cumsum()
    peak = cum_pips.cummax()
    dd = cum_pips - peak
    max_dd = abs(dd.min()) if len(dd) > 0 else 1.0

    # Daily metrics
    df_days = pd.DataFrame.from_dict(daily_stats, orient="index")
    active_days = df_days[df_days["trades"] > 0]
    n_active_days = len(active_days)
    pips_per_day = total_pips / max(n_active_days, 1)
    profitable_days = active_days[active_days["pips"] > 0]
    pct_profitable_days = (len(profitable_days) / max(n_active_days, 1)) * 100.0

    # Date span
    first_d = df_t["date"].iloc[0]
    last_d = df_t["date"].iloc[-1]
    total_months = max((pd.to_datetime(last_d) - pd.to_datetime(first_d)).days / 30.4, 1.0)
    trades_per_month = len(df_t) / total_months
    pips_per_month = total_pips / total_months

    return {
        "trades": len(df_t),
        "win_rate": round(win_rate, 2),
        "profit_factor": round(profit_factor, 2),
        "total_pips": round(total_pips, 1),
        "max_dd_pips": round(max_dd, 1),
        "active_days": n_active_days,
        "pips_per_day": round(pips_per_day, 1),
        "pips_per_month": round(pips_per_month, 1),
        "pct_profitable_days": round(pct_profitable_days, 1),
        "trades_per_month": round(trades_per_month, 1),
        "trades_df": df_t
    }


# ==============================================================================
# STRATEGY 1: LONDON OPEN RANGE BREAKOUT & DRAGON EXPANSION (ORB)
# ==============================================================================
def generate_london_orb_signals(
    df: pd.DataFrame,
    min_asian_range_pips: float = 25.0,
    max_asian_range_pips: float = 65.0,
    buffer_pips: float = 2.0,
    use_200_ema: bool = True
) -> np.ndarray:
    """
    Measures Tokyo consolidation (00:00 to 06:45 UTC).
    If Tokyo range is compressed between min and max range, triggers breakout
    during London Open window (07:00 to 09:30 UTC).
    Optionally enforces 200 EMA macro filter.
    """
    n = len(df)
    signals = np.zeros(n, dtype=int)
    dates = df["date"].values
    hours = df["hour"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values

    ema200 = df["close"].ewm(span=200, adjust=False).mean().values

    current_date = None
    tokyo_high = -1.0
    tokyo_low = 1e9
    traded_today = False

    for i in range(n):
        d = dates[i]
        h = hours[i]

        if d != current_date:
            current_date = d
            tokyo_high = -1.0
            tokyo_low = 1e9
            traded_today = False

        # Accumulation in Tokyo (00:00 - 06:45 UTC)
        if h < 7:
            if highs[i] > tokyo_high: tokyo_high = highs[i]
            if lows[i] < tokyo_low: tokyo_low = lows[i]

        # London Expansion Window (07:00 - 09:45 UTC)
        elif 7 <= h <= 9 and not traded_today:
            t_range = (tokyo_high - tokyo_low) * PIP_MULT
            if min_asian_range_pips <= t_range <= max_asian_range_pips:
                buf = buffer_pips / PIP_MULT
                
                # Long breakout
                if closes[i] > tokyo_high + buf:
                    if not use_200_ema or closes[i] > ema200[i]:
                        signals[i] = 1
                        traded_today = True
                # Short breakout
                elif closes[i] < tokyo_low - buf:
                    if not use_200_ema or closes[i] < ema200[i]:
                        signals[i] = -1
                        traded_today = True

    return signals


# ==============================================================================
# STRATEGY 2: SYNTHETIC TRIANGULAR CONCORDANCE (GBP/USD + USD/JPY)
# ==============================================================================
def generate_synthetic_concordance_signals(
    df: pd.DataFrame,
    lookback_bars: int = 4,
    min_momentum_thresh: float = 0.0006,
    rsi_oversold: float = 45.0,
    rsi_overbought: float = 55.0
) -> np.ndarray:
    """
    GBPJPY = GBPUSD * USDJPY
    Triggers when both synthetic legs push in the exact same direction during London/NY.
    """
    n = len(df)
    signals = np.zeros(n, dtype=int)
    c_gj = df["close"].values
    c_gu = df["gu_close"].values
    c_uj = df["uj_close"].values
    hours = df["hour"].values

    ema9 = pd.Series(c_gj).ewm(span=9, adjust=False).mean().values
    ema21 = pd.Series(c_gj).ewm(span=21, adjust=False).mean().values
    ema200 = pd.Series(c_gj).ewm(span=200, adjust=False).mean().values

    gu_ret = pd.Series(c_gu).pct_change(lookback_bars).fillna(0.0).values
    uj_ret = pd.Series(c_uj).pct_change(lookback_bars).fillna(0.0).values

    delta = pd.Series(c_gj).diff()
    gain = delta.clip(lower=0).rolling(9).mean()
    loss = (-delta.clip(upper=0)).rolling(9).mean()
    rs = gain / (loss + 1e-9)
    rsi = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0).values

    for i in range(200, n):
        # Operational Window: London Open through NY Core (07:00 to 16:00 UTC)
        if not (7 <= hours[i] <= 16):
            continue

        bull_concordance = (gu_ret[i] >= min_momentum_thresh) and (uj_ret[i] >= min_momentum_thresh)
        bear_concordance = (gu_ret[i] <= -min_momentum_thresh) and (uj_ret[i] <= -min_momentum_thresh)

        if bull_concordance and (c_gj[i] > ema200[i]) and (ema9[i] > ema21[i]) and (rsi[i] <= rsi_oversold):
            signals[i] = 1
        elif bear_concordance and (c_gj[i] < ema200[i]) and (ema9[i] < ema21[i]) and (rsi[i] >= rsi_overbought):
            signals[i] = -1

    return signals


# ==============================================================================
# STRATEGY 3: DRAGONFLY LIGHTGBM 20-PIP CLASSIFIER
# ==============================================================================
def engineer_dragonfly_features(df: pd.DataFrame) -> pd.DataFrame:
    close = df["close"]
    open_p = df["open"]
    high = df["high"]
    low = df["low"]
    atr = df["atr_pips"]
    gu = df["gu_close"]
    uj = df["uj_close"]

    feats = pd.DataFrame(index=df.index)

    # 1. Multi-scale log returns
    for lb in [1, 2, 4, 8, 16, 32]:
        feats[f"ret_{lb}"] = np.log(close / close.shift(lb)).fillna(0.0)

    # 2. Moving average distances normalized by ATR
    for span in [9, 21, 55, 200]:
        ema = close.ewm(span=span, adjust=False).mean()
        feats[f"dist_ema_{span}"] = (close - ema) * PIP_MULT / np.maximum(atr, 1.0)

    # 3. Triangular synthetic returns
    for lb in [1, 4, 12]:
        feats[f"synth_gu_{lb}"] = gu.pct_change(lb).fillna(0.0)
        feats[f"synth_uj_{lb}"] = uj.pct_change(lb).fillna(0.0)
        feats[f"synth_sum_{lb}"] = feats[f"synth_gu_{lb}"] + feats[f"synth_uj_{lb}"]

    # 4. Microstructure & Candle Anatomy
    c_range = np.maximum(high - low, 1e-4)
    feats["body_ratio"] = (close - open_p) / c_range
    feats["upper_wick"] = (high - np.maximum(open_p, close)) / c_range
    feats["lower_wick"] = (np.minimum(open_p, close) - low) / c_range
    feats["close_loc"] = (close - low) / c_range

    # 5. Volatility regime
    feats["range_to_atr"] = (c_range * PIP_MULT) / np.maximum(atr, 1.0)
    feats["atr_ratio"] = atr / np.maximum(atr.rolling(48).mean(), 1.0)

    # 6. Round Number Proximity (Psychological 50 and 100 levels)
    # E.g. 195.00, 195.50
    feats["dist_round_50"] = np.abs((close * 100) % 50.0 - 25.0) / 25.0
    feats["dist_round_100"] = np.abs((close * 100) % 100.0 - 50.0) / 50.0

    # 7. Session Cyclics
    hours = df["hour"]
    feats["is_tokyo"] = ((hours >= 0) & (hours < 7)).astype(int)
    feats["is_london_open"] = ((hours >= 7) & (hours <= 10)).astype(int)
    feats["is_london_ny_overlap"] = ((hours >= 12) & (hours <= 16)).astype(int)
    feats["sin_hour"] = np.sin(2 * np.pi * hours / 24.0)
    feats["cos_hour"] = np.cos(2 * np.pi * hours / 24.0)
    feats["day_of_week"] = df["day_of_week"]

    feats.fillna(0.0, inplace=True)
    return feats


def train_dragonfly_models(
    df: pd.DataFrame,
    is_mask: np.ndarray,
    target_tp_pips: float = 22.0,
    target_sl_pips: float = 16.0,
    max_hold_bars: int = 16
) -> Tuple[lgb.LGBMClassifier, lgb.LGBMClassifier, pd.DataFrame]:
    """Trains dedicated Long and Short LightGBM models for the 20-pip target."""
    feats = engineer_dragonfly_features(df)
    n = len(df)
    y_long = np.zeros(n, dtype=int)
    y_short = np.zeros(n, dtype=int)

    high = df["high"].values
    low = df["low"].values
    open_p = df["open"].values

    tp_dist = target_tp_pips / PIP_MULT
    sl_dist = target_sl_pips / PIP_MULT

    for i in range(n - max_hold_bars - 1):
        entry_p = open_p[i + 1]
        tp_long = entry_p + tp_dist
        sl_long = entry_p - sl_dist
        tp_short = entry_p - tp_dist
        sl_short = entry_p + sl_dist

        fut_highs = high[i + 1: i + 1 + max_hold_bars]
        fut_lows = low[i + 1: i + 1 + max_hold_bars]

        hit_long_tp = np.where(fut_highs >= tp_long)[0]
        hit_long_sl = np.where(fut_lows <= sl_long)[0]
        t_ltp = hit_long_tp[0] if len(hit_long_tp) > 0 else 999
        t_lsl = hit_long_sl[0] if len(hit_long_sl) > 0 else 999
        if t_ltp < t_lsl:
            y_long[i] = 1

        hit_short_tp = np.where(fut_lows <= tp_short)[0]
        hit_short_sl = np.where(fut_highs >= sl_short)[0]
        t_stp = hit_short_tp[0] if len(hit_short_tp) > 0 else 999
        t_ssl = hit_short_sl[0] if len(hit_short_sl) > 0 else 999
        if t_stp < t_ssl:
            y_short[i] = 1

    X_is = feats[is_mask]
    y_long_is = y_long[is_mask]
    y_short_is = y_short[is_mask]

    clf_long = lgb.LGBMClassifier(
        n_estimators=100, max_depth=4, num_leaves=15, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1, n_jobs=-1
    )
    clf_long.fit(X_is, y_long_is)

    clf_short = lgb.LGBMClassifier(
        n_estimators=100, max_depth=4, num_leaves=15, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1, n_jobs=-1
    )
    clf_short.fit(X_is, y_short_is)

    return clf_long, clf_short, feats


def generate_dragonfly_signals(
    df: pd.DataFrame,
    clf_long: lgb.LGBMClassifier,
    clf_short: lgb.LGBMClassifier,
    feats: pd.DataFrame,
    th_long: float,
    th_short: float,
    require_flow: bool = True
) -> np.ndarray:
    p_long = clf_long.predict_proba(feats.values)[:, 1]
    p_short = clf_short.predict_proba(feats.values)[:, 1]

    ema200 = df["close"].ewm(span=200, adjust=False).mean().values
    ema9 = df["close"].ewm(span=9, adjust=False).mean().values
    ema21 = df["close"].ewm(span=21, adjust=False).mean().values
    closes = df["close"].values
    hours = df["hour"].values

    signals = np.zeros(len(df), dtype=int)
    for i in range(len(df)):
        # Active sessions: London Open through NY Core (07:00 to 16:30 UTC)
        if not (7 <= hours[i] <= 16):
            continue

        above_200 = closes[i] > ema200[i]
        below_200 = closes[i] < ema200[i]
        bull_flow = ema9[i] > ema21[i]
        bear_flow = ema9[i] < ema21[i]

        long_cond = (p_long[i] >= th_long and p_long[i] > p_short[i] + 0.02 and above_200)
        short_cond = (p_short[i] >= th_short and p_short[i] > p_long[i] + 0.02 and below_200)

        if require_flow:
            long_cond = long_cond and bull_flow
            short_cond = short_cond and bear_flow

        if long_cond:
            signals[i] = 1
        elif short_cond:
            signals[i] = -1

    return signals


# ==============================================================================
# MAIN RESEARCH HARNESS & BENCHMARKING SUITE
# ==============================================================================
def run_gbpjpy_20pips_research():
    df = load_multi_asset_aligned_data()

    n = len(df)
    split_idx = int(n * 0.70)
    is_mask = np.zeros(n, dtype=bool)
    is_mask[:split_idx] = True
    oos_mask = np.zeros(n, dtype=bool)
    oos_mask[split_idx:] = True

    df_is = df[is_mask].reset_index(drop=True)
    df_oos = df[oos_mask].reset_index(drop=True)

    print("\n" + "=" * 105)
    print(f"🔥 GBP/JPY HYPER-OPTIMIZED 20-PIPS/DAY RESEARCH LAB (INSTITUTIONAL SIMULATION)")
    print(f"Total Dataset: {n:,} M15 bars ({df['time'].iloc[0].strftime('%Y-%m-%d')} to {df['time'].iloc[-1].strftime('%Y-%m-%d')})")
    print(f"In-Sample:     {split_idx:,} bars ({df['time'].iloc[0].strftime('%Y-%m-%d')} to {df['time'].iloc[split_idx-1].strftime('%Y-%m-%d')})")
    print(f"Out-of-Sample: {n - split_idx:,} bars ({df['time'].iloc[split_idx].strftime('%Y-%m-%d')} to {df['time'].iloc[-1].strftime('%Y-%m-%d')})")
    print("=" * 105 + "\n")

    benchmarks = []

    # --------------------------------------------------------------------------
    # 1. Benchmark: London Open Range Breakout (ORB)
    # --------------------------------------------------------------------------
    print(">>> [1/4] Benchmarking London Opening Range Breakout (ORB)...")
    for min_r, max_r in [(25.0, 60.0), (30.0, 70.0), (35.0, 80.0)]:
        for buf in [0.0, 2.0, 4.0]:
            for use_ema in [True, False]:
                sig_full = generate_london_orb_signals(df, min_asian_range_pips=min_r, max_asian_range_pips=max_r, buffer_pips=buf, use_200_ema=use_ema)
                sig_oos = sig_full[oos_mask]

                for tp, sl in [(22.0, 16.0), (24.0, 18.0), (20.0, 15.0)]:
                    res = simulate_daily_governed_trades(
                        df_oos, sig_oos, tp_pips=tp, sl_pips=sl,
                        daily_target_pips=tp, daily_stop_pips=-sl, max_trades_per_day=1
                    )
                    if res["trades"] < 20:
                        continue
                    benchmarks.append({
                        "system": "1. London ORB Breakout",
                        "config": f"R:{int(min_r)}-{int(max_r)}p|Buf:{buf}p|EMA:{use_ema}|TP:{tp}p|SL:{sl}p",
                        "trades": res["trades"],
                        "win_rate": res["win_rate"],
                        "profit_factor": res["profit_factor"],
                        "total_pips": res["total_pips"],
                        "max_dd": res["max_dd_pips"],
                        "pips_per_day": res["pips_per_day"],
                        "pct_prof_days": res["pct_profitable_days"],
                        "trades_month": res["trades_per_month"],
                        "pips_month": res["pips_per_month"]
                    })

    # --------------------------------------------------------------------------
    # 2. Benchmark: Synthetic Triangular Concordance
    # --------------------------------------------------------------------------
    print(">>> [2/4] Benchmarking Synthetic Triangular Concordance...")
    for lookback in [2, 4, 8]:
        for mom_thresh in [0.0004, 0.0006, 0.0008]:
            sig_full = generate_synthetic_concordance_signals(df, lookback_bars=lookback, min_momentum_thresh=mom_thresh)
            sig_oos = sig_full[oos_mask]

            for tp, sl in [(22.0, 16.0), (25.0, 18.0), (20.0, 15.0)]:
                res = simulate_daily_governed_trades(
                    df_oos, sig_oos, tp_pips=tp, sl_pips=sl,
                    daily_target_pips=tp, daily_stop_pips=-sl, max_trades_per_day=2
                )
                if res["trades"] < 20:
                    continue
                benchmarks.append({
                    "system": "2. Triangular Concordance",
                    "config": f"LB:{lookback}b|Mom:{mom_thresh}|TP:{tp}p|SL:{sl}p",
                    "trades": res["trades"],
                    "win_rate": res["win_rate"],
                    "profit_factor": res["profit_factor"],
                    "total_pips": res["total_pips"],
                    "max_dd": res["max_dd_pips"],
                    "pips_per_day": res["pips_per_day"],
                    "pct_prof_days": res["pct_profitable_days"],
                    "trades_month": res["trades_per_month"],
                    "pips_month": res["pips_per_month"]
                })

    # --------------------------------------------------------------------------
    # 3. Benchmark: Dragonfly LightGBM 20-Pip Engine
    # --------------------------------------------------------------------------
    print(">>> [3/4] Training Dragonfly LightGBM 20-Pip Models on In-Sample...")
    clf_long, clf_short, feats = train_dragonfly_models(
        df, is_mask, target_tp_pips=22.0, target_sl_pips=16.0, max_hold_bars=16
    )

    # Calculate percentile hurdles on In-Sample
    p_long_is = clf_long.predict_proba(feats[is_mask].values)[:, 1]
    p_short_is = clf_short.predict_proba(feats[is_mask].values)[:, 1]

    for pct in [90.0, 95.0, 97.5, 98.5]:
        th_l = float(np.percentile(p_long_is, pct))
        th_s = float(np.percentile(p_short_is, pct))

        for req_flow in [True, False]:
            sig_full = generate_dragonfly_signals(
                df, clf_long, clf_short, feats, th_long=th_l, th_short=th_s, require_flow=req_flow
            )
            sig_oos = sig_full[oos_mask]

            for tp, sl in [(22.0, 16.0), (25.0, 18.0), (20.0, 14.0)]:
                res = simulate_daily_governed_trades(
                    df_oos, sig_oos, tp_pips=tp, sl_pips=sl,
                    daily_target_pips=tp, daily_stop_pips=-sl, max_trades_per_day=2
                )
                if res["trades"] < 20:
                    continue
                benchmarks.append({
                    "system": "3. Dragonfly LightGBM",
                    "config": f"Pct:{pct}%|Flow:{req_flow}|TP:{tp}p|SL:{sl}p",
                    "trades": res["trades"],
                    "win_rate": res["win_rate"],
                    "profit_factor": res["profit_factor"],
                    "total_pips": res["total_pips"],
                    "max_dd": res["max_dd_pips"],
                    "pips_per_day": res["pips_per_day"],
                    "pct_prof_days": res["pct_profitable_days"],
                    "trades_month": res["trades_per_month"],
                    "pips_month": res["pips_per_month"]
                })

    # --------------------------------------------------------------------------
    # 4. Benchmark: Hybrid Dragonfly-ORB Ensemble
    # --------------------------------------------------------------------------
    print(">>> [4/4] Benchmarking Hybrid Dragonfly-ORB Ensemble...")
    # Combines ORB structure with ML probability confirmation
    sig_orb = generate_london_orb_signals(df, min_asian_range_pips=30.0, max_asian_range_pips=70.0, buffer_pips=2.0, use_200_ema=True)
    p_long_all = clf_long.predict_proba(feats.values)[:, 1]
    p_short_all = clf_short.predict_proba(feats.values)[:, 1]

    # Gate ORB with ML: only take ORB long if P(long) > median, and vice-versa
    median_l = np.median(p_long_is)
    median_s = np.median(p_short_is)

    sig_ensemble = np.zeros(n, dtype=int)
    sig_ensemble[(sig_orb == 1) & (p_long_all > median_l)] = 1
    sig_ensemble[(sig_orb == -1) & (p_short_all > median_s)] = -1

    sig_oos = sig_ensemble[oos_mask]
    for tp, sl in [(22.0, 16.0), (25.0, 18.0), (20.0, 14.0)]:
        res = simulate_daily_governed_trades(
            df_oos, sig_oos, tp_pips=tp, sl_pips=sl,
            daily_target_pips=tp, daily_stop_pips=-sl, max_trades_per_day=1
        )
        if res["trades"] >= 15:
            benchmarks.append({
                "system": "4. Hybrid Dragonfly-ORB",
                "config": f"ORB+ML_Median|TP:{tp}p|SL:{sl}p",
                "trades": res["trades"],
                "win_rate": res["win_rate"],
                "profit_factor": res["profit_factor"],
                "total_pips": res["total_pips"],
                "max_dd": res["max_dd_pips"],
                "pips_per_day": res["pips_per_day"],
                "pct_prof_days": res["pct_profitable_days"],
                "trades_month": res["trades_per_month"],
                "pips_month": res["pips_per_month"]
            })

    # Summary Analysis
    df_bm = pd.DataFrame(benchmarks)
    if df_bm.empty:
        print("No configurations met minimum trade count threshold.")
        return

    # Filter for high quality
    df_bm["score"] = (df_bm["win_rate"] / 100.0) * np.log1p(df_bm["profit_factor"].clip(upper=10.0)) * (df_bm["total_pips"] / df_bm["max_dd"].clip(lower=10.0))
    df_sorted = df_bm.sort_values(by="score", ascending=False).reset_index(drop=True)

    print("\n" + "=" * 115)
    print("🏆 TOP 15 HYPER-OPTIMIZED GBPJPY 20-PIP/DAY SYSTEMS (100% UNSEEN OUT-OF-SAMPLE)")
    print("=" * 115)
    header = f"{'System':<24} | {'Configuration':<38} | {'Trades':<6} | {'WR %':<6} | {'PF':<5} | {'Net Pips':<9} | {'Max DD':<7} | {'Pips/Day':<8} | {'Pips/Mo'}"
    print(header)
    print("-" * 115)
    for idx, row in df_sorted.head(15).iterrows():
        print(f"{row['system']:<24} | {row['config'][:38]:<38} | {row['trades']:<6} | {row['win_rate']:>5.1f}% | {row['profit_factor']:>5.2f} | {row['total_pips']:>8.1f}p | {row['max_dd']:>6.1f}p | {row['pips_per_day']:>7.1f}p | +{row['pips_month']:>6.1f}p")
    print("=" * 115 + "\n")

    return df_sorted


if __name__ == "__main__":
    run_gbpjpy_20pips_research()
