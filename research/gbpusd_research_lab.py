"""
GBP/USD Autonomous Quantitative Research Laboratory
Multi-Paradigm Exploration, Systematic Optimization, and Out-of-Sample Verification

Researching 5 distinct architectures:
1. London Open Range Breakout (ORB) & Tokyo Compression Expansion
2. Asian Liquidity Sweep & Institutional Reversal (ICT-style liquidity hunt)
3. Sterling Cross-Concordance & Multi-Timeframe Trend Engine (Cable + EURGBP)
4. Multi-Timeframe Squeeze Expansion (Bollinger / Keltner Squeeze)
5. Triple-Barrier ML Classification Engine (LightGBM + Microstructure Features)
"""

import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any, Optional
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, accuracy_score
import warnings
warnings.filterwarnings("ignore")

PIP_MULT = 10000.0  # 1 pip = 0.0001 for GBP/USD
SPREAD_PIPS = 1.2   # Realistic institutional spread for GBP/USD
DOLLAR_PER_PIP_PER_LOT = 10.0 # $10 per pip per standard lot on GBPUSD

def load_gbpusd_master_data() -> pd.DataFrame:
    """
    Loads and synchronizes GBPUSD M15, EURGBP M15, EURUSD M15, USDJPY M15, and GBPUSD H1.
    Computes ATR, returns, multi-timeframe moving averages, and session markers.
    """
    print("Loading multi-asset data for GBPUSD research...")
    df_gu = pd.read_parquet("data/historical/GBPUSD_M15.parquet")
    df_eg = pd.read_parquet("data/historical/EURGBP_M15.parquet")
    df_eu = pd.read_parquet("data/historical/EURUSD_M15.parquet")
    df_uj = pd.read_parquet("data/historical/USDJPY_M15.parquet")
    df_gu_h1 = pd.read_parquet("data/historical/GBPUSD_H1.parquet")

    for d in [df_gu, df_eg, df_eu, df_uj, df_gu_h1]:
        d["time"] = pd.to_datetime(d["time"], utc=True)
        d.sort_values("time", inplace=True)
        d.drop_duplicates(subset=["time"], inplace=True)
        d.set_index("time", inplace=True)

    # Compute H1 trend indicators on H1 df then reindex onto M15
    df_gu_h1["h1_ema21"] = df_gu_h1["close"].ewm(span=21, adjust=False).mean()
    df_gu_h1["h1_ema55"] = df_gu_h1["close"].ewm(span=55, adjust=False).mean()
    df_gu_h1["h1_trend"] = np.where(df_gu_h1["h1_ema21"] > df_gu_h1["h1_ema55"], 1, -1)
    df_gu_h1_reindexed = df_gu_h1[["h1_ema21", "h1_ema55", "h1_trend"]].reindex(df_gu.index, method="ffill")

    # Common index alignment
    common_idx = df_gu.index.intersection(df_eg.index).intersection(df_eu.index).intersection(df_uj.index)
    df = df_gu.loc[common_idx].copy()
    df["eg_close"] = df_eg.loc[common_idx, "close"]
    df["eu_close"] = df_eu.loc[common_idx, "close"]
    df["uj_close"] = df_uj.loc[common_idx, "close"]
    df["h1_trend"] = df_gu_h1_reindexed.loc[common_idx, "h1_trend"].fillna(0).values
    df["h1_ema21"] = df_gu_h1_reindexed.loc[common_idx, "h1_ema21"].fillna(df["close"]).values

    # Compute ATR for GBPUSD
    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    tr = np.maximum(high[1:] - low[1:], np.maximum(np.abs(high[1:] - close[:-1]), np.abs(low[1:] - close[:-1])))
    atr_series = pd.Series(index=df.index[1:], data=tr).rolling(14).mean()
    df["atr_pips"] = (atr_series * PIP_MULT).bfill()

    # Time features
    df["hour"] = df.index.hour
    df["minute"] = df.index.minute
    df["day_of_week"] = df.index.dayofweek
    df["date"] = df.index.date

    df = df.reset_index()
    print(f"Master Dataset Loaded: {len(df):,} M15 bars spanning {df['time'].iloc[0]} to {df['time'].iloc[-1]}")
    return df


def simulate_pure_trades(
    df: pd.DataFrame,
    signals: np.ndarray,      # 1 for BUY, -1 for SELL, 0 for FLAT
    sl_atr_mult: float,
    tp_atr_mult: float,
    max_hold_bars: int = 16,
    spread_pips: float = 1.2,
    lot_size: float = 5.0,
    capital: float = 100000.0,
    allow_reentry_same_bar: bool = False
) -> Dict[str, Any]:
    """
    Pessimistic intra-bar fill trade simulator:
    - SL and TP calibrated dynamically via ATR at entry bar.
    - If both SL and TP are within candle high/low on the same bar, SL is penalized first.
    - No breakeven moves (compliant with rule).
    - Exact pip and dollar accounting with spread.
    """
    n = len(df)
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr_pips"].values

    trades = []
    in_pos = False
    pos_dir = 0
    pos_entry = 0.0
    pos_sl = 0.0
    pos_tp = 0.0
    pos_bar = 0

    for i in range(1, n):
        # 1. Active position management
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
                    exit_reason = "TIME"

            else: # SHORT
                # Pessimistic: check SL first
                if bar_h >= pos_sl:
                    exit_price = pos_sl
                    exit_reason = "SL"
                elif bar_l <= pos_tp:
                    exit_price = pos_tp
                    exit_reason = "TP"
                elif bars_held >= max_hold_bars:
                    exit_price = bar_c
                    exit_reason = "TIME"

            if exit_price is not None:
                if pos_dir == 1:
                    raw_pips = (exit_price - pos_entry) * PIP_MULT
                else:
                    raw_pips = (pos_entry - exit_price) * PIP_MULT

                net_pips = raw_pips - spread_pips
                dollar_pnl = net_pips * DOLLAR_PER_PIP_PER_LOT * lot_size

                trades.append({
                    "entry_bar": pos_bar,
                    "exit_bar": i,
                    "entry_time": df["time"].iloc[pos_bar],
                    "exit_time": df["time"].iloc[i],
                    "direction": pos_dir,
                    "entry_price": pos_entry,
                    "exit_price": exit_price,
                    "raw_pips": raw_pips,
                    "pips": net_pips,
                    "dollar_pnl": dollar_pnl,
                    "reason": exit_reason,
                    "bars_held": bars_held
                })
                in_pos = False
                if not allow_reentry_same_bar:
                    continue

        # 2. Check for entry
        if not in_pos and signals[i] != 0:
            pos_dir = int(signals[i])
            pos_entry = opens[i]  # Enter at open of bar i
            pos_bar = i
            in_pos = True

            atr_val = atrs[i] / PIP_MULT
            sl_dist = atr_val * sl_atr_mult
            tp_dist = atr_val * tp_atr_mult

            if pos_dir == 1:
                pos_sl = pos_entry - sl_dist
                pos_tp = pos_entry + tp_dist
            else:
                pos_sl = pos_entry + sl_dist
                pos_tp = pos_entry - tp_dist

    if len(trades) == 0:
        return {
            "trades": 0, "win_rate": 0.0, "profit_factor": 0.0,
            "total_pips": 0.0, "total_return_pct": 0.0,
            "max_dd_pips": 0.0, "max_dd_pct": 0.0,
            "score": 0.0, "trades_df": pd.DataFrame()
        }

    df_t = pd.DataFrame(trades)
    wins = df_t[df_t["pips"] > 0]
    losses = df_t[df_t["pips"] <= 0]

    win_rate = (len(wins) / len(df_t)) * 100.0
    gross_win = wins["pips"].sum() if len(wins) > 0 else 0.0
    gross_loss = abs(losses["pips"].sum()) if len(losses) > 0 else 0.0001
    profit_factor = gross_win / gross_loss
    total_pips = df_t["pips"].sum()
    total_dollar = df_t["dollar_pnl"].sum()
    total_return_pct = (total_dollar / capital) * 100.0

    # Max Drawdown calculation in pips and %
    cum_pips = df_t["pips"].cumsum()
    peak_pips = cum_pips.cummax()
    dd_pips = cum_pips - peak_pips
    max_dd_pips = abs(dd_pips.min()) if len(dd_pips) > 0 else 1.0

    cum_dollar = df_t["dollar_pnl"].cumsum() + capital
    peak_equity = cum_dollar.cummax()
    dd_equity = (cum_dollar - peak_equity) / peak_equity * 100.0
    max_dd_pct = abs(dd_equity.min()) if len(dd_equity) > 0 else 0.1

    # Composite Institutional Balance Score:
    # High Win Rate (>= 55-60%), Robust PF (>= 1.5 - 3.0), High Return / DD ratio
    pf_clamped = min(profit_factor, 10.0)
    score = (win_rate / 100.0) * np.log1p(pf_clamped) * (total_pips / max(max_dd_pips, 10.0))

    return {
        "trades": len(df_t),
        "win_rate": round(win_rate, 2),
        "profit_factor": round(profit_factor, 2),
        "total_pips": round(total_pips, 1),
        "total_return_pct": round(total_return_pct, 2),
        "max_dd_pips": round(max_dd_pips, 1),
        "max_dd_pct": round(max_dd_pct, 2),
        "score": round(score, 2),
        "trades_df": df_t
    }


# ==============================================================================
# SYSTEM 1: LONDON OPEN RANGE BREAKOUT & TOKYO SQUEEZE EXPANSION (ORB)
# ==============================================================================
def generate_london_orb_signals(
    df: pd.DataFrame,
    min_range_pips: float = 15.0,
    max_range_pips: float = 45.0,
    buffer_pips: float = 2.0,
    use_h1_filter: bool = True
) -> np.ndarray:
    """
    Measures Tokyo consolidation range (00:00 to 06:45 UTC).
    Triggers breakout entries between 07:00 and 10:30 UTC if Tokyo range is compressed.
    Enforces London institutional order flow direction. Max 1 trade per day.
    """
    n = len(df)
    signals = np.zeros(n, dtype=int)

    dates = df["date"].values
    hours = df["hour"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    h1_trend = df["h1_trend"].values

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

        # Tokyo window: 00:00 to 06:45 UTC
        if h < 7:
            if highs[i] > tokyo_high: tokyo_high = highs[i]
            if lows[i] < tokyo_low: tokyo_low = lows[i]

        # London Open Breakout: 07:00 to 10:30 UTC
        elif 7 <= h <= 10 and not traded_today:
            tokyo_range = (tokyo_high - tokyo_low) * PIP_MULT
            if min_range_pips <= tokyo_range <= max_range_pips:
                buf = buffer_pips / PIP_MULT
                # Breakout LONG
                if closes[i] > tokyo_high + buf:
                    if not use_h1_filter or h1_trend[i] >= 0:
                        signals[i] = 1
                        traded_today = True
                # Breakout SHORT
                elif closes[i] < tokyo_low - buf:
                    if not use_h1_filter or h1_trend[i] <= 0:
                        signals[i] = -1
                        traded_today = True

    return signals


# ==============================================================================
# SYSTEM 2: ASIAN LIQUIDITY SWEEP & INSTITUTIONAL REVERSAL (ICT JUDAS SWING)
# ==============================================================================
def generate_asian_liquidity_sweep_signals(
    df: pd.DataFrame,
    sweep_min_pips: float = 3.0,
    sweep_max_pips: float = 18.0,
    wick_ratio_min: float = 0.35
) -> np.ndarray:
    """
    Identifies False Breakouts / Liquidity Hunts during London open (07:00 to 11:00 UTC).
    If price sweeps Asian High by 3-18 pips but closes back below it with upper wick rejection -> SELL.
    If price sweeps Asian Low by 3-18 pips but closes back above it with lower wick rejection -> BUY.
    Target: Opposite Asian extreme or large ATR expansion.
    """
    n = len(df)
    signals = np.zeros(n, dtype=int)

    dates = df["date"].values
    hours = df["hour"].values
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values

    current_date = None
    asian_high = -1.0
    asian_low = 1e9
    traded_today = False

    for i in range(n):
        d = dates[i]
        h = hours[i]

        if d != current_date:
            current_date = d
            asian_high = -1.0
            asian_low = 1e9
            traded_today = False

        if h < 7:
            if highs[i] > asian_high: asian_high = highs[i]
            if lows[i] < asian_low: asian_low = lows[i]

        elif 7 <= h <= 11 and not traded_today:
            c_high = highs[i]
            c_low = lows[i]
            c_close = closes[i]
            c_open = opens[i]
            c_range = max(c_high - c_low, 1e-6)

            # Bullish Sweep of Asian Low (Bear Trap)
            sweep_low_pips = (asian_low - c_low) * PIP_MULT
            if sweep_min_pips <= sweep_low_pips <= sweep_max_pips:
                lower_wick = (min(c_open, c_close) - c_low) / c_range
                if c_close > asian_low and lower_wick >= wick_ratio_min:
                    signals[i] = 1
                    traded_today = True

            # Bearish Sweep of Asian High (Bull Trap)
            sweep_high_pips = (c_high - asian_high) * PIP_MULT
            if sweep_min_pips <= sweep_high_pips <= sweep_max_pips:
                upper_wick = (c_high - max(c_open, c_close)) / c_range
                if c_close < asian_high and upper_wick >= wick_ratio_min:
                    signals[i] = -1
                    traded_today = True

    return signals


# ==============================================================================
# SYSTEM 3: STERLING TRI-CROSS CONCORDANCE & TREND PULLBACK (CABLE + EURGBP)
# ==============================================================================
def generate_sterling_concordance_signals(
    df: pd.DataFrame,
    lookback_bars: int = 4, # 1 hour
    rsi_period: int = 14,
    rsi_oversold: float = 42.0,
    rsi_overbought: float = 58.0
) -> np.ndarray:
    """
    Exploits triangular arbitrage relationship: GBPUSD vs EURGBP.
    Pure Sterling Strength: GBPUSD rises while EURGBP drops.
    Pure Sterling Weakness: GBPUSD falls while EURGBP rises.
    Enters on M15 pullback to EMA 21 when concordance is active.
    """
    n = len(df)
    signals = np.zeros(n, dtype=int)

    close_gu = df["close"].values
    close_eg = df["eg_close"].values
    hours = df["hour"].values
    h1_trend = df["h1_trend"].values

    # M15 EMA 21 and 55
    ema21 = pd.Series(close_gu).ewm(span=21, adjust=False).mean().values
    ema55 = pd.Series(close_gu).ewm(span=55, adjust=False).mean().values

    # RSI of GBPUSD
    delta = pd.Series(close_gu).diff()
    gain = delta.clip(lower=0).rolling(rsi_period).mean()
    loss = (-delta.clip(upper=0)).rolling(rsi_period).mean()
    rs = gain / (loss + 1e-9)
    rsi = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0).values

    # Multi-bar returns for concordance
    gu_ret = pd.Series(close_gu).pct_change(lookback_bars).fillna(0.0).values
    eg_ret = pd.Series(close_eg).pct_change(lookback_bars).fillna(0.0).values

    for i in range(55, n):
        # Trade during London & NY liquid hours (07:00 to 18:00 UTC)
        if not (7 <= hours[i] <= 18):
            continue

        # Sterling Concordance metric:
        # Bullish: Cable positive return, EURGBP negative return
        bull_concordance = (gu_ret[i] > 0.0004) and (eg_ret[i] < -0.0004)
        bear_concordance = (gu_ret[i] < -0.0004) and (eg_ret[i] > 0.0004)

        # BUY: H1 Uptrend + M15 EMA 21 > 55 + Cable above EMA 21 + Concordant + RSI pullback
        if bull_concordance and (h1_trend[i] >= 0) and (ema21[i] > ema55[i]):
            if (rsi[i] <= rsi_oversold) or (close_gu[i-1] < ema21[i-1] and close_gu[i] >= ema21[i]):
                signals[i] = 1

        # SELL: H1 Downtrend + M15 EMA 21 < 55 + Cable below EMA 21 + Concordant + RSI pullback
        elif bear_concordance and (h1_trend[i] <= 0) and (ema21[i] < ema55[i]):
            if (rsi[i] >= rsi_overbought) or (close_gu[i-1] > ema21[i-1] and close_gu[i] <= ema21[i]):
                signals[i] = -1

    return signals


# ==============================================================================
# SYSTEM 4: MULTI-TIMEFRAME VOLATILITY SQUEEZE & DONCHIAN BREAKOUT (TTM SQUEEZE)
# ==============================================================================
def generate_squeeze_expansion_signals(
    df: pd.DataFrame,
    bb_period: int = 20,
    bb_mult: float = 2.0,
    kc_mult: float = 1.5,
    donchian_period: int = 20
) -> np.ndarray:
    """
    Squeeze Momentum System:
    Identifies periods where 20-period Bollinger Bands are entirely contained inside
    20-period Keltner Channels (volatility compression).
    Fires directional impulse entries as bands expand outward with linear regression momentum.
    """
    n = len(df)
    signals = np.zeros(n, dtype=int)

    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    hours = df["hour"].values
    h1_trend = df["h1_trend"].values

    # Bollinger Bands
    sma20 = pd.Series(close).rolling(bb_period).mean().values
    std20 = pd.Series(close).rolling(bb_period).std().values
    bb_upper = sma20 + bb_mult * std20
    bb_lower = sma20 - bb_mult * std20

    # Keltner Channels
    atr20 = df["atr_pips"].values / PIP_MULT
    kc_upper = sma20 + kc_mult * atr20
    kc_lower = sma20 - kc_mult * atr20

    # Squeeze is ON when BB is completely inside KC
    squeeze_on = (bb_lower > kc_lower) & (bb_upper < kc_upper)

    # Donchian channel
    donch_high = pd.Series(high).shift(1).rolling(donchian_period).max().values
    donch_low = pd.Series(low).shift(1).rolling(donchian_period).min().values

    # Linear Regression Momentum approximation: close - sma20
    mom = close - sma20

    for i in range(max(bb_period, donchian_period) + 2, n):
        # Liquid hours: 07:00 to 17:00 UTC
        if not (7 <= hours[i] <= 17):
            continue

        # Squeeze release trigger: Squeeze was ON within last 3 bars and now OFF
        squeeze_just_released = (not squeeze_on[i]) and (squeeze_on[i-1] or squeeze_on[i-2])

        if squeeze_just_released:
            # Bullish Breakout
            if mom[i] > 0 and close[i] > donch_high[i] and h1_trend[i] >= 0:
                signals[i] = 1
            # Bearish Breakout
            elif mom[i] < 0 and close[i] < donch_low[i] and h1_trend[i] <= 0:
                signals[i] = -1

    return signals


# ==============================================================================
# SYSTEM 5: TRIPLE-BARRIER GRADIENT BOOSTED ENGINE (LIGHTGBM ADVANCED ALPHA)
# ==============================================================================
def train_and_predict_triple_barrier_lgbm(
    df: pd.DataFrame,
    is_mask: np.ndarray,
    oos_mask: np.ndarray,
    tp_mult: float = 2.0,
    sl_mult: float = 1.0,
    max_hold: int = 16,
    prob_long_thresh: float = 0.58,
    prob_short_thresh: float = 0.42
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Engineers institutional microstructure and cross-asset features.
    Labels training bars using Triple-Barrier logic:
      Target 1: Price hits +tp_mult * ATR before -sl_mult * ATR within max_hold bars
      Target 0: Price hits -sl_mult * ATR first (or fails to hit TP)
    Trains separate directional classifiers and outputs calibrated probability signals.
    """
    print("Engineering features for Triple-Barrier LightGBM system...")
    n = len(df)
    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    open_p = df["open"].values
    atr = df["atr_pips"].values
    eg_close = df["eg_close"].values
    eu_close = df["eu_close"].values
    uj_close = df["uj_close"].values

    feats = pd.DataFrame(index=df.index)

    # 1. Multi-horizon returns & relative cross returns
    for lb in [1, 3, 6, 12, 24]:
        feats[f"ret_{lb}"] = pd.Series(close).pct_change(lb).values
        feats[f"eg_ret_{lb}"] = pd.Series(eg_close).pct_change(lb).values
        feats[f"eu_ret_{lb}"] = pd.Series(eu_close).pct_change(lb).values
        feats[f"uj_ret_{lb}"] = pd.Series(uj_close).pct_change(lb).values
        # Synthetic GBP cross-flow advantage
        feats[f"gbp_vs_eg_{lb}"] = feats[f"ret_{lb}"] - feats[f"eg_ret_{lb}"]

    # 2. Moving average divergences
    for span in [9, 21, 55, 200]:
        ema = pd.Series(close).ewm(span=span, adjust=False).mean().values
        feats[f"dist_ema_{span}"] = (close - ema) / (close + 1e-9)

    # 3. Microstructure proxies
    candle_range = np.maximum(high - low, 1e-6)
    feats["body_ratio"] = np.abs(close - open_p) / candle_range
    feats["upper_wick_ratio"] = (high - np.maximum(open_p, close)) / candle_range
    feats["lower_wick_ratio"] = (np.minimum(open_p, close) - low) / candle_range
    feats["buying_pressure"] = (close - low) / candle_range

    # 4. Volatility regime
    feats["atr_ratio"] = atr / (pd.Series(atr).rolling(48).mean().values + 1e-6)
    
    # 5. Session indicators
    feats["sin_hour"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    feats["cos_hour"] = np.cos(2 * np.pi * df["hour"] / 24.0)
    feats["day_of_week"] = df["day_of_week"]
    feats["is_london"] = ((df["hour"] >= 7) & (df["hour"] <= 16)).astype(int)
    feats["is_ny"] = ((df["hour"] >= 12) & (df["hour"] <= 20)).astype(int)
    feats["h1_trend"] = df["h1_trend"]

    feats.fillna(0.0, inplace=True)
    X = feats.values
    feature_names = list(feats.columns)

    # Label generation: Triple-barrier for Longs and Shorts
    print("Generating Triple-Barrier labels across dataset...")
    y_long = np.zeros(n, dtype=int)
    y_short = np.zeros(n, dtype=int)

    for i in range(n - max_hold):
        entry_p = open_p[i+1] # Next bar open
        cur_atr = (atr[i] / PIP_MULT)
        tp_dist = cur_atr * tp_mult
        sl_dist = cur_atr * sl_mult

        long_tp = entry_p + tp_dist
        long_sl = entry_p - sl_dist
        short_tp = entry_p - tp_dist
        short_sl = entry_p + sl_dist

        # Scan forward
        long_hit_tp = False
        long_hit_sl = False
        short_hit_tp = False
        short_hit_sl = False

        for k in range(1, max_hold + 1):
            idx = i + k
            h_k = high[idx]
            l_k = low[idx]

            # Long check (pessimistic)
            if not long_hit_tp and not long_hit_sl:
                if l_k <= long_sl:
                    long_hit_sl = True
                elif h_k >= long_tp:
                    long_hit_tp = True

            # Short check (pessimistic)
            if not short_hit_tp and not short_hit_sl:
                if h_k >= short_sl:
                    short_hit_sl = True
                elif l_k <= short_tp:
                    short_hit_tp = True

            if (long_hit_tp or long_hit_sl) and (short_hit_tp or short_hit_sl):
                break

        if long_hit_tp and not long_hit_sl:
            y_long[i] = 1
        if short_hit_tp and not short_hit_sl:
            y_short[i] = 1

    # Train separate LightGBM models on In-Sample
    print(f"Training LightGBM on In-Sample ({is_mask.sum():,} bars)...")
    lgb_params = {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "n_estimators": 250,
        "learning_rate": 0.04,
        "num_leaves": 31,
        "max_depth": 5,
        "min_child_samples": 50,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
        "verbose": -1,
        "n_jobs": -1
    }

    # Model for Long
    clf_long = lgb.LGBMClassifier(**lgb_params)
    clf_long.fit(X[is_mask], y_long[is_mask])
    probs_long = clf_long.predict_proba(X)[:, 1]

    # Model for Short
    clf_short = lgb.LGBMClassifier(**lgb_params)
    clf_short.fit(X[is_mask], y_short[is_mask])
    probs_short = clf_short.predict_proba(X)[:, 1]

    # Evaluate AUC
    auc_long_is = roc_auc_score(y_long[is_mask], probs_long[is_mask])
    auc_long_oos = roc_auc_score(y_long[oos_mask], probs_long[oos_mask])
    auc_short_is = roc_auc_score(y_short[is_mask], probs_short[is_mask])
    auc_short_oos = roc_auc_score(y_short[oos_mask], probs_short[oos_mask])

    print(f"Long AUC - IS: {auc_long_is:.3f}, OOS: {auc_long_oos:.3f}")
    print(f"Short AUC - IS: {auc_short_is:.3f}, OOS: {auc_short_oos:.3f}")

    # Generate signals
    signals = np.zeros(n, dtype=int)
    for i in range(n):
        # Liquid hours only (07:00 to 19:00 UTC)
        if 7 <= df["hour"].iloc[i] <= 19:
            if probs_long[i] >= prob_long_thresh and probs_long[i] > probs_short[i]:
                signals[i] = 1
            elif probs_short[i] >= prob_short_thresh and probs_short[i] > probs_long[i]:
                signals[i] = -1

    meta = {
        "auc_long_is": auc_long_is, "auc_long_oos": auc_long_oos,
        "auc_short_is": auc_short_is, "auc_short_oos": auc_short_oos,
        "feature_importances_long": dict(zip(feature_names, clf_long.feature_importances_)),
        "feature_importances_short": dict(zip(feature_names, clf_short.feature_importances_))
    }

    return signals, meta


# ==============================================================================
# MULTI-PARADIGM EXPERIMENT RUNNER
# ==============================================================================
def run_multi_paradigm_lab():
    df = load_gbpusd_master_data()
    n = len(df)

    # Chronological Split:
    # 70% In-Sample (~Sep 2022 to mid 2025)
    # 30% Out-Of-Sample (~mid 2025 to Sep 2026 - completely unseen)
    split_idx = int(n * 0.70)
    is_mask = np.zeros(n, dtype=bool)
    is_mask[:split_idx] = True
    oos_mask = np.zeros(n, dtype=bool)
    oos_mask[split_idx:] = True

    df_is = df.iloc[:split_idx].reset_index(drop=True)
    df_oos = df.iloc[split_idx:].reset_index(drop=True)

    print(f"\n=======================================================")
    print(f"GBP/USD RESEARCH LAB - MULTI-PARADIGM BENCHMARK")
    print(f"Total Dataset: {n:,} M15 bars ({df['time'].iloc[0]} to {df['time'].iloc[-1]})")
    print(f"In-Sample (IS): {split_idx:,} bars ({df['time'].iloc[0]} to {df['time'].iloc[split_idx-1]})")
    print(f"Out-of-Sample (OOS): {n - split_idx:,} bars ({df['time'].iloc[split_idx]} to {df['time'].iloc[-1]})")
    print(f"Pessimistic Execution: SL checks first, Spread: {SPREAD_PIPS} pips, No Breakeven")
    print(f"=======================================================\n")

    results = []

    # ----------------------------------------------------
    # SYSTEM 1: London ORB (Tokyo Compression)
    # ----------------------------------------------------
    print("Evaluating Paradigm 1: London ORB & Tokyo Compression...")
    sig_orb = generate_london_orb_signals(df, min_range_pips=15.0, max_range_pips=45.0, buffer_pips=2.0)
    
    res_orb_is = simulate_pure_trades(df_is, sig_orb[:split_idx], sl_atr_mult=1.5, tp_atr_mult=2.5, max_hold_bars=16)
    res_orb_oos = simulate_pure_trades(df_oos, sig_orb[split_idx:], sl_atr_mult=1.5, tp_atr_mult=2.5, max_hold_bars=16)
    res_orb_full = simulate_pure_trades(df, sig_orb, sl_atr_mult=1.5, tp_atr_mult=2.5, max_hold_bars=16)

    results.append({
        "System": "1. London ORB (Breakout)",
        "IS_Trades": res_orb_is["trades"], "IS_WR": res_orb_is["win_rate"], "IS_PF": res_orb_is["profit_factor"], "IS_Pips": res_orb_is["total_pips"],
        "OOS_Trades": res_orb_oos["trades"], "OOS_WR": res_orb_oos["win_rate"], "OOS_PF": res_orb_oos["profit_factor"], "OOS_Pips": res_orb_oos["total_pips"], "OOS_DD": res_orb_oos["max_dd_pct"],
        "Full_Pips": res_orb_full["total_pips"], "Full_PF": res_orb_full["profit_factor"], "Score": res_orb_oos["score"]
    })

    # ----------------------------------------------------
    # SYSTEM 2: Asian Liquidity Sweep (ICT Judas Swing)
    # ----------------------------------------------------
    print("Evaluating Paradigm 2: Asian Liquidity Sweep & Institutional Reversal...")
    sig_sweep = generate_asian_liquidity_sweep_signals(df, sweep_min_pips=3.0, sweep_max_pips=20.0, wick_ratio_min=0.30)
    
    res_sw_is = simulate_pure_trades(df_is, sig_sweep[:split_idx], sl_atr_mult=1.2, tp_atr_mult=2.5, max_hold_bars=16)
    res_sw_oos = simulate_pure_trades(df_oos, sig_sweep[split_idx:], sl_atr_mult=1.2, tp_atr_mult=2.5, max_hold_bars=16)
    res_sw_full = simulate_pure_trades(df, sig_sweep, sl_atr_mult=1.2, tp_atr_mult=2.5, max_hold_bars=16)

    results.append({
        "System": "2. Asian Liquidity Sweep",
        "IS_Trades": res_sw_is["trades"], "IS_WR": res_sw_is["win_rate"], "IS_PF": res_sw_is["profit_factor"], "IS_Pips": res_sw_is["total_pips"],
        "OOS_Trades": res_sw_oos["trades"], "OOS_WR": res_sw_oos["win_rate"], "OOS_PF": res_sw_oos["profit_factor"], "OOS_Pips": res_sw_oos["total_pips"], "OOS_DD": res_sw_oos["max_dd_pct"],
        "Full_Pips": res_sw_full["total_pips"], "Full_PF": res_sw_full["profit_factor"], "Score": res_sw_oos["score"]
    })

    # ----------------------------------------------------
    # SYSTEM 3: Sterling Concordance (Cable + EURGBP)
    # ----------------------------------------------------
    print("Evaluating Paradigm 3: Sterling Tri-Cross Concordance...")
    sig_conc = generate_sterling_concordance_signals(df, lookback_bars=4, rsi_period=14, rsi_oversold=44.0, rsi_overbought=56.0)
    
    res_cn_is = simulate_pure_trades(df_is, sig_conc[:split_idx], sl_atr_mult=1.5, tp_atr_mult=3.0, max_hold_bars=16)
    res_cn_oos = simulate_pure_trades(df_oos, sig_conc[split_idx:], sl_atr_mult=1.5, tp_atr_mult=3.0, max_hold_bars=16)
    res_cn_full = simulate_pure_trades(df, sig_conc, sl_atr_mult=1.5, tp_atr_mult=3.0, max_hold_bars=16)

    results.append({
        "System": "3. Sterling Cross Concordance",
        "IS_Trades": res_cn_is["trades"], "IS_WR": res_cn_is["win_rate"], "IS_PF": res_cn_is["profit_factor"], "IS_Pips": res_cn_is["total_pips"],
        "OOS_Trades": res_cn_oos["trades"], "OOS_WR": res_cn_oos["win_rate"], "OOS_PF": res_cn_oos["profit_factor"], "OOS_Pips": res_cn_oos["total_pips"], "OOS_DD": res_cn_oos["max_dd_pct"],
        "Full_Pips": res_cn_full["total_pips"], "Full_PF": res_cn_full["profit_factor"], "Score": res_cn_oos["score"]
    })

    # ----------------------------------------------------
    # SYSTEM 4: Multi-Timeframe Squeeze Expansion
    # ----------------------------------------------------
    print("Evaluating Paradigm 4: Multi-Timeframe Squeeze Expansion...")
    sig_sq = generate_squeeze_expansion_signals(df, bb_period=20, bb_mult=2.0, kc_mult=1.5, donchian_period=20)
    
    res_sq_is = simulate_pure_trades(df_is, sig_sq[:split_idx], sl_atr_mult=1.5, tp_atr_mult=3.0, max_hold_bars=16)
    res_sq_oos = simulate_pure_trades(df_oos, sig_sq[split_idx:], sl_atr_mult=1.5, tp_atr_mult=3.0, max_hold_bars=16)
    res_sq_full = simulate_pure_trades(df, sig_sq, sl_atr_mult=1.5, tp_atr_mult=3.0, max_hold_bars=16)

    results.append({
        "System": "4. Volatility Squeeze Expansion",
        "IS_Trades": res_sq_is["trades"], "IS_WR": res_sq_is["win_rate"], "IS_PF": res_sq_is["profit_factor"], "IS_Pips": res_sq_is["total_pips"],
        "OOS_Trades": res_sq_oos["trades"], "OOS_WR": res_sq_oos["win_rate"], "OOS_PF": res_sq_oos["profit_factor"], "OOS_Pips": res_sq_oos["total_pips"], "OOS_DD": res_sq_oos["max_dd_pct"],
        "Full_Pips": res_sq_full["total_pips"], "Full_PF": res_sq_full["profit_factor"], "Score": res_sq_oos["score"]
    })

    # ----------------------------------------------------
    # SYSTEM 5: Triple-Barrier LightGBM
    # ----------------------------------------------------
    print("Evaluating Paradigm 5: Triple-Barrier LightGBM...")
    sig_lgb, meta_lgb = train_and_predict_triple_barrier_lgbm(
        df, is_mask=is_mask, oos_mask=oos_mask,
        tp_mult=2.2, sl_mult=1.2, max_hold=16,
        prob_long_thresh=0.55, prob_short_thresh=0.45
    )
    
    res_lgb_is = simulate_pure_trades(df_is, sig_lgb[:split_idx], sl_atr_mult=1.2, tp_atr_mult=2.2, max_hold_bars=16)
    res_lgb_oos = simulate_pure_trades(df_oos, sig_lgb[split_idx:], sl_atr_mult=1.2, tp_atr_mult=2.2, max_hold_bars=16)
    res_lgb_full = simulate_pure_trades(df, sig_lgb, sl_atr_mult=1.2, tp_atr_mult=2.2, max_hold_bars=16)

    results.append({
        "System": "5. Triple-Barrier LightGBM",
        "IS_Trades": res_lgb_is["trades"], "IS_WR": res_lgb_is["win_rate"], "IS_PF": res_lgb_is["profit_factor"], "IS_Pips": res_lgb_is["total_pips"],
        "OOS_Trades": res_lgb_oos["trades"], "OOS_WR": res_lgb_oos["win_rate"], "OOS_PF": res_lgb_oos["profit_factor"], "OOS_Pips": res_lgb_oos["total_pips"], "OOS_DD": res_lgb_oos["max_dd_pct"],
        "Full_Pips": res_lgb_full["total_pips"], "Full_PF": res_lgb_full["profit_factor"], "Score": res_lgb_oos["score"]
    })

    df_res = pd.DataFrame(results)
    print("\n" + "="*95)
    print("INITIAL MULTI-PARADIGM BENCHMARK RESULTS (STRICT OUT-OF-SAMPLE VERIFICATION)")
    print("="*95)
    print(df_res.to_string(index=False))
    print("="*95)
    return df_res

if __name__ == "__main__":
    run_multi_paradigm_lab()
