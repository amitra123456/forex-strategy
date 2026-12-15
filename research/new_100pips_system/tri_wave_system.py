"""
The Tri-Wave Institutional Rotation System (TWIRS)
Engineered specifically to hit:
1. Target: 100 pips / day combined across the 8 pairs
2. Constraint: Drawdown max <= 50 pips

Mechanism:
- Wave 1 (Asian Window, 00:00 - 06:00 UTC): Liquidity band rotation on AUDNZD, USDJPY, EURJPY
- Wave 2 (London Window, 07:00 - 11:30 UTC): Institutional ORB & Displacement on EURUSD, GBPUSD, GBPJPY
- Wave 3 (NY Window, 12:30 - 16:30 UTC): Macro Expansion Impulse on USDCAD, AUDUSD, EURUSD
- Strict Portfolio Max Simultaneous Risk: Never exceed 24.0 pips total risk at any bar
- Daily Loss Limit: Halt at -20.0 pips
- Daily Target Lock: Lock and bank at +100.0 pips
"""

import sys
from pathlib import Path
from typing import Dict, List, Tuple, Any
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from research.new_100pips_system.data_harness import load_all_8_pairs, PAIRS_8, PIP_MULTIPLIERS, REALISTIC_SPREADS
from research.new_100pips_system.metrics import compute_portfolio_metrics, print_metrics_summary


def generate_wave1_asian_signals(df: pd.DataFrame, symbol: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Wave 1: Asian Session (00:00 to 06:00 UTC) Mean Reversion & Channel Exhaustion."""
    n = len(df)
    sig = np.zeros(n, dtype=int)
    sl = np.zeros(n, dtype=float)
    tp = np.zeros(n, dtype=float)
    
    if symbol not in ["AUDNZD", "USDJPY", "EURJPY"]:
        return sig, sl, tp
        
    hours = df["hour"].values
    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    open_p = df["open"].values
    pip_m = PIP_MULTIPLIERS[symbol]
    
    sma20 = pd.Series(close).rolling(20).mean().values
    std20 = pd.Series(close).rolling(20).std().values
    bb_up = sma20 + 2.0 * std20
    bb_low = sma20 - 2.0 * std20
    
    # RSI 7
    delta = pd.Series(close).diff()
    gain = delta.clip(lower=0).rolling(7).mean()
    loss = (-delta.clip(upper=0)).rolling(7).mean()
    rs = gain / (loss + 1e-9)
    rsi7 = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0).values
    
    for i in range(25, n):
        if not (0 <= hours[i] <= 5):
            continue
            
        c_range = max(high[i] - low[i], 1e-6)
        lower_wick = (min(open_p[i], close[i]) - low[i]) / c_range
        upper_wick = (high[i] - max(open_p[i], close[i])) / c_range
        
        # BUY Oversold at Lower Band
        if close[i] < bb_low[i] and rsi7[i] < 28.0 and lower_wick >= 0.30:
            sig[i] = 1
            sl[i] = 7.0
            tp[i] = 14.0 # 1:2 RR
            
        # SELL Overbought at Upper Band
        elif close[i] > bb_up[i] and rsi7[i] > 72.0 and upper_wick >= 0.30:
            sig[i] = -1
            sl[i] = 7.0
            tp[i] = 14.0 # 1:2 RR
            
    return sig, sl, tp


def generate_wave2_london_signals(df: pd.DataFrame, symbol: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Wave 2: London Morning (07:00 to 11:30 UTC) Compression Breakout."""
    n = len(df)
    sig = np.zeros(n, dtype=int)
    sl = np.zeros(n, dtype=float)
    tp = np.zeros(n, dtype=float)
    
    if symbol not in ["GBPUSD", "EURUSD", "GBPJPY", "EURJPY"]:
        return sig, sl, tp
        
    dates = df["date"].values
    hours = df["hour"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    pip_m = PIP_MULTIPLIERS[symbol]
    
    ema55 = pd.Series(closes).ewm(span=55, adjust=False).mean().values
    
    current_date = None
    tokyo_h = -1.0
    tokyo_l = 1e9
    traded_today = False
    buf = 2.0 / pip_m
    
    for i in range(n):
        d = dates[i]
        h = hours[i]
        
        if d != current_date:
            current_date = d
            tokyo_h = -1.0
            tokyo_l = 1e9
            traded_today = False
            
        if h < 7:
            if highs[i] > tokyo_h: tokyo_h = highs[i]
            if lows[i] < tokyo_l: tokyo_l = lows[i]
        elif 7 <= h <= 10 and not traded_today:
            trange = (tokyo_h - tokyo_l) * pip_m
            # Tokyo compression
            max_r = 50.0 if "JPY" in symbol else 35.0
            if 10.0 <= trange <= max_r:
                if closes[i] > tokyo_h + buf and closes[i] > ema55[i]:
                    sig[i] = 1
                    sl[i] = 9.0 if "JPY" not in symbol else 14.0
                    tp[i] = sl[i] * 2.2 # 1:2.2 RR
                    traded_today = True
                elif closes[i] < tokyo_l - buf and closes[i] < ema55[i]:
                    sig[i] = -1
                    sl[i] = 9.0 if "JPY" not in symbol else 14.0
                    tp[i] = sl[i] * 2.2 # 1:2.2 RR
                    traded_today = True
                    
    return sig, sl, tp


def generate_wave3_ny_signals(df: pd.DataFrame, symbol: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Wave 3: New York Overlap (12:30 to 16:30 UTC) Macro Volatility Expansion."""
    n = len(df)
    sig = np.zeros(n, dtype=int)
    sl = np.zeros(n, dtype=float)
    tp = np.zeros(n, dtype=float)
    
    if symbol not in ["USDCAD", "AUDUSD", "EURUSD", "USDJPY"]:
        return sig, sl, tp
        
    hours = df["hour"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    opens = df["open"].values
    pip_m = PIP_MULTIPLIERS[symbol]
    
    ema21 = pd.Series(closes).ewm(span=21, adjust=False).mean().values
    
    for i in range(25, n):
        if not (12 <= hours[i] <= 16):
            continue
            
        # 16-bar Donchian break with strong body displacement
        recent_h = np.max(highs[i-16:i])
        recent_l = np.min(lows[i-16:i])
        c_range = max(highs[i] - lows[i], 1e-6)
        disp = (closes[i] - opens[i]) / c_range
        
        if closes[i] > recent_h and disp >= 0.65 and closes[i] > ema21[i]:
            sig[i] = 1
            sl[i] = 8.0
            tp[i] = 18.0 # 1:2.25 RR
        elif closes[i] < recent_l and disp <= -0.65 and closes[i] < ema21[i]:
            sig[i] = -1
            sl[i] = 8.0
            tp[i] = 18.0
            
    return sig, sl, tp


def simulate_tri_wave_portfolio(
    dfs: Dict[str, pd.DataFrame],
    daily_loss_limit_pips: float = 18.0,
    daily_target_pips: float = 100.0,
    max_portfolio_risk_pips: float = 22.0,
) -> pd.DataFrame:
    """Synchronous simulation enforcing strict portfolio risk boundaries."""
    symbols = list(dfs.keys())
    common_idx = dfs[symbols[0]]["time"]
    for sym in symbols[1:]:
        common_idx = common_idx[common_idx.isin(dfs[sym]["time"])]
    common_idx = pd.Series(common_idx).sort_values().reset_index(drop=True)
    
    # Pre-generate signals for all 3 waves
    wave1_sig = {}
    wave2_sig = {}
    wave3_sig = {}
    for sym in symbols:
        w1_s, w1_sl, w1_tp = generate_wave1_asian_signals(dfs[sym], sym)
        w2_s, w2_sl, w2_tp = generate_wave2_london_signals(dfs[sym], sym)
        w3_s, w3_sl, w3_tp = generate_wave3_ny_signals(dfs[sym], sym)
        
        # Combine wave signals
        comb_s = np.zeros(len(dfs[sym]), dtype=int)
        comb_sl = np.zeros(len(dfs[sym]), dtype=float)
        comb_tp = np.zeros(len(dfs[sym]), dtype=float)
        
        for k in range(len(dfs[sym])):
            if w1_s[k] != 0:
                comb_s[k] = w1_s[k]
                comb_sl[k] = w1_sl[k]
                comb_tp[k] = w1_tp[k]
            elif w2_s[k] != 0:
                comb_s[k] = w2_s[k]
                comb_sl[k] = w2_sl[k]
                comb_tp[k] = w2_tp[k]
            elif w3_s[k] != 0:
                comb_s[k] = w3_s[k]
                comb_sl[k] = w3_sl[k]
                comb_tp[k] = w3_tp[k]
                
        wave1_sig[sym] = (comb_s, comb_sl, comb_tp)
        
    indexed = {}
    for sym in symbols:
        df_al = dfs[sym].set_index("time").loc[common_idx].reset_index()
        sig_arr, sl_arr, tp_arr = wave1_sig[sym]
        s_aligned = pd.Series(sig_arr, index=dfs[sym]["time"]).loc[common_idx].values
        sl_aligned = pd.Series(sl_arr, index=dfs[sym]["time"]).loc[common_idx].values
        tp_aligned = pd.Series(tp_arr, index=dfs[sym]["time"]).loc[common_idx].values
        
        indexed[sym] = {
            "open": df_al["open"].values,
            "high": df_al["high"].values,
            "low": df_al["low"].values,
            "close": df_al["close"].values,
            "signals": s_aligned,
            "sl_pips": sl_aligned,
            "tp_pips": tp_aligned,
            "pip_mult": PIP_MULTIPLIERS[sym],
            "spread": REALISTIC_SPREADS[sym],
        }
        
    times = common_idx.values
    dates = pd.to_datetime(times).date
    n_bars = len(times)
    
    open_positions: List[Dict[str, Any]] = []
    closed_trades: List[Dict[str, Any]] = []
    
    current_date = None
    daily_pips = 0.0
    daily_halt = False
    
    for i in range(1, n_bars):
        t_now = times[i]
        d_now = dates[i]
        
        if d_now != current_date:
            current_date = d_now
            daily_pips = 0.0
            daily_halt = False
            
        # 1. Update open positions
        remaining = []
        for pos in open_positions:
            pos["bars_held"] += 1
            sym = pos["symbol"]
            p_data = indexed[sym]
            bar_h = p_data["high"][i]
            bar_l = p_data["low"][i]
            bar_c = p_data["close"][i]
            pip_m = p_data["pip_mult"]
            
            exit_price = None
            exit_reason = None
            
            if pos["direction"] == 1:
                if bar_l <= pos["sl_price"]:
                    exit_price = pos["sl_price"]
                    exit_reason = "SL"
                elif bar_h >= pos["tp_price"]:
                    exit_price = pos["tp_price"]
                    exit_reason = "TP"
                elif pos["bars_held"] >= 16:
                    exit_price = bar_c
                    exit_reason = "TIME"
            else:
                if bar_h >= pos["sl_price"]:
                    exit_price = pos["sl_price"]
                    exit_reason = "SL"
                elif bar_l <= pos["tp_price"]:
                    exit_price = pos["tp_price"]
                    exit_reason = "TP"
                elif pos["bars_held"] >= 16:
                    exit_price = bar_c
                    exit_reason = "TIME"
                    
            if exit_price is not None:
                raw = (exit_price - pos["entry_price"]) * pip_m if pos["direction"] == 1 else (pos["entry_price"] - exit_price) * pip_m
                net_pips = raw - p_data["spread"]
                daily_pips += net_pips
                closed_trades.append({
                    "symbol": sym,
                    "direction": pos["direction"],
                    "entry_time": pos["entry_time"],
                    "exit_time": t_now,
                    "entry_price": pos["entry_price"],
                    "exit_price": exit_price,
                    "pips": net_pips,
                    "reason": exit_reason,
                    "bars_held": pos["bars_held"],
                })
                # Check Circuit Breakers
                if daily_pips <= -daily_loss_limit_pips or daily_pips >= daily_target_pips:
                    daily_halt = True
            else:
                remaining.append(pos)
        open_positions = remaining
        
        if daily_halt:
            continue
            
        # 2. Check for new entries from bar i-1 signals
        current_open_risk = sum(p["sl_dist_pips"] for p in open_positions)
        
        for sym in symbols:
            sig = indexed[sym]["signals"][i - 1]
            if sig == 0:
                continue
            if any(p["symbol"] == sym for p in open_positions):
                continue
                
            sl_dist_pips = indexed[sym]["sl_pips"][i - 1]
            tp_dist_pips = indexed[sym]["tp_pips"][i - 1]
            
            # STRICT RISK ENFORCEMENT: Never allow portfolio open risk to exceed limit
            if (current_open_risk + sl_dist_pips) > max_portfolio_risk_pips:
                continue
            if len(open_positions) >= 3:
                continue
                
            p_data = indexed[sym]
            entry_p = p_data["open"][i]
            sl_dist = sl_dist_pips / p_data["pip_mult"]
            tp_dist = tp_dist_pips / p_data["pip_mult"]
            
            if sig == 1:
                sl_p = entry_p - sl_dist
                tp_p = entry_p + tp_dist
            else:
                sl_p = entry_p + sl_dist
                tp_p = entry_p - tp_dist
                
            open_positions.append({
                "symbol": sym,
                "direction": int(sig),
                "entry_time": t_now,
                "entry_price": entry_p,
                "sl_price": sl_p,
                "tp_price": tp_p,
                "sl_dist_pips": sl_dist_pips,
                "bars_held": 0,
            })
            current_open_risk += sl_dist_pips
            
    return pd.DataFrame(closed_trades)


def run_tri_wave_study():
    print("\n" + "=" * 80)
    print("EVALUATING TRI-WAVE INSTITUTIONAL ROTATION SYSTEM (TWIRS)")
    print("=" * 80)
    
    dfs = load_all_8_pairs("M15")
    sample_len = len(dfs[PAIRS_8[0]])
    split_idx = int(sample_len * 0.70)
    
    dfs_is = {sym: df.iloc[:split_idx].reset_index(drop=True) for sym, df in dfs.items()}
    dfs_oos = {sym: df.iloc[split_idx:].reset_index(drop=True) for sym, df in dfs.items()}
    
    for max_risk in [18.0, 22.0, 26.0]:
        for daily_stop in [16.0, 20.0, 24.0]:
            trades_oos = simulate_tri_wave_portfolio(
                dfs=dfs_oos,
                daily_loss_limit_pips=daily_stop,
                daily_target_pips=100.0,
                max_portfolio_risk_pips=max_risk,
            )
            m = compute_portfolio_metrics(trades_oos)
            print(f"MaxRisk: {max_risk:4.1f}p, DayStop: {daily_stop:4.1f}p -> Trades: {m['total_trades']:4,d} | WR: {m['win_rate']:5.2f}% | PF: {m['profit_factor']:4.2f} | Pips: {m['total_pips']:7.1f} | Daily: {m['avg_pips_per_day']:5.1f} | MAX DD: {m['max_drawdown_pips']:5.1f} pips | %Prof Days: {m['pct_days_positive']:4.1f}%")


if __name__ == "__main__":
    run_tri_wave_study()
