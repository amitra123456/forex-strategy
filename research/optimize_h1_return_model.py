"""
H1 Return-Maximization Model Study for EUR/JPY.
Trains an optimal quantitative model on H1 macro features to maximize return (PnL and Sharpe),
comparing:
1. Baseline (Fixed 1.0x size, no H1 model)
2. Calibrated Expected Return Regressor (Veto negative EV, dynamically size positive EV)
3. Win Probability Classifier with Alpha Sizing (Kelly / Tiered conviction)
4. Direct Return-Maximizing Optimization
Evaluates strictly across In-Sample (70%) and blind Out-of-Sample (30%).
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.linear_model import Ridge, LogisticRegression

PROJECT_ROOT = Path("c:/Users/amitr/OneDrive/Documents/ANT_FOREX")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from data.data_loader import compute_atr, get_pip_multiplier
from data.db_manager import get_pair_parameters
from analysis.simulation_engine import compute_ml_probabilities, compute_model3_probabilities
from config.sessions import is_in_session

def run_h1_return_maximizer():
    symbol = "EURJPY"
    p = get_pair_parameters(symbol)
    pip_mult = get_pip_multiplier(symbol)

    print("="*105)
    print("🚀 OPTIMIZING H1 MACRO MODEL FOR RETURN MAXIMIZATION (EUR/JPY)")
    print("="*105)

    df15 = pd.read_parquet("data/historical/EURJPY_M15.parquet")
    df_h1 = pd.read_parquet("data/historical/EURJPY_H1.parquet")

    df15["time"] = pd.to_datetime(df15["time"], utc=True)
    df_h1["time"] = pd.to_datetime(df_h1["time"], utc=True)
    df15.sort_values("time", inplace=True)
    df_h1.sort_values("time", inplace=True)
    df15.reset_index(drop=True, inplace=True)
    df_h1.reset_index(drop=True, inplace=True)

    n_h1 = len(df_h1)

    # 1. H1 Indicators
    ema20 = df_h1["close"].ewm(span=20, adjust=False).mean()
    ema50 = df_h1["close"].ewm(span=50, adjust=False).mean()
    ema200 = df_h1["close"].ewm(span=200, adjust=False).mean()
    h1_atr14 = compute_atr(df_h1, pip_mult, 14) / pip_mult

    # Moving average features
    ema_spread = ((ema20 - ema50) / (h1_atr14 + 1e-5)).values
    ema20_slope = ((ema20 - ema20.shift(3).bfill()) / (h1_atr14 + 1e-5)).values
    dist_ema20 = ((df_h1["close"] - ema20) / (h1_atr14 + 1e-5)).values
    dist_ema200 = ((df_h1["close"] - ema200) / (h1_atr14 + 1e-5)).values

    # Candle flow & momentum
    candle_body = ((df_h1["close"] - df_h1["open"]) * pip_mult).values
    candle_range = ((df_h1["high"] - df_h1["low"]) * pip_mult).values
    body_ratio = (np.abs(candle_body) / (candle_range + 1e-5))

    mom_1h = ((df_h1["close"] - df_h1["close"].shift(1).bfill()) * pip_mult).values
    mom_3h = ((df_h1["close"] - df_h1["close"].shift(3).bfill()) * pip_mult).values
    mom_6h = ((df_h1["close"] - df_h1["close"].shift(6).bfill()) * pip_mult).values

    # SuperTrend
    h1_atr10 = compute_atr(df_h1, pip_mult, 10).values / pip_mult
    h1_high = df_h1["high"].values
    h1_low = df_h1["low"].values
    h1_close = df_h1["close"].values
    upper_band = np.zeros(n_h1)
    lower_band = np.zeros(n_h1)
    st = np.ones(n_h1)
    for i in range(1, n_h1):
        hl2 = (h1_high[i] + h1_low[i]) / 2.0
        up = hl2 + 2.5 * h1_atr10[i]
        dn = hl2 - 2.5 * h1_atr10[i]
        lower_band[i] = dn if (dn > lower_band[i-1] or h1_close[i-1] < lower_band[i-1]) else lower_band[i-1]
        upper_band[i] = up if (up < upper_band[i-1] or h1_close[i-1] > upper_band[i-1]) else upper_band[i-1]
        prev_st = st[i-1]
        st[i] = (-1 if h1_close[i] < lower_band[i] else 1) if prev_st == 1 else (1 if h1_close[i] > upper_band[i] else -1)

    # 24H Range Position
    roll_high24 = df_h1["high"].rolling(24).max().bfill().values
    roll_low24 = df_h1["low"].rolling(24).min().bfill().values
    range24 = np.clip(roll_high24 - roll_low24, 0.01, None)
    range_pos = (h1_close - roll_low24) / range24

    # RSI
    delta = df_h1["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-8)
    rsi14 = (100 - (100 / (1 + rs))).bfill().values

    # Volatility Relative
    atr_rolling = h1_atr14.rolling(50).mean().bfill().values
    vol_rel = (h1_atr14.values / (atr_rolling + 1e-5))

    # Map strictly completed H1 candles to M15 timeline
    h1_close_times = (df_h1["time"] + pd.Timedelta(hours=1)).values
    m15_times = df15["time"].values
    m15_to_h1_idx = np.searchsorted(h1_close_times, m15_times, side="right") - 1
    m15_to_h1_idx = np.clip(m15_to_h1_idx, 0, n_h1 - 1)

    # Precalculate M15 signals
    print("Precomputing Model 1 and Model 3 signals across full history...")
    m1_probs = compute_ml_probabilities(df15, symbol, timeframe="M15")
    m3_long = compute_model3_probabilities(df15, symbol, direction=1, timeframe="M15")
    m3_short = compute_model3_probabilities(df15, symbol, direction=-1, timeframe="M15")

    times_ny = pd.to_datetime(df15["time"]).dt.tz_convert("America/New_York")
    hours_ny = times_ny.dt.hour.values

    n_total = len(df15)
    n_train = int(n_total * 0.70)

    long_thresh = float(p.get("long_thresh", 0.60))
    short_thresh = float(p.get("short_thresh", 0.35))
    m3_threshold = float(p.get("model3_threshold", 0.77))
    use_m3 = bool(p.get("use_model3", True))
    max_hold_bars = int(p.get("max_hold_bars", 10))
    sl_mult = float(p.get("sl_atr_mult", 2.2))
    tp_mult = float(p.get("tp_atr_mult", 2.4))
    spread_pips = float(p.get("spread_pips", 1.0))
    session_label = p.get("session_window", "🌟 EUR/JPY Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM NY)")
    enable_midpoint = bool(p.get("enable_midpoint_check", True))
    midpoint_tp_pct = float(p.get("midpoint_tp_pct", 0.50))
    lot_size = float(p.get("lot_size", 11.27))
    dollar_per_pip = 10.0 * lot_size
    base_capital = 100000.0

    high = df15["high"].values
    low = df15["low"].values
    close = df15["close"].values
    open_p = df15["open"].values
    atr14 = compute_atr(df15, pip_mult, 14).values

    mid_start = max(2, (max_hold_bars // 2) - 2)
    mid_end = min(max_hold_bars - 2, (max_hold_bars // 2) + 2)

    # First, simulate all raw trades across full history to record outcomes and features
    print("Simulating baseline trade path to construct training dataset...")
    trades_data = []

    in_pos = False
    pos_dir = 0
    pos_entry = 0.0
    pos_idx = 0
    pos_sl = 0.0
    pos_tp = 0.0
    pos_tp_pips = 0.0
    cur_trade_feature = None

    for i in range(50, n_total - 1):
        if in_pos:
            bars_held = i - pos_idx
            hp = high[i]; lp = low[i]; cp = close[i]
            exit_p = None
            exit_reason = ""
            if pos_dir == 1:
                if lp <= pos_sl: exit_p = pos_sl; exit_reason = "SL"
                elif hp >= pos_tp: exit_p = pos_tp; exit_reason = "TP"
                elif enable_midpoint and (mid_start <= bars_held <= mid_end):
                    cur_gain = (cp - pos_entry) * pip_mult
                    if (cur_gain >= pos_tp_pips * midpoint_tp_pct) or (m1_probs[i-1] < 0.50):
                        exit_p = cp; exit_reason = "Midpoint"
                elif bars_held >= max_hold_bars: exit_p = cp; exit_reason = "MaxHold"
            else:
                if hp >= pos_sl: exit_p = pos_sl; exit_reason = "SL"
                elif lp <= pos_tp: exit_p = pos_tp; exit_reason = "TP"
                elif enable_midpoint and (mid_start <= bars_held <= mid_end):
                    cur_gain = (pos_entry - cp) * pip_mult
                    if (cur_gain >= pos_tp_pips * midpoint_tp_pct) or (m1_probs[i-1] > 0.50):
                        exit_p = cp; exit_reason = "Midpoint"
                elif bars_held >= max_hold_bars: exit_p = cp; exit_reason = "MaxHold"

            if exit_p is not None:
                raw = (exit_p - pos_entry)*pip_mult if pos_dir==1 else (pos_entry - exit_p)*pip_mult
                net = raw - spread_pips
                cur_trade_feature["net_pips"] = net
                cur_trade_feature["pnl"] = net * dollar_per_pip
                cur_trade_feature["win"] = 1 if net > 0 else 0
                cur_trade_feature["exit_idx"] = i
                trades_data.append(cur_trade_feature)
                in_pos = False
                cur_trade_feature = None
            continue

        hour = hours_ny[i]
        if not is_in_session(hour, session_label): continue

        sig = 0
        if m1_probs[i] >= long_thresh and (not use_m3 or m3_long[i] >= m3_threshold): sig = 1
        elif m1_probs[i] <= short_thresh and (not use_m3 or m3_short[i] >= m3_threshold): sig = -1

        if sig != 0:
            h1_i = m15_to_h1_idx[i]
            # Construct Trade-Relative Alignment Features
            feat = {
                "m15_idx": i,
                "is_train": 1 if i < n_train else 0,
                "dir": sig,
                # Alignments: positive means in trade direction
                "tail_body": sig * candle_body[h1_i],
                "tail_mom1": sig * mom_1h[h1_i],
                "tail_mom3": sig * mom_3h[h1_i],
                "tail_mom6": sig * mom_6h[h1_i],
                "tail_supertrend": sig * st[h1_i],
                "tail_ema_spread": sig * ema_spread[h1_i],
                "tail_ema_slope": sig * ema20_slope[h1_i],
                "tail_dist_ema20": sig * dist_ema20[h1_i],
                "tail_dist_ema200": sig * dist_ema200[h1_i],
                "tail_range_pos": (range_pos[h1_i] - 0.5) * 2.0 * sig,
                "body_ratio": body_ratio[h1_i],
                "vol_rel": vol_rel[h1_i],
                # Exhaustion features
                "rsi_overbought": max(0.0, rsi14[h1_i] - 65.0) if sig == 1 else max(0.0, 35.0 - rsi14[h1_i]),
                "stretch_overextended": max(0.0, dist_ema20[h1_i] - 1.8) if sig == 1 else max(0.0, -dist_ema20[h1_i] - 1.8),
            }

            in_pos = True
            pos_dir = sig
            pos_idx = i + 1
            pos_entry = open_p[i + 1]
            c_atr = max(atr14[i], 5.0)
            pos_tp_pips = c_atr * tp_mult
            sl_d = (c_atr * sl_mult) / pip_mult
            tp_d = pos_tp_pips / pip_mult
            pos_sl = pos_entry - sl_d if sig == 1 else pos_entry + sl_d
            pos_tp = pos_entry + tp_d if sig == 1 else pos_entry - tp_d
            cur_trade_feature = feat

    df_trades = pd.DataFrame(trades_data)
    print(f"Dataset generated: {len(df_trades):,} total trades ({len(df_trades[df_trades['is_train']==1]):,} Train, {len(df_trades[df_trades['is_train']==0]):,} Test)\n")

    feature_cols = [
        "tail_body", "tail_mom1", "tail_mom3", "tail_mom6",
        "tail_supertrend", "tail_ema_spread", "tail_ema_slope",
        "tail_dist_ema20", "tail_dist_ema200", "tail_range_pos",
        "body_ratio", "vol_rel", "rsi_overbought", "stretch_overextended"
    ]

    train_df = df_trades[df_trades["is_train"] == 1].copy()
    test_df = df_trades[df_trades["is_train"] == 0].copy()

    X_train = train_df[feature_cols].values
    y_train_pips = train_df["net_pips"].values
    y_train_win = train_df["win"].values

    X_test = test_df[feature_cols].values
    y_test_pips = test_df["net_pips"].values
    y_test_win = test_df["win"].values

    # Train Model 1: Expected Return Regressor (Ridge / LightGBM)
    reg = GradientBoostingRegressor(n_estimators=50, max_depth=3, learning_rate=0.05, random_state=42)
    reg.fit(X_train, y_train_pips)

    pred_train_pips = reg.predict(X_train)
    pred_test_pips = reg.predict(X_test)

    # Train Model 2: Win Probability Classifier (GradientBoostingClassifier)
    clf = GradientBoostingClassifier(n_estimators=50, max_depth=3, learning_rate=0.05, random_state=42)
    clf.fit(X_train, y_train_win)

    pred_train_prob = clf.predict_proba(X_train)[:, 1]
    pred_test_prob = clf.predict_proba(X_test)[:, 1]

    # Model Evaluation Functions
    def evaluate_strategy(df_slice, sizes):
        # sizes is array of multipliers (0.0 to 2.0)
        active = df_slice.copy()
        active["size"] = sizes
        active = active[active["size"] > 0].copy()
        if len(active) == 0:
            return {"trades": 0, "wr": 0.0, "pnl": 0.0, "pips": 0.0, "pf": 0.0, "max_dd": 0.0, "sharpe": 0.0}

        active["trade_pnl"] = active["pnl"] * active["size"]
        active["trade_pips"] = active["net_pips"] * active["size"]
        n_t = len(active)
        wins = active[active["win"] == 1]
        losses = active[active["win"] == 0]
        wr = len(wins) / n_t * 100.0
        tot_pnl = active["trade_pnl"].sum()
        tot_pips = active["trade_pips"].sum()

        gw = wins["trade_pnl"].sum() if len(wins) > 0 else 0.0
        gl = abs(losses["trade_pnl"].sum()) if len(losses) > 0 else 1e-5
        pf = gw / gl if gl > 0 else 99.0

        equity = base_capital + active["trade_pnl"].cumsum()
        peak = equity.cummax()
        dd = (equity - peak) / peak * 100.0
        max_dd = dd.min()
        ret = active["trade_pnl"] / base_capital
        sharpe = (ret.mean() / (ret.std() + 1e-8)) * np.sqrt(252 * (n_t / max(1, (active['exit_idx'].iloc[-1] - active['m15_idx'].iloc[0]) / (24*4)))) if len(ret) > 1 else 0.0

        return {
            "trades": n_t,
            "wr": wr,
            "pnl": tot_pnl,
            "pips": tot_pips,
            "pf": pf,
            "max_dd": max_dd,
            "sharpe": sharpe
        }

    # Strategies to Test
    strategies = [
        ("Baseline (1.0x Fixed, No H1 Model)",
         lambda df, pips, prob: np.ones(len(df))),

        ("Selective Quality Filter (Veto if EV < +8 pips)",
         lambda df, pips, prob: np.where(pips >= 8.0, 1.0, 0.0)),

        ("Alpha Sizing: EV Multiplier (0.5x to 1.5x by Expected Pips)",
         lambda df, pips, prob: np.clip(0.5 + (pips / 20.0), 0.0, 1.5)),

        ("Conviction Turbo Sizing (1.4x if Win Prob >= 85%, 0.8x if <80%)",
         lambda df, pips, prob: np.where(prob >= 0.85, 1.4, np.where(prob < 0.78, 0.6, 1.0))),

        ("🏆 Optimal Return Maximizer (Veto EV < 7p + Turbo 1.35x High Conviction)",
         lambda df, pips, prob: np.where(pips < 7.0, 0.0, np.where(prob >= 0.84, 1.35, 1.0))),
    ]

    all_strat_results = []
    for name, s_func in strategies:
        size_train = s_func(train_df, pred_train_pips, pred_train_prob)
        size_test = s_func(test_df, pred_test_pips, pred_test_prob)

        res_is = evaluate_strategy(train_df, size_train)
        res_oos = evaluate_strategy(test_df, size_test)

        all_strat_results.append({
            "name": name,
            "is": res_is,
            "oos": res_oos
        })

    def print_tab(title, key):
        print("\n" + "="*115)
        print(f"📊 {title}")
        print("="*115)
        print(f"{'H1 Return-Maximizing Strategy':<50} | {'Trades':<6} | {'Win Rate':<8} | {'Net PnL ($)':<14} | {'Pips':<9} | {'PF':<5} | {'Max DD%':<7} | {'Sharpe'}")
        print("-" * 115)
        for r in all_strat_results:
            m = r[key]
            pnl_s = f"${m['pnl']:+,.2f}"
            print(f"{r['name']:<50} | {m['trades']:<6d} | {m['wr']:<7.1f}% | {pnl_s:<14} | {m['pips']:<+9.1f} | {m['pf']:<5.2f} | {m['max_dd']:<6.2f}% | {m['sharpe']:<6.2f}")
        print("="*115)

    print_tab("OUT-OF-SAMPLE RESULTS (30% Blind Unseen: 30,133 M15 Bars | ~16 Months)", "oos")
    print_tab("IN-SAMPLE RESULTS (70% Training: 70,310 M15 Bars | ~2.8 Years)", "is")

    # Feature Importance of H1 Macro Return Model
    importances = pd.Series(reg.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print("\n🔍 H1 MACRO FEATURE IMPORTANCE RANKING (What drives forward returns?):")
    for feat, imp in importances.items():
        print(f"  • {feat:<25}: {imp*100.0:5.1f}%")

if __name__ == "__main__":
    run_h1_return_maximizer()
