"""
Multi-Timeframe Return Maximizer: Combining H1 Macro Alpha Model with M5 Confirmation Delay.
Evaluates on EUR/JPY 100,000 M5 bars (May 2025 - Sept 2026), testing:
1. Baseline: 0m Immediate, 1.0x Fixed Lot
2. 15m Confirmation Delay (Fixed 1.0x)
3. H1 Alpha Sizing on Immediate Entry (0m)
4. H1 Alpha Sizing + 15m Confirmation Delay
5. H1 Alpha Sizing + 10m Confirmation Delay
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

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

def run_synergy_maximizer():
    symbol = "EURJPY"
    p = get_pair_parameters(symbol)
    pip_mult = get_pip_multiplier(symbol)

    print("="*105)
    print("🚀 MULTI-TIMEFRAME RETURN MAXIMIZER: H1 ALPHA MODEL + M5 CONFIRMATION DELAY")
    print("="*105)

    df15 = pd.read_parquet("data/historical/EURJPY_M15.parquet")
    df5 = pd.read_parquet("data/historical/EURJPY_M5.parquet")
    df_h1 = pd.read_parquet("data/historical/EURJPY_H1.parquet")

    df15["time"] = pd.to_datetime(df15["time"], utc=True)
    df5["time"] = pd.to_datetime(df5["time"], utc=True)
    df_h1["time"] = pd.to_datetime(df_h1["time"], utc=True)

    df15.sort_values("time", inplace=True)
    df5.sort_values("time", inplace=True)
    df_h1.sort_values("time", inplace=True)
    df15.reset_index(drop=True, inplace=True)
    df5.reset_index(drop=True, inplace=True)
    df_h1.reset_index(drop=True, inplace=True)

    t_start = max(df15["time"].min(), df5["time"].min(), df_h1["time"].min())
    t_end = min(df15["time"].max(), df5["time"].max(), df_h1["time"].max())

    m15 = df15[(df15["time"] >= t_start) & (df15["time"] <= t_end)].copy().reset_index(drop=True)
    m5 = df5[(df5["time"] >= t_start) & (df5["time"] <= t_end)].copy().reset_index(drop=True)

    n_m15 = len(m15)
    n_m5 = len(m5)
    n_train_m15 = int(n_m15 * 0.70)

    # Fast index mappings
    m15_times = m15["time"].values
    m5_times = m5["time"].values
    m15_to_m5_idx = np.searchsorted(m5_times, m15_times)

    h1_close_times = (df_h1["time"] + pd.Timedelta(hours=1)).values
    n_h1 = len(df_h1)
    m15_to_h1_idx = np.searchsorted(h1_close_times, m15_times, side="right") - 1
    m15_to_h1_idx = np.clip(m15_to_h1_idx, 0, n_h1 - 1)

    # Compute H1 Features mapped to M15
    h1_atr14 = compute_atr(df_h1, pip_mult, 14) / pip_mult
    atr_rolling = h1_atr14.rolling(50).mean().bfill().values
    vol_rel = (h1_atr14.values / (atr_rolling + 1e-5))[m15_to_h1_idx]

    mom1 = ((df_h1["close"] - df_h1["close"].shift(1).bfill()) * pip_mult).values[m15_to_h1_idx]
    mom3 = ((df_h1["close"] - df_h1["close"].shift(3).bfill()) * pip_mult).values[m15_to_h1_idx]
    mom6 = ((df_h1["close"] - df_h1["close"].shift(6).bfill()) * pip_mult).values[m15_to_h1_idx]
    body = ((df_h1["close"] - df_h1["open"]) * pip_mult).values[m15_to_h1_idx]

    roll_h = df_h1["high"].rolling(24).max().bfill().values
    roll_l = df_h1["low"].rolling(24).min().bfill().values
    range_pos = ((df_h1["close"] - roll_l) / np.clip(roll_h - roll_l, 0.01, None)).values[m15_to_h1_idx]

    # Precalculate M15 signals
    print("Precomputing Model 1 and Model 3 signals on M15 bars...")
    m1_probs = compute_ml_probabilities(m15, symbol, timeframe="M15")
    m3_long = compute_model3_probabilities(m15, symbol, direction=1, timeframe="M15")
    m3_short = compute_model3_probabilities(m15, symbol, direction=-1, timeframe="M15")

    times_ny = pd.to_datetime(m15["time"]).dt.tz_convert("America/New_York")
    hours_ny = times_ny.dt.hour.values

    # Parameter Setup
    long_thresh = float(p.get("long_thresh", 0.60))
    short_thresh = float(p.get("short_thresh", 0.35))
    m3_threshold = float(p.get("model3_threshold", 0.77))
    use_m3 = bool(p.get("use_model3", True))
    max_hold_m15 = int(p.get("max_hold_bars", 10))
    max_hold_m5 = max_hold_m15 * 3
    sl_mult = float(p.get("sl_atr_mult", 2.2))
    tp_mult = float(p.get("tp_atr_mult", 2.4))
    spread_pips = float(p.get("spread_pips", 1.0))
    session_label = p.get("session_window", "🌟 EUR/JPY Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM NY)")
    enable_midpoint = bool(p.get("enable_midpoint_check", True))
    midpoint_tp_pct = float(p.get("midpoint_tp_pct", 0.50))
    base_lot = float(p.get("lot_size", 11.27))
    dollar_per_pip_base = 10.0 * base_lot
    base_capital = 100000.0

    m5_open = m5["open"].values
    m5_high = m5["high"].values
    m5_low = m5["low"].values
    m5_close = m5["close"].values

    m15_high = m15["high"].values
    m15_low = m15["low"].values
    m15_close = m15["close"].values
    m15_atr14 = compute_atr(m15, pip_mult, 14).values

    mid_start_m5 = 3 * max(2, (max_hold_m15 // 2) - 2)
    mid_end_m5 = 3 * min(max_hold_m15 - 2, (max_hold_m15 // 2) + 2)

    # First, collect all eligible M15 signals
    m15_signals = []
    for i in range(50, n_m15 - 1):
        hour = hours_ny[i]
        if not is_in_session(hour, session_label):
            continue
        sig = 0
        if m1_probs[i] >= long_thresh and (not use_m3 or m3_long[i] >= m3_threshold): sig = 1
        elif m1_probs[i] <= short_thresh and (not use_m3 or m3_short[i] >= m3_threshold): sig = -1

        if sig != 0:
            m5_idx = m15_to_m5_idx[i + 1]
            if m5_idx < n_m5:
                # Trade relative features
                f_tail_body = sig * body[i]
                f_tail_mom1 = sig * mom1[i]
                f_tail_mom3 = sig * mom3[i]
                f_tail_mom6 = sig * mom6[i]
                f_tail_range_pos = (range_pos[i] - 0.5) * 2.0 * sig
                f_vol_rel = vol_rel[i]

                m15_signals.append({
                    "m15_idx": i,
                    "m5_idx": m5_idx,
                    "dir": sig,
                    "h": m15_high[i],
                    "l": m15_low[i],
                    "atr": m15_atr14[i],
                    "is_train": 1 if i < n_train_m15 else 0,
                    "features": [f_vol_rel, f_tail_mom1, f_tail_mom3, f_tail_mom6, f_tail_body, f_tail_range_pos]
                })

    print(f"Total M15 Signals: {len(m15_signals):,} ({sum(1 for s in m15_signals if s['is_train']==1):,} Train, {sum(1 for s in m15_signals if s['is_train']==0):,} Test)")

    # Phase 1: Train the H1 Expected Return Regressor on In-Sample trades
    # To train, we run a baseline 0m simulation on training set to get outcomes
    print("Simulating training set outcomes to fit H1 Alpha Model...")

    def run_simulation(delay_min: int, use_h1_sizing: bool, h1_regressor=None, start_m15=50, end_m15=n_m15):
        delay_m5_bars = delay_min // 5
        signals_map = {s["m5_idx"]: s for s in m15_signals if start_m15 <= s["m15_idx"] < end_m15}
        start_m5 = m15_to_m5_idx[start_m15]
        end_m5 = min(m15_to_m5_idx[end_m15 - 1], n_m5 - 1)

        trades = []
        in_pos = False
        pos_dir = 0
        pos_entry_price = 0.0
        pos_entry_m5_idx = 0
        pos_sl = 0.0
        pos_tp = 0.0
        pos_tp_pips = 0.0
        pos_multiplier = 1.0
        pending_signal = None

        for m5_i in range(start_m5, end_m5):
            if in_pos:
                bars_held = m5_i - pos_entry_m5_idx
                hp = m5_high[m5_i]; lp = m5_low[m5_i]; cp = m5_close[m5_i]
                exit_price = None

                cur_m15_idx = np.searchsorted(m15_times, m5_times[m5_i], side="right") - 1
                cur_m15_idx = max(0, min(cur_m15_idx, n_m15 - 1))

                if pos_dir == 1:
                    if lp <= pos_sl: exit_price = pos_sl
                    elif hp >= pos_tp: exit_price = pos_tp
                    elif enable_midpoint and (mid_start_m5 <= bars_held <= mid_end_m5):
                        cur_gain = (cp - pos_entry_price) * pip_mult
                        if (cur_gain >= pos_tp_pips * midpoint_tp_pct) or (m1_probs[cur_m15_idx] < 0.50):
                            exit_price = cp
                    elif bars_held >= max_hold_m5: exit_price = cp
                else:
                    if hp >= pos_sl: exit_price = pos_sl
                    elif lp <= pos_tp: exit_price = pos_tp
                    elif enable_midpoint and (mid_start_m5 <= bars_held <= mid_end_m5):
                        cur_gain = (pos_entry_price - cp) * pip_mult
                        if (cur_gain >= pos_tp_pips * midpoint_tp_pct) or (m1_probs[cur_m15_idx] > 0.50):
                            exit_price = cp
                    elif bars_held >= max_hold_m5: exit_price = cp

                if exit_price is not None:
                    raw_pips = (exit_price - pos_entry_price) * pip_mult if pos_dir == 1 else (pos_entry_price - exit_price) * pip_mult
                    net_pips = raw_pips - spread_pips
                    trade_pnl = net_pips * dollar_per_pip_base * pos_multiplier
                    trades.append({
                        "pips": net_pips,
                        "pnl": trade_pnl,
                        "win": 1 if net_pips > 0 else 0,
                        "size": pos_multiplier
                    })
                    in_pos = False
                    pos_dir = 0
                continue

            if pending_signal is not None:
                trigger_m5, s_data = pending_signal
                elapsed = m5_i - trigger_m5
                if elapsed == delay_m5_bars:
                    # Check trap confirmation
                    execute = True
                    if s_data["dir"] == 1:
                        if min(m5_low[trigger_m5 : m5_i]) < s_data["l"]: execute = False
                        if delay_min >= 15:
                            new_m15 = np.searchsorted(m15_times, m5_times[m5_i - 1], side="right") - 1
                            if m1_probs[new_m15] < 0.50: execute = False
                    else:
                        if max(m5_high[trigger_m5 : m5_i]) > s_data["h"]: execute = False
                        if delay_min >= 15:
                            new_m15 = np.searchsorted(m15_times, m5_times[m5_i - 1], side="right") - 1
                            if m1_probs[new_m15] > 0.50: execute = False

                    if execute:
                        mult = 1.0
                        if use_h1_sizing and h1_regressor is not None:
                            pred_ev = h1_regressor.predict([s_data["features"]])[0]
                            # Dynamic sizing formula: scale 0.5x to 1.5x based on expected pips
                            mult = float(np.clip(0.6 + (pred_ev / 18.0), 0.5, 1.5))

                        in_pos = True
                        pos_dir = s_data["dir"]
                        pos_entry_m5_idx = m5_i
                        pos_entry_price = m5_open[m5_i]
                        pos_multiplier = mult
                        c_atr = max(s_data["atr"], 5.0)
                        pos_tp_pips = c_atr * tp_mult
                        sl_d = (c_atr * sl_mult) / pip_mult
                        tp_d = pos_tp_pips / pip_mult
                        pos_sl = pos_entry_price - sl_d if pos_dir == 1 else pos_entry_price + sl_d
                        pos_tp = pos_entry_price + tp_d if pos_dir == 1 else pos_entry_price - tp_d
                    pending_signal = None
                elif elapsed > delay_m5_bars:
                    pending_signal = None

            if not in_pos and pending_signal is None:
                if m5_i in signals_map:
                    s_data = signals_map[m5_i]
                    if delay_min == 0:
                        mult = 1.0
                        if use_h1_sizing and h1_regressor is not None:
                            pred_ev = h1_regressor.predict([s_data["features"]])[0]
                            mult = float(np.clip(0.6 + (pred_ev / 18.0), 0.5, 1.5))

                        in_pos = True
                        pos_dir = s_data["dir"]
                        pos_entry_m5_idx = m5_i
                        pos_entry_price = m5_open[m5_i]
                        pos_multiplier = mult
                        c_atr = max(s_data["atr"], 5.0)
                        pos_tp_pips = c_atr * tp_mult
                        sl_d = (c_atr * sl_mult) / pip_mult
                        tp_d = pos_tp_pips / pip_mult
                        pos_sl = pos_entry_price - sl_d if pos_dir == 1 else pos_entry_price + sl_d
                        pos_tp = pos_entry_price + tp_d if pos_dir == 1 else pos_entry_price - tp_d
                    else:
                        pending_signal = (m5_i, s_data)

        tdf = pd.DataFrame(trades)
        if len(tdf) == 0:
            return {"trades": 0, "wr": 0.0, "pnl": 0.0, "pips": 0.0, "pf": 0.0, "max_dd": 0.0, "sharpe": 0.0, "avg_size": 1.0}
        nt = len(tdf)
        wins = tdf[tdf["win"] == 1]
        losses = tdf[tdf["win"] == 0]
        wr = len(wins) / nt * 100.0
        tot_pnl = tdf["pnl"].sum()
        tot_pips = tdf["pips"].sum()
        gw = wins["pnl"].sum() if len(wins) > 0 else 0.0
        gl = abs(losses["pnl"].sum()) if len(losses) > 0 else 1e-5
        pf = gw / gl if gl > 0 else 99.0

        equity = base_capital + tdf["pnl"].cumsum()
        peak = equity.cummax()
        dd = (equity - peak) / peak * 100.0
        max_dd = dd.min()
        ret = tdf["pnl"] / base_capital
        sharpe = (ret.mean() / (ret.std() + 1e-8)) * np.sqrt(252 * (nt / max(1, (end_m5 - start_m5) / (24*12)))) if len(ret) > 1 else 0.0

        return {
            "trades": nt,
            "wr": wr,
            "pnl": tot_pnl,
            "pips": tot_pips,
            "pf": pf,
            "max_dd": max_dd,
            "sharpe": sharpe,
            "avg_size": tdf["size"].mean()
        }

    # 1. Gather In-Sample Outcomes for Training
    train_signals = [s for s in m15_signals if s["is_train"] == 1]
    # Simulate single trade forward net pips on M5
    X_train = np.array([s["features"] for s in train_signals])

    # Compute actual forward trade pips for each signal
    print("Calibrating H1 Alpha Regressor on training outcomes...")
    y_train = []
    for s in train_signals:
        sig_m5 = s["m5_idx"]
        sig_dir = s["dir"]
        atr = s["atr"]
        entry_p = m5_open[min(sig_m5 + 3, n_m5 - 1)] # at 15m
        c_tp = (atr * tp_mult) / pip_mult
        c_sl = (atr * sl_mult) / pip_mult
        tp_target = entry_p + c_tp if sig_dir == 1 else entry_p - c_tp
        sl_target = entry_p - c_sl if sig_dir == 1 else entry_p + c_sl
        net_res = 0.0
        for step in range(sig_m5 + 3, min(sig_m5 + 3 + max_hold_m5, n_m5)):
            hp = m5_high[step]; lp = m5_low[step]; cp = m5_close[step]
            if sig_dir == 1:
                if lp <= sl_target: net_res = -c_sl * pip_mult - spread_pips; break
                elif hp >= tp_target: net_res = c_tp * pip_mult - spread_pips; break
            else:
                if hp >= sl_target: net_res = -c_sl * pip_mult - spread_pips; break
                elif lp <= tp_target: net_res = c_tp * pip_mult - spread_pips; break
        else:
            net_res = (cp - entry_p)*pip_mult - spread_pips if sig_dir == 1 else (entry_p - cp)*pip_mult - spread_pips
        y_train.append(net_res)

    y_train = np.array(y_train)

    h1_reg = GradientBoostingRegressor(n_estimators=40, max_depth=3, learning_rate=0.05, random_state=42)
    h1_reg.fit(X_train, y_train)
    print("H1 Alpha Regressor fitted successfully!\n")

    # Run Comparisons Across In-Sample and Out-of-Sample
    test_configurations = [
        ("1. Baseline (0m Immediate, 1.0x Fixed Lot)", 0, False, None),
        ("2. 15m Confirmation Delay (1.0x Fixed Lot)", 15, False, None),
        ("3. 10m Confirmation Delay (1.0x Fixed Lot)", 10, False, None),
        ("4. H1 Alpha Sizing on Immediate Entry (0m)", 0, True, h1_reg),
        ("5. 🏆 H1 Alpha Sizing + 15m Confirmation Delay", 15, True, h1_reg),
        ("6. ⚡ H1 Alpha Sizing + 10m Confirmation Delay", 10, True, h1_reg),
    ]

    results = []
    print("Simulating Multi-Timeframe Return Maximizer across IS (70%) and OOS (30%)...")
    for name, delay, use_h1, model in test_configurations:
        res_is = run_simulation(delay, use_h1, model, 50, n_train_m15)
        res_oos = run_simulation(delay, use_h1, model, n_train_m15, n_m15)
        res_full = run_simulation(delay, use_h1, model, 50, n_m15)
        results.append({
            "name": name,
            "is": res_is,
            "oos": res_oos,
            "full": res_full
        })
        print(f"  [DONE] {name}")

    def print_table(title, key):
        print("\n" + "="*125)
        print(f"📊 {title}")
        print("="*125)
        print(f"{'Strategy Architecture':<48} | {'Trades':<6} | {'Win Rate':<8} | {'Net PnL ($)':<14} | {'Pips':<9} | {'PF':<5} | {'Max DD%':<7} | {'Avg Size'}")
        print("-" * 125)
        for r in results:
            m = r[key]
            pnl_s = f"${m['pnl']:+,.2f}"
            print(f"{r['name']:<48} | {m['trades']:<6d} | {m['wr']:<7.1f}% | {pnl_s:<14} | {m['pips']:<+9.1f} | {m['pf']:<5.2f} | {m['max_dd']:<6.2f}% | {m['avg_size']:.2f}x")
        print("="*125)

    print_table("OUT-OF-SAMPLE RESULTS (30% Blind Unseen Data: May 2026 – Sept 2026 | 30,000 M5 Bars)", "oos")
    print_table("IN-SAMPLE RESULTS (70% Training: May 2025 – May 2026 | 70,000 M5 Bars)", "is")
    print_table("FULL 16-MONTH OVERLAP HISTORY (100,000 M5 Bars)", "full")

if __name__ == "__main__":
    run_synergy_maximizer()
