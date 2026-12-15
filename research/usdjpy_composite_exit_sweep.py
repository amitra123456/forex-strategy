"""
USD/JPY 1-Year Backtest (Oct 2025 - Oct 2026)
Entry Values: M1 >= 0.68, M3 >= 0.70
Sweeping M1/M3 Composite Exit Weights (50/50 to 90/10) to cut losing trades early.
"""

import sys
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timezone
import warnings
warnings.filterwarnings("ignore")

from research.usdjpy_dual_engine_system import load_dataset

def run_composite_exit_sweep():
    print("="*95)
    print("🚀 LOADING USD/JPY 1-YEAR HOLDOUT (Oct 1, 2025 to Oct 1, 2026)...")
    print("="*95)

    df = load_dataset()
    df_1y = df[(df["time"] >= "2025-10-01") & (df["time"] <= "2026-10-01")].copy().reset_index(drop=True)
    n_bars = len(df_1y)

    live_dir = PROJECT_ROOT / "models" / "live"
    m1_data = joblib.load(live_dir / "USDJPY_M1.joblib")
    m3_data = joblib.load(live_dir / "USDJPY_M3.joblib")

    print(f"Loaded {n_bars:,} candles. Computing M1 & M3 probabilities...")
    p_m1 = m1_data["model"].predict_proba(df_1y[m1_data["feature_cols"]].values)[:, 1]

    m3_df = df_1y[[c for c in m3_data["feature_cols"] if c != "trade_direction"]].copy()
    m3_df_l = m3_df.copy(); m3_df_l["trade_direction"] = 1
    m3_df_s = m3_df.copy(); m3_df_s["trade_direction"] = -1
    p_m3_l = m3_data["model"].predict_proba(m3_df_l[m3_data["feature_cols"]].values)[:, 1]
    p_m3_s = m3_data["model"].predict_proba(m3_df_s[m3_data["feature_cols"]].values)[:, 1]

    opens = df_1y["open"].values
    highs = df_1y["high"].values
    lows = df_1y["low"].values
    closes = df_1y["close"].values
    atrs = df_1y["atr"].values
    times = pd.to_datetime(df_1y["time"], utc=True)
    hours = times.dt.hour.values
    minutes = times.dt.minute.values

    # Fixed Execution Params
    pip_mult = 100.0
    pip_size = 0.01
    spread = 1.0 * pip_size
    buffer_amt = 1.5 * pip_size
    sl_atr_mult = 2.0
    tp_atr_mult = 2.8
    max_hold_bars = 16

    # Target Entry thresholds specified by user: M1=0.68, M3=0.70
    M1_ENTRY_TH = 0.68
    M3_ENTRY_TH = 0.70

    def simulate_with_exit(w_m1, w_m3, cut_loss_composite_th, min_loss_r_for_cut=-0.1, profit_lock_r=0.8):
        trades = []
        active = None

        for i in range(1, n_bars - 1):
            if active is not None:
                d = active["direction"]
                ep = active["entry_p"]
                sl = active["sl_p"]
                tp = active["tp_p"]
                ir = active["ir"]
                eb = active["entry_bar"]
                bh, bl, bc = highs[i], lows[i], closes[i]
                bars_held = i - eb

                float_r = (bc - ep) / ir if d == 1 else (ep - bc) / ir
                m1_edge = p_m1[i] if d == 1 else (1.0 - p_m1[i])
                m3_edge = p_m3_l[i] if d == 1 else p_m3_s[i]
                comp_prob = (w_m1 * m1_edge) + (w_m3 * m3_edge)

                exit_trade = False
                xp = 0.0
                reason = ""

                # 1. Hard SL
                if (d == 1 and bl <= sl) or (d == -1 and bh >= sl):
                    exit_trade = True
                    xp = sl
                    reason = "Hard_SL"
                # 2. Hard TP
                elif (d == 1 and bh >= tp) or (d == -1 and bl <= tp):
                    exit_trade = True
                    xp = tp
                    reason = "Hard_TP"
                # 3. Early Cut-Loss (Amputate losing trade if composite collapses)
                elif cut_loss_composite_th is not None and bars_held >= 1 and float_r <= min_loss_r_for_cut and comp_prob < cut_loss_composite_th:
                    exit_trade = True
                    xp = bc
                    reason = "EarlyCutLoss"
                # 4. Profit Lock (+0.8R alpha exit if composite flips)
                elif profit_lock_r is not None and float_r >= profit_lock_r and comp_prob < 0.50:
                    exit_trade = True
                    xp = bc
                    reason = "AlphaProfitLock"
                # 5. Expiry Max Hold
                elif bars_held >= max_hold_bars:
                    exit_trade = True
                    xp = bc
                    reason = "Expiry"

                if exit_trade:
                    pnl_p = (xp - ep) * pip_mult if d == 1 else (ep - xp) * pip_mult
                    pnl_r = (xp - ep) / ir if d == 1 else (ep - xp) / ir
                    trades.append({
                        "pips": pnl_p,
                        "r": pnl_r,
                        "reason": reason
                    })
                    active = None
                    continue

            # Shield Check (London Fix 14:00 - 16:45 UTC)
            h = hours[i]
            m = minutes[i]
            if (h == 14 or h == 15 or (h == 16 and m < 45)):
                continue

            # Entry Check: M1 >= 0.68, M3 >= 0.70
            if p_m1[i] >= M1_ENTRY_TH and p_m3_l[i] >= M3_ENTRY_TH:
                if h == 1 or (h == 2 and m <= 30): # Tokyo post-fix long shield
                    continue
                ep = opens[i + 1] + spread
                sl_dist = (atrs[i] * sl_atr_mult) + buffer_amt
                tp_dist = (atrs[i] * tp_atr_mult)
                active = {
                    "direction": 1,
                    "entry_p": ep,
                    "sl_p": ep - sl_dist,
                    "tp_p": ep + tp_dist,
                    "ir": sl_dist,
                    "entry_bar": i + 1
                }
            elif p_m1[i] <= (1.0 - M1_ENTRY_TH) and p_m3_s[i] >= M3_ENTRY_TH:
                ep = opens[i + 1]
                sl_dist = (atrs[i] * sl_atr_mult) + buffer_amt
                tp_dist = (atrs[i] * tp_atr_mult)
                active = {
                    "direction": -1,
                    "entry_p": ep,
                    "sl_p": ep + sl_dist,
                    "tp_p": ep - tp_dist,
                    "ir": sl_dist,
                    "entry_bar": i + 1
                }

        df_t = pd.DataFrame(trades)
        if len(df_t) == 0:
            return {
                "trades": 0, "wins": 0, "losses": 0, "win_rate": 0.0,
                "profit_factor": 0.0, "net_r": 0.0, "max_dd_r": 0.0,
                "cut_losses_count": 0, "hard_sl_count": 0
            }

        wins = df_t[df_t["r"] > 0]
        losses = df_t[df_t["r"] <= 0]
        tot_win = wins["r"].sum()
        tot_loss = abs(losses["r"].sum())
        pf = (tot_win / tot_loss) if tot_loss > 0 else 99.0
        cum_r = df_t["r"].cumsum()
        max_dd = (cum_r - cum_r.cummax()).min()
        cut_cnt = len(df_t[df_t["reason"] == "EarlyCutLoss"])
        sl_cnt = len(df_t[df_t["reason"] == "Hard_SL"])

        return {
            "trades": len(df_t),
            "wins": len(wins),
            "losses": len(losses),
            "win_rate": round(len(wins) / len(df_t) * 100.0, 1),
            "profit_factor": round(pf, 2),
            "net_r": round(df_t["r"].sum(), 2),
            "max_dd_r": round(max_dd, 2),
            "cut_losses_count": cut_cnt,
            "hard_sl_count": sl_cnt,
            "avg_loss_r": round(abs(losses["r"].mean()), 2) if len(losses) > 0 else 0.0
        }

    # 1. Baseline: No Early Cut Loss (Standard Stop-Loss & Alpha Profit Lock)
    base_res = simulate_with_exit(w_m1=1.0, w_m3=0.0, cut_loss_composite_th=None)
    print("\n" + "="*95)
    print(f"📌 BASELINE (Entry: M1>=0.68, M3>=0.70 | Standard SL, No Early Cut):")
    print(f"   Trades: {base_res['trades']} | Wins: {base_res['wins']} | Losses: {base_res['losses']} (Hard SL: {base_res['hard_sl_count']})")
    print(f"   Win Rate: {base_res['win_rate']}% | Profit Factor: {base_res['profit_factor']}")
    print(f"   Net Return: {base_res['net_r']:+.2f}R | Max Drawdown: {base_res['max_dd_r']:.2f}R | Avg Loss: -{base_res['avg_loss_r']}R")
    print("="*95)

    # 2. Sweep Weights from 50/50 to 90/10 across different Cut-Loss Thresholds
    weight_pairs = [
        (0.50, 0.50),
        (0.60, 0.40),
        (0.65, 0.35),
        (0.70, 0.30),
        (0.75, 0.25),
        (0.80, 0.20),
        (0.85, 0.15),
        (0.90, 0.10),
        (1.00, 0.00)
    ]

    cut_thresholds = [0.48, 0.45, 0.42, 0.40, 0.38, 0.35]

    all_results = []
    for cut_th in cut_thresholds:
        for wm1, wm3 in weight_pairs:
            res = simulate_with_exit(w_m1=wm1, w_m3=wm3, cut_loss_composite_th=cut_th, min_loss_r_for_cut=-0.1)
            res["w_m1_pct"] = int(wm1 * 100)
            res["w_m3_pct"] = int(wm3 * 100)
            res["weight_ratio"] = f"{int(wm1*100)}/{int(wm3*100)}"
            res["cut_th"] = cut_th
            all_results.append(res)

    df_res = pd.DataFrame(all_results)
    
    # Sort by Net Return and Profit Factor
    df_sorted = df_res.sort_values(by="net_r", ascending=False).reset_index(drop=True)

    print("\n" + "="*105)
    print("🏆 TOP 15 RANKED CONFIGURATIONS (Sorted by Total Return R):")
    print("="*105)
    cols = ["weight_ratio", "cut_th", "trades", "wins", "losses", "win_rate", "profit_factor", "net_r", "max_dd_r", "cut_losses_count", "hard_sl_count", "avg_loss_r"]
    print(df_sorted[cols].head(15).to_string(index=True))

    print("\n" + "="*105)
    print("📊 COMPARISON ACROSS WEIGHT RATIOS AT THE BEST CUT-LOSS THRESHOLD:")
    print("="*105)
    best_th = df_sorted.iloc[0]["cut_th"]
    df_best_th = df_res[df_res["cut_th"] == best_th].sort_values(by="net_r", ascending=False)
    print(f"Showing results for Cut-Loss Threshold Composite < {best_th}:")
    print(df_best_th[cols].to_string(index=False))

    return df_res, base_res

if __name__ == "__main__":
    run_composite_exit_sweep()
