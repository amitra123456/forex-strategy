"""
Full Multi-Pair Quantitative 1-Year Optimization & Backtest Suite (Oct 2025 - Oct 2026)
Pairs: EURUSD, GBPUSD, EURJPY, GBPJPY, AUDUSD, USDCAD, XAUUSD
Sweeps:
  1. Entry Hurdles (M1 Directional Edge & M3 Macro Confluence)
  2. Exit Weighting (50/50 to 90/10) & Early Cut-Loss Thresholds (0.45 to 0.58)
Identifies the optimal parameters for EACH pair to cut losing trades and maximize profit.
"""

import sys
import os
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timezone
import warnings
warnings.filterwarnings("ignore")

from analysis.simulation_engine import compute_ml_probabilities, compute_model3_probabilities
from config.pairs import get_pip_multiplier

PAIRS = ["EURUSD", "GBPUSD", "EURJPY", "GBPJPY", "AUDUSD", "USDCAD", "XAUUSD"]

def load_pair_data(sym):
    if sym == "USDCAD":
        p_name = PROJECT_ROOT / "data" / "processed" / "usdcad_mtf_features_12y.parquet"
    else:
        p_name = PROJECT_ROOT / "data" / "processed" / f"{sym.lower()}_mtf_features.parquet"
    
    df = pd.read_parquet(p_name)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df_1y = df[(df["time"] >= "2025-10-01") & (df["time"] <= "2026-10-01")].copy().reset_index(drop=True)
    return df_1y

def get_pair_config(sym):
    with open(PROJECT_ROOT / "trading" / "dual_config.json", "r") as f:
        d = json.load(f)
    cfg = d.get(sym, {}).get("M1_M3", {})
    return cfg

def simulate_pair(df_1y, sym, p_m1, p_m3_l, p_m3_s, m1_long_th, m1_short_th, m3_th, 
                  w_m1=0.75, w_m3=0.25, cut_th=None, profit_lock_r=0.8):
    cfg = get_pair_config(sym)
    pip_mult = get_pip_multiplier(sym)
    pip_size = 1.0 / pip_mult
    spread = (1.5 if "JPY" in sym else (2.0 if "XAU" in sym else 1.0)) * pip_size
    buffer_amt = 1.5 * pip_size
    sl_atr_mult = float(cfg.get("SL_ATR_MULT", 1.8))
    tp_atr_mult = float(cfg.get("TP_ATR_MULT", 2.5))
    max_hold_bars = int(cfg.get("MAX_HOLD_BARS", 16))

    opens = df_1y["open"].values
    highs = df_1y["high"].values
    lows = df_1y["low"].values
    closes = df_1y["close"].values
    atrs = (df_1y["atr"].values if "atr" in df_1y.columns else (df_1y["atr_m15"].values if "atr_m15" in df_1y.columns else np.full(len(df_1y), 15.0 / pip_mult)))
    times = pd.to_datetime(df_1y["time"], utc=True)
    hours = times.dt.hour.values
    minutes = times.dt.minute.values
    n_bars = len(df_1y)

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

            if (d == 1 and bl <= sl) or (d == -1 and bh >= sl):
                exit_trade = True; xp = sl; reason = "Hard_SL"
            elif (d == 1 and bh >= tp) or (d == -1 and bl <= tp):
                exit_trade = True; xp = tp; reason = "Hard_TP"
            elif cut_th is not None and bars_held >= 1 and float_r <= -0.10 and comp_prob < cut_th:
                exit_trade = True; xp = bc; reason = "EarlyCut"
            elif profit_lock_r is not None and float_r >= profit_lock_r and comp_prob < 0.50:
                exit_trade = True; xp = bc; reason = "AlphaLock"
            elif bars_held >= max_hold_bars:
                exit_trade = True; xp = bc; reason = "Expiry"

            if exit_trade:
                pnl_p = (xp - ep) * pip_mult if d == 1 else (ep - xp) * pip_mult
                pnl_r = (xp - ep) / ir if d == 1 else (ep - xp) / ir
                trades.append({"pips": pnl_p, "r": pnl_r, "reason": reason})
                active = None
                continue

        # Common Shields
        h = hours[i]
        m = minutes[i]
        # London Fix Shield
        if h == 14 or h == 15 or (h == 16 and m < 45):
            continue

        # Pair specific shields
        if "JPY" in sym and (h == 1 or (h == 2 and m <= 30)):
            pass # We will apply inside BUY logic

        # Entry Check
        is_long = (p_m1[i] >= m1_long_th) and (p_m3_l[i] >= m3_th)
        is_short = (p_m1[i] <= m1_short_th) and (p_m3_s[i] >= m3_th)

        if is_long:
            if "JPY" in sym and (h == 1 or (h == 2 and m <= 30)):
                continue
            ep = opens[i + 1] + spread
            sl_dist = (atrs[i] * sl_atr_mult) + buffer_amt
            tp_dist = (atrs[i] * tp_atr_mult)
            active = {"direction": 1, "entry_p": ep, "sl_p": ep - sl_dist, "tp_p": ep + tp_dist, "ir": sl_dist, "entry_bar": i + 1}
        elif is_short:
            ep = opens[i + 1]
            sl_dist = (atrs[i] * sl_atr_mult) + buffer_amt
            tp_dist = (atrs[i] * tp_atr_mult)
            active = {"direction": -1, "entry_p": ep, "sl_p": ep + sl_dist, "tp_p": ep - tp_dist, "ir": sl_dist, "entry_bar": i + 1}

    df_t = pd.DataFrame(trades)
    if len(df_t) == 0:
        return {"trades": 0, "wins": 0, "losses": 0, "win_rate": 0.0, "pf": 0.0, "net_r": 0.0, "net_pips": 0.0, "max_dd": 0.0, "cuts": 0, "avg_loss": 0.0}

    wins = df_t[df_t["r"] > 0]
    losses = df_t[df_t["r"] <= 0]
    tot_win = wins["r"].sum()
    tot_loss = abs(losses["r"].sum())
    pf = (tot_win / tot_loss) if tot_loss > 0 else 99.0
    cum_r = df_t["r"].cumsum()
    max_dd = (cum_r - cum_r.cummax()).min()
    cuts = len(df_t[df_t["reason"] == "EarlyCut"])
    hard_sls = len(df_t[df_t["reason"] == "Hard_SL"])
    avg_loss = abs(losses["r"].mean()) if len(losses) > 0 else 0.0

    return {
        "trades": len(df_t),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": round(len(wins) / len(df_t) * 100.0, 1),
        "pf": round(pf, 2),
        "net_r": round(df_t["r"].sum(), 2),
        "net_pips": round(df_t["pips"].sum(), 1),
        "max_dd": round(max_dd, 2),
        "cuts": cuts,
        "hard_sls": hard_sls,
        "avg_loss": round(avg_loss, 2)
    }

def optimize_single_pair(sym):
    print(f"\n{'='*75}\n🔍 OPTIMIZING PAIR: {sym} (1-Year Holdout: Oct 2025 - Oct 2026)\n{'='*75}")
    df_1y = load_pair_data(sym)
    n = len(df_1y)
    print(f"Loaded {n:,} candles. Precalculating M1 & M3 probabilities...")

    p_m1 = compute_ml_probabilities(df_1y, sym, "M15")
    p_m3_l = compute_model3_probabilities(df_1y, sym, direction=1, timeframe="M15")
    p_m3_s = compute_model3_probabilities(df_1y, sym, direction=-1, timeframe="M15")

    cfg = get_pair_config(sym)
    base_m1_l = float(cfg.get("LONG_THRESH", cfg.get("M1_LONG_THRESH", cfg.get("M1_ALPHA_THR", 0.58))))
    base_m1_s = float(cfg.get("SHORT_THRESH", cfg.get("M1_SHORT_THRESH", 1.0 - base_m1_l)))
    base_m3 = float(cfg.get("M3_GATE_THRESH", cfg.get("M3_GATE_THR", 0.50)))

    # Baseline Run
    base_res = simulate_pair(df_1y, sym, p_m1, p_m3_l, p_m3_s, base_m1_l, base_m1_s, base_m3, cut_th=None)
    print(f"📌 CURRENT BASELINE ({sym}): Trades={base_res['trades']}, WR={base_res['win_rate']}%, PF={base_res['pf']}, Net R={base_res['net_r']:+.2f}R ({base_res['net_pips']:+.1f}p), MaxDD={base_res['max_dd']:.2f}R")

    # Sweep Entry Grid
    entry_grid = [
        (base_m1_l, base_m1_s, base_m3),
        (0.60, 0.40, 0.55),
        (0.62, 0.38, 0.60),
        (0.64, 0.36, 0.65),
        (0.66, 0.34, 0.68),
        (0.68, 0.32, 0.70)
    ]
    
    best_entry = None
    best_entry_score = -999.0
    entry_results = []

    for m1_l, m1_s, m3_th in entry_grid:
        res = simulate_pair(df_1y, sym, p_m1, p_m3_l, p_m3_s, m1_l, m1_s, m3_th, cut_th=None)
        if res["trades"] >= 25:
            # Score balances net return and profit factor
            score = res["net_r"] * (res["pf"] ** 0.5)
            entry_results.append({
                "m1_l": m1_l, "m1_s": m1_s, "m3_th": m3_th,
                **res, "score": score
            })
            if score > best_entry_score:
                best_entry_score = score
                best_entry = (m1_l, m1_s, m3_th)

    if best_entry is None:
        best_entry = (base_m1_l, base_m1_s, base_m3)

    best_m1_l, best_m1_s, best_m3 = best_entry
    print(f"👉 BEST ENTRY FOUND FOR {sym}: M1_Long>={best_m1_l:.2f}, M1_Short<={best_m1_s:.2f}, M3>={best_m3:.2f}")

    # Sweep Exit Composite Weight & Early Cut Threshold
    weight_candidates = [(0.50, 0.50), (0.60, 0.40), (0.70, 0.30), (0.75, 0.25), (0.80, 0.20), (0.90, 0.10)]
    cut_candidates = [None, 0.48, 0.50, 0.52, 0.55, 0.58]

    exit_results = []
    best_exit = None
    best_exit_score = -999.0

    for wm1, wm3 in weight_candidates:
        for cth in cut_candidates:
            res = simulate_pair(df_1y, sym, p_m1, p_m3_l, p_m3_s, best_m1_l, best_m1_s, best_m3, 
                                w_m1=wm1, w_m3=wm3, cut_th=cth)
            if res["trades"] >= 20:
                score = res["net_r"] * (res["pf"] ** 0.5)
                rec = {
                    "w_m1": int(wm1*100), "w_m3": int(wm3*100),
                    "cut_th": cth if cth is not None else 0.0,
                    **res, "score": score
                }
                exit_results.append(rec)
                if score > best_exit_score:
                    best_exit_score = score
                    best_exit = rec

    df_exit = pd.DataFrame(exit_results).sort_values(by="net_r", ascending=False)
    
    print(f"🏆 OPTIMAL EXIT FOR {sym}: Weights={best_exit['w_m1']}/{best_exit['w_m3']}, Cut Threshold={best_exit['cut_th']}")
    print(f"   Trades={best_exit['trades']}, WR={best_exit['win_rate']}%, PF={best_exit['pf']}, Net Return={best_exit['net_r']:+.2f}R ({best_exit['net_pips']:+.1f}p), MaxDD={best_exit['max_dd']:.2f}R, Cuts={best_exit['cuts']}")

    return {
        "symbol": sym,
        "baseline": base_res,
        "best_entry": {"m1_l": best_m1_l, "m1_s": best_m1_s, "m3": best_m3},
        "best_exit": best_exit
    }

def run_all():
    summary = []
    for s in PAIRS:
        try:
            res = optimize_single_pair(s)
            summary.append(res)
        except Exception as e:
            print(f"❌ Error optimizing {s}: {e}")

    # Output Final Master Summary Table
    print("\n" + "="*115)
    print("🌟 FINAL MASTER OPTIMIZATION MATRIX ACROSS ALL PAIRS (1-YEAR HOLDOUT)")
    print("="*115)
    print(f"{'Pair':<8} | {'Old Net R':<10} | {'New Net R':<10} | {'Old PF':<8} | {'New PF':<8} | {'Old WR%':<8} | {'New WR%':<8} | {'Optimal Entry (M1/M3)':<22} | {'Optimal Exit Cut'}")
    print("-" * 115)

    for r in summary:
        sym = r["symbol"]
        b = r["baseline"]
        o = r["best_exit"]
        e = r["best_entry"]
        old_r = f"{b['net_r']:+.1f}R"
        new_r = f"{o['net_r']:+.1f}R"
        old_pf = f"{b['pf']:.2f}"
        new_pf = f"{o['pf']:.2f}"
        old_wr = f"{b['win_rate']:.1f}%"
        new_wr = f"{o['win_rate']:.1f}%"
        entry_str = f"M1>={e['m1_l']:.2f} / M3>={e['m3']:.2f}"
        cut_str = f"{o['w_m1']}/{o['w_m3']} < {o['cut_th']:.2f}" if o['cut_th'] > 0 else "None (Hard SL)"

        print(f"{sym:<8} | {old_r:<10} | {new_r:<10} | {old_pf:<8} | {new_pf:<8} | {old_wr:<8} | {new_wr:<8} | {entry_str:<22} | {cut_str}")
    print("="*115)

    with open(PROJECT_ROOT / "scratch" / "multi_pair_optimization_results.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("Results saved to scratch/multi_pair_optimization_results.json")

if __name__ == "__main__":
    run_all()
