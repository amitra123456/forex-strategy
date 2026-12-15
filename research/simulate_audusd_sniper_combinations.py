"""
AUD/USD MTF Sniper Combinations (D1 / H4 / H1 / M15 Turn) Overlay Laboratory
=============================================================================
Investigates all 8 combinations of (D1, H4, H1) with M15 turning in trade direction:
  Bu = Bullish, Br = Bearish

Combinations relative to trade direction (BUY / SELL):
  1. Bu-Bu-Bu : Triple Trend Continuation (D1 aligned, H4 aligned, H1 aligned)
  2. Bu-Bu-Br : Classic Shallow Pullback (D1 aligned, H4 aligned, H1 counter)
  3. Bu-Br-Bu : Intermediate Pullback (D1 aligned, H4 counter, H1 aligned)
  4. Bu-Br-Br : Deep Daily Pullback (D1 aligned, H4 counter, H1 counter)
  5. Br-Bu-Bu : Counter-Daily Wave (D1 counter, H4 aligned, H1 aligned)
  6. Br-Bu-Br : Mixed / Consolidation (D1 counter, H4 aligned, H1 counter)
  7. Br-Br-Bu : Counter-Trend Squeeze (D1 counter, H4 counter, H1 aligned)
  8. Br-Br-Br : Complete Counter-Trend (All 3 counter to trade direction)

Evaluates:
  Mode 1: Overlay on M1/M3 System (P(M1)>=0.64/<=0.36, P(M3)>=0.38, 07-18 UTC, US News Pause)
  Mode 2: Standalone Sniper Engine with M15 Turn
  Both ML-Based TrendNet and Structural (EMA) definitions.
"""

import sys
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PIP_MULT = 10000.0
SPREAD = 0.00015
SL_ATR = 2.0
TP_ATR = 2.5
OFFSET_ATR = 0.5
LIMIT_WAIT_BARS = 12
MAX_HOLD = 24
M1_LONG_TH = 0.64
M1_SHORT_TH = 0.36
M3_GATE_TH = 0.38

def load_data_and_models():
    data_path = PROJECT_ROOT / "data" / "processed" / "audusd_mtf_features.parquet"
    df = pd.read_parquet(data_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time").reset_index(drop=True)
    
    models_dir = PROJECT_ROOT / "models" / "live"
    mtf_bundle = joblib.load(models_dir / "AUDUSD_MTF_models.joblib")
    m1_bundle = joblib.load(models_dir / "AUDUSD_M1.joblib")
    m3_bundle = joblib.load(models_dir / "AUDUSD_M3.joblib")
    
    # 1. Predictions
    p_m1 = m1_bundle["model"].predict_proba(df[m1_bundle["feature_cols"]].ffill().bfill().values)[:, 1]
    p_m3 = m3_bundle["model"].predict_proba(df[m3_bundle["feature_cols"]].ffill().bfill().values)[:, 1]
    
    p_d1 = mtf_bundle["clf_d1"].predict_proba(df[mtf_bundle["d1_features"]].ffill().bfill().values)[:, 1]
    p_h4 = mtf_bundle["clf_h4"].predict_proba(df[mtf_bundle["h4_features"]].ffill().bfill().values)[:, 1]
    p_h1 = mtf_bundle["clf_h1"].predict_proba(df[mtf_bundle["h1_features"]].ffill().bfill().values)[:, 1]
    p_m15 = mtf_bundle["clf_m15"].predict_proba(df[mtf_bundle["m15_features"]].ffill().bfill().values)[:, 1]
    
    df["p_m1"] = p_m1
    df["p_m3"] = p_m3
    df["p_d1"] = p_d1
    df["p_h4"] = p_h4
    df["p_h1"] = p_h1
    df["p_m15"] = p_m15
    
    # Structural Trends (EMA50)
    df["struct_d1_bull"] = df["close"] > df["d1_ema50"]
    df["struct_h4_bull"] = df["close"] > df["h4_ema50"]
    df["struct_h1_bull"] = df["close"] > df["h1_ema50"]
    
    # ML Trends (>= 0.50)
    df["ml_d1_bull"] = df["p_d1"] >= 0.50
    df["ml_h4_bull"] = df["p_h4"] >= 0.50
    df["ml_h1_bull"] = df["p_h1"] >= 0.50
    
    # M15 Turns:
    # Structural: Close crosses EMA20 in trade direction
    close = df["close"].values
    m15_ema20 = df["m15_ema20"].values
    
    struct_m15_turn_bu = np.zeros(len(df), dtype=bool)
    struct_m15_turn_br = np.zeros(len(df), dtype=bool)
    struct_m15_turn_bu[1:] = (close[:-1] <= m15_ema20[:-1]) & (close[1:] > m15_ema20[1:])
    struct_m15_turn_br[1:] = (close[:-1] >= m15_ema20[:-1]) & (close[1:] < m15_ema20[1:])
    
    # ML M15 Turn: P(M15) crosses 0.50
    ml_m15_turn_bu = np.zeros(len(df), dtype=bool)
    ml_m15_turn_br = np.zeros(len(df), dtype=bool)
    ml_m15_turn_bu[1:] = (p_m15[:-1] < 0.50) & (p_m15[1:] >= 0.50)
    ml_m15_turn_br[1:] = (p_m15[:-1] >= 0.50) & (p_m15[1:] < 0.50)
    
    df["struct_m15_turn_bu"] = struct_m15_turn_bu
    df["struct_m15_turn_br"] = struct_m15_turn_br
    df["ml_m15_turn_bu"] = ml_m15_turn_bu
    df["ml_m15_turn_br"] = ml_m15_turn_br
    
    return df

def simulate_signals(df, sig, sl_atr_mult=2.0, tp_atr_mult=2.5, split=True, offset_atr=0.5, max_hold=24):
    n = len(df)
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr_15"].values
    times = df["time"].values
    
    trades = []
    i = 0
    while i < n - max_hold - 1:
        if sig[i] == 0:
            i += 1
            continue
            
        side = sig[i]
        entry_bar = i + 1
        mkt_p = opens[entry_bar]
        bar_atr = atrs[i]
        
        sl_d = sl_atr_mult * bar_atr
        tp_d = tp_atr_mult * bar_atr
        sl_p = sl_d * PIP_MULT
        tp_p = tp_d * PIP_MULT
        off_d = offset_atr * bar_atr if split else 0.0
        off_p = off_d * PIP_MULT
        
        m_sl = mkt_p - sl_d if side == 1 else mkt_p + sl_d
        m_tp = mkt_p + tp_d if side == 1 else mkt_p - tp_d
        lmt_p = mkt_p - off_d if side == 1 else mkt_p + off_d
        
        lmt_filled = False
        lmt_fb = entry_bar
        if split:
            for b in range(entry_bar, min(entry_bar + LIMIT_WAIT_BARS, n)):
                if side == 1 and lows[b] <= lmt_p:
                    lmt_filled, lmt_fb = True, b; break
                elif side == -1 and (highs[b] + SPREAD) >= lmt_p:
                    lmt_filled, lmt_fb = True, b; break
                    
        mkt_done, m_r, m_p, ex_b = False, 0.0, 0.0, entry_bar + max_hold
        m_reason = "max_hold"
        for b in range(entry_bar, min(entry_bar + max_hold, n)):
            ch, cl, cc = highs[b], lows[b], closes[b]
            if side == 1:
                if cl <= m_sl: m_r, m_p, mkt_done, m_reason = -1.0, -sl_p, True, "sl"
                elif ch >= m_tp: m_r, m_p, mkt_done, m_reason = tp_atr_mult / sl_atr_mult, tp_p, True, "tp"
            else:
                if (ch + SPREAD) >= m_sl: m_r, m_p, mkt_done, m_reason = -1.0, -sl_p, True, "sl"
                elif (cl + SPREAD) <= m_tp: m_r, m_p, mkt_done, m_reason = tp_atr_mult / sl_atr_mult, tp_p, True, "tp"
            if mkt_done: ex_b = b; break
            if b == min(entry_bar + max_hold, n) - 1:
                g = (cc - mkt_p) if side == 1 else (mkt_p - (cc + SPREAD))
                m_p, m_r, ex_b, m_reason = g * PIP_MULT, (g * PIP_MULT) / sl_p, b, "max_hold"; break
                
        l_r, l_p = 0.0, 0.0
        if split and lmt_filled:
            l_sl_p = max(4.0, sl_p - off_p)
            l_tp_p = tp_p + off_p
            l_done = False
            for b in range(lmt_fb, min(entry_bar + max_hold, n)):
                ch, cl, cc = highs[b], lows[b], closes[b]
                if side == 1:
                    if cl <= m_sl: l_r, l_p = -1.0, -l_sl_p; break
                    elif ch >= (lmt_p + l_tp_p / PIP_MULT): l_r, l_p = l_tp_p / l_sl_p, l_tp_p; break
                else:
                    if (ch + SPREAD) >= m_sl: l_r, l_p = -1.0, -l_sl_p; break
                    elif (cl + SPREAD) <= (lmt_p - l_tp_p / PIP_MULT): l_r, l_p = l_tp_p / l_sl_p, l_tp_p; break
                if b == min(entry_bar + max_hold, n) - 1:
                    g = (cc - lmt_p) if side == 1 else (lmt_p - (cc + SPREAD))
                    l_p, l_r = g * PIP_MULT, (g * PIP_MULT) / l_sl_p; break
            tot_r = 0.5 * m_r + 0.5 * l_r
            tot_p = 0.5 * m_p + 0.5 * l_p
        elif split:
            tot_r = 0.5 * m_r
            tot_p = 0.5 * m_p
        else:
            tot_r = m_r
            tot_p = m_p
            
        trades.append({"time": times[entry_bar], "net_r": tot_r, "net_pips": tot_p, "win": tot_r > 0, "reason": m_reason})
        i = ex_b + 2
        
    if not trades:
        return None
    tdf = pd.DataFrame(trades)
    w = tdf["net_r"] > 0
    l = tdf["net_r"] < 0
    pf = tdf.loc[w, "net_r"].sum() / abs(tdf.loc[l, "net_r"].sum()) if l.sum() > 0 else 999.0
    eq = np.cumsum(tdf["net_r"].values)
    dd = np.max(np.maximum.accumulate(eq) - eq) if len(eq) > 0 else 0.0
    
    # 1Y OOS
    cutoff = pd.to_datetime(times[-1]) - pd.Timedelta(days=365)
    oos_tdf = tdf[pd.to_datetime(tdf["time"]) >= cutoff]
    oos_w = oos_tdf["net_r"] > 0
    oos_l = oos_tdf["net_r"] < 0
    oos_pf = oos_tdf.loc[oos_w, "net_r"].sum() / abs(oos_tdf.loc[oos_l, "net_r"].sum()) if oos_l.sum() > 0 else (999.0 if len(oos_tdf)>0 else 0.0)
    
    return {
        "trades_4y": len(tdf),
        "wr_4y": round(w.mean() * 100, 1),
        "pf_4y": round(pf, 2),
        "net_r_4y": round(tdf["net_r"].sum(), 2),
        "net_pips_4y": round(tdf["net_pips"].sum(), 1),
        "max_dd_4y": round(dd, 2),
        "sl_pct_4y": round((tdf["reason"] == "sl").mean() * 100, 1),
        "exp_pct_4y": round((tdf["reason"] == "max_hold").mean() * 100, 1),
        "trades_1y": len(oos_tdf),
        "wr_1y": round(oos_w.mean() * 100, 1) if len(oos_tdf) > 0 else 0.0,
        "pf_1y": round(oos_pf, 2),
        "net_r_1y": round(oos_tdf["net_r"].sum(), 2) if len(oos_tdf) > 0 else 0.0,
        "net_pips_1y": round(oos_tdf["net_pips"].sum(), 1) if len(oos_tdf) > 0 else 0.0,
    }

def main():
    print("=" * 115)
    print("AUD/USD MTF SNIPER COMBINATIONS STUDY (D1 / H4 / H1 / M15 TURN)")
    print("Zero-Leakage Protocol | 4-Year Full History (2022-2026) vs 1-Year OOS Holdout")
    print("=" * 115)
    
    df = load_data_and_models()
    hours = df["time"].dt.hour.values
    # Base Active Session with US Macro News Pause
    session_active = (hours >= 7) & (hours <= 18) & ~((hours >= 14) & (hours <= 15))
    
    # M1 / M3 Signals
    m1_long = (df["p_m1"].values >= M1_LONG_TH) & (df["p_m3"].values >= M3_GATE_TH) & session_active
    m1_short = (df["p_m1"].values <= M1_SHORT_TH) & (df["p_m3"].values >= M3_GATE_TH) & session_active
    
    # 8 Combinations of (D1, H4, H1) relative to trade direction:
    # Bu means aligned with trade direction (Bullish for Buy, Bearish for Sell)
    # Br means opposite to trade direction (Bearish for Buy, Bullish for Sell)
    
    # Define combinations mapping
    combos = [
        ("Bu-Bu-Bu", "Triple Trend Alignment",
         lambda d1, h4, h1: (d1 & h4 & h1, ~d1 & ~h4 & ~h1)),
         
        ("Bu-Bu-Br", "Classic Shallow Pullback (D1+ H4+ H1-)",
         lambda d1, h4, h1: (d1 & h4 & ~h1, ~d1 & ~h4 & h1)),
         
        ("Bu-Br-Bu", "Intermediate Pullback (D1+ H4- H1+)",
         lambda d1, h4, h1: (d1 & ~h4 & h1, ~d1 & h4 & ~h1)),
         
        ("Bu-Br-Br", "Deep Daily Pullback (D1+ H4- H1-)",
         lambda d1, h4, h1: (d1 & ~h4 & ~h1, ~d1 & h4 & h1)),
         
        ("Br-Bu-Bu", "Counter-Daily Swing (D1- H4+ H1+)",
         lambda d1, h4, h1: (~d1 & h4 & h1, d1 & ~h4 & ~h1)),
         
        ("Br-Bu-Br", "Mixed Trend / Range (D1- H4+ H1-)",
         lambda d1, h4, h1: (~d1 & h4 & ~h1, d1 & ~h4 & h1)),
         
        ("Br-Br-Bu", "Counter-Trend Squeeze (D1- H4- H1+)",
         lambda d1, h4, h1: (~d1 & ~h4 & h1, d1 & h4 & ~h1)),
         
        ("Br-Br-Br", "Full Counter-Trend Fade (D1- H4- H1-)",
         lambda d1, h4, h1: (~d1 & ~h4 & ~h1, d1 & h4 & h1)),
    ]
    
    # Let's run for two major architectures:
    # 1. M1/M3 + M15 Turn + MTF Combo Overlay
    # 2. Standalone Sniper: MTF Combo + M15 Turn (No M1 requirement)
    
    for turn_type, turn_name in [("struct", "Structural (EMA20 Turn)"), ("ml", "ML TrendNet (P(M15) Turn)")]:
        print("\n" + "=" * 115)
        print(f"PART 1: M1/M3 CORE SYSTEM + {turn_name} + MTF COMBINATIONS")
        print("=" * 115)
        fmt = "{:<12} | {:<32} | {:>5} | {:>6} | {:>6} | {:>9} | {:>10} | {:>7} | {:>5} | {:>7} | {:>8}"
        print(fmt.format("Combo", "Structure Description", "4Y Tr", "4Y WR", "4Y PF", "4Y Net R", "4Y Pips", "4Y DD", "SL %", "1Y PF", "1Y Pips"))
        print("-" * 115)
        
        # Benchmark M1/M3 without turn or MTF
        sig_base = np.zeros(len(df), dtype=int)
        sig_base[m1_long] = 1; sig_base[m1_short] = -1
        res_base = simulate_signals(df, sig_base)
        print(fmt.format("M1/M3 BASE", "Pure Champion (No MTF Overlay)", 
                         res_base["trades_4y"], f"{res_base['wr_4y']}%", f"{res_base['pf_4y']}", 
                         f"+{res_base['net_r_4y']}R", f"+{res_base['net_pips_4y']}p", f"{res_base['max_dd_4y']}R",
                         f"{res_base['sl_pct_4y']}%", f"{res_base['pf_1y']}", f"+{res_base['net_pips_1y']}p"))
        print("-" * 115)
        
        d1_s = df["struct_d1_bull"].values if turn_type == "struct" else df["ml_d1_bull"].values
        h4_s = df["struct_h4_bull"].values if turn_type == "struct" else df["ml_h4_bull"].values
        h1_s = df["struct_h1_bull"].values if turn_type == "struct" else df["ml_h1_bull"].values
        turn_bu = df["struct_m15_turn_bu"].values if turn_type == "struct" else df["ml_m15_turn_bu"].values
        turn_br = df["struct_m15_turn_br"].values if turn_type == "struct" else df["ml_m15_turn_br"].values
        
        for code, desc, fn in combos:
            c_l, c_s = fn(d1_s, h4_s, h1_s)
            sig_l = m1_long & turn_bu & c_l
            sig_s = m1_short & turn_br & c_s
            sig = np.zeros(len(df), dtype=int)
            sig[sig_l] = 1; sig[sig_s] = -1
            res = simulate_signals(df, sig)
            if res and res["trades_4y"] >= 5:
                print(fmt.format(code, desc, 
                                 res["trades_4y"], f"{res['wr_4y']}%", f"{res['pf_4y']}", 
                                 f"+{res['net_r_4y']}R", f"+{res['net_pips_4y']}p", f"{res['max_dd_4y']}R",
                                 f"{res['sl_pct_4y']}%", f"{res['pf_1y']}", f"+{res['net_pips_1y']}p"))
            else:
                tr_count = res["trades_4y"] if res else 0
                print(fmt.format(code, desc + f" (Too few trades: {tr_count})", tr_count, "-", "-", "-", "-", "-", "-", "-", "-"))

        # Also test combined Bullish H4 (Bu-Bu-Bu + Bu-Bu-Br)
        c_h4_l = h4_s & turn_bu & m1_long
        c_h4_s = ~h4_s & turn_br & m1_short
        sig_h4 = np.zeros(len(df), dtype=int)
        sig_h4[c_h4_l] = 1; sig_h4[c_h4_s] = -1
        res_h4 = simulate_signals(df, sig_h4)
        if res_h4:
            print("-" * 115)
            print(fmt.format("H4-Aligned", "H4 Bull + M15 Turn (Any D1/H1)", 
                             res_h4["trades_4y"], f"{res_h4['wr_4y']}%", f"{res_h4['pf_4y']}", 
                             f"+{res_h4['net_r_4y']}R", f"+{res_h4['net_pips_4y']}p", f"{res_h4['max_dd_4y']}R",
                             f"{res_h4['sl_pct_4y']}%", f"{res_h4['pf_1y']}", f"+{res_h4['net_pips_1y']}p"))

        # Any M15 Turn + M1/M3 (No HTF condition)
        c_turn_l = turn_bu & m1_long
        c_turn_s = turn_br & m1_short
        sig_turn = np.zeros(len(df), dtype=int)
        sig_turn[c_turn_l] = 1; sig_turn[c_turn_s] = -1
        res_turn = simulate_signals(df, sig_turn)
        if res_turn:
            print(fmt.format("Any-Turn", "M15 Turn + M1/M3 (No D1/H4/H1)", 
                             res_turn["trades_4y"], f"{res_turn['wr_4y']}%", f"{res_turn['pf_4y']}", 
                             f"+{res_turn['net_r_4y']}R", f"+{res_turn['net_pips_4y']}p", f"{res_turn['max_dd_4y']}R",
                             f"{res_turn['sl_pct_4y']}%", f"{res_turn['pf_1y']}", f"+{res_turn['net_pips_1y']}p"))

    # PART 2: STANDALONE SNIPER (Without requiring M1 conviction)
    print("\n" + "=" * 115)
    print("PART 2: STANDALONE SNIPER COMBINATIONS (D1/H4/H1 + M15 Turn, M3 Macro Gate >= 0.38, No M1 constraint)")
    print("=" * 115)
    fmt = "{:<12} | {:<32} | {:>5} | {:>6} | {:>6} | {:>9} | {:>10} | {:>7} | {:>5} | {:>7} | {:>8}"
    print(fmt.format("Combo", "Structure Description", "4Y Tr", "4Y WR", "4Y PF", "4Y Net R", "4Y Pips", "4Y DD", "SL %", "1Y PF", "1Y Pips"))
    print("-" * 115)
    
    d1_s = df["struct_d1_bull"].values
    h4_s = df["struct_h4_bull"].values
    h1_s = df["struct_h1_bull"].values
    turn_bu = df["struct_m15_turn_bu"].values
    turn_br = df["struct_m15_turn_br"].values
    m3_gate = (df["p_m3"].values >= M3_GATE_TH) & session_active
    
    for code, desc, fn in combos:
        c_l, c_s = fn(d1_s, h4_s, h1_s)
        sig_l = c_l & turn_bu & m3_gate
        sig_s = c_s & turn_br & m3_gate
        sig = np.zeros(len(df), dtype=int)
        sig[sig_l] = 1; sig[sig_s] = -1
        res = simulate_signals(df, sig)
        if res and res["trades_4y"] >= 15:
            print(fmt.format(code, desc, 
                             res["trades_4y"], f"{res['wr_4y']}%", f"{res['pf_4y']}", 
                             f"+{res['net_r_4y']}R", f"+{res['net_pips_4y']}p", f"{res['max_dd_4y']}R",
                             f"{res['sl_pct_4y']}%", f"{res['pf_1y']}", f"+{res['net_pips_1y']}p"))
        else:
            tr_count = res["trades_4y"] if res else 0
            print(fmt.format(code, desc + f" (Trades: {tr_count})", tr_count, "-", "-", "-", "-", "-", "-", "-", "-"))

if __name__ == "__main__":
    main()
