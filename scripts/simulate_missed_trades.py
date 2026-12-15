"""
Simulate Missed Trades from Bot Logs (Nov 9 to Nov 16, 2026)
Evaluates exact trade outcomes (TP, SL, Expiry/Liquidation, Win Rate, Pips)
using real MT5 M15/M1 price feeds.
"""

import re, json
from datetime import datetime, timezone, timedelta
from pathlib import Path
import MetaTrader5 as mt5
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def get_pip_mult(sym):
    if "XAU" in sym or "GOLD" in sym:
        return 1.0
    if "JPY" in sym:
        return 100.0
    return 10000.0

def load_candles():
    if not mt5.initialize():
        raise RuntimeError("MT5 initialization failed")
    pairs = ["EURUSD", "USDJPY", "EURJPY", "GBPUSD", "USDCAD", "GBPJPY", "XAUUSD", "AUDUSD"]
    candles = {}
    for p in pairs:
        rates = mt5.copy_rates_range(
            p, mt5.TIMEFRAME_M15,
            datetime(2026, 11, 8, 0, 0, tzinfo=timezone.utc),
            datetime(2026, 11, 16, 23, 59, tzinfo=timezone.utc)
        )
        if rates is not None and len(rates) > 0:
            df = pd.DataFrame(rates)
            df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
            h = df["high"].values
            l = df["low"].values
            c = df["close"].values
            tr = np.maximum(h[1:] - l[1:], np.maximum(abs(h[1:] - c[:-1]), abs(l[1:] - c[:-1])))
            tr = np.insert(tr, 0, h[0] - l[0])
            df["atr"] = pd.Series(tr).rolling(14).mean().bfill()
            candles[p] = df
    return candles

def parse_all_attempts():
    attempts = []
    
    # 1. EURUSD
    p_eu = PROJECT_ROOT / "logs" / "eurusd_bot.log"
    if p_eu.exists():
        lines = p_eu.read_text(encoding="utf-8", errors="replace").splitlines()
        last_bar_time = None
        last_price = None
        last_atr = None
        for l in lines:
            m_bar = re.search(r"NEW M15 BAR \[(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\+00:00)\].*Price:\s*([0-9.]+).*ATR:\s*([0-9.]+)p", l)
            if m_bar:
                last_bar_time = datetime.fromisoformat(m_bar.group(1))
                last_price = float(m_bar.group(2))
                last_atr = float(m_bar.group(3))
            if "Order FAILED" in l:
                side = "BUY" if "BUY" in l else "SELL"
                engine = "SM1" if "SM1" in l else "M1_M3"
                if last_bar_time and last_bar_time >= datetime(2026, 11, 9, 0, 0, tzinfo=timezone.utc):
                    attempts.append({
                        "symbol": "EURUSD",
                        "time": last_bar_time,
                        "engine": engine,
                        "side": side,
                        "entry_price": last_price,
                        "atr_pips": last_atr
                    })

    # 2. USDJPY
    p_uj = PROJECT_ROOT / "logs" / "usdjpy_bot.log"
    if p_uj.exists():
        lines = p_uj.read_text(encoding="utf-8", errors="replace").splitlines()
        last_bar_time = None
        last_price = None
        for l in lines:
            m_bar = re.search(r"Bar (\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}) Closed @ ([0-9.]+)", l)
            if m_bar:
                last_bar_time = datetime.strptime(m_bar.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
                last_price = float(m_bar.group(2))
            if "Order FAILED" in l:
                side = "BUY" if "BUY" in l else "SELL"
                if last_bar_time and last_bar_time >= datetime(2026, 11, 9, 0, 0, tzinfo=timezone.utc):
                    attempts.append({
                        "symbol": "USDJPY",
                        "time": last_bar_time,
                        "engine": "M1_M3",
                        "side": side,
                        "entry_price": last_price,
                        "atr_pips": None
                    })

    # 3. EURJPY
    p_ej = PROJECT_ROOT / "logs" / "eurjpy_bot.log"
    if p_ej.exists():
        lines = p_ej.read_text(encoding="utf-8", errors="replace").splitlines()
        last_bar_time = None
        last_price = None
        last_atr = None
        for l in lines:
            m_bar = re.search(r"NEW M15 CANDLE DETECTED:\s*(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\+00:00).*Close:\s*([0-9.]+).*ATR:\s*([0-9.]+)p", l)
            if m_bar:
                last_bar_time = datetime.fromisoformat(m_bar.group(1))
                last_price = float(m_bar.group(2))
                last_atr = float(m_bar.group(3))
            if "EXECUTION FAILED" in l:
                # determine side from context
                side = "BUY" if "BUY" in l else ("SELL" if "SELL" in l else "BUY")
                if last_bar_time and last_bar_time >= datetime(2026, 11, 9, 0, 0, tzinfo=timezone.utc):
                    attempts.append({
                        "symbol": "EURJPY",
                        "time": last_bar_time,
                        "engine": "M1_M3",
                        "side": side,
                        "entry_price": last_price,
                        "atr_pips": last_atr
                    })

    # 4. GBPUSD
    p_gu = PROJECT_ROOT / "logs" / "gbpusd_bot.log"
    if p_gu.exists():
        lines = p_gu.read_text(encoding="utf-8", errors="replace").splitlines()
        last_price = None
        last_atr = None
        for l in lines:
            m_bar = re.search(r"Spot:\s*([0-9.]+).*ATR:\s*([0-9.]+)p", l)
            if m_bar:
                last_price = float(m_bar.group(1))
                last_atr = float(m_bar.group(2))
            if "Order FAILED" in l:
                m_ts = re.search(r"\[(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})\]", l)
                if m_ts:
                    log_dt = datetime.strptime(m_ts.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
                    if log_dt >= datetime(2026, 11, 9, 0, 0, tzinfo=timezone.utc):
                        attempts.append({
                            "symbol": "GBPUSD",
                            "time": log_dt,
                            "engine": "M1_M3",
                            "side": "BUY" if "BUY" in l else "SELL",
                            "entry_price": last_price,
                            "atr_pips": last_atr
                        })

    # 5. USDCAD
    p_uc = PROJECT_ROOT / "logs" / "usdcad_bot.log"
    if p_uc.exists():
        lines = p_uc.read_text(encoding="utf-8", errors="replace").splitlines()
        last_bar_time = None
        last_price = None
        last_atr = None
        for l in lines:
            m_bar = re.search(r"M15 Bar Closed @ (\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\+00:00).*Spot:\s*([0-9.]+).*ATR:\s*([0-9.]+)p", l)
            if m_bar:
                last_bar_time = datetime.fromisoformat(m_bar.group(1))
                last_price = float(m_bar.group(2))
                last_atr = float(m_bar.group(3))
            if "ORDER REJECTED" in l:
                if last_bar_time and last_bar_time >= datetime(2026, 11, 9, 0, 0, tzinfo=timezone.utc):
                    attempts.append({
                        "symbol": "USDCAD",
                        "time": last_bar_time,
                        "engine": "NY_CORE",
                        "side": "BUY" if "BUY" in l else "SELL",
                        "entry_price": last_price,
                        "atr_pips": last_atr
                    })

    return sorted(attempts, key=lambda x: x["time"])

def simulate_trade(sym, entry_time, side, entry_p, atr_pips, candles_df, cfg):
    pip_mult = get_pip_mult(sym)
    pair_cfg = cfg.get(sym, {}).get("M1_M3", cfg.get(sym, {}))
    
    sl_mult = float(pair_cfg.get("SL_ATR_MULT", 1.2))
    tp_mult = float(pair_cfg.get("TP_ATR_MULT", 1.5))
    min_sl = float(pair_cfg.get("MIN_SL_PIPS", 6.0))
    max_sl = float(pair_cfg.get("MAX_SL_PIPS", 40.0))
    max_bars = int(pair_cfg.get("MAX_HOLD_BARS", 48))
    
    # Calculate SL and TP pips
    sl_pips = np.clip(atr_pips * sl_mult, min_sl, max_sl)
    tp_pips = sl_pips * (tp_mult / sl_mult)
    
    sl_delta = sl_pips / pip_mult
    tp_delta = tp_pips / pip_mult
    
    if side == "BUY":
        sl_price = entry_p - sl_delta
        tp_price = entry_p + tp_delta
    else:
        sl_price = entry_p + sl_delta
        tp_price = entry_p - tp_delta
        
    # Get bars following entry_time
    future_bars = candles_df[candles_df["time"] > entry_time].reset_index(drop=True)
    if future_bars.empty:
        return {
            "status": "OPEN",
            "exit_time": entry_time,
            "exit_price": entry_p,
            "pips": 0.0,
            "bars_held": 0,
            "reason": "STILL_OPEN"
        }
        
    for i, row in future_bars.iterrows():
        b_time = row["time"]
        high = row["high"]
        low = row["low"]
        close = row["close"]
        
        # Friday auto-liquidation check (Friday 15:45 NY time = 20:45 UTC in standard time)
        # Nov 13, 2026 was Friday. 15:45 NY = 20:45 UTC
        if b_time.weekday() == 4 and (b_time.hour > 20 or (b_time.hour == 20 and b_time.minute >= 45)):
            pips = (close - entry_p) * pip_mult if side == "BUY" else (entry_p - close) * pip_mult
            return {
                "status": "WIN" if pips > 0 else "LOSS",
                "exit_time": b_time,
                "exit_price": close,
                "pips": round(pips, 1),
                "bars_held": i + 1,
                "reason": "FRIDAY_AUTO_LIQUIDATE",
                "sl_pips": round(sl_pips, 1),
                "tp_pips": round(tp_pips, 1)
            }
            
        # Check TP and SL within bar
        if side == "BUY":
            # Check if hit SL
            hit_sl = low <= sl_price
            hit_tp = high >= tp_price
            if hit_sl and hit_tp:
                # Conservative assumption: hit SL first if both hit in same 15m candle
                return {
                    "status": "LOSS",
                    "exit_time": b_time,
                    "exit_price": sl_price,
                    "pips": round(-sl_pips, 1),
                    "bars_held": i + 1,
                    "reason": "HIT_SL",
                    "sl_pips": round(sl_pips, 1),
                    "tp_pips": round(tp_pips, 1)
                }
            elif hit_tp:
                return {
                    "status": "WIN",
                    "exit_time": b_time,
                    "exit_price": tp_price,
                    "pips": round(tp_pips, 1),
                    "bars_held": i + 1,
                    "reason": "HIT_TP",
                    "sl_pips": round(sl_pips, 1),
                    "tp_pips": round(tp_pips, 1)
                }
            elif hit_sl:
                return {
                    "status": "LOSS",
                    "exit_time": b_time,
                    "exit_price": sl_price,
                    "pips": round(-sl_pips, 1),
                    "bars_held": i + 1,
                    "reason": "HIT_SL",
                    "sl_pips": round(sl_pips, 1),
                    "tp_pips": round(tp_pips, 1)
                }
        else: # SELL
            hit_sl = high >= sl_price
            hit_tp = low <= tp_price
            if hit_sl and hit_tp:
                return {
                    "status": "LOSS",
                    "exit_time": b_time,
                    "exit_price": sl_price,
                    "pips": round(-sl_pips, 1),
                    "bars_held": i + 1,
                    "reason": "HIT_SL",
                    "sl_pips": round(sl_pips, 1),
                    "tp_pips": round(tp_pips, 1)
                }
            elif hit_tp:
                return {
                    "status": "WIN",
                    "exit_time": b_time,
                    "exit_price": tp_price,
                    "pips": round(tp_pips, 1),
                    "bars_held": i + 1,
                    "reason": "HIT_TP",
                    "sl_pips": round(sl_pips, 1),
                    "tp_pips": round(tp_pips, 1)
                }
            elif hit_sl:
                return {
                    "status": "LOSS",
                    "exit_time": b_time,
                    "exit_price": sl_price,
                    "pips": round(-sl_pips, 1),
                    "bars_held": i + 1,
                    "reason": "HIT_SL",
                    "sl_pips": round(sl_pips, 1),
                    "tp_pips": round(tp_pips, 1)
                }
                
        # Max hold bars exit
        if i + 1 >= max_bars:
            pips = (close - entry_p) * pip_mult if side == "BUY" else (entry_p - close) * pip_mult
            return {
                "status": "WIN" if pips > 0 else "LOSS",
                "exit_time": b_time,
                "exit_price": close,
                "pips": round(pips, 1),
                "bars_held": i + 1,
                "reason": "MAX_HOLD_EXPIRY",
                "sl_pips": round(sl_pips, 1),
                "tp_pips": round(tp_pips, 1)
            }
            
    # If still open right now
    last_row = future_bars.iloc[-1]
    pips = (last_row["close"] - entry_p) * pip_mult if side == "BUY" else (entry_p - last_row["close"]) * pip_mult
    return {
        "status": "OPEN",
        "exit_time": last_row["time"],
        "exit_price": last_row["close"],
        "pips": round(pips, 1),
        "bars_held": len(future_bars),
        "reason": "STILL_OPEN_NOW",
        "sl_pips": round(sl_pips, 1),
        "tp_pips": round(tp_pips, 1)
    }

def main():
    candles = load_candles()
    attempts = parse_all_attempts()
    cfg_data = json.load(open(PROJECT_ROOT / "trading" / "dual_config.json", encoding="utf-8"))
    
    print(f"Loaded {len(attempts)} attempted executions.")
    
    # Simulate realistic sequential trading per pair:
    # If a pair enters a trade, it cannot enter another trade on that pair until the position closes.
    realistic_trades = []
    
    # Group by pair
    by_pair = {}
    for a in attempts:
        by_pair.setdefault(a["symbol"], []).append(a)
        
    for sym, pair_attempts in by_pair.items():
        if sym not in candles:
            continue
        c_df = candles[sym]
        pip_m = get_pip_mult(sym)
        
        busy_until = datetime(1970, 1, 1, tzinfo=timezone.utc)
        
        for att in pair_attempts:
            t = att["time"]
            if t < busy_until:
                continue # Already in a position on this pair!
                
            entry_p = att["entry_price"]
            # If price was None, get close price of that bar from candles
            matching_candle = c_df[c_df["time"] == t]
            if matching_candle.empty:
                matching_candle = c_df[c_df["time"] <= t].tail(1)
            
            if entry_p is None and not matching_candle.empty:
                entry_p = float(matching_candle.iloc[0]["close"])
                
            atr_p = att["atr_pips"]
            if (atr_p is None or atr_p <= 0) and not matching_candle.empty:
                atr_p = float(matching_candle.iloc[0]["atr"]) * pip_m
            if atr_p is None or atr_p <= 0:
                atr_p = 10.0
                
            res = simulate_trade(sym, t, att["side"], entry_p, atr_p, c_df, cfg_data)
            
            realistic_trades.append({
                "symbol": sym,
                "entry_time": t,
                "side": att["side"],
                "entry_price": entry_p,
                "sl_pips": res["sl_pips"],
                "tp_pips": res["tp_pips"],
                "exit_time": res["exit_time"],
                "exit_price": res["exit_price"],
                "status": res["status"],
                "reason": res["reason"],
                "pips": res["pips"],
                "bars_held": res["bars_held"]
            })
            
            busy_until = res["exit_time"]
            
    df_res = pd.DataFrame(realistic_trades).sort_values("entry_time").reset_index(drop=True)
    df_res.to_csv(PROJECT_ROOT / "scripts" / "missed_trades_outcomes.csv", index=False)
    
    print("\n" + "=" * 90)
    print("REALISTIC SEQUENTIAL SIMULATION RESULTS (NOV 9 - NOV 16, 2026)")
    print("=" * 90)
    
    wins = len(df_res[df_res["status"] == "WIN"])
    losses = len(df_res[df_res["status"] == "LOSS"])
    open_trades = len(df_res[df_res["status"] == "OPEN"])
    closed = wins + losses
    win_rate = (wins / closed * 100) if closed > 0 else 0.0
    total_pips = df_res["pips"].sum()
    
    print(f"Total Unique Trades Triggered: {len(df_res)}")
    print(f"Closed Trades: {closed} | Wins: {wins} | Losses: {losses} | Still Open: {open_trades}")
    print(f"Win Rate: {win_rate:.1f}%")
    print(f"Total Net Pips: {total_pips:+.1f} pips")
    
    print("\nBreakdown by Pair:")
    for sym in df_res["symbol"].unique():
        sub = df_res[df_res["symbol"] == sym]
        s_wins = len(sub[sub["status"] == "WIN"])
        s_loss = len(sub[sub["status"] == "LOSS"])
        s_open = len(sub[sub["status"] == "OPEN"])
        s_closed = s_wins + s_loss
        s_wr = (s_wins / s_closed * 100) if s_closed > 0 else 0.0
        s_pips = sub["pips"].sum()
        print(f"  {sym:6s} | Trades: {len(sub):2d} | W: {s_wins:2d} | L: {s_loss:2d} | Open: {s_open:1d} | WR: {s_wr:5.1f}% | Net Pips: {s_pips:+6.1f}p")
        
    print("\nDetailed Trade Log:")
    for _, r in df_res.iterrows():
        print(f"  {r['entry_time'].strftime('%Y-%m-%d %H:%M')} | {r['symbol']:6s} {r['side']:4s} @ {r['entry_price']:.5f} | SL={r['sl_pips']:4.1f}p TP={r['tp_pips']:4.1f}p | Exit: {r['exit_time'].strftime('%m-%d %H:%M')} ({r['reason']:15s}) | Pips: {r['pips']:+6.1f}p | {r['status']}")

if __name__ == "__main__":
    main()
