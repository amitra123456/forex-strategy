"""
ANT_FOREX Trade Statistics Report: Post-5:00 PM NY Time (Asian Open & Evening Session)
========================================================================================
Audits all trades closed, entered, and currently running since 5:00 PM New York time (EDT).
========================================================================================
"""

import sys
from pathlib import Path
import MetaTrader5 as mt5
from datetime import datetime, timezone, timedelta
import zoneinfo
import pandas as pd
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

def compute_post_5pm_ny_stats():
    if not mt5.initialize():
        print("Failed to initialize MT5")
        return

    ny_tz = zoneinfo.ZoneInfo("America/New_York")
    now_utc = datetime.now(timezone.utc)
    now_ny = now_utc.astimezone(ny_tz)

    # 5:00 PM NY Cutoff
    cutoff_ny = datetime(now_ny.year, now_ny.month, now_ny.day, 17, 0, 0, tzinfo=ny_tz)
    cutoff_utc = cutoff_ny.astimezone(timezone.utc)

    deals = mt5.history_deals_get(cutoff_utc, now_utc + timedelta(hours=2))
    closed_deals = []
    entered_deals = []

    if deals:
        for d in deals:
            t_utc = datetime.fromtimestamp(d.time, tz=timezone.utc)
            t_ny = t_utc.astimezone(ny_tz)

            m = d.magic
            if m == 777101: eng = "USDJPY M1+M3"
            elif m == 777150: eng = "USDJPY Sniper Mkt"
            elif m == 777151: eng = "USDJPY Sniper Lmt"
            elif m == 777201: eng = "GBPUSD M1+M3"
            elif m == 777250: eng = "GBPUSD Sniper Mkt"
            elif m == 777251: eng = "GBPUSD Sniper Lmt"
            elif m == 777301: eng = "EURUSD M1+M3"
            elif m == 777701: eng = "EURJPY M1+M3"
            elif m == 999111: eng = "EURUSD Scalper"
            else: eng = f"Magic {m}"

            if d.entry == 1: # Position Closed
                closed_deals.append({
                    "ticket": d.ticket,
                    "order": d.order,
                    "pos_id": d.position_id,
                    "time_ny": t_ny.strftime("%I:%M:%S %p"),
                    "symbol": d.symbol,
                    "engine": eng,
                    "type": "BUY" if d.type == 0 else "SELL",
                    "volume": d.volume,
                    "price": d.price,
                    "profit": round(d.profit, 2),
                    "swap": d.swap,
                    "commission": d.commission,
                    "net_profit": round(d.profit + d.swap + d.commission, 2),
                    "comment": d.comment
                })
            elif d.entry == 0: # Position Opened
                entered_deals.append({
                    "ticket": d.ticket,
                    "order": d.order,
                    "pos_id": d.position_id,
                    "time_ny": t_ny.strftime("%I:%M:%S %p"),
                    "symbol": d.symbol,
                    "engine": eng,
                    "type": "BUY" if d.type == 0 else "SELL",
                    "volume": d.volume,
                    "price": d.price,
                    "comment": d.comment
                })

    df_closed = pd.DataFrame(closed_deals)
    df_entered = pd.DataFrame(entered_deals)

    acc = mt5.account_info()
    open_pos = mt5.positions_get() or []

    print("=" * 85)
    print(f"📊 ANT_FOREX TRADE PERFORMANCE REPORT: AFTER 5:00 PM NY TIME")
    print(f"Cutoff: {cutoff_ny.strftime('%Y-%m-%d %I:%M %p %Z')} | Current Time: {now_ny.strftime('%Y-%m-%d %I:%M %p %Z')}")
    print("=" * 85)
    print(f"Account Balance: ${acc.balance:,.2f} | Current Equity: ${acc.equity:,.2f}")

    print("\n--- 1. POSITIONS CLOSED AFTER 5:00 PM NY ---")
    if len(df_closed) > 0:
        print(df_closed[["time_ny", "symbol", "engine", "type", "volume", "price", "net_profit", "comment"]].to_string(index=False))
        wins = df_closed[df_closed["net_profit"] > 0]
        losses = df_closed[df_closed["net_profit"] < 0]
        n_w = len(wins)
        n_l = len(losses)
        tot_closed_pnl = df_closed["net_profit"].sum()
        gw = wins["net_profit"].sum()
        gl = abs(losses["net_profit"].sum())
        pf = gw / gl if gl > 0 else (999.0 if gw > 0 else 0.0)
        wr = (n_w / len(df_closed)) * 100.0

        print(f"\n  • Closed Trades:          {len(df_closed)} ({n_w} Wins / {n_l} Losses)")
        print(f"  • Closed Win Rate:        {wr:.1f}%")
        print(f"  • Realized Profit:        ${tot_closed_pnl:+,.2f}")
        print(f"  • Profit Factor:          {pf:.2f}")
    else:
        print("  No positions closed after 5:00 PM NY time yet.")

    print("\n--- 2. POSITIONS ENTERED AFTER 5:00 PM NY ---")
    if len(df_entered) > 0:
        print(df_entered[["time_ny", "symbol", "engine", "type", "volume", "price", "comment"]].to_string(index=False))
        print(f"\n  • Total New Entries:      {len(df_entered)} positions launched in evening session")
    else:
        print("  No new entries after 5:00 PM NY time.")

    print("\n--- 3. CURRENT ACTIVE MARKET POSITIONS (RUNNING) ---")
    active_rows = []
    tot_floating = 0.0
    for p in open_pos:
        t_utc = datetime.fromtimestamp(p.time, tz=timezone.utc)
        t_ny = t_utc.astimezone(ny_tz)
        side_str = "BUY" if p.type == 0 else "SELL"
        tot_floating += p.profit

        m = p.magic
        if m == 777101: eng = "USDJPY M1+M3"
        elif m == 777150: eng = "USDJPY Sniper Mkt"
        elif m == 777151: eng = "USDJPY Sniper Lmt"
        elif m == 777201: eng = "GBPUSD M1+M3"
        elif m == 777250: eng = "GBPUSD Sniper Mkt"
        elif m == 777251: eng = "GBPUSD Sniper Lmt"
        elif m == 777701: eng = "EURJPY M1+M3"
        else: eng = f"Magic {m}"

        entered_after_5pm = "YES" if t_ny >= cutoff_ny else "Prior to 5 PM"

        active_rows.append({
            "Ticket": p.ticket,
            "Symbol": p.symbol,
            "Side": side_str,
            "Lots": p.volume,
            "Open Price": p.price_open,
            "Current": p.price_current,
            "Opened (NY)": t_ny.strftime("%I:%M %p"),
            "After 5PM?": entered_after_5pm,
            "Engine": eng,
            "Floating ($)": f"${p.profit:+,.2f}"
        })

    if active_rows:
        print(pd.DataFrame(active_rows).to_string(index=False))
        print(f"\n  • Total Floating Profit:  ${tot_floating:+,.2f} 🟢")
    else:
        print("  No open positions running.")

    # Combined Evening Session Metrics (Closed Realized + Open Floating for trades active after 5 PM)
    print("\n--- 4. EVENING SESSION SUMMARY (5:00 PM - 9:00 PM NY) ---")
    evening_trades_count = len(df_entered)
    print(f"  • Balance:                ${acc.balance:,.2f}")
    print(f"  • Equity:                 ${acc.equity:,.2f}")
    print(f"  • Unrealized Floating:    ${tot_floating:+,.2f} 🟢")
    print(f"  • Realized since 5 PM:    ${df_closed['net_profit'].sum() if len(df_closed)>0 else 0.0:+,.2f}")

    mt5.shutdown()

if __name__ == "__main__":
    compute_post_5pm_ny_stats()
