"""
ANT_FOREX Daily Trade Performance & Statistical Report
======================================================
Calculates:
  - Total Closed Trades
  - Win Rate (%)
  - Profit Factor (PF)
  - Gross Win / Gross Loss ($)
  - Average Win / Average Loss ($)
  - Win / Loss Payout Ratio
  - Expectancy ($/trade)
  - Sharpe Ratio
  - Max Drawdown / Recovery
  - Strategy & Pair Breakdowns
  - Open Positions Floating Impact
======================================================
"""

import sys
from pathlib import Path
import MetaTrader5 as mt5
from datetime import datetime, timezone, timedelta
import pandas as pd
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

def compute_today_stats():
    if not mt5.initialize():
        print("Failed to initialize MT5")
        return

    now_utc = datetime.now(timezone.utc)
    today_utc = datetime(now_utc.year, now_utc.month, now_utc.day, 0, 0, 0, tzinfo=timezone.utc)

    deals = mt5.history_deals_get(today_utc, now_utc + timedelta(hours=2))
    closed_deals = []

    if deals:
        for d in deals:
            if d.entry == 1: # Closed position
                m = d.magic
                if m == 777101: eng = "USDJPY M1+M3"
                elif m == 777201: eng = "GBPUSD M1+M3"
                elif m == 777250: eng = "GBPUSD Sniper Mkt"
                elif m == 777251: eng = "GBPUSD Sniper Lmt"
                elif m == 777301: eng = "EURUSD M1+M3"
                elif m == 777701: eng = "EURJPY M1+M3"
                elif m == 888888: eng = "XAUUSD Scalper"
                elif m == 999111: eng = "EURUSD Scalper (Decommissioned)"
                else: eng = f"Magic {m}"

                closed_deals.append({
                    "ticket": d.ticket,
                    "order": d.order,
                    "pos_id": d.position_id,
                    "time_utc": datetime.fromtimestamp(d.time, tz=timezone.utc),
                    "symbol": d.symbol,
                    "engine": eng,
                    "magic": d.magic,
                    "type": "BUY" if d.type == 0 else "SELL",
                    "volume": d.volume,
                    "price": d.price,
                    "profit": d.profit,
                    "swap": d.swap,
                    "commission": d.commission,
                    "net_profit": round(d.profit + d.swap + d.commission, 2),
                    "comment": d.comment
                })

    df = pd.DataFrame(closed_deals)
    print("=" * 80)
    print(f"📊 ANT_FOREX TRADE PERFORMANCE REPORT FOR TODAY ({today_utc.strftime('%Y-%m-%d')} UTC)")
    print("=" * 80)

    acc = mt5.account_info()
    open_pos = mt5.positions_get() or []
    tot_floating = sum(p.profit for p in open_pos)

    print(f"Account Balance: ${acc.balance:,.2f} | Current Equity: ${acc.equity:,.2f} | Floating: ${tot_floating:+,.2f}")
    print(f"Total Closed Trades Today: {len(df)}")

    if len(df) > 0:
        wins = df[df["net_profit"] > 0]
        losses = df[df["net_profit"] < 0]
        scratch = df[df["net_profit"] == 0]

        n_total = len(df)
        n_wins = len(wins)
        n_losses = len(losses)
        n_scratch = len(scratch)

        win_rate = (n_wins / n_total) * 100.0 if n_total > 0 else 0.0
        tot_pnl = df["net_profit"].sum()
        gross_win = wins["net_profit"].sum()
        gross_loss = abs(losses["net_profit"].sum())

        pf = (gross_win / gross_loss) if gross_loss > 0 else (np.inf if gross_win > 0 else 0.0)
        avg_win = wins["net_profit"].mean() if n_wins > 0 else 0.0
        avg_loss = losses["net_profit"].mean() if n_losses > 0 else 0.0
        win_loss_ratio = abs(avg_win / avg_loss) if avg_loss != 0 else np.nan

        expectancy = df["net_profit"].mean()
        pnl_std = df["net_profit"].std()
        # Daily Sharpe annualized approximation (assuming 252 trading days)
        sharpe = (expectancy / pnl_std) * np.sqrt(252) if (pnl_std > 0 and len(df) > 1) else 0.0

        print("\n--- CORE METRICS ---")
        print(f"  • Win Rate:               {win_rate:.1f}% ({n_wins} Wins / {n_losses} Losses / {n_scratch} Scratches)")
        print(f"  • Profit Factor (PF):     {pf:.2f}")
        print(f"  • Realized Net Profit:    ${tot_pnl:+,.2f}")
        print(f"  • Gross Wins:             ${gross_win:+,.2f}")
        print(f"  • Gross Losses:           ${-gross_loss:+,.2f}")
        print(f"  • Average Win:            ${avg_win:+,.2f}")
        print(f"  • Average Loss:           ${avg_loss:+,.2f}")
        print(f"  • Win/Loss Payout Ratio:  {win_loss_ratio:.2f}x (Avg Win is {win_loss_ratio:.2f}x the Avg Loss)")
        print(f"  • Trade Expectancy:       ${expectancy:+,.2f} per trade")
        print(f"  • Trade PnL Std Dev:      ${pnl_std:,.2f}")
        print(f"  • Trade-Level Sharpe:     {sharpe:.2f}")

        # Breakdown excluding legacy scalp engine
        core_df = df[df["magic"] != 999111] # Exclude the decommissioned micro scalper
        if len(core_df) > 0 and len(core_df) != len(df):
            c_wins = core_df[core_df["net_profit"] > 0]
            c_losses = core_df[core_df["net_profit"] < 0]
            c_gw = c_wins["net_profit"].sum()
            c_gl = abs(c_losses["net_profit"].sum())
            c_pf = c_gw / c_gl if c_gl > 0 else np.nan
            print(f"\n--- CORE INSTITUTIONAL DESK (Excluding Decommissioned Micro Scalper) ---")
            print(f"  • Core Trades:            {len(core_df)}")
            print(f"  • Core Win Rate:          {(len(c_wins)/len(core_df)*100):.1f}% ({len(c_wins)} Wins / {len(c_losses)} Losses)")
            print(f"  • Core Net Profit:        ${core_df['net_profit'].sum():+,.2f}")
            print(f"  • Core Profit Factor:     {c_pf:.2f}")
            print(f"  • Core Average Win:       ${c_wins['net_profit'].mean():+,.2f}")
            print(f"  • Core Average Loss:      ${c_losses['net_profit'].mean():+,.2f}")

        print("\n--- BREAKDOWN BY STRATEGY / ENGINE ---")
        eng_summary = []
        for eng_name, grp in df.groupby("engine"):
            w = (grp["net_profit"] > 0).sum()
            l = (grp["net_profit"] < 0).sum()
            tot = grp["net_profit"].sum()
            gw = grp[grp["net_profit"] > 0]["net_profit"].sum()
            gl = abs(grp[grp["net_profit"] < 0]["net_profit"].sum())
            p_factor = round(gw / gl, 2) if gl > 0 else (999.0 if gw > 0 else 0.0)
            wr_str = f"{(w/len(grp)*100):.1f}%"
            eng_summary.append({
                "Engine": eng_name,
                "Trades": len(grp),
                "W / L": f"{w} / {l}",
                "Win Rate": wr_str,
                "Total PnL ($)": round(tot, 2),
                "Profit Factor": p_factor
            })
        print(pd.DataFrame(eng_summary).to_string(index=False))

        print("\n--- BREAKDOWN BY PAIR ---")
        pair_summary = []
        for sym, grp in df.groupby("symbol"):
            w = (grp["net_profit"] > 0).sum()
            l = (grp["net_profit"] < 0).sum()
            tot = grp["net_profit"].sum()
            gw = grp[grp["net_profit"] > 0]["net_profit"].sum()
            gl = abs(grp[grp["net_profit"] < 0]["net_profit"].sum())
            p_factor = round(gw / gl, 2) if gl > 0 else (999.0 if gw > 0 else 0.0)
            pair_summary.append({
                "Pair": sym,
                "Trades": len(grp),
                "W / L": f"{w} / {l}",
                "Win Rate": f"{(w/len(grp)*100):.1f}%",
                "Total PnL ($)": round(tot, 2),
                "Profit Factor": p_factor
            })
        print(pd.DataFrame(pair_summary).to_string(index=False))

    print("\n--- LIVE ACTIVE POSITIONS (RUNNING) ---")
    if open_pos:
        for p in open_pos:
            side = "BUY" if p.type == 0 else "SELL"
            eng_name = "Sniper Market" if p.magic == 777250 else ("Sniper Limit" if p.magic == 777251 else f"Magic {p.magic}")
            print(f"  • Ticket #{p.ticket}: {p.symbol} {side} {p.volume:.2f}L ({eng_name}) @ {p.price_open:.5f} -> {p.price_current:.5f} | P/L: ${p.profit:+,.2f}")
        print(f"  Total Floating P/L: ${tot_floating:+,.2f}")
    else:
        print("  No open market positions.")

    mt5.shutdown()

if __name__ == "__main__":
    compute_today_stats()
