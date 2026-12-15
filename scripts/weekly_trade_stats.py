import MetaTrader5 as mt5
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
import pandas as pd

NY_TZ = ZoneInfo("America/New_York")
ROOT = Path(__file__).resolve().parent.parent


def main():
    if not mt5.initialize():
        print("MT5 init failed:", mt5.last_error())
        return

    acc = mt5.account_info()
    print(f"ACCOUNT: Balance=${acc.balance:,.2f} | Equity=${acc.equity:,.2f} | Floating=${acc.profit:,.2f} | Margin=${acc.margin:,.2f}")

    # Query from Saturday Nov 14 00:00 through Thursday Nov 19 00:00 to capture full current week
    deals = mt5.history_deals_get(datetime(2026, 11, 14, 0, 0), datetime(2026, 11, 19, 0, 0))
    if deals is None or len(deals) == 0:
        print("No MT5 deals found this week.")
    else:
        rows = []
        for d in deals:
            srv_dt = pd.Timestamp(d.time, unit="s")
            ny_dt = (srv_dt - pd.Timedelta(hours=7)).tz_localize(NY_TZ)
            utc_dt = ny_dt.tz_convert("UTC")
            rows.append({
                "ticket": d.ticket,
                "order": d.order,
                "pos_id": d.position_id,
                "time_ny": ny_dt,
                "time_utc": utc_dt,
                "symbol": d.symbol,
                "type": d.type,
                "entry": d.entry,
                "reason": getattr(d, "reason", -1),
                "magic": d.magic,
                "volume": d.volume,
                "price": d.price,
                "profit": d.profit,
                "swap": d.swap,
                "commission": d.commission,
                "fee": d.fee,
                "net_pnl": d.profit + d.swap + d.commission + d.fee,
                "comment": d.comment,
            })
        df = pd.DataFrame(rows)
        # Keep only actual trading deals (type 0=BUY, 1=SELL; ignore balance/credit type=2 if any, though print them separately)
        non_trade = df[~df["type"].isin([0, 1])]
        if not non_trade.empty:
            print("\nNON-TRADE BALANCE/CREDIT EVENTS:")
            print(non_trade[["time_ny", "type", "net_pnl", "comment"]].to_string(index=False))

        tdf = df[df["type"].isin([0, 1])].copy()
        ins = tdf[tdf["entry"] == 0].groupby("pos_id").first()
        outs = tdf[tdf["entry"].isin([1, 2])].copy()

        closed_rows = []
        for _, o in outs.iterrows():
            pid = o["pos_id"]
            sym = o["symbol"]
            pip_mult = 1.0 if "XAU" in sym else (100.0 if "JPY" in sym else 10000.0)
            if pid in ins.index:
                i_row = ins.loc[pid]
                side = "BUY" if i_row["type"] == 0 else "SELL"
                ep = float(i_row["price"])
                xp = float(o["price"])
                pips = (xp - ep) * pip_mult if side == "BUY" else (ep - xp) * pip_mult
                in_comm = float(i_row["commission"] + i_row["fee"])
                t_in = i_row["time_ny"]
                dur_min = (o["time_ny"] - t_in).total_seconds() / 60.0
                magic = i_row["magic"] if i_row["magic"] else o["magic"]
                cmt_in = i_row["comment"]
            else:
                side = "BUY" if o["type"] == 1 else "SELL"
                ep = float("nan")
                xp = float(o["price"])
                pips = float("nan")
                in_comm = 0.0
                t_in = pd.NaT
                dur_min = float("nan")
                magic = o["magic"]
                cmt_in = ""

            tot_net = float(o["net_pnl"]) + in_comm
            closed_rows.append({
                "pos_id": pid,
                "symbol": sym,
                "side": side,
                "lots": o["volume"],
                "entry_ny": t_in.strftime("%m-%d %H:%M") if pd.notna(t_in) else "?",
                "exit_ny": o["time_ny"].strftime("%m-%d %H:%M"),
                "day_ny": o["time_ny"].strftime("%Y-%m-%d (%a)"),
                "dur_m": round(dur_min, 1) if pd.notna(dur_min) else None,
                "entry_p": ep,
                "exit_p": xp,
                "pips": round(pips, 1) if pd.notna(pips) else None,
                "gross": round(float(o["profit"]), 2),
                "costs": round(float(o["swap"] + o["commission"] + o["fee"]) + in_comm, 2),
                "net_usd": round(tot_net, 2),
                "magic": magic,
                "in_cmt": cmt_in,
                "out_cmt": o["comment"],
            })

        cdf = pd.DataFrame(closed_rows)
        if not cdf.empty:
            print(f"\n=== CLOSED MT5 POSITIONS THIS WEEK ({len(cdf)} trades) ===")
            print(cdf.to_string(index=False))

            wins = cdf[cdf["net_usd"] > 0]
            losses = cdf[cdf["net_usd"] <= 0]
            gp = wins["net_usd"].sum()
            gl = abs(losses["net_usd"].sum())
            pf = gp / gl if gl > 0 else float("inf")
            avg_w = wins["net_usd"].mean() if len(wins) > 0 else 0.0
            avg_l = losses["net_usd"].mean() if len(losses) > 0 else 0.0

            cum = cdf["net_usd"].cumsum()
            mdd_usd = (cum.cummax() - cum).max()

            print("\n=== WEEKLY CLOSED SUMMARY ===")
            print(
                f"Total Closed: {len(cdf)} | Wins: {len(wins)} | Losses: {len(losses)} | "
                f"Win Rate: {len(wins)/len(cdf)*100:.1f}% | Profit Factor: {pf:.2f}"
            )
            print(
                f"Gross USD: ${cdf['gross'].sum():+,.2f} | Costs/Swap: ${cdf['costs'].sum():+,.2f} | "
                f"Net Realized USD: ${cdf['net_usd'].sum():+,.2f} ({cdf['net_usd'].sum()/100000.0*100:+.2f}% on $100k start) | "
                f"Net Pips: {cdf['pips'].dropna().sum():+.1f}p | Closed MaxDD: ${mdd_usd:,.2f}"
            )
            print(f"Avg Win: ${avg_w:+,.2f} | Avg Loss: ${avg_l:+,.2f} | Payoff Ratio: {abs(avg_w/avg_l) if avg_l != 0 else 0:.2f}")

            print("\n=== BY SYMBOL (CLOSED) ===")
            for sym, g in cdf.groupby("symbol"):
                w = int((g["net_usd"] > 0).sum())
                gp_s = g[g["net_usd"] > 0]["net_usd"].sum()
                gl_s = abs(g[g["net_usd"] <= 0]["net_usd"].sum())
                pf_s = gp_s / gl_s if gl_s > 0 else float("inf")
                print(
                    f"  {sym:<8} | Trades={len(g):2d} | W/L={w:2d}/{len(g)-w:2d} ({w/len(g)*100:5.1f}% WR) | "
                    f"PF={pf_s:5.2f} | Pips={g['pips'].dropna().sum():+7.1f}p | Net=${g['net_usd'].sum():+9,.2f}"
                )

            print("\n=== BY ENGINE / MAGIC (CLOSED) ===")
            for (sym, mg, ic), g in cdf.groupby(["symbol", "magic", "in_cmt"]):
                w = int((g["net_usd"] > 0).sum())
                print(
                    f"  {sym:<7} | Magic={mg:<7} | {str(ic):<20} | Trades={len(g):2d} | "
                    f"W/L={w}/{len(g)-w} ({w/len(g)*100:5.1f}% WR) | Pips={g['pips'].dropna().sum():+6.1f}p | Net=${g['net_usd'].sum():+9,.2f}"
                )

            print("\n=== BY DAY (NY TIME) ===")
            for day_s, g in cdf.groupby("day_ny"):
                w = int((g["net_usd"] > 0).sum())
                print(
                    f"  {day_s} | Trades={len(g):2d} | W/L={w}/{len(g)-w} ({w/len(g)*100:5.1f}% WR) | "
                    f"Pips={g['pips'].dropna().sum():+6.1f}p | Net=${g['net_usd'].sum():+9,.2f}"
                )

    pos = mt5.positions_get()
    print(f"\n=== CURRENT OPEN MT5 POSITIONS ({len(pos) if pos else 0}) ===")
    if pos:
        for p in pos:
            pip_mult = 1.0 if "XAU" in p.symbol else (100.0 if "JPY" in p.symbol else 10000.0)
            side = "BUY" if p.type == 0 else "SELL"
            pips = (p.price_current - p.price_open) * pip_mult if side == "BUY" else (p.price_open - p.price_current) * pip_mult
            srv_dt = pd.Timestamp(p.time, unit="s")
            ny_dt = (srv_dt - pd.Timedelta(hours=7)).tz_localize(NY_TZ)
            print(
                f"  #{p.ticket} | {p.symbol:<7} | {side:<4} | {p.volume:.2f}L | OpenNY={ny_dt.strftime('%m-%d %H:%M')} | "
                f"Entry={p.price_open} -> Cur={p.price_current} | SL={p.sl} | TP={p.tp} | "
                f"Pips={pips:+.1f}p | Floating=${p.profit+p.swap:+,.2f} | Magic={p.magic} | {p.comment}"
            )

    mt5.shutdown()

    # Also check paper trading log for this week if present
    pt_file = ROOT / "data" / "paper_trading" / "paper_trade_log.csv"
    if pt_file.exists():
        pt = pd.read_csv(pt_file)
        print(f"\n=== PAPER TRADING LOG CHECK ({pt_file.name}, cols={list(pt.columns)}) ===")
        tcol = next((c for c in pt.columns if "exit" in c.lower() or "time" in c.lower()), None)
        if tcol:
            pt["_ts"] = pd.to_datetime(pt[tcol], errors="coerce", utc=True)
            wk_pt = pt[pt["_ts"] >= pd.Timestamp("2026-11-16", tz="UTC")]
            print(f"Paper trades closed since 2026-11-16 UTC: {len(wk_pt)}")
            if len(wk_pt) > 0:
                print(wk_pt.drop(columns=["_ts"]).to_string(index=False))


if __name__ == "__main__":
    main()
