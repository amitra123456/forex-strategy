r"""
Forensic Analysis of All 38 Closed Live MT5 Trades This Week (22 Losses vs 16 Wins)
Checks both engineering/execution defects AND market-regime filters, always measuring the
exact trade-off on BOTH the 22 losses AND the 16 winners (no cherry-picking losses in isolation).
"""

import json
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from pathlib import Path
import MetaTrader5 as mt5
import numpy as np
import pandas as pd

NY_TZ = ZoneInfo("America/New_York")
ROOT = Path(__file__).resolve().parent.parent


def mt5_ts_to_utc(ts_sec) -> pd.Timestamp:
    srv_dt = pd.Timestamp(ts_sec, unit="s")
    ny_dt = (srv_dt - pd.Timedelta(hours=7)).tz_localize(NY_TZ)
    return ny_dt.tz_convert("UTC")


def main():
    if not mt5.initialize():
        raise RuntimeError(f"MT5 init failed: {mt5.last_error()}")

    with open(ROOT / "trading" / "dual_config.json", "r") as f:
        dual_cfg = json.load(f)

    deals = mt5.history_deals_get(datetime(2026, 11, 14, 0, 0), datetime(2026, 11, 19, 0, 0))
    rows = []
    for d in deals:
        if d.type not in (0, 1):
            continue
        utc_dt = mt5_ts_to_utc(d.time)
        rows.append({
            "ticket": d.ticket, "pos_id": d.position_id,
            "time_utc": utc_dt, "time_ny": utc_dt.tz_convert(NY_TZ),
            "srv_hour": pd.Timestamp(d.time, unit="s").hour,
            "symbol": d.symbol, "type": d.type, "entry": d.entry,
            "magic": d.magic, "volume": d.volume, "price": d.price,
            "profit": d.profit, "swap": d.swap, "comm": d.commission + d.fee,
            "comment": d.comment,
        })
    df = pd.DataFrame(rows)
    ins = df[df["entry"] == 0].groupby("pos_id").first()
    outs = df[df["entry"].isin([1, 2])].copy()

    # Load M1 and H1 candles for all traded symbols to measure exact MFE/MAE and H1/20d trend alignment
    traded_syms = sorted(outs["symbol"].unique())
    m1_map = {}
    h1_map = {}
    for sym in traded_syms:
        r_m1 = mt5.copy_rates_range(sym, mt5.TIMEFRAME_M1, datetime(2026, 11, 15, 0, 0), datetime(2026, 11, 19, 0, 0))
        df_m1 = pd.DataFrame(r_m1)
        df_m1["time_utc"] = df_m1["time"].apply(mt5_ts_to_utc)
        m1_map[sym] = df_m1.sort_values("time_utc").reset_index(drop=True)

        r_h1 = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_H1, 0, 1600)
        df_h1 = pd.DataFrame(r_h1)
        df_h1["time_utc"] = df_h1["time"].apply(mt5_ts_to_utc)
        df_h1 = df_h1.sort_values("time_utc").reset_index(drop=True)
        c = df_h1["close"]
        h = df_h1["high"]
        l = df_h1["low"]
        df_h1["ema50_h1"] = c.ewm(span=50, adjust=False).mean()
        df_h1["ema200_h1"] = c.ewm(span=200, adjust=False).mean()
        df_h1["ret_20d"] = np.log(c / c.shift(480))
        df_h1["hi_80h"] = h.shift(1).rolling(80).max()
        df_h1["lo_80h"] = l.shift(1).rolling(80).min()
        # Completed H1 bar available at time_utc + 1h
        df_h1["avail_utc"] = df_h1["time_utc"] + pd.Timedelta(hours=1)
        h1_map[sym] = df_h1

    trades = []
    for _, o in outs.iterrows():
        pid = o["pos_id"]
        if pid not in ins.index:
            continue
        i_r = ins.loc[pid]
        sym = o["symbol"]
        pip_mult = 1.0 if "XAU" in sym else (100.0 if "JPY" in sym else 10000.0)
        side = "BUY" if i_r["type"] == 0 else "SELL"
        d_sign = 1 if side == "BUY" else -1
        ep, xp = float(i_r["price"]), float(o["price"])
        pips = d_sign * (xp - ep) * pip_mult
        net_usd = float(o["profit"] + o["swap"] + o["comm"] + i_r["comm"])
        t_in_utc, t_out_utc = i_r["time_utc"], o["time_utc"]

        # M1 excursion during trade
        m1 = m1_map[sym]
        sub_m1 = m1[(m1["time_utc"] >= t_in_utc.floor("min")) & (m1["time_utc"] <= t_out_utc.ceil("min"))]
        if len(sub_m1) > 0:
            if side == "BUY":
                mfe_p = (float(sub_m1["high"].max()) - ep) * pip_mult
                mae_p = (ep - float(sub_m1["low"].min())) * pip_mult
            else:
                mfe_p = (ep - float(sub_m1["low"].min())) * pip_mult
                mae_p = (float(sub_m1["high"].max()) - ep) * pip_mult
        else:
            mfe_p, mae_p = np.nan, np.nan

        # H1 context strictly prior to entry
        h1 = h1_map[sym]
        prior_h1 = h1[h1["avail_utc"] <= t_in_utc]
        if len(prior_h1) > 0:
            last_h1 = prior_h1.iloc[-1]
            c_h1 = float(last_h1["close"])
            aligned_ema50 = (d_sign == 1 and c_h1 >= float(last_h1["ema50_h1"])) or (d_sign == -1 and c_h1 <= float(last_h1["ema50_h1"]))
            aligned_ema200 = (d_sign == 1 and c_h1 >= float(last_h1["ema200_h1"])) or (d_sign == -1 and c_h1 <= float(last_h1["ema200_h1"]))
            r20 = float(last_h1["ret_20d"])
            aligned_20d = (d_sign * r20) > 0 if not np.isnan(r20) else False
        else:
            aligned_ema50, aligned_ema200, aligned_20d = False, False, False

        exit_cmt = str(o["comment"])
        exit_type = "SL_HIT" if "[sl" in exit_cmt.lower() else ("TP_HIT" if "[tp" in exit_cmt.lower() else "BOT_EARLY_EXIT")
        # Note: XAUUSD trailing stop also prints [sl ...] even when profitable!
        if exit_type == "SL_HIT" and net_usd > 0:
            exit_type = "TRAIL_PROFIT_SL"

        trades.append({
            "pos_id": pid, "sym": sym, "side": side, "sign": d_sign,
            "lots": float(i_r["volume"]),
            "in_utc": t_in_utc, "out_utc": t_out_utc,
            "in_ny": i_r["time_ny"], "out_ny": o["time_ny"],
            "utc_hr": t_in_utc.hour, "srv_hr": int(i_r["srv_hour"]),
            "dur_m": round((t_out_utc - t_in_utc).total_seconds() / 60.0, 1),
            "ep": ep, "xp": xp, "pips": round(pips, 1),
            "mfe_p": round(mfe_p, 1), "mae_p": round(mae_p, 1),
            "net_usd": round(net_usd, 2),
            "magic": int(i_r["magic"]), "in_cmt": str(i_r["comment"]),
            "exit_type": exit_type,
            "aligned_ema50": aligned_ema50,
            "aligned_ema200": aligned_ema200,
            "aligned_20d": aligned_20d,
        })

    tdf = pd.DataFrame(trades).sort_values("in_utc").reset_index(drop=True)

    # Detect self-hedging / opposing open position on SAME symbol at entry time!
    opposing_open = []
    same_sym_stack = []
    rapid_flip_30m = []
    for idx, r in tdf.iterrows():
        # Other trades already open when r entered:
        active = tdf[(tdf.index != idx) & (tdf["in_utc"] < r["in_utc"]) & (tdf["out_utc"] > r["in_utc"])]
        same_s = active[active["sym"] == r["sym"]]
        opp = same_s[same_s["sign"] != r["sign"]]
        stk = same_s[same_s["sign"] == r["sign"]]
        opposing_open.append(len(opp) > 0)
        same_sym_stack.append(len(stk) > 0)

        # Rapid re-entry or flip within 30 minutes of a previous loss on same symbol
        recent_loss = tdf[
            (tdf.index != idx)
            & (tdf["sym"] == r["sym"])
            & (tdf["net_usd"] < 0)
            & (tdf["out_utc"] <= r["in_utc"])
            & ((r["in_utc"] - tdf["out_utc"]) <= pd.Timedelta(minutes=35))
        ]
        rapid_flip_30m.append(len(recent_loss) > 0)

    tdf["opposing_hedge"] = opposing_open
    tdf["same_sym_stack"] = same_sym_stack
    tdf["reentry_after_loss_35m"] = rapid_flip_30m
    tdf["off_liquid_hours"] = ~tdf["utc_hr"].between(7, 17)  # Outside 07:00-17:59 True UTC (London + NY core)

    losses = tdf[tdf["net_usd"] <= 0]
    wins = tdf[tdf["net_usd"] > 0]

    print(f"TOTAL TRADES: {len(tdf)} | WINS: {len(wins)} (${wins['net_usd'].sum():+,.2f}) | LOSSES: {len(losses)} (${losses['net_usd'].sum():+,.2f})")
    print("\n=== ALL 22 LOSING TRADES IN DETAIL ===")
    cols_show = ["sym", "side", "in_ny", "utc_hr", "dur_m", "pips", "mfe_p", "mae_p", "net_usd", "exit_type", "in_cmt", "aligned_ema200", "aligned_20d", "opposing_hedge", "same_sym_stack", "off_liquid_hours"]
    disp = losses.copy()
    disp["in_ny"] = disp["in_ny"].dt.strftime("%m-%d %H:%M")
    print(disp[cols_show].to_string(index=False))

    print("\n=== EXIT MECHANISM BREAKDOWN ON THE 22 LOSSES ===")
    for et, g in losses.groupby("exit_type"):
        print(f"  {et:<18}: {len(g):2d} losses | Total=${g['net_usd'].sum():+9,.2f} | Avg=${g['net_usd'].mean():+7,.2f} | Median MFE={g['mfe_p'].median():+5.1f}p")

    print("\n=== COUNTERFACTUAL FILTER AUDIT (Impact on BOTH Losses Avoided AND Winners Lost!) ===")
    filters = [
        ("1. Block Self-Hedging (opposing trade already open on same pair)", tdf["opposing_hedge"]),
        ("2. Block Same-Pair Multi-Engine Stacking (duplicate bet open)",     tdf["same_sym_stack"]),
        ("3. Block Off-Session Asian/Rollover Entries (outside 07-17 UTC)",   tdf["off_liquid_hours"]),
        ("4. Block Counter-Trend vs H1 EMA-200",                              ~tdf["aligned_ema200"]),
        ("5. Block Counter-Trend vs 20-Day Momentum",                         ~tdf["aligned_20d"]),
        ("6. Block Rapid Re-Entry within 35m of Same-Pair Loss",              tdf["reentry_after_loss_35m"]),
        ("7. Block Bot Early Alpha-Decay Closes (what happened on early exits?)", tdf["exit_type"] == "BOT_EARLY_EXIT"),
    ]
    print(f"{'CONDITION / FILTER':<68} | {'LOSSES BLOCKED':<22} | {'WINNERS BLOCKED':<22} | {'NET $ DELTA'}")
    print("-" * 132)
    for fname, mask in filters:
        l_blk = tdf[mask & (tdf["net_usd"] <= 0)]
        w_blk = tdf[mask & (tdf["net_usd"] > 0)]
        saved_loss = -l_blk["net_usd"].sum()  # positive dollars saved by avoiding losses
        lost_win = w_blk["net_usd"].sum()     # positive dollars forfeited by blocking winners
        net_delta = saved_loss - lost_win
        print(
            f"{fname:<68} | {len(l_blk):2d} (${l_blk['net_usd'].sum():+8,.2f})    | "
            f"{len(w_blk):2d} (${w_blk['net_usd'].sum():+8,.2f})    | ${net_delta:+9,.2f}"
        )

    # Check dual_config session settings vs actual bot behavior!
    print("\n=== CONFIGURED SESSION WINDOWS IN dual_config.json VS ACTUAL ENTRIES ===")
    for sym in traded_syms:
        scfg = dual_cfg.get(sym, {})
        m1c = scfg.get("M1_M3", {})
        print(f"  {sym:<7}: M1_M3 session keys = {[k for k in m1c.keys() if 'SESS' in k or 'HOUR' in k or 'WINDOW' in k or 'UTC' in k]}")

    mt5.shutdown()


if __name__ == "__main__":
    main()
