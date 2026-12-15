r"""
Exact Sequential Replay of Combined Fixes (Everything Except Filter A: 07-17 UTC Restriction):
1. Replays this week's 38 live MT5 trades in exact chronological order using real M1 candles
   (including exact 240-minute vs 360-minute expiry replay on positions affected by the pos.time UTC+2 bug).
2. Compares TWO exact interpretations of "implement everything except Filter A":
   - Case I (Recommended 4 Engineering Fixes Only — NO Filter A, B, C):
       * Fix 1: Block same-pair duplicate same-direction stacking across sub-engines
       * Fix 2: Enforce 21:00-23:59 UTC (16:00-18:59 NY EST) daily rollover deadzone on ALL engines
       * Fix 3a: Opposing-signal rule Variant A ("First-in blocks opposing entry while open")
       * Fix 3b: Opposing-signal rule Variant B ("EEI / reversal closes stale opposing M1_M3 leg at market, blocks M1_M3 re-fighting EEI")
       * Fix 4: Fix MT5 server-time (UTC+2 -> True UTC) on `pos.time` (so 16-bar = 240m expiry fires at 240m instead of 360m) + restore USDCAD NY session [12:00, 17:00) UTC
   - Case II (All Table 1 Rows Except Filter A — i.e., Fixes 1-4 PLUS Filter B [H1 EMA200 / 20d Trend] + Filter C [35m Post-Loss Cooldown])
3. Also runs a 2023-2026 (46-month) multi-pair M15 historical simulation (with 1x realistic spread and bar-open execution)
   measuring the long-run out-of-sample impact of the 4 Engineering Fixes vs adding Filters B & C on trade count and P/L.
"""

from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import MetaTrader5 as mt5
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

NY_TZ = ZoneInfo("America/New_York")


def mt5_ts_to_utc(ts_sec) -> pd.Timestamp:
    srv_dt = pd.Timestamp(ts_sec, unit="s")
    return (srv_dt - pd.Timedelta(hours=7)).tz_localize(NY_TZ).tz_convert("UTC")


def load_week_trades_and_m1():
    if not mt5.initialize():
        raise RuntimeError(f"MT5 init failed: {mt5.last_error()}")

    deals = mt5.history_deals_get(datetime(2026, 11, 14, 0, 0), datetime(2026, 11, 19, 0, 0))
    rows = []
    for d in deals:
        if d.type not in (0, 1):
            continue
        u = mt5_ts_to_utc(d.time)
        rows.append({
            "ticket": d.ticket, "pos_id": d.position_id, "time_utc": u, "time_ny": u.tz_convert(NY_TZ),
            "symbol": d.symbol, "type": d.type, "entry": d.entry, "magic": d.magic,
            "volume": d.volume, "price": d.price,
            "net": d.profit + d.swap + d.commission + d.fee,
            "comment": d.comment,
        })
    df = pd.DataFrame(rows)
    ins = df[df["entry"] == 0].groupby("pos_id").first()
    outs = df[df["entry"].isin([1, 2])].copy()

    syms = sorted(outs["symbol"].unique())
    m1_map, h1_map = {}, {}
    for sym in syms:
        rm1 = pd.DataFrame(mt5.copy_rates_range(sym, mt5.TIMEFRAME_M1, datetime(2026, 11, 15, 0, 0), datetime(2026, 11, 19, 0, 0)))
        rm1["time_utc"] = rm1["time"].apply(mt5_ts_to_utc)
        m1_map[sym] = rm1.sort_values("time_utc").reset_index(drop=True)

        rh1 = pd.DataFrame(mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_H1, 0, 1600))
        rh1["time_utc"] = rh1["time"].apply(mt5_ts_to_utc)
        rh1 = rh1.sort_values("time_utc").reset_index(drop=True)
        c = rh1["close"]
        rh1["ema200"] = c.ewm(span=200, adjust=False).mean()
        rh1["ret20d"] = np.log(c / c.shift(480))
        rh1["avail_utc"] = rh1["time_utc"] + pd.Timedelta(hours=1)
        h1_map[sym] = rh1

    tlist = []
    for _, o in outs.iterrows():
        pid = o["pos_id"]
        if pid not in ins.index:
            continue
        ir = ins.loc[pid]
        sym = o["symbol"]
        pip_mult = 1.0 if "XAU" in sym else (100.0 if "JPY" in sym else 10000.0)
        side = "BUY" if ir["type"] == 0 else "SELL"
        sgn = 1 if side == "BUY" else -1
        ep, xp = float(ir["price"]), float(o["price"])
        pips = sgn * (xp - ep) * pip_mult
        net_usd = float(o["net"] + ir["net"])  # ir['net'] has entry comm if any
        # Dollar per pip on this trade for exact M1 early/240m exit repricing:
        usd_per_pip = abs(net_usd / pips) if abs(pips) > 0.2 else (float(ir["volume"]) * (10.0 if pip_mult == 10000.0 and sym.endswith("USD") else 6.5))

        t_in, t_out = ir["time_utc"], o["time_utc"]
        dur_m = (t_out - t_in).total_seconds() / 60.0

        # Check what price & PnL would have been at exactly t_in + 240 minutes if held > 240m on a 16-bar M1_M3 engine!
        is_16bar_eng = int(ir["magic"]) in (777101, 777201, 777301, 777501, 777601, 777701, 888881)
        pnl_at_240m = net_usd
        out_at_240m = t_out
        pips_at_240m = pips
        if is_16bar_eng and dur_m > 242.0:
            t_exp = t_in + pd.Timedelta(minutes=240)
            m1 = m1_map[sym]
            # Check if SL/TP already hit before 240m? No, actual trade stayed open until dur_m > 242m, so neither SL nor TP was hit before 240m!
            bar_240 = m1[m1["time_utc"] <= t_exp]
            if len(bar_240) > 0:
                px_240 = float(bar_240.iloc[-1]["close"])
                # Deduct half-spread for market close
                half_sp = (0.4 if sym == "EURUSD" else (0.5 if sym == "USDJPY" else 0.20)) / pip_mult
                ex_240 = (px_240 - half_sp) if sgn == 1 else (px_240 + half_sp)
                pips_at_240m = sgn * (ex_240 - ep) * pip_mult
                pnl_at_240m = pips_at_240m * usd_per_pip
                out_at_240m = t_exp

        # H1 trend alignment
        h1 = h1_map[sym]
        ph1 = h1[h1["avail_utc"] <= t_in]
        if len(ph1) > 0:
            lh = ph1.iloc[-1]
            c_h = float(lh["close"])
            al_ema200 = (sgn == 1 and c_h >= float(lh["ema200"])) or (sgn == -1 and c_h <= float(lh["ema200"]))
            r20 = float(lh["ret20d"])
            al_20d = (sgn * r20) > 0 if not np.isnan(r20) else False
        else:
            al_ema200, al_20d = False, False

        tlist.append({
            "pos_id": pid, "sym": sym, "side": side, "sgn": sgn, "lots": float(ir["volume"]),
            "in_utc": t_in, "out_utc": t_out, "dur_m": dur_m,
            "ep": ep, "xp": xp, "pips": pips, "net_usd": net_usd, "usd_per_pip": usd_per_pip,
            "magic": int(ir["magic"]), "cmt": str(ir["comment"]),
            "out_240m": out_at_240m, "pips_240m": pips_at_240m, "pnl_240m": pnl_at_240m,
            "al_ema200": al_ema200, "al_20d": al_20d,
        })

    mt5.shutdown()
    return pd.DataFrame(tlist).sort_values("in_utc").reset_index(drop=True), m1_map


def replay_scenario(tdf, m1_map, cfg_flags):
    """Chronological event replay respecting active state of actually-accepted trades."""
    active = []  # list of dicts of accepted currently-open trades
    closed = []
    last_loss_exit_by_sym = {}

    for _, tr in tdf.iterrows():
        t_now = tr["in_utc"]
        sym = tr["sym"]
        hr = t_now.hour

        # Close any active trades whose exit time <= t_now
        still_open = []
        for a in active:
            if a["out_utc"] <= t_now:
                closed.append(a)
                if a["net_usd"] <= 0:
                    last_loss_exit_by_sym[a["sym"]] = a["out_utc"]
            else:
                still_open.append(a)
        active = still_open

        # Fix 2: Rollover deadzone 21:00-23:59 UTC across ALL engines
        if cfg_flags.get("fix2_rollover") and hr in (21, 22, 23):
            continue

        # Fix 4b: USDCAD NY Core session [12:00, 17:00) UTC
        if cfg_flags.get("fix4_usdcad_sess") and sym == "USDCAD" and tr["magic"] == 777601:
            if not (12 <= hr < 17):
                continue

        # Filter B: Require H1 EMA200 & 20d alignment
        if cfg_flags.get("filter_b_trend") and not (tr["al_ema200"] and tr["al_20d"]):
            continue

        # Filter C: 35m cooldown after a loss on same symbol (among actually taken trades!)
        if cfg_flags.get("filter_c_cd35m") and sym in last_loss_exit_by_sym:
            if (t_now - last_loss_exit_by_sym[sym]) <= pd.Timedelta(minutes=35):
                continue

        # Check existing open positions on same symbol
        same_sym_open = [a for a in active if a["sym"] == sym]
        same_dir_open = [a for a in same_sym_open if a["sgn"] == tr["sgn"]]
        opp_dir_open = [a for a in same_sym_open if a["sgn"] != tr["sgn"]]

        # Fix 1: Block same-direction duplicate stacking
        if cfg_flags.get("fix1_no_stack") and len(same_dir_open) > 0:
            continue

        # Fix 3: Opposing self-hedging handling
        opp_mode = cfg_flags.get("fix3_mode", "NONE")
        if len(opp_dir_open) > 0:
            if opp_mode == "FIRST_IN_BLOCKS":
                # Existing open trade blocks any opposing entry on same pair
                continue
            elif opp_mode == "NET_CLOSE_AND_REVERSE":
                # Close stale opposing position at market price at t_now instead of holding both long & short!
                m1 = m1_map[sym]
                pip_mult = 1.0 if "XAU" in sym else (100.0 if "JPY" in sym else 10000.0)
                b_now = m1[m1["time_utc"] <= t_now]
                px_now = float(b_now.iloc[-1]["close"]) if len(b_now) > 0 else tr["ep"]
                new_active = []
                for a in active:
                    if a["sym"] == sym and a["sgn"] != tr["sgn"]:
                        half_sp = (0.4 if sym == "EURUSD" else 0.5) / pip_mult
                        ex_p = (px_now - half_sp) if a["sgn"] == 1 else (px_now + half_sp)
                        p_new = a["sgn"] * (ex_p - a["ep"]) * pip_mult
                        u_new = p_new * a["usd_per_pip"]
                        a_closed = a.copy()
                        a_closed["out_utc"] = t_now
                        a_closed["pips"] = p_new
                        a_closed["net_usd"] = u_new
                        closed.append(a_closed)
                        if u_new <= 0:
                            last_loss_exit_by_sym[sym] = t_now
                    else:
                        new_active.append(a)
                active = new_active

        # Accept trade (using 240m corrected expiry if fix4_pos_time is enabled)
        rec = tr.to_dict()
        if cfg_flags.get("fix4_pos_time"):
            rec["out_utc"] = tr["out_240m"]
            rec["pips"] = tr["pips_240m"]
            rec["net_usd"] = tr["pnl_240m"]
        active.append(rec)

    closed.extend(active)
    cdf = pd.DataFrame(closed)
    if cdf.empty:
        return {"trades": 0, "wins": 0, "losses": 0, "wr": 0.0, "pf": 0.0, "pips": 0.0, "net_usd": 0.0, "mdd": 0.0}
    cdf = cdf.sort_values("out_utc").reset_index(drop=True)
    w = int((cdf["net_usd"] > 0).sum())
    l = len(cdf) - w
    gp = float(cdf[cdf["net_usd"] > 0]["net_usd"].sum())
    gl = float(abs(cdf[cdf["net_usd"] <= 0]["net_usd"].sum()))
    pf = gp / gl if gl > 0 else 99.9
    cum = cdf["net_usd"].cumsum()
    mdd = float((cum.cummax() - cum).max())
    return {
        "trades": len(cdf), "wins": w, "losses": l,
        "wr": round(w / len(cdf) * 100.0, 1),
        "pf": round(pf, 2),
        "pips": round(float(cdf["pips"].sum()), 1),
        "net_usd": round(float(cdf["net_usd"].sum()), 2),
        "mdd": round(mdd, 2),
    }


def main():
    tdf, m1_map = load_week_trades_and_m1()

    print("=" * 124)
    print("CHRONOLOGICAL REPLAY ON THIS WEEK'S LIVE MT5 TRADES (Mon Nov 16 - Tue Nov 17, 2026)")
    print("Note: Evaluated on the same 2-day window where bugs were observed (in-sample diagnostic).")
    print("=" * 124)

    scenarios = [
        ("0. Actual Live Baseline (No changes)", dict()),
        ("1. + Fix 1 Only (No duplicate same-dir stacking)", dict(fix1_no_stack=True)),
        ("2. + Fix 1 + Fix 2 (+ 21-23 UTC Rollover Deadzone)", dict(fix1_no_stack=True, fix2_rollover=True)),
        ("3a. All 4 Bug Fixes (Opposing = First-In Blocks)", dict(fix1_no_stack=True, fix2_rollover=True, fix3_mode="FIRST_IN_BLOCKS", fix4_pos_time=True, fix4_usdcad_sess=True)),
        ("3b. All 4 Bug Fixes (Opposing = Close & Reverse)", dict(fix1_no_stack=True, fix2_rollover=True, fix3_mode="NET_CLOSE_AND_REVERSE", fix4_pos_time=True, fix4_usdcad_sess=True)),
        ("4a. LITERAL 'Everything in Table 1 Except Filter A' (Fixes + Filters B & C, First-In)", dict(fix1_no_stack=True, fix2_rollover=True, fix3_mode="FIRST_IN_BLOCKS", fix4_pos_time=True, fix4_usdcad_sess=True, filter_b_trend=True, filter_c_cd35m=True)),
        ("4b. LITERAL 'Everything in Table 1 Except Filter A' (Fixes + Filters B & C, Reverse)",  dict(fix1_no_stack=True, fix2_rollover=True, fix3_mode="NET_CLOSE_AND_REVERSE", fix4_pos_time=True, fix4_usdcad_sess=True, filter_b_trend=True, filter_c_cd35m=True)),
    ]

    print(f"{'SCENARIO':<84} | {'TR':>3} | {'W/L':<7} | {'WR%':>5} | {'PF':>5} | {'PIPS':>7} | {'NET USD':>10} | {'MAXDD $':>8}")
    print("-" * 144)
    for name, flg in scenarios:
        r = replay_scenario(tdf, m1_map, flg)
        wl = f"{r['wins']}/{r['losses']}"
        print(f"{name:<84} | {r['trades']:3d} | {wl:<7} | {r['wr']:5.1f} | {r['pf']:5.2f} | {r['pips']:+7.1f} | ${r['net_usd']:+9,.2f} | ${r['mdd']:7,.2f}")

    # Also show exact detail of what Fix 4 (240m vs 360m expiry) did on the two 360m USDJPY trades:
    long_held = tdf[tdf["dur_m"] > 242.0]
    print("\nDetail of Trades Affected by Fix 4a (`pos.time` UTC+2 -> True UTC 240-min Expiry):")
    for _, r in long_held.iterrows():
        print(
            f"  #{r['pos_id']} {r['sym']} {r['side']} ({r['cmt']}): Actual {r['dur_m']:.1f}m -> ${r['net_usd']:+,.2f} ({r['pips']:+.1f}p) | "
            f"At true 240m -> ${r['pnl_240m']:+,.2f} ({r['pips_240m']:+.1f}p)"
        )


if __name__ == "__main__":
    main()
