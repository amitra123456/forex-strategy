r"""
Reconstructs the exact causal M15 Swing S/R state at the moment each live MT5 trade was opened
this week (using only M15 bars closed strictly BEFORE the position open timestamp, zero lookahead)
to check which live trades entered directly into overhead Resistance (for BUY) or Support (for SELL).
"""

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import MetaTrader5 as mt5

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.mt5_feed import initialize_mt5, mt5_ts_to_utc_epoch, mt5_server_ts_to_utc_series
from research.stage1_m15_sr_wall_is_2015_2022 import compute_pivot_arrays, eval_sr_rules_at_bar


def main():
    if not initialize_mt5():
        print("MT5 init failed")
        return

    now_utc = datetime.now(timezone.utc)
    start_utc = datetime(2026, 11, 15, 0, 0, tzinfo=timezone.utc)
    deals = mt5.history_deals_get(int(start_utc.timestamp()) - 86400, int(now_utc.timestamp()) + 86400) or []

    # Group by position_id
    by_pos = {}
    for d in deals:
        if d.position_id == 0:
            continue
        by_pos.setdefault(d.position_id, []).append(d)

    closed_trades = []
    for pid, dlist in by_pos.items():
        ins = [d for d in dlist if d.entry == mt5.DEAL_ENTRY_IN]
        outs = [d for d in dlist if d.entry in (mt5.DEAL_ENTRY_OUT, mt5.DEAL_ENTRY_OUT_BY)]
        if not ins or not outs:
            continue
        d_in = min(ins, key=lambda x: x.time)
        open_utc = datetime.fromtimestamp(mt5_ts_to_utc_epoch(d_in.time), tz=timezone.utc)
        if open_utc < datetime(2026, 11, 16, 0, 0, tzinfo=timezone.utc):
            continue
        net_pnl = sum(d.profit + d.commission + d.swap + getattr(d, "fee", 0.0) for d in dlist)
        direction = 1 if d_in.type == mt5.DEAL_TYPE_BUY else -1
        closed_trades.append({
            "pos_id": pid,
            "symbol": d_in.symbol,
            "magic": d_in.magic,
            "dir": direction,
            "side": "BUY" if direction == 1 else "SELL",
            "entry_px": float(d_in.price),
            "open_utc": pd.Timestamp(open_utc),
            "net_pnl": float(net_pnl),
        })

    closed_trades.sort(key=lambda x: x["open_utc"])
    print(f"Loaded {len(closed_trades)} closed live MT5 trades since Mon 2026-11-16 00:00 UTC.")

    # Fetch 1,200 M15 bars per symbol once
    symbols = sorted({t["symbol"] for t in closed_trades})
    sym_data = {}
    for sym in symbols:
        mt5.symbol_select(sym, True)
        rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_M15, 0, 1200)
        df = pd.DataFrame(rates)
        df["time"] = mt5_server_ts_to_utc_series(df["time"])
        df = df.sort_values("time").reset_index(drop=True)
        highs = df["high"].to_numpy(dtype=np.float64)
        lows = df["low"].to_numpy(dtype=np.float64)
        closes = df["close"].to_numpy(dtype=np.float64)
        prev_c = np.roll(closes, 1)
        prev_c[0] = closes[0]
        tr = np.maximum(highs - lows, np.maximum(np.abs(highs - prev_c), np.abs(lows - prev_c)))
        atr = pd.Series(tr).rolling(14).mean().to_numpy()
        day_floor = df["time"].dt.floor("D")
        daily_hl = df.groupby(day_floor).agg(pdh=("high", "max"), pdl=("low", "min")).shift(1)
        pdh_arr = day_floor.map(daily_hl["pdh"]).to_numpy(dtype=np.float64)
        pdl_arr = day_floor.map(daily_hl["pdl"]).to_numpy(dtype=np.float64)
        is_sh5, is_sl5 = compute_pivot_arrays(highs, lows, 5, 5)
        is_sh10, is_sl10 = compute_pivot_arrays(highs, lows, 10, 5)
        sym_data[sym] = (df, highs, lows, closes, atr, pdh_arr, pdl_arr, is_sh5, is_sl5, is_sh10, is_sl10)

    rule_stats = {r: {"kept_pnl": 0.0, "kept_n": 0, "veto_pnl": 0.0, "veto_n": 0, "veto_w": 0, "veto_l": 0} for r in range(0, 7)}

    for trd in closed_trades:
        sym = trd["symbol"]
        df, highs, lows, closes, atr, pdh_arr, pdl_arr, is_sh5, is_sl5, is_sh10, is_sl10 = sym_data[sym]
        # Latest completed M15 bar strictly before open_utc (bar closes at time + 15min <= open_utc)
        completed_mask = (df["time"] + pd.Timedelta(minutes=15)) <= trd["open_utc"]
        idxs = np.nonzero(completed_mask.to_numpy())[0]
        if len(idxs) == 0:
            continue
        t = int(idxs[-1])
        vmap = eval_sr_rules_at_bar(
            t, trd["dir"], trd["entry_px"], float(atr[t]),
            highs, lows, closes, is_sh5, is_sl5, is_sh10, is_sl10,
            pdh_arr[t], pdl_arr[t]
        )
        vmap[0] = False
        trd["vmap"] = vmap
        for r in range(0, 7):
            if vmap[r]:
                rule_stats[r]["veto_pnl"] += trd["net_pnl"]
                rule_stats[r]["veto_n"] += 1
                if trd["net_pnl"] > 0:
                    rule_stats[r]["veto_w"] += 1
                else:
                    rule_stats[r]["veto_l"] += 1
            else:
                rule_stats[r]["kept_pnl"] += trd["net_pnl"]
                rule_stats[r]["kept_n"] += 1

    print("\n=== COUNTERFACTUAL ON THIS WEEK'S CLOSED LIVE MT5 TRADES ===")
    print(f"{'Rule':10s} | {'Kept N':>6s} | {'Kept PnL ($)':>13s} | {'Vetoed N (W/L)':>16s} | {'Vetoed PnL ($)':>14s}")
    print("-" * 72)
    for r in range(0, 7):
        st = rule_stats[r]
        wl = f"{st['veto_n']} ({st['veto_w']}W/{st['veto_l']}L)"
        print(f"Rule R{r}   | {st['kept_n']:6d} | {st['kept_pnl']:+13.2f} | {wl:>16s} | {st['veto_pnl']:+14.2f}")


if __name__ == "__main__":
    main()
