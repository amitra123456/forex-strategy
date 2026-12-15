r"""
Tests the Counter-Trend vs With-Trend S/R Wall hypothesis:
- With-Trend into S/R Wall: BUY into Resistance while Close > H1/M15 EMA200 (Breakout continuation)
- Counter-Trend into S/R Wall: BUY into Resistance while Close < EMA200, or SELL into Support while Close > EMA200
  (Counter-trend rally slamming into supply / counter-trend dip slamming into demand!)

Evaluated on:
1) Blind post-cutoff live M1+M3 signals (2026-10-06 to 2026-11-17, all 8 pairs)
2) This week's 40 closed live MT5 trades (Mon Nov 16 - Tue Nov 17, 2026)
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import MetaTrader5 as mt5

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.mt5_feed import initialize_mt5, mt5_server_ts_to_utc_series, mt5_ts_to_utc_epoch
from analysis.simulation_engine import compute_ml_probabilities, compute_model3_probabilities
from research.stage1_m15_sr_wall_is_2015_2022 import compute_pivot_arrays, eval_sr_rules_at_bar


def main():
    if not initialize_mt5():
        return

    with open(PROJECT_ROOT / "trading" / "dual_config.json", "r", encoding="utf-8") as f:
        dcfg = json.load(f)

    pairs = [
        ("EURUSD", 0.0001, 0.8),
        ("GBPUSD", 0.0001, 1.0),
        ("USDJPY", 0.01,   0.8),
        ("EURJPY", 0.01,   1.2),
        ("GBPJPY", 0.01,   1.6),
        ("USDCAD", 0.0001, 1.0),
        ("AUDUSD", 0.0001, 0.9),
        ("XAUUSD", 0.10,   3.0),
    ]
    cutoff_utc = pd.Timestamp("2026-10-06 00:00:00", tz="UTC")

    splits = {
        "WITH_TREND_AT_WALL": [],
        "COUNTER_TREND_AT_WALL": [],
        "WITH_TREND_CLEAR": [],
        "COUNTER_TREND_CLEAR": [],
    }

    sym_cache = {}
    for sym, pip_sz, spr in pairs:
        mt5.symbol_select(sym, True)
        rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_M15, 0, 3500)
        df = pd.DataFrame(rates)
        df["time"] = mt5_server_ts_to_utc_series(df["time"])
        if "tick_volume" in df.columns and "volume" not in df.columns:
            df["volume"] = df["tick_volume"]
        df = df.sort_values("time").reset_index(drop=True)

        opens = df["open"].to_numpy(dtype=np.float64)
        highs = df["high"].to_numpy(dtype=np.float64)
        lows = df["low"].to_numpy(dtype=np.float64)
        closes = df["close"].to_numpy(dtype=np.float64)
        prev_c = np.roll(closes, 1)
        prev_c[0] = closes[0]
        tr = np.maximum(highs - lows, np.maximum(np.abs(highs - prev_c), np.abs(lows - prev_c)))
        atr = pd.Series(tr).rolling(14).mean().to_numpy()
        ema200_m15 = pd.Series(closes).ewm(span=200, adjust=False).mean().to_numpy()
        ema200_h1 = pd.Series(closes).ewm(span=800, adjust=False).mean().to_numpy()

        day_floor = df["time"].dt.floor("D")
        daily_hl = df.groupby(day_floor).agg(pdh=("high", "max"), pdl=("low", "min")).shift(1)
        pdh_arr = day_floor.map(daily_hl["pdh"]).to_numpy(dtype=np.float64)
        pdl_arr = day_floor.map(daily_hl["pdl"]).to_numpy(dtype=np.float64)
        is_sh5, is_sl5 = compute_pivot_arrays(highs, lows, 5, 5)
        is_sh10, is_sl10 = compute_pivot_arrays(highs, lows, 10, 5)

        sym_cache[sym] = (df, highs, lows, closes, atr, ema200_m15, ema200_h1, pdh_arr, pdl_arr, is_sh5, is_sl5, is_sh10, is_sl10)

        p_m1 = compute_ml_probabilities(df, sym, "M15")
        p_m3_l = compute_model3_probabilities(df, sym, direction=1, timeframe="M15")
        p_m3_s = compute_model3_probabilities(df, sym, direction=-1, timeframe="M15")

        m1_cfg = dcfg.get(sym, {}).get("M1_M3", {})
        l_thr = float(m1_cfg.get("LONG_THRESH", 0.56))
        s_thr = float(m1_cfg.get("SHORT_THRESH", 0.44))
        g_thr = float(m1_cfg.get("M3_GATE_THRESH", 0.52))
        sl_m = float(m1_cfg.get("SL_ATR_MULT", 1.5))
        tp_m = float(m1_cfg.get("TP_ATR_MULT", 2.4))
        max_h = int(m1_cfg.get("MAX_HOLD_BARS", 16))

        long_sig = (p_m1 >= l_thr) & (p_m3_l >= g_thr)
        short_sig = (p_m1 <= s_thr) & (p_m3_s >= g_thr)

        next_free = 450
        n = len(df)
        for t in range(800, n - max_h - 2):
            if df["time"].iloc[t] < cutoff_utc or t < next_free:
                continue
            if not (long_sig[t] or short_sig[t]):
                continue
            c_atr = atr[t]
            if np.isnan(c_atr) or c_atr <= 0:
                continue
            d = 1 if long_sig[t] else -1
            vmap = eval_sr_rules_at_bar(
                t, d, closes[t], c_atr, highs, lows, closes,
                is_sh5, is_sl5, is_sh10, is_sl10, pdh_arr[t], pdl_arr[t]
            )
            at_wall = vmap[3]  # >=2-touch M15 cluster within [-0.10, +0.50] ATR
            with_h1_trend = (closes[t] > ema200_h1[t]) if d == 1 else (closes[t] < ema200_h1[t])

            entry_px = opens[t + 1]
            sl_d = sl_m * c_atr
            tp_d = tp_m * c_atr
            cost_r = (spr * pip_sz) / sl_d
            gross_r = None
            exit_b = t + 1 + max_h
            if d == 1:
                for k in range(t + 1, t + 1 + max_h):
                    if lows[k] <= entry_px - sl_d:
                        gross_r = -1.0
                        exit_b = k + 1
                        break
                    if highs[k] >= entry_px + tp_d:
                        gross_r = tp_m / sl_m
                        exit_b = k + 1
                        break
                if gross_r is None:
                    gross_r = (closes[t + max_h] - entry_px) / sl_d
            else:
                for k in range(t + 1, t + 1 + max_h):
                    if highs[k] >= entry_px + sl_d:
                        gross_r = -1.0
                        exit_b = k + 1
                        break
                    if lows[k] <= entry_px - tp_d:
                        gross_r = tp_m / sl_m
                        exit_b = k + 1
                        break
                if gross_r is None:
                    gross_r = (entry_px - closes[t + max_h]) / sl_d

            net_r = gross_r - cost_r
            next_free = exit_b
            if with_h1_trend and at_wall:
                splits["WITH_TREND_AT_WALL"].append(net_r)
            elif (not with_h1_trend) and at_wall:
                splits["COUNTER_TREND_AT_WALL"].append(net_r)
            elif with_h1_trend and (not at_wall):
                splits["WITH_TREND_CLEAR"].append(net_r)
            else:
                splits["COUNTER_TREND_CLEAR"].append(net_r)

    print("=== BLIND POST-CUTOFF M1+M3 SPLIT: WITH-TREND vs COUNTER-TREND AT >=2-TOUCH M15 WALL ===")
    for k, vals in splits.items():
        arr = np.array(vals) if vals else np.array([0.0])
        wr = 100.0 * np.mean(arr > 0)
        print(f"  {k:25s} | N={len(vals):4d} | WR={wr:5.1f}% | AvgR={arr.mean():+8.4f} | TotR={arr.sum():+8.2f}")

    # Now check this week's 40 live MT5 trades on COUNTER_TREND_AT_WALL only!
    now_utc = datetime.now(timezone.utc)
    deals = mt5.history_deals_get(int(datetime(2026, 11, 15, tzinfo=timezone.utc).timestamp()), int(now_utc.timestamp()) + 86400) or []
    by_pos = {}
    for d in deals:
        if d.position_id:
            by_pos.setdefault(d.position_id, []).append(d)

    ct_veto_pnl, ct_veto_w, ct_veto_l = 0.0, 0, 0
    wt_veto_pnl, wt_veto_w, wt_veto_l = 0.0, 0, 0
    for pid, dlist in by_pos.items():
        ins = [d for d in dlist if d.entry == mt5.DEAL_ENTRY_IN]
        outs = [d for d in dlist if d.entry in (mt5.DEAL_ENTRY_OUT, mt5.DEAL_ENTRY_OUT_BY)]
        if not ins or not outs:
            continue
        d_in = min(ins, key=lambda x: x.time)
        open_utc = pd.Timestamp(datetime.fromtimestamp(mt5_ts_to_utc_epoch(d_in.time), tz=timezone.utc))
        if open_utc < pd.Timestamp("2026-11-16 00:00:00", tz="UTC") or d_in.symbol not in sym_cache:
            continue
        pnl = sum(d.profit + d.commission + d.swap + getattr(d, "fee", 0.0) for d in dlist)
        direction = 1 if d_in.type == mt5.DEAL_TYPE_BUY else -1
        df, highs, lows, closes, atr, ema200_m15, ema200_h1, pdh_arr, pdl_arr, is_sh5, is_sl5, is_sh10, is_sl10 = sym_cache[d_in.symbol]
        idxs = np.nonzero(((df["time"] + pd.Timedelta(minutes=15)) <= open_utc).to_numpy())[0]
        if len(idxs) == 0:
            continue
        t = int(idxs[-1])
        vmap = eval_sr_rules_at_bar(t, direction, float(d_in.price), float(atr[t]), highs, lows, closes, is_sh5, is_sl5, is_sh10, is_sl10, pdh_arr[t], pdl_arr[t])
        with_h1 = (closes[t] > ema200_h1[t]) if direction == 1 else (closes[t] < ema200_h1[t])
        if vmap[3]:
            if with_h1:
                wt_veto_pnl += pnl
                wt_veto_w += int(pnl > 0)
                wt_veto_l += int(pnl <= 0)
            else:
                ct_veto_pnl += pnl
                ct_veto_w += int(pnl > 0)
                ct_veto_l += int(pnl <= 0)

    print(f"\n=== THIS WEEK'S 40 LIVE TRADES AT >=2-TOUCH M15 S/R WALL ===")
    print(f"  With-Trend into S/R Wall   : {wt_veto_w + wt_veto_l:2d} trades ({wt_veto_w}W / {wt_veto_l}L) | Net PnL = ${wt_veto_pnl:+,.2f}")
    print(f"  Counter-Trend into S/R Wall: {ct_veto_w + ct_veto_l:2d} trades ({ct_veto_w}W / {ct_veto_l}L) | Net PnL = ${ct_veto_pnl:+,.2f}")


if __name__ == "__main__":
    main()
