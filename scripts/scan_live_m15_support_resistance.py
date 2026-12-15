r"""
Causal 15-Minute (M15) Swing High/Low Support & Resistance Scanner across all 8 live pairs.

Methodology (100% causal, zero lookahead):
1. Fetches the last 400 completed M15 candles (~4 trading days) from live MetaTrader 5 in True UTC.
2. Identifies confirmed fractal swing highs and swing lows using left=5, right=5 M15 bars
   (a swing pivot at bar i is strictly confirmed only after bar i+5 closes).
3. Clusters nearby swing pivots within 0.35 * ATR(14) into structural S/R zones, counting:
   - Total swing touches
   - Unbroken vs swept status
   - Recency (hours since last touch)
   - Also computes Prior Day High (PDH), Prior Day Low (PDL), and Current Asian Range High/Low for comparison.
4. Outputs nearest 3 Resistance zones above spot and nearest 3 Support zones below spot for every pair,
   with exact price, zone width, touch count, distance in pips, and distance in M15 ATR multiples.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import MetaTrader5 as mt5

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.mt5_feed import initialize_mt5, fetch_candles, get_live_tick

PAIRS = ["EURUSD", "GBPUSD", "USDJPY", "EURJPY", "GBPJPY", "USDCAD", "AUDUSD", "XAUUSD"]


def pip_mult_for(sym: str) -> float:
    if "XAU" in sym:
        return 10.0  # $0.10 = 1 pip (consistent with xauusd_bot.py; we also print $ distance)
    if "JPY" in sym:
        return 100.0
    return 10000.0


def fmt_price(sym: str, p: float) -> str:
    if "XAU" in sym:
        return f"{p:.2f}"
    if "JPY" in sym:
        return f"{p:.3f}"
    return f"{p:.5f}"


def detect_causal_swings(df: pd.DataFrame, left: int = 5, right: int = 5):
    """
    Detects confirmed swing highs and swing lows on completed M15 bars.
    Bar i is a confirmed swing high iff high[i] == max(high[i-left : i+right+1])
    and i <= len(df) - 1 - right (so right-side confirmation bars have already closed).
    """
    highs = df["high"].values
    lows = df["low"].values
    times = list(df["time"])
    n = len(df)

    pivots = []
    for i in range(left, n - right):
        win_h = highs[i - left : i + right + 1]
        win_l = lows[i - left : i + right + 1]
        if highs[i] >= np.max(win_h) and np.sum(win_h == highs[i]) == 1:
            # Check how many subsequent bars closed strictly above this swing high (broken count)
            post_closes = df["close"].values[i + right :]
            breaks = int(np.sum(post_closes > highs[i]))
            pivots.append({
                "idx": i,
                "time": pd.Timestamp(times[i]),
                "price": float(highs[i]),
                "kind": "SWING_HIGH",
                "breaks_after": breaks,
            })
        if lows[i] <= np.min(win_l) and np.sum(win_l == lows[i]) == 1:
            post_closes = df["close"].values[i + right :]
            breaks = int(np.sum(post_closes < lows[i]))
            pivots.append({
                "idx": i,
                "time": pd.Timestamp(times[i]),
                "price": float(lows[i]),
                "kind": "SWING_LOW",
                "breaks_after": breaks,
            })
    return pivots


def cluster_sr_zones(pivots: list, tol_price: float, now_time: pd.Timestamp):
    """
    Agglomerates swing pivots within `tol_price` (0.35 * ATR14) of zone center into S/R zones.
    Includes polarity-flip pivots (old swing highs below spot become support; old swing lows above spot become resistance).
    """
    if not pivots:
        return []
    # Sort pivots from most recent to oldest so recent structure anchors zone centers
    pts = sorted(pivots, key=lambda x: x["idx"], reverse=True)
    clusters = []
    for p in pts:
        placed = False
        for c in clusters:
            if abs(p["price"] - c["center"]) <= tol_price:
                c["items"].append(p)
                prices = [x["price"] for x in c["items"]]
                c["center"] = float(np.mean(prices))
                c["low"] = float(np.min(prices))
                c["high"] = float(np.max(prices))
                placed = True
                break
        if not placed:
            clusters.append({
                "center": p["price"],
                "low": p["price"],
                "high": p["price"],
                "items": [p],
            })

    zones = []
    for c in clusters:
        items = c["items"]
        n_highs = sum(1 for x in items if x["kind"] == "SWING_HIGH")
        n_lows = sum(1 for x in items if x["kind"] == "SWING_LOW")
        last_touch = max(x["time"] for x in items)
        age_hrs = max(0.0, (now_time - last_touch).total_seconds() / 3600.0)
        min_breaks = min(x["breaks_after"] for x in items)
        # Strength score: touches + virgin/unbroken bonus + recency weight + flip confluence
        virgin_bonus = 1.5 if min_breaks == 0 else 0.0
        flip_bonus = 1.0 if (n_highs > 0 and n_lows > 0) else 0.0
        recency_w = max(0.2, 1.0 - age_hrs / 120.0)
        score = len(items) + virgin_bonus + flip_bonus + recency_w
        zones.append({
            "level": c["center"],
            "zone_low": c["low"],
            "zone_high": c["high"],
            "touches": len(items),
            "n_sh": n_highs,
            "n_sl": n_lows,
            "unbroken": (min_breaks == 0),
            "last_touch_utc": last_touch.strftime("%m-%d %H:%M"),
            "age_hrs": round(age_hrs, 1),
            "score": round(score, 2),
        })
    return zones


def main():
    if not initialize_mt5():
        print("ERROR: MT5 not connected")
        return

    print("=" * 118)
    print("LIVE M15 CAUSAL SWING SUPPORT & RESISTANCE MAP (400 M15 BARS / ~4 TRADING DAYS | 5-BAR LEFT/RIGHT PIVOTS)")
    print("=" * 118)

    for sym in PAIRS:
        df = fetch_candles(sym, mt5.TIMEFRAME_M15, count=400, completed_only=True)
        tick = get_live_tick(sym)
        if df is None or len(df) < 100 or tick is None:
            print(f"{sym}: insufficient data")
            continue

        spot = (tick["bid"] + tick["ask"]) / 2.0
        tr = np.maximum(
            df["high"] - df["low"],
            np.maximum((df["high"] - df["close"].shift(1)).abs(), (df["low"] - df["close"].shift(1)).abs()),
        )
        atr14 = float(tr.rolling(14).mean().iloc[-1])
        pm = pip_mult_for(sym)
        atr_pips = atr14 * pm

        now_bar_time = pd.Timestamp(df["time"].iloc[-1])
        pivots = detect_causal_swings(df, left=5, right=5)
        zones = cluster_sr_zones(pivots, tol_price=0.35 * atr14, now_time=now_bar_time)

        # Prior UTC Day High / Low
        df["utc_date"] = df["time"].dt.date
        unique_dates = sorted(df["utc_date"].unique())
        pdh, pdl = np.nan, np.nan
        if len(unique_dates) >= 2:
            prev_d = df[df["utc_date"] == unique_dates[-2]]
            pdh = float(prev_d["high"].max())
            pdl = float(prev_d["low"].min())

        resistances = sorted([z for z in zones if z["level"] > spot], key=lambda z: z["level"] - spot)
        supports = sorted([z for z in zones if z["level"] < spot], key=lambda z: spot - z["level"])

        unit_lbl = "pts($)" if "XAU" in sym else "pips"
        disp_mult = 1.0 if "XAU" in sym else pm
        disp_atr = atr14 * disp_mult

        print(
            f"\n[{sym}] Spot: {fmt_price(sym, spot)} | M15 ATR(14): {disp_atr:.1f} {unit_lbl} "
            f"| PDH: {fmt_price(sym, pdh)} | PDL: {fmt_price(sym, pdl)} | Total Pivots (400b): {len(pivots)}"
        )
        for idx, r in enumerate(resistances[:3], 1):
            dist_u = (r["level"] - spot) * disp_mult
            dist_atr = (r["level"] - spot) / (atr14 + 1e-12)
            tag = "UNBROKEN" if r["unbroken"] else "FLIP/RETEST"
            print(
                f"  R{idx}: {fmt_price(sym, r['level'])} [{fmt_price(sym, r['zone_low'])}..{fmt_price(sym, r['zone_high'])}] "
                f"| +{dist_u:6.1f} {unit_lbl} (+{dist_atr:4.2f} ATR) | Touches={r['touches']} (SH:{r['n_sh']}/SL:{r['n_sl']}) "
                f"| {tag:11s} | Last: {r['last_touch_utc']} UTC"
            )
        for idx, s in enumerate(supports[:3], 1):
            dist_u = (spot - s["level"]) * disp_mult
            dist_atr = (spot - s["level"]) / (atr14 + 1e-12)
            tag = "UNBROKEN" if s["unbroken"] else "FLIP/RETEST"
            print(
                f"  S{idx}: {fmt_price(sym, s['level'])} [{fmt_price(sym, s['zone_low'])}..{fmt_price(sym, s['zone_high'])}] "
                f"| -{dist_u:6.1f} {unit_lbl} (-{dist_atr:4.2f} ATR) | Touches={s['touches']} (SH:{s['n_sh']}/SL:{s['n_sl']}) "
                f"| {tag:11s} | Last: {s['last_touch_utc']} UTC"
            )


if __name__ == "__main__":
    main()
