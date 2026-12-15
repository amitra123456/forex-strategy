r"""
Stage 1 (STRICT IN-SAMPLE 2015-01-01 to 2022-12-31 ONLY):
Empirical test of 6 pre-declared causal M15 Swing Support/Resistance "Don't Buy Resistance / Don't Short Support"
filters across all 8 pairs.

Zero-lookahead guarantees:
- Data filtered strictly < 2023-01-01 before any computation (2023-2026 OOS untouched).
- Fractal swing pivot (left, right) at bar i is visible at entry bar t ONLY if i <= t - right.
- Unbroken status at bar t checks highs/lows/closes strictly within (i, t] (never > t).
- Execution enters at next-bar open[t+1] with realistic 1x and 2x spread deducted on every trade.
"""

import gc
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PAIR_SPECS = {
    "EURUSD": ("data/processed/eurusd_mtf_features.parquet", 0.0001, 0.8),
    "GBPUSD": ("data/processed/gbpusd_mtf_features.parquet", 0.0001, 1.0),
    "USDJPY": ("data/processed/usdjpy_mtf_features.parquet", 0.01,   0.8),
    "EURJPY": ("data/processed/eurjpy_mtf_features.parquet", 0.01,   1.2),
    "GBPJPY": ("data/processed/gbpjpy_mtf_features.parquet", 0.01,   1.6),
    "USDCAD": ("data/processed/usdcad_mtf_features_12y.parquet", 0.0001, 1.0),
    "AUDUSD": ("data/processed/audusd_mtf_features.parquet", 0.0001, 0.9),
    "XAUUSD": ("data/processed/xauusd_mtf_features.parquet", 0.10,   3.0),  # 3.0 * $0.10 = $0.30 spread
}


def compute_pivot_arrays(highs: np.ndarray, lows: np.ndarray, left: int = 5, right: int = 5):
    """Precomputes boolean arrays is_sh[i], is_sl[i] for causal lookup at i <= t - right."""
    n = len(highs)
    s_h = pd.Series(highs)
    s_l = pd.Series(lows)
    win = left + right + 1
    # Centered rolling max/min shifted so index i looks at [i-left, i+right]
    roll_max = s_h.rolling(win, center=False).max().shift(-right).values
    roll_min = s_l.rolling(win, center=False).min().shift(-right).values
    is_sh = (highs == roll_max) & (~np.isnan(roll_max))
    is_sl = (lows == roll_min) & (~np.isnan(roll_min))
    return is_sh, is_sl


def eval_sr_rules_at_bar(
    t: int,
    direction: int,
    price: float,
    atr: float,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    is_sh5: np.ndarray,
    is_sl5: np.ndarray,
    is_sh10: np.ndarray,
    is_sl10: np.ndarray,
    pdh: float,
    pdl: float,
) -> dict:
    """
    Evaluates Rules 1..6 causally at bar t using only confirmed pivots in [max(0, t-400), t-5].
    Returns {rule_id: veto_bool} where True means VETO (blocked by S/R wall).
    """
    start_i = max(0, t - 400)
    end_i = t - 5  # inclusive: pivot at end_i has 5 closed bars [end_i+1 .. t] confirming it
    if end_i <= start_i or atr <= 0:
        return {r: False for r in range(1, 7)}

    sh_idx = np.nonzero(is_sh5[start_i : end_i + 1])[0] + start_i
    sl_idx = np.nonzero(is_sl5[start_i : end_i + 1])[0] + start_i

    pivots = []
    # Build causal pivot list & check unbroken status strictly up to bar t
    for idx in sh_idx:
        p_val = float(highs[idx])
        unbroken = not np.any(closes[idx + 1 : t + 1] > p_val)
        pivots.append((idx, p_val, 1, unbroken))  # 1 = SH
    for idx in sl_idx:
        p_val = float(lows[idx])
        unbroken = not np.any(closes[idx + 1 : t + 1] < p_val)
        pivots.append((idx, p_val, -1, unbroken))  # -1 = SL

    # Cluster pivots within 0.35 * ATR (most recent anchor first, identical to live scanner)
    pivots.sort(key=lambda x: x[0], reverse=True)
    tol = 0.35 * atr
    clusters = []
    for idx, p_val, kind, unbrk in pivots:
        placed = False
        for c in clusters:
            if abs(p_val - c[0]) <= tol:
                c[1].append(p_val)
                c[0] = float(np.mean(c[1]))
                c[2] += 1
                c[3] = c[3] or unbrk
                placed = True
                break
        if not placed:
            clusters.append([p_val, [p_val], 1, unbrk])

    # Major 10-bar left / 5-bar right unbroken wall for Rule 5
    sh10_idx = np.nonzero(is_sh10[start_i : end_i + 1])[0] + start_i
    sl10_idx = np.nonzero(is_sl10[start_i : end_i + 1])[0] + start_i

    veto = {}
    if direction == 1:  # BUY: check overhead resistance
        # Rule 1: Any zone in (price, price + 0.50 ATR]
        veto[1] = any(0.0 < (c[0] - price) <= 0.50 * atr for c in clusters)
        # Rule 2: Unbroken 5-bar swing high in (price, price + 0.50 ATR]
        veto[2] = any(
            (kind == 1 and unbrk and 0.0 < (p_val - price) <= 0.50 * atr)
            for _, p_val, kind, unbrk in pivots
        )
        # Rule 3: Multi-touch (>=2) zone in [-0.10 ATR, +0.50 ATR] around/above price
        veto[3] = any(
            (c[2] >= 2 and -0.10 * atr <= (c[0] - price) <= 0.50 * atr)
            for c in clusters
        )
        # Rule 4: Strong multi-touch (>=3) zone in [-0.10 ATR, +0.60 ATR]
        veto[4] = any(
            (c[2] >= 3 and -0.10 * atr <= (c[0] - price) <= 0.60 * atr)
            for c in clusters
        )
        # Rule 5: Major unbroken 10-bar SH OR >=2-touch cluster within (0, +0.75 ATR]
        maj_wall = any(
            (0.0 < (highs[i] - price) <= 0.75 * atr) and (not np.any(closes[i + 1 : t + 1] > highs[i]))
            for i in sh10_idx
        )
        cl2_wall = any(c[2] >= 2 and 0.0 < (c[0] - price) <= 0.75 * atr for c in clusters)
        veto[5] = maj_wall or cl2_wall
        # Rule 6: Prior Day High wall in [-0.10 ATR, +0.50 ATR]
        veto[6] = (not np.isnan(pdh)) and (-0.10 * atr <= (pdh - price) <= 0.50 * atr)
    else:  # SELL: check underlying support
        veto[1] = any(0.0 < (price - c[0]) <= 0.50 * atr for c in clusters)
        veto[2] = any(
            (kind == -1 and unbrk and 0.0 < (price - p_val) <= 0.50 * atr)
            for _, p_val, kind, unbrk in pivots
        )
        veto[3] = any(
            (c[2] >= 2 and -0.10 * atr <= (price - c[0]) <= 0.50 * atr)
            for c in clusters
        )
        veto[4] = any(
            (c[2] >= 3 and -0.10 * atr <= (price - c[0]) <= 0.60 * atr)
            for c in clusters
        )
        maj_wall = any(
            (0.0 < (price - lows[i]) <= 0.75 * atr) and (not np.any(closes[i + 1 : t + 1] < lows[i]))
            for i in sl10_idx
        )
        cl2_wall = any(c[2] >= 2 and 0.0 < (price - c[0]) <= 0.75 * atr for c in clusters)
        veto[5] = maj_wall or cl2_wall
        veto[6] = (not np.isnan(pdl)) and (-0.10 * atr <= (price - pdl) <= 0.50 * atr)

    return veto


def simulate_pair_is(sym: str, rel_path: str, pip_size: float, spread_pips: float):
    tbl = pq.read_table(PROJECT_ROOT / rel_path, columns=["time", "open", "high", "low", "close"])
    df = tbl.to_pandas()
    del tbl
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df[(df["time"] >= "2015-01-01") & (df["time"] < "2023-01-01")].sort_values("time").reset_index(drop=True)

    opens = df["open"].to_numpy(dtype=np.float64)
    highs = df["high"].to_numpy(dtype=np.float64)
    lows = df["low"].to_numpy(dtype=np.float64)
    closes = df["close"].to_numpy(dtype=np.float64)
    hours = df["time"].dt.hour.to_numpy()

    # Causal ATR(14), EMA50, EMA200, 4-bar momentum thrust (standard M15 momentum/trend trigger)
    prev_c = np.roll(closes, 1)
    prev_c[0] = closes[0]
    tr = np.maximum(highs - lows, np.maximum(np.abs(highs - prev_c), np.abs(lows - prev_c)))
    atr = pd.Series(tr).rolling(14).mean().to_numpy()
    ema50 = pd.Series(closes).ewm(span=50, adjust=False).mean().to_numpy()
    ema200 = pd.Series(closes).ewm(span=200, adjust=False).mean().to_numpy()
    thrust4 = (closes - pd.Series(closes).shift(4).to_numpy()) / (atr + 1e-12)

    # Prior UTC Day High / Low (strictly lagged by 1 full UTC day)
    day_floor = df["time"].dt.floor("D")
    daily_hl = df.groupby(day_floor).agg(pdh=("high", "max"), pdl=("low", "min")).shift(1)
    pdh_arr = day_floor.map(daily_hl["pdh"]).to_numpy(dtype=np.float64)
    pdl_arr = day_floor.map(daily_hl["pdl"]).to_numpy(dtype=np.float64)

    is_sh5, is_sl5 = compute_pivot_arrays(highs, lows, left=5, right=5)
    is_sh10, is_sl10 = compute_pivot_arrays(highs, lows, left=10, right=5)

    # Candidate M15 momentum signals during liquid hours (00:00-20:59 UTC), SL=1.5 ATR, TP=2.25 ATR, max_hold=16 bars
    long_sig = (closes > ema50) & (ema50 > ema200) & (thrust4 >= 0.80) & (thrust4 <= 2.50) & (hours <= 20)
    short_sig = (closes < ema50) & (ema50 < ema200) & (thrust4 <= -0.80) & (thrust4 >= -2.50) & (hours <= 20)

    # Note: each rule has its own independent non-overlapping position state (cooldown until trade exits)!
    next_free_bar = {r: 450 for r in range(0, 7)}
    trades = {r: [] for r in range(0, 7)}

    n = len(closes)
    cand_indices = np.nonzero(long_sig | short_sig)[0]
    spread_px_1x = spread_pips * pip_size

    for t in cand_indices:
        if t < 450 or t >= n - 18:
            continue
        # Only compute S/R if at least one rule is flat at bar t
        if all(t < next_free_bar[r] for r in range(0, 7)):
            continue

        direction = 1 if long_sig[t] else -1
        c_atr = atr[t]
        if np.isnan(c_atr) or c_atr <= 0:
            continue

        veto_map = eval_sr_rules_at_bar(
            t, direction, closes[t], c_atr, highs, lows, closes,
            is_sh5, is_sl5, is_sh10, is_sl10, pdh_arr[t], pdl_arr[t]
        )
        veto_map[0] = False

        # Simulate exact forward outcome once from open[t+1]
        entry_px = opens[t + 1]
        sl_dist = 1.50 * c_atr
        tp_dist = 2.25 * c_atr
        cost_r_1x = spread_px_1x / sl_dist

        gross_r = None
        exit_bar = t + 1 + 16
        if direction == 1:
            sl_px = entry_px - sl_dist
            tp_px = entry_px + tp_dist
            for k in range(t + 1, min(n, t + 1 + 16)):
                hit_sl = lows[k] <= sl_px
                hit_tp = highs[k] >= tp_px
                if hit_sl and hit_tp:
                    gross_r = -1.0  # conservative tie-break: SL first
                    exit_bar = k + 1
                    break
                elif hit_sl:
                    gross_r = -1.0
                    exit_bar = k + 1
                    break
                elif hit_tp:
                    gross_r = 2.25 / 1.50  # +1.50R
                    exit_bar = k + 1
                    break
            if gross_r is None:
                gross_r = (closes[min(n - 1, t + 16)] - entry_px) / sl_dist
        else:
            sl_px = entry_px + sl_dist
            tp_px = entry_px - tp_dist
            for k in range(t + 1, min(n, t + 1 + 16)):
                hit_sl = highs[k] >= sl_px
                hit_tp = lows[k] <= tp_px
                if hit_sl and hit_tp:
                    gross_r = -1.0
                    exit_bar = k + 1
                    break
                elif hit_sl:
                    gross_r = -1.0
                    exit_bar = k + 1
                    break
                elif hit_tp:
                    gross_r = 1.50
                    exit_bar = k + 1
                    break
            if gross_r is None:
                gross_r = (entry_px - closes[min(n - 1, t + 16)]) / sl_dist

        net_r_1x = gross_r - cost_r_1x
        net_r_2x = gross_r - 2.0 * cost_r_1x

        for r in range(0, 7):
            if t >= next_free_bar[r] and not veto_map[r]:
                trades[r].append((net_r_1x, net_r_2x))
                next_free_bar[r] = exit_bar

    del df, opens, highs, lows, closes
    gc.collect()
    return trades


def main():
    rule_names = {
        0: "R0 Baseline (No S/R Filter)",
        1: "R1 Veto Any Pivot Zone <= 0.50 ATR",
        2: "R2 Veto Unbroken 5b Swing <= 0.50 ATR",
        3: "R3 Veto >=2-Touch Cluster [-0.10,+0.50] ATR",
        4: "R4 Veto >=3-Touch Cluster [-0.10,+0.60] ATR",
        5: "R5 Veto Major 10b/2-Touch Wall <= 0.75 ATR",
        6: "R6 Veto Prior Day High/Low [-0.10,+0.50] ATR",
    }

    agg = {r: [] for r in range(0, 7)}
    per_pair_r = {sym: {} for sym in PAIR_SPECS}

    for sym, (path, pip_sz, spr) in PAIR_SPECS.items():
        tr_map = simulate_pair_is(sym, path, pip_sz, spr)
        for r in range(0, 7):
            agg[r].extend(tr_map[r])
            arr1 = np.array([x[0] for x in tr_map[r]]) if tr_map[r] else np.array([0.0])
            per_pair_r[sym][r] = (len(tr_map[r]), float(arr1.sum()), float(arr1.mean()))

    print("=" * 115)
    print("STAGE 1 IN-SAMPLE AUDIT (2015-2022 ONLY, 8 PAIRS, NON-OVERLAPPING TRADES, 6 S/R HYPOTHESES)")
    print("=" * 115)
    print(f"{'Rule':45s} | {'Trades':>7s} | {'Kept%':>6s} | {'WR(1x)':>6s} | {'PF(1x)':>6s} | {'AvgR(1x)':>9s} | {'TotR(1x)':>9s} | {'TotR(2x)':>9s}")
    print("-" * 115)

    base_n = len(agg[0])
    for r in range(0, 7):
        arr1 = np.array([x[0] for x in agg[r]])
        arr2 = np.array([x[1] for x in agg[r]])
        n_tr = len(arr1)
        wr = 100.0 * np.mean(arr1 > 0)
        wins = arr1[arr1 > 0].sum()
        losses = abs(arr1[arr1 < 0].sum())
        pf = wins / losses if losses > 0 else 0.0
        print(
            f"{rule_names[r]:45s} | {n_tr:7d} | {100.0*n_tr/base_n:5.1f}% | {wr:5.1f}% | {pf:6.3f} | "
            f"{arr1.mean():+9.4f} | {arr1.sum():+9.1f} | {arr2.sum():+9.1f}"
        )

    print("\n--- Per-Pair Net R (1x Spread) Delta vs R0 Baseline (2015-2022 IS) ---")
    header = f"{'Pair':8s} | {'R0 BaseR':>9s} | " + " | ".join([f"R{r} dR" for r in range(1, 7)])
    print(header)
    print("-" * len(header))
    for sym in PAIR_SPECS:
        b_n, b_tot, _ = per_pair_r[sym][0]
        deltas = [f"{per_pair_r[sym][r][1] - b_tot:+7.1f}" for r in range(1, 7)]
        print(f"{sym:8s} | {b_tot:+9.1f} | " + " | ".join(deltas))


if __name__ == "__main__":
    main()
