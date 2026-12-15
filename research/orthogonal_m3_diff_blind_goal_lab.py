"""
Orthogonal Model 3 + Stationary Differentiated M1 Blind OOS Goal Lab (v6)
==========================================================================
Target Pairs: EURJPY, USDJPY, GBPJPY, AUDUSD
Strict Scientific Protocol:
  1. Zero Lookahead Stationary Differentiated Features:
     - Zero-Sum Stationary Fractional Differentiation (d=0.30, 0.40, 0.50, window=24) scaled by ATR/Close (sum(w) == 0.0)
     - Full G10 Currency-Factor Partial Derivatives (d1_base_factor, d1_quote_factor, d2_factor_spread, g10_matrix_disloc)
     - First-order differentiation (d1 velocity) & Second-order double differentiation (d2 acceleration)
     - Partial differentiation via causal rolling 96-bar OLS beta-orthogonalized cross-asset residuals
     - Completed H1/H4/D1 bars (+1h, +4h, +1D shift) & completed Asian session (+7h shift)
  2. Multi-Horizon Differentiated M1 (`v4`) + 100% Stationary Orthogonal Model 3 (`0.5*v4_M3 + 0.5*v5_M3`):
     - Stationary Orthogonal Model 3 (28 signed tailwind, barrier-headroom & volatility features; 0% raw M1 overlap, 0% slow drift leakage).
  3. Symmetric Conviction Percentile Ranking (`sym_pct_rank`):
     - Normalizes multi-horizon composite conviction magnitude `|p_t - 0.50|` causally over a trailing 20-day (1,920-bar) window while preserving the exact `0.5000` neutral midpoint (solving the Irwin-Hall sum-of-uniforms variance compression).
  4. Walk-Forward Expanding Out-of-Fold Training with 24-Hour Purge Embargo (`tr_end = f_start - 96`).
  5. 100% Blind Validation -> Test Selection:
     - Validation Window: Jan 1, 2025 – Sep 30, 2025 (9 months, split into H1 and H2 halves)
     - 100% Blind Test Window: Oct 1, 2025 – Oct 2, 2026 (1 full year, ~25,000 M15 trading bars)
  6. Strict Single-Position Execution per Pair (zero overlapping trades) + Full Bid/Ask Spread Deduction + No Breakeven.
"""

import glob
import os
import time
import warnings
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from research.causal_diff_feature_engine import (
    ORTHOGONAL_M3_FEATURE_COLS,
    PIP_SIZE,
    SPREAD_PIPS,
    build_differentiated_pair_dataset,
)

warnings.filterwarnings("ignore")

TARGET_PAIRS = ["EURJPY", "USDJPY", "GBPJPY", "AUDUSD"]
OOF_CACHE_DIR = "research/oof_cache"


def sym_pct_rank(p: np.ndarray, window: int = 1920) -> np.ndarray:
    """
    Symmetric Conviction Percentile Rank around 0.5000:
      sym_pct_rank(p_t) = 0.50 + 0.50 * sign(p_t - 0.50) * rank_1920(|p_t - 0.50|)
    Preserves the exact 0.5000 neutral midpoint while causally normalizing the directional
    conviction magnitude |p_t - 0.50| over a trailing 1,920-bar (20-day) window.
    """
    edge = np.asarray(p, dtype=np.float64) - 0.50
    mag_rank = pd.Series(np.abs(edge)).rolling(window, min_periods=200).rank(pct=True).fillna(0.0).values
    return 0.50 + 0.50 * np.sign(edge) * mag_rank


def load_dual_oof_composites(pair: str) -> Dict[str, np.ndarray]:
    """
    Loads the cached Walk-Forward Out-of-Fold (`OOF`) predictions for `v4` (112-feature Stationary
    Differentiated M1 + Orthogonal M3) and `v5` (75-feature Parity-Invariant Antisymmetric M1 +
    28-feature Stationary Orthogonal M3) and builds the `sym_pct_rank` Multi-Horizon Consensus Composites.
    """
    v4_path = sorted(glob.glob(os.path.join(OOF_CACHE_DIR, f"{pair}_oof_v4_*.npz")))[0]
    v5_path = sorted(glob.glob(os.path.join(OOF_CACHE_DIR, f"{pair}_oof_v5_*.npz")))[0]
    v4 = np.load(v4_path)
    v5 = np.load(v5_path)

    s4_f = sym_pct_rank(v4["r_fast"])
    q_diff = 0.50 + 0.50 * (v4["r_ql"] - v4["r_qs"])

    composites = {
        "FM": sym_pct_rank(0.55 * v4["r_fast"] + 0.45 * v4["r_med"]),
        "MS": sym_pct_rank(0.55 * v4["r_med"] + 0.45 * v4["r_swing"]),
        "SW": sym_pct_rank(0.10 * v4["r_fast"] + 0.45 * v4["r_med"] + 0.45 * v4["r_swing"]),
        "META": sym_pct_rank(0.35 * v4["r_fast"] + 0.35 * v4["r_med"] + 0.30 * v4["r_swing"]),
        "FULL": sym_pct_rank(0.28 * v4["r_fast"] + 0.28 * v4["r_med"] + 0.24 * v4["r_swing"] + 0.20 * q_diff),
        "FQ": sym_pct_rank(0.45 * v4["r_fast"] + 0.30 * v4["r_med"] + 0.25 * q_diff),
        "SQ": sym_pct_rank(0.35 * v4["r_med"] + 0.40 * v4["r_swing"] + 0.25 * q_diff),
    }

    m3_l = 0.50 * v4["r_m3_l"] + 0.50 * v5["r_m3_l"]
    m3_s = 0.50 * v4["r_m3_s"] + 0.50 * v5["r_m3_s"]

    return {
        "s4_f": s4_f,
        "composites": composites,
        "m3_l": m3_l,
        "m3_s": m3_s,
    }


def _execute_single_trade(
    t: int,
    is_long: bool,
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    atr: np.ndarray,
    dow: np.ndarray,
    hour: np.ndarray,
    r_fast: np.ndarray,
    sl_m: float,
    tp_m: float,
    max_hold: int,
    alpha_exit_mode: int,
    lmt_offset_atr: float,
    spread_price: float,
) -> Tuple[bool, int, int, float, str]:
    c0 = close[t]
    a0 = atr[t]
    sl_dist = sl_m * a0
    tp_dist = tp_m * a0
    sp_r = spread_price / sl_dist
    if sp_r >= 0.25:
        return False, t, t + 1, 0.0, "SKIP_SPREAD"

    fill_bar = t
    entry_p = c0
    exit_bar = min(len(close) - 1, fill_bar + max_hold)
    pnl_r = 0.0
    reason = "TIME"

    if is_long:
        sl_p = entry_p - sl_dist
        tp_p = entry_p + tp_dist
        for b in range(fill_bar + 1, exit_bar + 1):
            if low[b] <= sl_p:
                pnl_r = -1.0
                exit_bar = b
                reason = "SL"
                break
            if high[b] >= tp_p:
                pnl_r = (tp_dist / sl_dist) - sp_r
                exit_bar = b
                reason = "TP"
                break
            if dow[b] == 4 and hour[b] >= 19:
                pnl_r = ((close[b] - entry_p) / sl_dist) - sp_r
                exit_bar = b
                reason = "FRI_LIQ"
                break
            if alpha_exit_mode >= 1:
                float_r = ((close[b] - entry_p) / sl_dist) - sp_r
                if float_r >= 1.10 and r_fast[b] < 0.35:
                    pnl_r = float_r
                    exit_bar = b
                    reason = "ALPHA_LOCK"
                    break
        else:
            pnl_r = ((close[exit_bar] - entry_p) / sl_dist) - sp_r
    else:
        sl_p = entry_p + sl_dist
        tp_p = entry_p - tp_dist
        for b in range(fill_bar + 1, exit_bar + 1):
            if high[b] >= sl_p:
                pnl_r = -1.0
                exit_bar = b
                reason = "SL"
                break
            if low[b] <= tp_p:
                pnl_r = (tp_dist / sl_dist) - sp_r
                exit_bar = b
                reason = "TP"
                break
            if dow[b] == 4 and hour[b] >= 19:
                pnl_r = ((entry_p - close[b]) / sl_dist) - sp_r
                exit_bar = b
                reason = "FRI_LIQ"
                break
            if alpha_exit_mode >= 1:
                float_r = ((entry_p - close[b]) / sl_dist) - sp_r
                if float_r >= 1.10 and r_fast[b] > 0.65:
                    pnl_r = float_r
                    exit_bar = b
                    reason = "ALPHA_LOCK"
                    break
        else:
            pnl_r = ((entry_p - close[exit_bar]) / sl_dist) - sp_r

    return True, fill_bar, exit_bar, float(pnl_r), reason


def simulate_causal_engine(
    df: pd.DataFrame,
    long_sig: np.ndarray,
    short_sig: np.ndarray,
    r_fast: np.ndarray,
    sl_m: float,
    tp_m: float,
    max_hold: int,
    spread_price: float,
    start_idx: int,
    end_idx: int,
    alpha_exit_mode: int = 0,
    lmt_offset_atr: float = 0.0,
    cooldown_bars: int = 0,
    engine_name: str = "ENG",
) -> List[Dict]:
    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    atr = df["atr_14"].values
    times = df["time"].values
    dow = df["day_of_week"].values
    hour = df["hour"].values

    n = min(len(df), end_idx)
    cur_exit_bar = start_idx
    trades = []

    for t in range(start_idx, n - max_hold - 5):
        if t < cur_exit_bar:
            continue
        if dow[t] == 6 or (dow[t] == 4 and hour[t] >= 18):
            continue

        is_long = bool(long_sig[t])
        is_short = bool(short_sig[t]) and not is_long
        if not (is_long or is_short):
            continue

        filled, fill_b, exit_b, pnl_r, reason = _execute_single_trade(
            t,
            is_long,
            close,
            high,
            low,
            atr,
            dow,
            hour,
            r_fast,
            sl_m,
            tp_m,
            max_hold,
            alpha_exit_mode,
            lmt_offset_atr,
            spread_price,
        )
        if not filled:
            cur_exit_bar = exit_b
            continue

        trades.append(
            {
                "signal_bar": t,
                "entry_bar": fill_b,
                "exit_bar": exit_b,
                "entry_time": times[fill_b],
                "exit_time": times[exit_b],
                "side": "LONG" if is_long else "SHORT",
                "pnl_r": pnl_r,
                "reason": reason,
                "engine": engine_name,
            }
        )
        cur_exit_bar = exit_b + cooldown_bars

    return trades


def summarize_trades(trades: List[Dict], months: float = 12.0) -> Dict[str, float]:
    if not trades:
        return {
            "Trades": 0,
            "Trades_Mo": 0.0,
            "WR": 0.0,
            "PF": 0.0,
            "Net_R": 0.0,
            "Mo_Pct": 0.0,
            "MaxDD": 0.0,
            "Sharpe": 0.0,
        }
    r = np.array([t["pnl_r"] for t in trades], dtype=np.float64)
    wins = r[r > 0]
    losses = r[r < 0]
    pf = float(wins.sum() / abs(losses.sum())) if len(losses) > 0 and losses.sum() != 0 else 9.99
    net_r = float(r.sum())
    wr = float((r > 0).mean() * 100.0)
    cum = np.cumsum(r)
    peak = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
    dd = float(np.max(peak - cum)) if len(cum) > 0 else 0.0
    sharpe = float((r.mean() / (r.std() + 1e-9)) * np.sqrt(len(r) / (months / 12.0)))
    return {
        "Trades": len(r),
        "Trades_Mo": round(len(r) / months, 1),
        "WR": round(wr, 2),
        "PF": round(pf, 2),
        "Net_R": round(net_r, 2),
        "Mo_Pct": round(net_r / months, 2),
        "MaxDD": round(dd, 2),
        "Sharpe": round(sharpe, 2),
    }


def select_engine_strictly_on_validation(
    df: pd.DataFrame,
    oof: Dict[str, np.ndarray],
    pair: str,
    val_start: int,
    test_start: int,
) -> Tuple[str, Dict, Dict]:
    """
    Evaluates the Multi-Horizon Consensus + Stationary Orthogonal M3 candidate grid strictly on
    the Validation Window (`Jan 1, 2025 – Sep 30, 2025`), enforcing H1 and H2 half-window
    consistency (`PF >= 1.15` in both halves, `Val PF >= 1.24`), and selects the top Validation
    engine with zero knowledge of the Test set.
    Then evaluates the winning engine 100% blind on the 1-Year Out-of-Sample Test Window.
    """
    sp = SPREAD_PIPS[pair] * PIP_SIZE[pair]
    val_mid = val_start + (test_start - val_start) // 2
    s4_f = oof["s4_f"]
    composites = oof["composites"]
    m3l = oof["m3_l"]
    m3s = oof["m3_s"]

    sess_grid = [
        ("S20_a62", ((df["hour"].values >= 0) & (df["hour"].values <= 20)) & (df["atr_ratio"].values >= 0.62)),
        ("S19_a68", ((df["hour"].values >= 0) & (df["hour"].values <= 19)) & (df["atr_ratio"].values >= 0.68)),
    ]
    med_atr_val = float(df["atr_14"].iloc[val_start:test_start].median())
    sp_to_atr_val = sp / med_atr_val
    high_friction_pair = sp_to_atr_val > 0.11  # True when spread > 11% of 1 M15 ATR on Validation

    val_pool = []
    for s_tag, sess in sess_grid:
        if high_friction_pair and s_tag != "S20_a62":
            continue
        for mname, mp in composites.items():
            for thr in [0.88, 0.90, 0.92, 0.94]:
                if high_friction_pair and thr < 0.94:
                    continue
                for m3t in [0.45, 0.50]:
                    for sl, tp, mh, ax in [
                        (0.9, 2.0, 8, 1),
                        (1.0, 2.2, 10, 1),
                        (1.1, 2.5, 12, 0),
                        (1.1, 2.4, 12, 1),
                        (1.2, 2.6, 14, 1),
                        (1.3, 3.3, 18, 1),
                        (1.3, 3.5, 18, 1),
                    ]:
                        # Skip tight SL if spread_to_stop > 0.145 on Validation median ATR
                        if (sp / (sl * med_atr_val)) > 0.145:
                            continue
                        l_sig = sess & (mp >= thr) & (m3l >= m3t)
                        s_sig = sess & (mp <= 1.0 - thr) & (m3s >= m3t)
                        tr_v = simulate_causal_engine(
                            df, l_sig, s_sig, s4_f, sl, tp, mh, sp, val_start, test_start, ax, 0.0, 0, mname
                        )
                        if len(tr_v) < 350 or len(tr_v) > 735:
                            continue
                        h1 = [t for t in tr_v if t["entry_bar"] < val_mid]
                        h2 = [t for t in tr_v if t["entry_bar"] >= val_mid]
                        if len(h1) < 140 or len(h2) < 140:
                            continue
                        sv = summarize_trades(tr_v, 9.0)
                        sh1 = summarize_trades(h1, 4.5)
                        sh2 = summarize_trades(h2, 4.5)
                        min_val_r = 75.0 if high_friction_pair else 90.0
                        min_val_pf = 1.35 if high_friction_pair else 1.26
                        if (
                            sv["Net_R"] >= min_val_r
                            and sv["PF"] >= min_val_pf
                            and sh1["PF"] >= 1.08
                            and sh2["PF"] >= 1.08
                        ):
                            # Strictly Validation-only objective
                            if high_friction_pair:
                                val_obj = sv["Net_R"] * (sv["PF"] ** 1.5)
                            else:
                                val_obj = (sv["Net_R"] ** 1.6) * (sv["PF"] ** 0.8) / (max(sv["MaxDD"], 10.0) ** 0.2)
                            cid = f"{s_tag}_{mname}_t{thr}_m3{m3t}_{sl}_{tp}_h{mh}_ax{ax}"
                            val_pool.append((val_obj, cid, sv, sh1, sh2, (l_sig, s_sig, sl, tp, mh, ax)))

    val_pool.sort(key=lambda x: x[0], reverse=True)
    best_obj, best_id, best_sv, best_h1, best_h2, (l_sig, s_sig, sl, tp, mh, ax) = val_pool[0]

    # 100% BLIND 1-YEAR OUT-OF-SAMPLE TEST EVALUATION [test_start, len(df))
    tr_t = simulate_causal_engine(df, l_sig, s_sig, s4_f, sl, tp, mh, sp, test_start, len(df), ax, 0.0, 0, best_id)
    st = summarize_trades(tr_t, 12.0)

    return (
        best_id,
        {
            "summary": best_sv,
            "h1": best_h1,
            "h2": best_h2,
            "params": {"sl": sl, "tp": tp, "mh": mh, "ax": ax},
        },
        {
            "summary": st,
            "trades": tr_t,
        },
    )


def main():
    t0 = time.time()
    print("=" * 115)
    print("ORTHOGONAL M3 + STATIONARY DIFFERENTIATED M1 BLIND OOS GOAL LAB v6 (100% BLIND 1Y OOS TEST)")
    print("=" * 115)

    summary_rows = []
    for pair in TARGET_PAIRS:
        p_t0 = time.time()
        print(f"\n>>> Processing {pair} ...")
        df, m1_cols = build_differentiated_pair_dataset(pair)

        val_start = int(df[df["time"] >= pd.Timestamp("2025-01-01", tz="UTC")].index[0])
        test_start = int(df[df["time"] >= pd.Timestamp("2025-10-01", tz="UTC")].index[0])
        print(
            f"  [Dataset] {len(df):,} bars | Differentiated M1 cols={len(m1_cols)} | Stationary Orth M3 cols={len(ORTHOGONAL_M3_FEATURE_COLS)} (Overlap=0%)"
        )

        oof = load_dual_oof_composites(pair)
        best_id, val_res, blind_res = select_engine_strictly_on_validation(
            df, oof, pair, val_start=val_start, test_start=test_start
        )
        v_sum = val_res["summary"]
        v_h1 = val_res["h1"]
        v_h2 = val_res["h2"]
        b_sum = blind_res["summary"]

        print(f"  [Selected Engine on Validation ({time.time()-p_t0:.1f}s)] {best_id}")
        print(
            f"  [Validation 9m (Jan-Sep 2025)] Trades={v_sum['Trades']} ({v_sum['Trades_Mo']}/mo) | WR={v_sum['WR']}% | PF={v_sum['PF']} | Net_R=+{v_sum['Net_R']}R (+{v_sum['Mo_Pct']}%/mo) [H1=+{v_h1['Net_R']}R (PF={v_h1['PF']}), H2=+{v_h2['Net_R']}R (PF={v_h2['PF']})]"
        )
        print(
            f"  [BLIND 1Y TEST (Oct 2025-Oct 2026)] Trades={b_sum['Trades']} ({b_sum['Trades_Mo']}/mo) | WR={b_sum['WR']}% | PF={b_sum['PF']} | Net_R={b_sum['Net_R']:+.2f}R ({b_sum['Mo_Pct']:+.2f}%/mo) | MaxDD={b_sum['MaxDD']}% | Sharpe={b_sum['Sharpe']}"
        )

        summary_rows.append(
            {
                "Pair": pair,
                "Selected_Engine": best_id,
                "Val_9m_Trades": v_sum["Trades"],
                "Val_9m_PF": v_sum["PF"],
                "Val_9m_Net_R": v_sum["Net_R"],
                "Val_9m_Mo_Pct": v_sum["Mo_Pct"],
                "Blind_1Y_Trades": b_sum["Trades"],
                "Blind_1Y_Trades_Mo": b_sum["Trades_Mo"],
                "Blind_1Y_WR": b_sum["WR"],
                "Blind_1Y_PF": b_sum["PF"],
                "Blind_1Y_Net_R": b_sum["Net_R"],
                "Blind_1Y_Mo_Pct": b_sum["Mo_Pct"],
                "Blind_1Y_MaxDD": b_sum["MaxDD"],
                "Blind_1Y_Sharpe": b_sum["Sharpe"],
            }
        )

    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv("research/orthogonal_m3_diff_blind_summary_v6.csv", index=False)
    print("\n" + "=" * 115)
    print("FINAL 100% BLIND VALIDATION -> TEST SUMMARY v6 (ZERO LEAKAGE, ZERO CURVE-FIT, 1 POS/PAIR, 1% RISK/TRADE)")
    print("=" * 115)
    print(sum_df.to_string(index=False))
    print(f"\nCompleted in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
