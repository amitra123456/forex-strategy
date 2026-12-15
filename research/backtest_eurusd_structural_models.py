"""
Backtest & Benchmark EUR/USD Institutional Structural Research Models (v7)
Compares:
1. Baseline Production Model (Market Order)
2. Baseline Production Model (Limit 0.2 ATR Order)
3. Structural Research v7 Master Model (Market Order)
4. Structural Research v7 Master Model (Limit 0.2 ATR Order)
5. Structural Research v7 Master Model (Smart Hybrid Router: Continuation @ Market, Pullback @ Limit 0.2 ATR)
6. Structural Research v7 180d Decay Model (Smart Hybrid Router)
"""

import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timezone

from config.pairs import get_pip_multiplier
from config.sessions import MASTER_SESSION_WINDOWS
from data.data_loader import compute_atr
from research.eurusd_structural_feature_engine import (
    extract_structural_features,
    extract_orthogonal_gate_features,
    STRUCTURAL_M1_COLS,
    STRUCTURAL_GATE_ORTHOGONAL_COLS
)
from research.causal_feature_pipeline import (
    extract_causal_m1_features,
    extract_causal_m3_features
)


def run_benchmark():
    print("=" * 95)
    print("⚔️ BENCHMARK: EUR/USD STRUCTURAL RESEARCH v7 vs PRODUCTION BASELINE")
    print("   Evaluating Academic & Microstructure Features + Order Type Mechanics")
    print("=" * 95)

    symbol = "EURUSD"
    pip_mult = get_pip_multiplier(symbol)

    df_path = root_dir / "data" / "historical" / "EURUSD_M15.parquet"
    df = pd.read_parquet(df_path)
    if "time" not in df.columns:
        df["time"] = df.index
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Focus on OOS holdout: last 20,000 bars and last 6 months (April 2026 - September 2026)
    cutoff_6m = pd.Timestamp("2026-04-01", tz="UTC")
    cutoff_oos = df["time"].iloc[-20000]

    print(f"Total dataset: {len(df):,} bars | OOS start: {cutoff_oos} | 6M start: {cutoff_6m}")

    # Session window
    sess_str = "🗽 EUR/USD Best: NY Afternoon & London Fix (11:00 AM – 4:00 PM NY)"
    sess_allowed = MASTER_SESSION_WINDOWS.get(sess_str, [(15, 20)])

    # 1. Load Production Models
    prod_m1_path = root_dir / "models" / "lgbm_m1_eurusd_hl365d.joblib"
    prod_m3_path = root_dir / "models" / "lgbm_model3_eurusd_hl365d.joblib"
    prod_m1_pkg = joblib.load(prod_m1_path)
    prod_m3_pkg = joblib.load(prod_m3_path)

    # 2. Load Structural Research Models
    res_m1_path = root_dir / "models" / "research_m1_eurusd_structural_v7.joblib"
    res_m1_180_path = root_dir / "models" / "research_m1_eurusd_structural_v7_hl180d.joblib"
    res_gate_path = root_dir / "models" / "research_gate_m3_eurusd_structural_v7.joblib"

    res_m1_pkg = joblib.load(res_m1_path)
    res_m1_180_pkg = joblib.load(res_m1_180_path)
    res_gate_pkg = joblib.load(res_gate_path)

    print("\n[Step 1/3] Extracting Features...")
    # Production features
    feat_prod_m1 = extract_causal_m1_features(df, symbol)
    p_prod_m1 = prod_m1_pkg["model"].predict_proba(feat_prod_m1[prod_m1_pkg["feature_cols"]].values)[:, 1]

    feat_prod_m3_l = extract_causal_m3_features(df, symbol, p_prod_m1, direction=1)
    feat_prod_m3_s = extract_causal_m3_features(df, symbol, p_prod_m1, direction=-1)
    p_prod_m3_l = prod_m3_pkg["model"].predict_proba(feat_prod_m3_l[prod_m3_pkg["feature_cols"]].values)[:, 1]
    p_prod_m3_s = prod_m3_pkg["model"].predict_proba(feat_prod_m3_s[prod_m3_pkg["feature_cols"]].values)[:, 1]

    # Structural v7 features
    feat_res_m1, feat_res_gate_base = extract_structural_features(df, symbol)
    
    # Master M1 predictions (3-class: 0=Down, 1=Chop, 2=Up)
    probs_res_m1 = res_m1_pkg["model"].predict_proba(feat_res_m1[res_m1_pkg["feature_cols"]])
    p_res_down = probs_res_m1[:, 0]
    p_res_up = probs_res_m1[:, 2]

    # 180d M1 predictions
    probs_res_m1_180 = res_m1_180_pkg["model"].predict_proba(feat_res_m1[res_m1_180_pkg["feature_cols"]])
    p_res_down_180 = probs_res_m1_180[:, 0]
    p_res_up_180 = probs_res_m1_180[:, 2]

    # Gate predictions for Long and Short (Purely Orthogonal)
    gate_model = res_gate_pkg["model"]
    gate_cols = res_gate_pkg["feature_cols"]

    gate_df_l = extract_orthogonal_gate_features(feat_res_gate_base, feat_res_m1, direction=1.0, alpha_prob=p_res_up)
    p_res_gate_l = gate_model.predict_proba(gate_df_l[gate_cols])[:, 1]

    gate_df_s = extract_orthogonal_gate_features(feat_res_gate_base, feat_res_m1, direction=-1.0, alpha_prob=p_res_down)
    p_res_gate_s = gate_model.predict_proba(gate_df_s[gate_cols])[:, 1]

    gate_df_l_180 = extract_orthogonal_gate_features(feat_res_gate_base, feat_res_m1, direction=1.0, alpha_prob=p_res_up_180)
    p_res_gate_l_180 = gate_model.predict_proba(gate_df_l_180[gate_cols])[:, 1]

    gate_df_s_180 = extract_orthogonal_gate_features(feat_res_gate_base, feat_res_m1, direction=-1.0, alpha_prob=p_res_down_180)
    p_res_gate_s_180 = gate_model.predict_proba(gate_df_s_180[gate_cols])[:, 1]

    # Precompute ATR
    tr = np.maximum(df["high"] - df["low"], np.maximum((df["high"] - df["close"].shift(1)).abs(), (df["low"] - df["close"].shift(1)).abs())) * pip_mult
    atr14_pips = tr.ewm(span=14).mean().fillna(10.0).values
    atr14_price = atr14_pips / pip_mult

    print("\n[Step 2/3] Simulating Trade Signals and Order Mechanics...")

    # Simulation engine function for realistic execution
    def simulate_strategy(
        is_structural=False,
        m1_hl=None,
        exec_mode="market", # "market", "limit_0.2", "hybrid"
        limit_offset_atr=0.2,
        ttl_bars=2,
        sl_atr=2.3,
        sl_buffer=1.5,
        tp_atr=2.6,
        max_tp_cap=24.0,
        m1_thresh_bull=0.55,
        m1_thresh_bear=0.45,
        m3_thresh=0.70,
        spread=1.2,
        test_mask=None
    ):
        trades = []
        n = len(df)
        indices = np.where(test_mask)[0] if test_mask is not None else np.arange(100, n - 20)

        c = df["close"].values
        h = df["high"].values
        l = df["low"].values
        o = df["open"].values
        times = df["time"].values
        hours = pd.to_datetime(df["time"], utc=True).dt.hour.values

        # Track active position to prevent overlapping trades
        last_exit_idx = -1

        for i in indices:
            if i <= last_exit_idx or i >= n - 20:
                continue

            # Session filter
            hr = hours[i]
            in_session = any(start <= hr < end for start, end in sess_allowed)
            if not in_session:
                continue

            # Check signal
            sig = 0
            alpha_val = 0.0
            gate_val = 0.0

            if not is_structural:
                # Production model logic
                p1 = p_prod_m1[i]
                p3_l = p_prod_m3_l[i]
                p3_s = p_prod_m3_s[i]

                if p1 >= m1_thresh_bull and p3_l >= m3_thresh:
                    sig = 1
                    alpha_val = p1
                    gate_val = p3_l
                elif p1 <= m1_thresh_bear and p3_s >= m3_thresh:
                    sig = -1
                    alpha_val = 1.0 - p1
                    gate_val = p3_s
            else:
                # Structural model logic
                p_up = p_res_up[i] if m1_hl is None else p_res_up_180[i]
                p_dn = p_res_down[i] if m1_hl is None else p_res_down_180[i]
                g_l = p_res_gate_l[i] if m1_hl is None else p_res_gate_l_180[i]
                g_s = p_res_gate_s[i] if m1_hl is None else p_res_gate_s_180[i]

                # Structural ternary: threshold on positive edge
                if p_up >= m1_thresh_bull and p_up > p_dn and g_l >= m3_thresh:
                    sig = 1
                    alpha_val = p_up
                    gate_val = g_l
                elif p_dn >= m1_thresh_bull and p_dn > p_up and g_s >= m3_thresh:
                    sig = -1
                    alpha_val = p_dn
                    gate_val = g_s

            if sig == 0:
                continue

            cur_atr = max(atr14_price[i], 0.0005)
            cur_atr_pips = max(atr14_pips[i], 5.0)

            # Execution logic: Market, Limit, or Smart Hybrid
            actual_exec = exec_mode
            if exec_mode == "hybrid":
                # Smart Hybrid Router:
                # Continuation if high alpha conviction, strong candle body, minimal opposing wick
                body_ratio = feat_res_m1['candle_body_ratio'].iloc[i]
                opp_wick = feat_res_m1['lower_wick_ratio'].iloc[i] if sig == 1 else feat_res_m1['upper_wick_ratio'].iloc[i]
                
                is_runaway_continuation = (
                    (alpha_val >= 0.58) and 
                    (body_ratio >= 0.40) and 
                    (opp_wick <= 0.25)
                )
                actual_exec = "market" if is_runaway_continuation else "limit"

            entry_price = None
            entry_bar = None
            fill_type = None

            if actual_exec == "market":
                entry_bar = i
                fill_type = "Market"
                entry_price = c[i] + (spread / pip_mult) if sig == 1 else c[i]
            else:
                # Limit order execution
                fill_type = "Limit"
                limit_target_price = c[i] - (limit_offset_atr * cur_atr) if sig == 1 else c[i] + (limit_offset_atr * cur_atr)
                
                # Check next ttl_bars for fill
                for fill_bar in range(i + 1, min(i + 1 + ttl_bars, n - 1)):
                    if sig == 1:
                        # Filled if low touches limit price
                        if l[fill_bar] <= limit_target_price:
                            entry_price = limit_target_price + (spread / pip_mult)
                            entry_bar = fill_bar
                            break
                    else:
                        # Filled if high touches limit price
                        if h[fill_bar] >= limit_target_price:
                            entry_price = limit_target_price
                            entry_bar = fill_bar
                            break

            if entry_price is None or entry_bar is None:
                # Unfilled limit order expired
                continue

            # Compute TP & SL
            tp_dist_pips = min(tp_atr * cur_atr_pips, max_tp_cap)
            sl_dist_pips = sl_atr * cur_atr_pips + sl_buffer

            tp_price = entry_price + (tp_dist_pips / pip_mult) if sig == 1 else entry_price - (tp_dist_pips / pip_mult)
            sl_price = entry_price - (sl_dist_pips / pip_mult) if sig == 1 else entry_price + (sl_dist_pips / pip_mult)

            # Evaluate trade outcome up to 16 bars from entry
            exit_bar = entry_bar
            exit_price = None
            exit_reason = "Expiry"

            for b in range(entry_bar + 1, min(entry_bar + 17, n)):
                hb = h[b]
                lb = l[b]
                cb = c[b]

                if sig == 1:
                    if lb <= sl_price:
                        exit_price = sl_price
                        exit_bar = b
                        exit_reason = "SL"
                        break
                    elif hb >= tp_price:
                        exit_price = tp_price
                        exit_bar = b
                        exit_reason = "TP"
                        break
                else:
                    if hb >= sl_price:
                        exit_price = sl_price
                        exit_bar = b
                        exit_reason = "SL"
                        break
                    elif lb <= tp_price:
                        exit_price = tp_price
                        exit_bar = b
                        exit_reason = "TP"
                        break

            if exit_price is None:
                # Max hold expired
                exit_bar = min(entry_bar + 16, n - 1)
                exit_price = c[exit_bar]
                exit_reason = "Expiry"

            # Calculate PnL in pips
            if sig == 1:
                pips = (exit_price - entry_price) * pip_mult
            else:
                pips = (entry_price - exit_price) * pip_mult

            last_exit_idx = exit_bar

            trades.append({
                "entry_time": times[entry_bar],
                "exit_time": times[exit_bar],
                "direction": sig,
                "fill_type": fill_type,
                "entry_price": entry_price,
                "exit_price": exit_price,
                "exit_reason": exit_reason,
                "pips": pips,
                "sl_pips": sl_dist_pips,
                "tp_pips": tp_dist_pips,
                "alpha_prob": alpha_val,
                "gate_prob": gate_val,
                "bars_held": exit_bar - entry_bar
            })

        t_df = pd.DataFrame(trades)
        if t_df.empty:
            return {
                "trades": 0, "win_rate": 0.0, "profit_factor": 0.0,
                "net_pips": 0.0, "avg_trade": 0.0, "max_dd_pips": 0.0,
                "sl_hits": 0, "tp_hits": 0, "trades_df": t_df
            }

        wins = t_df[t_df["pips"] > 0]["pips"].sum()
        losses = abs(t_df[t_df["pips"] < 0]["pips"].sum())
        pf = (wins / losses) if losses > 0 else 99.0
        wr = (t_df["pips"] > 0).mean() * 100.0
        net_p = t_df["pips"].sum()
        avg_t = t_df["pips"].mean()

        cum_pips = t_df["pips"].cumsum()
        peak = cum_pips.cummax()
        dd = peak - cum_pips
        max_dd = dd.max()

        sl_hits = (t_df["exit_reason"] == "SL").sum()
        tp_hits = (t_df["exit_reason"] == "TP").sum()

        return {
            "trades": len(t_df),
            "win_rate": wr,
            "profit_factor": pf,
            "net_pips": net_p,
            "avg_trade": avg_t,
            "max_dd_pips": max_dd,
            "sl_hits": sl_hits,
            "tp_hits": tp_hits,
            "trades_df": t_df
        }

    # Configurations to test:
    configs = [
        # Production Baselines
        ("1. Production Baseline (Market Orders)", False, None, "market", 0.55, 0.45, 0.70),
        ("2. Production Baseline (Limit 0.2 ATR)", False, None, "limit_0.2", 0.55, 0.45, 0.70),
        ("3. Production Baseline (Smart Hybrid Router)", False, None, "hybrid", 0.55, 0.45, 0.70),
        
        # Structural v7 Master (No Decay)
        ("4. Structural v7 Master - Balanced (Market)", True, None, "market", 0.38, 0.38, 0.55),
        ("5. Structural v7 Master - Balanced (Limit 0.2 ATR)", True, None, "limit_0.2", 0.38, 0.38, 0.55),
        ("6. Structural v7 Master - Balanced (Smart Hybrid)", True, None, "hybrid", 0.38, 0.38, 0.55),
        ("7. Structural v7 Master - Selective (Smart Hybrid)", True, None, "hybrid", 0.42, 0.42, 0.58),
        ("8. Structural v7 Master - Sniper (Smart Hybrid)", True, None, "hybrid", 0.45, 0.45, 0.62),

        # Structural v7 180d Decay
        ("9. Structural v7 180d Decay - Balanced (Smart Hybrid)", True, 180, "hybrid", 0.38, 0.38, 0.55),
        ("10. Structural v7 180d Decay - Selective (Smart Hybrid)", True, 180, "hybrid", 0.42, 0.42, 0.58),
        ("11. Structural v7 180d Decay - Sniper (Smart Hybrid)", True, 180, "hybrid", 0.45, 0.45, 0.62),
    ]

    print("\n" + "=" * 95)
    print("RESULTS: RECENT 6-MONTH REGIME (April 2026 – September 2026)")
    print("=" * 95)
    mask_6m = df["time"] >= cutoff_6m

    summary_6m = []
    for name, is_struc, m1_hl, exec_m, m1_bull, m1_bear, m3_th in configs:
        res = simulate_strategy(
            is_structural=is_struc,
            m1_hl=m1_hl,
            exec_mode=exec_m,
            m1_thresh_bull=m1_bull,
            m1_thresh_bear=m1_bear,
            m3_thresh=m3_th,
            test_mask=mask_6m
        )
        summary_6m.append({
            "Strategy": name,
            "Trades": res["trades"],
            "Win Rate": f"{res['win_rate']:.1f}%",
            "Profit Factor": f"{res['profit_factor']:.2f}",
            "Net Pips": f"{res['net_pips']:+.1f}",
            "Avg Trade": f"{res['avg_trade']:+.1f} p",
            "Max DD": f"-{res['max_dd_pips']:.1f} p",
            "SL Hits": res["sl_hits"],
            "TP Hits": res["tp_hits"]
        })

    print(pd.DataFrame(summary_6m).to_string(index=False))

    print("\n" + "=" * 95)
    print("RESULTS: FULL 20,000-BAR OUT-OF-SAMPLE HOLDOUT (Dec 2025 – Sept 2026)")
    print("=" * 95)
    mask_oos = df["time"] >= cutoff_oos

    summary_oos = []
    for name, is_struc, m1_hl, exec_m, m1_bull, m1_bear, m3_th in configs:
        res = simulate_strategy(
            is_structural=is_struc,
            m1_hl=m1_hl,
            exec_mode=exec_m,
            m1_thresh_bull=m1_bull,
            m1_thresh_bear=m1_bear,
            m3_thresh=m3_th,
            test_mask=mask_oos
        )
        summary_oos.append({
            "Strategy": name,
            "Trades": res["trades"],
            "Win Rate": f"{res['win_rate']:.1f}%",
            "Profit Factor": f"{res['profit_factor']:.2f}",
            "Net Pips": f"{res['net_pips']:+.1f}",
            "Avg Trade": f"{res['avg_trade']:+.1f} p",
            "Max DD": f"-{res['max_dd_pips']:.1f} p",
            "SL Hits": res["sl_hits"],
            "TP Hits": res["tp_hits"]
        })

    print(pd.DataFrame(summary_oos).to_string(index=False))
    print("=" * 95)


if __name__ == "__main__":
    run_benchmark()
