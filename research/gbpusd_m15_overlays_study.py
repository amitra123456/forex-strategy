"""
GBP/USD M15 Sniper Overlay Research: Integrating M1/M3 & SM1/SM3 Models
========================================================================
Analyzes whether layering Model 1, Model 3, SM1, and SM3 filters on top of
the M15 Sniper Option 4 Split Entry enhances Win Rate, Profit Factor, Net R,
and reduces Drawdown over 4 Years and the Exact Last 1 Year.
========================================================================
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import joblib
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

from trading.gbpusd_bot import GBPUSDDualEngine
from analysis.simulation_engine import compute_ml_probabilities, compute_model3_probabilities

FEAT_PATH = PROJECT_ROOT / "data" / "processed" / "gbpusd_mtf_features.parquet"
BUNDLE_PATH = PROJECT_ROOT / "models" / "live" / "GBPUSD_MTF_models.joblib"

def run_overlays_study():
    print("=" * 95)
    print("🔬 GBP/USD M15 SNIPER MODEL OVERLAYS RESEARCH (M1/M3 & SM1/SM3 INTEGRATION)")
    print("=" * 95)

    print("\n[Step 1] Loading feature matrix and production models...")
    df = pd.read_parquet(FEAT_PATH)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)
    if "volume" not in df.columns and "tick_volume" in df.columns:
        df["volume"] = df["tick_volume"]

    bot = GBPUSDDualEngine()
    bundle = joblib.load(BUNDLE_PATH)

    d1_feats = bundle["d1_features"]
    h4_feats = bundle["h4_features"]
    h1_feats = bundle["h1_features"]
    m15_feats = bundle["m15_features"]

    valid_mask = df["d1_ema200"].notna() & df["us_uk_2y_spread"].notna()
    clean_df = df[valid_mask].copy().reset_index(drop=True)
    N = len(clean_df)
    print(f"Total dataset: {N:,} bars ({clean_df['time'].iloc[0]} to {clean_df['time'].iloc[-1]})")

    print("\n[Step 2] Computing Multi-Timeframe Trend Classifiers & Transitions...")
    clean_df["p_d1"] = bundle["clf_d1"].predict_proba(clean_df[d1_feats].values)[:, 1]
    clean_df["p_h4"] = bundle["clf_h4"].predict_proba(clean_df[h4_feats].values)[:, 1]
    clean_df["p_h1"] = bundle["clf_h1"].predict_proba(clean_df[h1_feats].values)[:, 1]
    clean_df["p_m15"] = bundle["clf_m15"].predict_proba(clean_df[m15_feats].values)[:, 1]

    d1_s = np.where(clean_df["p_d1"] >= 0.50, "BULL", "BEAR")
    h4_s = np.where(clean_df["p_h4"] >= 0.50, "BULL", "BEAR")
    h1_s = np.where(clean_df["p_h1"] >= 0.50, "BULL", "BEAR")
    m15_s = np.where(clean_df["p_m15"] >= 0.50, "BULL", "BEAR")

    clean_df["state_4way"] = [f"{d}_{h4}_{h1}_{m}" for d, h4, h1, m in zip(d1_s, h4_s, h1_s, m15_s)]
    clean_df["prev_state"] = clean_df["state_4way"].shift(1)

    print("\n[Step 3] Computing M1/M3 and SM1/SM3 model probabilities on all bars...")
    # 1. SM1 Features & Inference
    df_sm1 = bot.compute_sm1_features(clean_df)
    clean_df["p_sm1_l"] = bot.sm1_long.predict(df_sm1[bot.sm1_features])
    clean_df["p_sm1_s"] = bot.sm1_short.predict(df_sm1[bot.sm1_features])

    # 2. SM3 Macro Inference
    df_m3 = pd.DataFrame({
        'us_de_2y_spread_z252': df_sm1['us_2y_z252'].values,
        'dxy_ret_1d': df_sm1['dxy_ret_1d'].values,
        'vix_z': df_sm1['vix_z'].values
    })
    clean_df["p_sm3"] = bot.sm3_model.predict_proba(df_m3[bot.sm3_features])[:, 1]

    # 3. M1 Momentum Inference
    print("Computing M1 Momentum Probabilities across dataset...")
    p_m1_arr = compute_ml_probabilities(clean_df, "GBPUSD", "M15")
    clean_df["p_m1"] = p_m1_arr

    # 4. M3 Macro Inference
    print("Computing M3 Directional Confluence Probabilities...")
    p_m3_buy = compute_model3_probabilities(clean_df, "GBPUSD", direction=1, timeframe="M15")
    p_m3_sell = compute_model3_probabilities(clean_df, "GBPUSD", direction=-1, timeframe="M15")
    clean_df["p_m3_buy"] = p_m3_buy
    clean_df["p_m3_sell"] = p_m3_sell

    # Add Structural columns
    clean_df["lower_wick_ratio"] = df_sm1["lower_wick_ratio"].values
    clean_df["upper_wick_ratio"] = df_sm1["upper_wick_ratio"].values
    clean_df["dist_daily_vwap"] = df_sm1["dist_daily_vwap"].values

    print("\n[Step 4] Extracting Sniper candidates (Combo 1 & Combo 2 transitions)...")
    opens = clean_df["open"].values
    highs = clean_df["high"].values
    lows = clean_df["low"].values
    closes = clean_df["close"].values
    hours = clean_df["time"].dt.hour.values
    states = clean_df["state_4way"].values
    prev_states = clean_df["prev_state"].values

    triggers = [
        ("BULL_BULL_BULL_BEAR", "BULL_BULL_BULL_BULL", "BUY"),
        ("BEAR_BEAR_BEAR_BULL", "BEAR_BEAR_BEAR_BEAR", "SELL"),
        ("BULL_BULL_BEAR_BEAR", "BULL_BULL_BEAR_BULL", "BUY"),
        ("BEAR_BEAR_BULL_BULL", "BEAR_BEAR_BULL_BEAR", "SELL")
    ]

    all_candidates = []
    for f_st, t_st, side in triggers:
        for i in range(1, N - 1):
            if prev_states[i] == f_st and states[i] == t_st:
                # London & NY session: 06:00 to 18:30 UTC
                if 6 <= hours[i] <= 18:
                    all_candidates.append({
                        "bar_idx": i + 1,
                        "time": clean_df["time"].iloc[i + 1],
                        "side": side,
                        "p_m1": clean_df["p_m1"].iloc[i],
                        "p_m3": clean_df["p_m3_buy"].iloc[i] if side == "BUY" else clean_df["p_m3_sell"].iloc[i],
                        "p_sm1": clean_df["p_sm1_l"].iloc[i] if side == "BUY" else clean_df["p_sm1_s"].iloc[i],
                        "p_sm3": clean_df["p_sm3"].iloc[i],
                        "low_wick": clean_df["lower_wick_ratio"].iloc[i],
                        "up_wick": clean_df["upper_wick_ratio"].iloc[i],
                        "vwap_dist": clean_df["dist_daily_vwap"].iloc[i],
                        "hour": hours[i]
                    })

    all_candidates.sort(key=lambda x: x["bar_idx"])
    print(f"Total raw Sniper transitions found: {len(all_candidates):,}")

    # Simulation engine for Option 4 Split Entry with custom candidate filter
    def evaluate_configuration(filter_fn, config_name: str) -> dict:
        filtered = [c for c in all_candidates if filter_fn(c)]
        if len(filtered) < 10:
            return None

        mkt_trades = []
        lmt_trades = []
        last_exit = -1

        for c in filtered:
            entry_idx = c["bar_idx"]
            if entry_idx <= last_exit or entry_idx >= N - 1:
                continue

            side = c["side"]
            p0 = opens[entry_idx]
            sl_p = p0 - 0.0030 if side == "BUY" else p0 + 0.0030
            tp_p = p0 + 0.0090 if side == "BUY" else p0 - 0.0090
            lmt_price = p0 - 0.0005 if side == "BUY" else p0 + 0.0005

            # Market order simulation (1% risk, 30p SL / 90p TP)
            exit_mkt = None; exit_mkt_idx = None
            for j in range(entry_idx, min(entry_idx + 80, N)):
                if side == "BUY":
                    if lows[j] <= sl_p: exit_mkt = sl_p; exit_mkt_idx = j; break
                    elif highs[j] >= tp_p: exit_mkt = tp_p; exit_mkt_idx = j; break
                else:
                    if highs[j] >= sl_p: exit_mkt = sl_p; exit_mkt_idx = j; break
                    elif lows[j] <= tp_p: exit_mkt = tp_p; exit_mkt_idx = j; break
            if exit_mkt is None:
                exit_mkt_idx = min(entry_idx + 79, N - 1); exit_mkt = closes[exit_mkt_idx]

            # Limit order simulation (1% risk, -5p limit, 25p SL / 95p TP)
            lmt_filled = False; lmt_fill_idx = None; exit_lmt = None; exit_lmt_idx = None
            for j in range(entry_idx, min(entry_idx + 16, N)):
                if side == "BUY" and lows[j] <= lmt_price:
                    lmt_filled = True; lmt_fill_idx = j; break
                elif side == "SELL" and highs[j] >= lmt_price:
                    lmt_filled = True; lmt_fill_idx = j; break

            if lmt_filled:
                for j in range(lmt_fill_idx, min(entry_idx + 80, N)):
                    if side == "BUY":
                        if lows[j] <= sl_p: exit_lmt = sl_p; exit_lmt_idx = j; break
                        elif highs[j] >= tp_p: exit_lmt = tp_p; exit_lmt_idx = j; break
                    else:
                        if highs[j] >= sl_p: exit_lmt = sl_p; exit_lmt_idx = j; break
                        elif lows[j] <= tp_p: exit_lmt = tp_p; exit_lmt_idx = j; break
                if exit_lmt is None:
                    exit_lmt_idx = min(entry_idx + 79, N - 1); exit_lmt = closes[exit_lmt_idx]

            last_exit = max(exit_mkt_idx or entry_idx, exit_lmt_idx or entry_idx)

            pips_mkt = (exit_mkt - p0)*10000.0 - 1.0 if side == "BUY" else (p0 - exit_mkt)*10000.0 - 1.0
            r_mkt = pips_mkt / 30.0

            mkt_trades.append({
                "time": clean_df["time"].iloc[entry_idx],
                "r": r_mkt,
                "pips": pips_mkt,
                "is_win": r_mkt > 0
            })

            if lmt_filled:
                pips_lmt = (exit_lmt - lmt_price)*10000.0 - 1.0 if side == "BUY" else (lmt_price - exit_lmt)*10000.0 - 1.0
                r_lmt = pips_lmt / 25.0
                lmt_trades.append({
                    "time": clean_df["time"].iloc[lmt_fill_idx],
                    "r": r_lmt,
                    "pips": pips_lmt,
                    "is_win": r_lmt > 0
                })

        df_m = pd.DataFrame(mkt_trades)
        df_l = pd.DataFrame(lmt_trades)

        tot_trades = len(df_m)
        all_r = pd.concat([df_m["r"], df_l["r"]])
        all_pips = pd.concat([df_m["pips"], df_l["pips"]])
        all_wins = all_r > 0

        wr = all_wins.mean() * 100.0
        gp = all_r[all_wins].sum()
        gl = abs(all_r[~all_wins].sum())
        pf = (gp / gl) if gl > 0 else 99.0
        net_r = all_r.sum()
        net_pips = all_pips.sum()

        cum_r = all_r.cumsum()
        max_dd = (cum_r.cummax() - cum_r).max()

        # 1-Year Holdout (Last 365 Days)
        one_yr_ago = clean_df["time"].iloc[-1] - pd.Timedelta(days=365)
        m_1y = df_m[df_m["time"] >= one_yr_ago]
        l_1y = df_l[df_l["time"] >= one_yr_ago]
        r_1y = pd.concat([m_1y["r"], l_1y["r"]]) if len(m_1y) > 0 else pd.Series([0.0])
        w_1y = (r_1y > 0).mean() * 100.0 if len(r_1y) > 0 else 0.0
        gp_1y = r_1y[r_1y > 0].sum()
        gl_1y = abs(r_1y[r_1y < 0].sum())
        pf_1y = (gp_1y / gl_1y) if gl_1y > 0 else 99.0
        net_r_1y = r_1y.sum()

        return {
            "Config": config_name,
            "Setups": tot_trades,
            "Fills": len(all_r),
            "Lmt Fill %": f"{len(df_l)/tot_trades*100:.1f}%",
            "Win Rate": f"{wr:.1f}%",
            "PF": round(pf, 2),
            "Net R (4Y)": round(net_r, 1),
            "Net Pips (4Y)": round(net_pips, 1),
            "Max DD": round(max_dd, 1),
            "1Y Trades": len(m_1y),
            "1Y WR": f"{w_1y:.1f}%",
            "1Y PF": round(pf_1y, 2),
            "1Y Net R": round(net_r_1y, 1),
            "raw_net_r": net_r,
            "raw_1y_r": net_r_1y,
            "raw_pf": pf
        }

    # =========================================================================
    # EXPERIMENTAL GRID OF OVERLAYS
    # =========================================================================
    experiments = [
        # Baseline
        (lambda c: True, "Baseline (Option 4, No Model Overlay)"),

        # Experiment 1: M1 Momentum Gate
        (lambda c: (c["side"] == "BUY" and c["p_m1"] >= 0.50) or (c["side"] == "SELL" and c["p_m1"] <= 0.50), "Overlay A1: M1 Trend Directional Match (P>=0.50)"),
        (lambda c: (c["side"] == "BUY" and c["p_m1"] >= 0.52) or (c["side"] == "SELL" and c["p_m1"] <= 0.48), "Overlay A2: M1 Moderate Conviction (P>=0.52 / <=0.48)"),
        (lambda c: (c["side"] == "BUY" and c["p_m1"] >= 0.55) or (c["side"] == "SELL" and c["p_m1"] <= 0.45), "Overlay A3: M1 Strong Conviction (P>=0.55 / <=0.45)"),

        # Experiment 2: M3 Cross-Asset Macro Gate
        (lambda c: c["p_m3"] >= 0.40, "Overlay B1: M3 Cross-Asset Gate >= 0.40"),
        (lambda c: c["p_m3"] >= 0.45, "Overlay B2: M3 Cross-Asset Gate >= 0.45"),
        (lambda c: c["p_m3"] >= 0.50, "Overlay B3: M3 Cross-Asset Gate >= 0.50"),

        # Experiment 3: SM1 Swing Conviction Gate
        (lambda c: c["p_sm1"] >= 0.10, "Overlay C1: SM1 Swing Conviction >= 0.10"),
        (lambda c: c["p_sm1"] >= 0.15, "Overlay C2: SM1 Swing Conviction >= 0.15"),
        (lambda c: c["p_sm1"] >= 0.20, "Overlay C3: SM1 Swing Conviction >= 0.20"),

        # Experiment 4: SM3 Macro Gate
        (lambda c: c["p_sm3"] >= 0.40, "Overlay D1: SM3 Macro Gate >= 0.40"),
        (lambda c: c["p_sm3"] >= 0.50, "Overlay D2: SM3 Macro Gate >= 0.50"),

        # Experiment 5: Dual Confluence
        (lambda c: ((c["side"] == "BUY" and c["p_m1"] >= 0.50) or (c["side"] == "SELL" and c["p_m1"] <= 0.50)) and c["p_m3"] >= 0.40, "Overlay E1: M1 Directional + M3 Gate >= 0.40"),
        (lambda c: ((c["side"] == "BUY" and c["p_m1"] >= 0.50) or (c["side"] == "SELL" and c["p_m1"] <= 0.50)) and c["p_sm1"] >= 0.10, "Overlay E2: M1 Directional + SM1 Conviction >= 0.10"),
        (lambda c: c["p_sm1"] >= 0.10 and c["p_sm3"] >= 0.40, "Overlay E3: SM1 Conviction >= 0.10 + SM3 Gate >= 0.40"),

        # Experiment 6: Triple Harmonic Synergy
        (lambda c: ((c["side"] == "BUY" and c["p_m1"] >= 0.50) or (c["side"] == "SELL" and c["p_m1"] <= 0.50)) and c["p_sm1"] >= 0.10 and c["p_m3"] >= 0.40, "Overlay F1: M1 Trend + SM1 + M3 Gate"),
        (lambda c: ((c["side"] == "BUY" and c["p_m1"] >= 0.52) or (c["side"] == "SELL" and c["p_m1"] <= 0.48)) and c["p_sm1"] >= 0.15 and c["p_m3"] >= 0.40, "Overlay F2: M1 Strong + SM1 (0.15) + M3 Gate"),

        # Experiment 7: Structural Shields
        (lambda c: ((c["side"] == "BUY" and c["low_wick"] >= 0.20) or (c["side"] == "SELL" and c["up_wick"] >= 0.20)), "Overlay G1: Rejection Wick Armor (>= 20%)"),
        (lambda c: (c["side"] == "BUY" and c["vwap_dist"] <= 0.20) or (c["side"] == "SELL" and c["vwap_dist"] >= -0.20), "Overlay G2: VWAP Alignment (<= +0.20 ATR Long / >= -0.20 Short)"),
        (lambda c: not (c["hour"] == 15 or c["hour"] == 16), "Overlay G3: London Fix Shield (Skip 15:00-16:00 UTC)"),

        # Experiment 8: Grand Champion Candidates (Combo H)
        (lambda c: ((c["side"] == "BUY" and c["p_m1"] >= 0.50) or (c["side"] == "SELL" and c["p_m1"] <= 0.50)) and c["p_m3"] >= 0.40 and ((c["side"] == "BUY" and c["low_wick"] >= 0.15) or (c["side"] == "SELL" and c["up_wick"] >= 0.15)), "🏆 Combo H1: M1 Match + M3 Gate >= 0.40 + Wick Armor"),
        (lambda c: ((c["side"] == "BUY" and c["p_m1"] >= 0.50) or (c["side"] == "SELL" and c["p_m1"] <= 0.50)) and c["p_sm1"] >= 0.10 and c["p_m3"] >= 0.40 and ((c["side"] == "BUY" and c["vwap_dist"] <= 0.25) or (c["side"] == "SELL" and c["vwap_dist"] >= -0.25)), "🏆 Combo H2: Triple Engine Synergy + VWAP Discount"),
        (lambda c: ((c["side"] == "BUY" and c["p_m1"] >= 0.50) or (c["side"] == "SELL" and c["p_m1"] <= 0.50)) and c["p_m3"] >= 0.40 and c["p_sm3"] >= 0.40, "🏆 Combo H3: M1 Trend + Dual Macro Shields (M3 >= 0.40 + SM3 >= 0.40)")
    ]

    print(f"\n[Step 5] Evaluating {len(experiments)} overlay configurations...")
    results = []
    for flt, name in experiments:
        res = evaluate_configuration(flt, name)
        if res:
            results.append(res)

    res_df = pd.DataFrame(results).sort_values("raw_net_r", ascending=False)

    print("\n" + "=" * 125)
    print("🏆 GBP/USD M15 SNIPER MODEL OVERLAYS LEADERBOARD (4-YEAR AUDIT & 1-YEAR HOLDOUT)")
    print("=" * 125)
    disp_cols = ["Config", "Setups", "Lmt Fill %", "Win Rate", "PF", "Net R (4Y)", "Net Pips (4Y)", "Max DD", "1Y Trades", "1Y WR", "1Y PF", "1Y Net R"]
    print(res_df[disp_cols].to_string(index=False))

    return res_df

if __name__ == "__main__":
    run_overlays_study()
