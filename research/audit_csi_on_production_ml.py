"""
Audit Currency Relative Strength Matrix (CSI) on ANT_FOREX Production ML
========================================================================
Applies the Multi-Currency Relative Strength Index (CSI) as an institutional
confluence gate on top of OUR ACTUAL PRODUCTION MACHINE LEARNING ENGINE:
  - Model 1 LightGBM Directional Classifier
  - Model 3 Cross-Asset Confluence Gate
  - Dynamic ATR Stops & Targets (Breakeven disabled)
  - Production Session & Volatility Filters

Compares:
  Tier 1: Actual Production ML Baseline (M1 + M3 Gate)
  Tier 2: Production ML + Soft CSI Concordance (Delta CSI > 0 for Long, < 0 for Short)
  Tier 3: Production ML + Moderate CSI Concordance (Delta CSI > +0.25 std)
  Tier 4: Production ML + Elite Basket Ranking (Base in Top 2, Quote in Bottom 2)

Evaluates In-Sample (2022-2024) vs Out-of-Sample (2025-2026) across EURUSD, GBPUSD, USDJPY.
"""

import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path("c:/Users/amitr/OneDrive/Documents/ANT_FOREX")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from data.db_manager import get_pair_parameters
from data.data_loader import get_pip_multiplier
from analysis.simulation_engine import (
    compute_ml_probabilities,
    compute_model3_probabilities,
    run_forex_simulation
)
from config.sessions import MASTER_SESSION_WINDOWS

DATA_DIR = PROJECT_ROOT / "data" / "historical"

def load_synchronized_pairs():
    print("Loading synchronized M15 datasets across 7 currency pairs (2022-2026)...")
    pairs = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "EURJPY", "GBPJPY"]
    dfs = {}
    for p in pairs:
        file_p = DATA_DIR / f"{p}_M15.parquet"
        df = pd.read_parquet(file_p)
        df["time"] = pd.to_datetime(df["time"], utc=True)
        if "volume" not in df.columns and "tick_volume" in df.columns:
            df["volume"] = df["tick_volume"]
        df.sort_values("time", inplace=True)
        df.drop_duplicates(subset=["time"], inplace=True)
        df.set_index("time", inplace=True)
        dfs[p] = df
    
    # Common index
    common_idx = dfs["EURUSD"].index
    for p in pairs[1:]:
        common_idx = common_idx.intersection(dfs[p].index)
    
    print(f"Aligned {len(common_idx):,} common M15 candles across all 7 pairs.")
    aligned_dfs = {p: dfs[p].loc[common_idx].copy() for p in pairs}
    return aligned_dfs

def compute_csi_matrix(aligned_dfs, lookback=16):
    closes = pd.DataFrame({p: aligned_dfs[p]["close"] for p in aligned_dfs})
    
    r_eurusd = closes["EURUSD"].pct_change(lookback)
    r_gbpusd = closes["GBPUSD"].pct_change(lookback)
    r_usdjpy = closes["USDJPY"].pct_change(lookback)
    r_usdcad = closes["USDCAD"].pct_change(lookback)
    r_audusd = closes["AUDUSD"].pct_change(lookback)
    r_eurjpy = closes["EURJPY"].pct_change(lookback)
    r_gbpjpy = closes["GBPJPY"].pct_change(lookback)

    csi = pd.DataFrame(index=closes.index)
    csi["EUR"] = (r_eurusd + r_eurjpy) / 2.0
    csi["GBP"] = (r_gbpusd + r_gbpjpy) / 2.0
    csi["JPY"] = (-r_usdjpy - r_eurjpy - r_gbpjpy) / 3.0
    csi["AUD"] = r_audusd
    csi["CAD"] = -r_usdcad
    csi["USD"] = (-r_eurusd - r_gbpusd + r_usdjpy + r_usdcad - r_audusd) / 5.0

    csi["DIFF_EURUSD"] = csi["EUR"] - csi["USD"]
    csi["DIFF_GBPUSD"] = csi["GBP"] - csi["USD"]
    csi["DIFF_USDJPY"] = csi["USD"] - csi["JPY"]

    # Rank 1 to 6 (1 = weakest, 6 = strongest)
    cur_cols = ["EUR", "GBP", "JPY", "AUD", "CAD", "USD"]
    ranks = csi[cur_cols].rank(axis=1, ascending=True)
    for col in cur_cols:
        csi[f"RANK_{col}"] = ranks[col]
        
    return csi

def run_production_csi_audit(symbol: str, aligned_dfs: dict, csi_df: pd.DataFrame):
    base_cur = symbol[:3]
    quote_cur = symbol[3:]
    diff_col = f"DIFF_{symbol}"
    rank_base_col = f"RANK_{base_cur}"
    rank_quote_col = f"RANK_{quote_cur}"

    pair_df = aligned_dfs[symbol].reset_index()
    p = get_pair_parameters(symbol)

    sess_choice = p.get("session_window", "All Sessions (24/5 Global)")
    session_allowed = MASTER_SESSION_WINDOWS.get(sess_choice, [(0, 24)])
    lot_size = float(p.get("lot_size", 0.20))
    spread_pips = float(p.get("spread_pips", 1.0))
    sl_atr_mult = float(p.get("sl_atr_mult", 1.5))
    tp_atr_mult = float(p.get("tp_atr_mult", 3.0))
    max_hold_bars = int(p.get("max_hold_bars", 12))
    long_thresh = float(p.get("long_thresh", 0.53))
    short_thresh = float(p.get("short_thresh", 0.47))
    model3_thresh = float(p.get("model3_threshold", 0.50))

    # Precompute ML probabilities on the full synchronized series
    print(f"\nComputing M1 & M3 probabilities for {symbol}...")
    m1_probs = compute_ml_probabilities(pair_df, symbol, timeframe="M15")
    m3_long = compute_model3_probabilities(pair_df, symbol, direction=1, timeframe="M15")
    m3_short = compute_model3_probabilities(pair_df, symbol, direction=-1, timeframe="M15")

    diff_vals = csi_df[diff_col].values
    rank_base = csi_df[rank_base_col].values
    rank_quote = csi_df[rank_quote_col].values
    rolling_std = csi_df[diff_col].rolling(96).std().fillna(1e-4).values

    # We test 3 versions of probabilities:
    # 1. Baseline: Raw M1 (no CSI modification)
    # 2. Soft CSI: If Long but diff <= 0, neutralize M1 to 0.50; If Short but diff >= 0, neutralize M1 to 0.50
    # 3. Moderate CSI: Long requires diff > +0.25*std; Short requires diff < -0.25*std
    # 4. Elite Basket: Long requires Base in Top 2 (rank >= 5) and Quote in Bottom 2 (rank <= 2); Short reverse

    tiers = {
        "1. Prod Baseline (M1+M3)": m1_probs.copy(),
        "2. Prod + Soft CSI": m1_probs.copy(),
        "3. Prod + Moderate CSI": m1_probs.copy(),
        "4. Prod + Elite Basket": m1_probs.copy(),
    }

    # Soft CSI filter
    m1_soft = m1_probs.copy()
    for idx in range(len(m1_soft)):
        # For Long signal
        if m1_soft[idx] >= long_thresh and diff_vals[idx] <= 0:
            m1_soft[idx] = 0.50 # Vetoed
        # For Short signal
        elif m1_soft[idx] <= short_thresh and diff_vals[idx] >= 0:
            m1_soft[idx] = 0.50 # Vetoed
    tiers["2. Prod + Soft CSI"] = m1_soft

    # Moderate CSI filter
    m1_mod = m1_probs.copy()
    for idx in range(len(m1_mod)):
        std_val = rolling_std[idx]
        if m1_mod[idx] >= long_thresh and diff_vals[idx] <= (0.25 * std_val):
            m1_mod[idx] = 0.50
        elif m1_mod[idx] <= short_thresh and diff_vals[idx] >= (-0.25 * std_val):
            m1_mod[idx] = 0.50
    tiers["3. Prod + Moderate CSI"] = m1_mod

    # Elite Basket filter
    m1_elite = m1_probs.copy()
    for idx in range(len(m1_elite)):
        rb = rank_base[idx]
        rq = rank_quote[idx]
        # Long: Base top 2 (5 or 6) and Quote bottom 2 (1 or 2)
        if m1_elite[idx] >= long_thresh and not (rb >= 5 and rq <= 2):
            m1_elite[idx] = 0.50
        # Short: Base bottom 2 (1 or 2) and Quote top 2 (5 or 6)
        elif m1_elite[idx] <= short_thresh and not (rb <= 2 and rq >= 5):
            m1_elite[idx] = 0.50
    tiers["4. Prod + Elite Basket"] = m1_elite

    # Date splits:
    # Full: 2022-09 to 2026-10
    # In-Sample (IS): 2022-09 to 2024-12-31 (~57,000 bars)
    # Out-of-Sample (OOS): 2025-01-01 to 2026-10-01 (~40,000 bars)
    times = pd.to_datetime(pair_df["time"], utc=True)
    is_mask = times < pd.Timestamp("2025-01-01", tz="UTC")
    oos_mask = times >= pd.Timestamp("2025-01-01", tz="UTC")

    split_dfs = {
        "IS (2022-2024)": (pair_df[is_mask].copy().reset_index(drop=True), is_mask),
        "OOS (2025-2026)": (pair_df[oos_mask].copy().reset_index(drop=True), oos_mask),
        "FULL (2022-2026)": (pair_df.copy().reset_index(drop=True), None)
    }

    results = []

    for tier_name, prob_arr in tiers.items():
        for split_name, (sub_df, mask) in split_dfs.items():
            if mask is not None:
                sub_m1 = prob_arr[mask]
                sub_m3_l = m3_long[mask]
                sub_m3_s = m3_short[mask]
            else:
                sub_m1 = prob_arr
                sub_m3_l = m3_long
                sub_m3_s = m3_short

            trades_df, eq_series, m = run_forex_simulation(
                df=sub_df,
                symbol=symbol,
                target_mode=p.get("target_mode", "Dynamic ATR Multipliers"),
                sl_atr_mult=sl_atr_mult,
                tp_atr_mult=tp_atr_mult,
                max_hold_bars=max_hold_bars,
                session_allowed=session_allowed,
                spread_pips=spread_pips,
                lot_size=lot_size,
                capital=100000.0,
                engine_mode="LightGBM ML Conviction",
                long_thresh=long_thresh,
                short_thresh=short_thresh,
                enable_breakeven=False,
                use_model3_gate=True,
                model3_threshold=model3_thresh,
                ml_probs_custom=sub_m1,
                m3_probs_long=sub_m3_l,
                m3_probs_short=sub_m3_s
            )

            results.append({
                "symbol": symbol,
                "tier": tier_name,
                "split": split_name,
                "trades": m.get("trades", 0),
                "win_rate": m.get("win_rate_pct", 0.0),
                "profit_factor": m.get("profit_factor", 0.0),
                "net_return_pct": m.get("net_return_pct", 0.0),
                "total_pips": m.get("total_pips", 0.0),
                "max_dd_pct": m.get("max_dd_pct", 0.0),
                "sharpe": m.get("sharpe", 0.0)
            })

    return pd.DataFrame(results)

def main():
    aligned_dfs = load_synchronized_pairs()
    csi_df = compute_csi_matrix(aligned_dfs, lookback=16)

    all_res = []
    for sym in ["EURUSD", "GBPUSD", "USDJPY"]:
        res_df = run_production_csi_audit(sym, aligned_dfs, csi_df)
        all_res.append(res_df)

    final_df = pd.concat(all_res, ignore_index=True)
    out_csv = PROJECT_ROOT / "research" / "production_ml_csi_audit_results.csv"
    final_df.to_csv(out_csv, index=False)
    print(f"\nSaved results to {out_csv}")
    print("\n" + "=" * 120)
    print("CONSOLIDATED PRODUCTION ML + CSI AUDIT RESULTS")
    print("=" * 120)
    for sym in ["EURUSD", "GBPUSD", "USDJPY"]:
        print(f"\n--- {sym} ---")
        sub = final_df[final_df["symbol"] == sym]
        for split in ["IS (2022-2024)", "OOS (2025-2026)", "FULL (2022-2026)"]:
            print(f"\n[{split}]")
            cols = ["tier", "trades", "win_rate", "profit_factor", "net_return_pct", "total_pips", "max_dd_pct", "sharpe"]
            print(sub[sub["split"] == split][cols].to_string(index=False))

if __name__ == "__main__":
    main()
