"""
Research Module: Extreme News Liquidity Exhaustion Fade (ELEF) Engine
=====================================================================
Analyzes and optimizes a news-spike mean-reversion system on USD/CAD and AUD/USD.
Strictly split into:
  - In-Sample (IS) Training & Calibration: September 2022 - May 2025 (70%)
  - Out-of-Sample (OOS) Blind Testing: June 2025 - October 2026 (30%)

Core Microstructure Concept:
  1. Bar 0 (Shock Climax): Occurs during US Macro / Fix window (12:00-16:00 UTC),
     range >= 2.0x ATR, volume >= 1.8x 24h avg, pierces >= 2.5 std Bollinger Band.
  2. Bar 1 (Liquidity Absorption): Closes back inside Bollinger Band, reverses
     candle direction (c < o for short / c > o for long), rejection wick >= 30%.
  3. Execution: Enter on Bar 1 close. Structural SL anchored past extreme spike top/bottom.
     Take profit targets 20-period SMA / session VWAP. Max hold 16 bars (4h).
  4. Breakeven Protection: STRICTLY DISABLED BY DESIGN.
"""

import sys
import json
from pathlib import Path
from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd
import lightgbm as lgb
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

IS_SPLIT_DATE = pd.Timestamp("2025-06-01", tz="UTC")

def load_pair_data(symbol: str) -> pd.DataFrame:
    path = PROJECT_ROOT / "data" / "historical" / f"{symbol.upper()}_M15.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Missing data file: {path}")
    df = pd.read_parquet(path)
    if "time" not in df.columns:
        df["time"] = df.index
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)
    
    if "volume" in df.columns and "tick_volume" in df.columns:
        df["volume"] = df["volume"].fillna(df["tick_volume"])
    elif "volume" not in df.columns and "tick_volume" in df.columns:
        df["volume"] = df["tick_volume"]
    elif "tick_volume" not in df.columns and "volume" in df.columns:
        df["volume"] = df["volume"]
    df["volume"] = df["volume"].fillna(1.0)
        
    return df

def calculate_exhaustion_features(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Calculates all structural indicators and features needed for news fade evaluation."""
    df = df.copy()
    h, l, c, o = df["high"], df["low"], df["close"], df["open"]
    vol = df["volume"]
    
    # 1. Volatility & Bands
    tr = np.maximum(h - l, np.maximum(abs(h - c.shift(1)), abs(l - c.shift(1))))
    df["atr_14"] = tr.rolling(14).mean()
    
    df["sma_20"] = c.rolling(20).mean()
    df["std_20"] = c.rolling(20).std()
    df["upper_bb_20"] = df["sma_20"] + 2.0 * df["std_20"]
    df["lower_bb_20"] = df["sma_20"] - 2.0 * df["std_20"]
    df["upper_bb_25"] = df["sma_20"] + 2.5 * df["std_20"]
    df["lower_bb_25"] = df["sma_20"] - 2.5 * df["std_20"]
    
    df["ema_50"] = c.ewm(span=50, adjust=False).mean()
    df["ema_200"] = c.ewm(span=200, adjust=False).mean()
    
    # 2. Volume Climax Ratio (vs. 24h rolling 96 bars)
    df["vol_ratio"] = vol / (vol.rolling(96).mean() + 1e-9)
    
    # 3. Candle Morphology
    bar_range = (h - l).replace(0, 1e-9)
    df["bar_range_atr"] = bar_range / (df["atr_14"] + 1e-9)
    df["body_ratio"] = abs(c - o) / bar_range
    df["upper_wick_ratio"] = (h - np.maximum(o, c)) / bar_range
    df["lower_wick_ratio"] = (np.minimum(o, c) - l) / bar_range
    
    # 4. Momentum & Distance
    df["dist_sma20_atr"] = (c - df["sma_20"]) / (df["atr_14"] + 1e-9)
    df["dist_ema200_atr"] = (c - df["ema_200"]) / (df["atr_14"] + 1e-9)
    
    delta = c.diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    df["rsi_14"] = 100 - (100 / (1 + gain / (loss + 1e-9)))
    
    # 5. Time Filter: US Macro & London Fix window (12:00 to 16:00 UTC)
    df["hour"] = df["time"].dt.hour
    df["is_news_window"] = df["hour"].isin([12, 13, 14, 15, 16])
    
    return df

def simulate_fade_engine(
    df: pd.DataFrame,
    symbol: str,
    params: Dict[str, Any],
    start_date: pd.Timestamp = None,
    end_date: pd.Timestamp = None
) -> Dict[str, Any]:
    """Simulates the 2-Bar News Exhaustion Fade Engine over the designated date slice."""
    pip_mult = 100.0 if "JPY" in symbol else 10000.0
    buffer_pips = params.get("sl_buffer_pips", 4.0) / pip_mult
    min_bar0_atr = params.get("min_bar0_atr", 2.0)
    min_vol_ratio = params.get("min_vol_ratio", 1.8)
    bb_level = params.get("bb_level", 2.5) # 2.0 or 2.5
    min_wick_ratio = params.get("min_wick_ratio", 0.30)
    max_hold_bars = params.get("max_hold_bars", 16)
    target_mode = params.get("target_mode", "SMA_20") # "SMA_20" or "RETRACE_70"
    
    h = df["high"]
    l = df["low"]
    c = df["close"]
    o = df["open"]
    
    upper_bb = df["upper_bb_25"] if bb_level >= 2.5 else df["upper_bb_20"]
    lower_bb = df["lower_bb_25"] if bb_level >= 2.5 else df["lower_bb_20"]
    
    # Bar 0 (Spike on prior bar)
    bar0_is_spike = (
        (df["bar_range_atr"].shift(1) >= min_bar0_atr) &
        (df["vol_ratio"].shift(1) >= min_vol_ratio) &
        (df["is_news_window"].shift(1))
    )
    
    # Bar 1 (Absorption & Reversal on current bar)
    # Short Fade Setup:
    #   - Bar 0 pierced above upper BB
    #   - Bar 1 closes back inside upper BB (c < upper_bb)
    #   - Bar 1 is bearish (c < o) or has upper rejection wick >= min_wick_ratio
    short_setup = (
        bar0_is_spike &
        (h.shift(1) >= upper_bb.shift(1)) &
        (c < upper_bb) &
        ((c < o) | (df["upper_wick_ratio"] >= min_wick_ratio))
    )
    
    # Long Fade Setup:
    #   - Bar 0 pierced below lower BB
    #   - Bar 1 closes back inside lower BB (c > lower_bb)
    #   - Bar 1 is bullish (c > o) or has lower rejection wick >= min_wick_ratio
    long_setup = (
        bar0_is_spike &
        (l.shift(1) <= lower_bb.shift(1)) &
        (c > lower_bb) &
        ((c > o) | (df["lower_wick_ratio"] >= min_wick_ratio))
    )
    
    # Filter by date if requested
    signal_mask = short_setup | long_setup
    if start_date is not None:
        signal_mask = signal_mask & (df["time"] >= start_date)
    if end_date is not None:
        signal_mask = signal_mask & (df["time"] < end_date)
        
    signal_indices = df[signal_mask].index.tolist()
    
    trades = []
    last_exit_idx = 0
    
    for idx in signal_indices:
        if idx <= last_exit_idx or (idx + max_hold_bars + 1) >= len(df):
            continue
            
        is_short = short_setup.loc[idx]
        entry_p = c.loc[idx]
        entry_time = df.loc[idx, "time"]
        
        # Stop loss anchored 4 pips past the 2-bar extreme
        if is_short:
            spike_top = max(h.loc[idx-1], h.loc[idx])
            sl = spike_top + buffer_pips
            if target_mode == "SMA_20":
                tp = df.loc[idx, "sma_20"]
            else:
                spike_origin = min(o.loc[idx-1], l.loc[idx-1])
                tp = entry_p - 0.70 * (entry_p - spike_origin)
        else:
            spike_bot = min(l.loc[idx-1], l.loc[idx])
            sl = spike_bot - buffer_pips
            if target_mode == "SMA_20":
                tp = df.loc[idx, "sma_20"]
            else:
                spike_origin = max(o.loc[idx-1], h.loc[idx-1])
                tp = entry_p + 0.70 * (spike_origin - entry_p)
                
        sl_dist = abs(entry_p - sl)
        tp_dist = abs(entry_p - tp)
        
        # Guard against zero or unviable distances
        min_viable = 2.0 / pip_mult
        if sl_dist < min_viable or tp_dist < min_viable:
            continue
            
        hit_tp = False
        hit_sl = False
        exit_p = entry_p
        exit_time = entry_time
        exit_reason = "EXPIRY"
        bars_held = 0
        
        for bar in range(1, max_hold_bars + 1):
            cur_idx = idx + bar
            bar_h = h.loc[cur_idx]
            bar_l = l.loc[cur_idx]
            bars_held = bar
            
            if is_short:
                if bar_h >= sl:
                    hit_sl = True
                    exit_p = sl
                    exit_time = df.loc[cur_idx, "time"]
                    exit_reason = "STOP_LOSS"
                    last_exit_idx = cur_idx
                    break
                elif bar_l <= tp:
                    hit_tp = True
                    exit_p = tp
                    exit_time = df.loc[cur_idx, "time"]
                    exit_reason = "TAKE_PROFIT"
                    last_exit_idx = cur_idx
                    break
            else:
                if bar_l <= sl:
                    hit_sl = True
                    exit_p = sl
                    exit_time = df.loc[cur_idx, "time"]
                    exit_reason = "STOP_LOSS"
                    last_exit_idx = cur_idx
                    break
                elif bar_h >= tp:
                    hit_tp = True
                    exit_p = tp
                    exit_time = df.loc[cur_idx, "time"]
                    exit_reason = "TAKE_PROFIT"
                    last_exit_idx = cur_idx
                    break
                    
        if not (hit_tp or hit_sl):
            cur_idx = idx + max_hold_bars
            exit_p = c.loc[cur_idx]
            exit_time = df.loc[cur_idx, "time"]
            exit_reason = "EXPIRY"
            last_exit_idx = cur_idx
            
        pips = (entry_p - exit_p) * pip_mult if is_short else (exit_p - entry_p) * pip_mult
        r_mult = pips / (sl_dist * pip_mult)
        
        trades.append({
            "entry_time": entry_time,
            "exit_time": exit_time,
            "side": "SELL" if is_short else "BUY",
            "entry_price": entry_p,
            "exit_price": exit_p,
            "sl_price": sl,
            "tp_price": tp,
            "pips": round(pips, 2),
            "r_mult": round(r_mult, 3),
            "bars_held": bars_held,
            "exit_reason": exit_reason,
            "win": pips > 0
        })
        
    tdf = pd.DataFrame(trades)
    if len(tdf) == 0:
        return {
            "total_trades": 0,
            "win_rate": 0.0,
            "net_pips": 0.0,
            "total_r": 0.0,
            "profit_factor": 0.0,
            "trades_df": tdf
        }
        
    wr = float(tdf["win"].mean() * 100)
    net_pips = float(tdf["pips"].sum())
    total_r = float(tdf["r_mult"].sum())
    gross_win = float(tdf[tdf["pips"] > 0]["pips"].sum())
    gross_loss = float(abs(tdf[tdf["pips"] < 0]["pips"].sum()))
    pf = round(gross_win / (gross_loss + 1e-9), 3)
    
    return {
        "total_trades": len(tdf),
        "win_rate": round(wr, 1),
        "net_pips": round(net_pips, 1),
        "total_r": round(total_r, 2),
        "profit_factor": pf,
        "avg_trade_pips": round(net_pips / len(tdf), 2),
        "avg_hold_bars": round(tdf["bars_held"].mean(), 1),
        "trades_df": tdf
    }

def run_grid_search_in_sample(df: pd.DataFrame, symbol: str) -> Dict[str, Any]:
    """Performs grid search strictly on the In-Sample dataset (Sep 2022 - May 2025)."""
    print(f"[{symbol}] Running Grid Search on In-Sample (IS: Sep 2022 - May 2025)...")
    
    param_grid = [
        {"min_bar0_atr": 1.8, "min_vol_ratio": 1.5, "bb_level": 2.0, "min_wick_ratio": 0.25, "sl_buffer_pips": 3.0, "target_mode": "SMA_20"},
        {"min_bar0_atr": 2.0, "min_vol_ratio": 1.8, "bb_level": 2.5, "min_wick_ratio": 0.30, "sl_buffer_pips": 4.0, "target_mode": "SMA_20"},
        {"min_bar0_atr": 2.2, "min_vol_ratio": 2.0, "bb_level": 2.5, "min_wick_ratio": 0.35, "sl_buffer_pips": 4.0, "target_mode": "SMA_20"},
        {"min_bar0_atr": 2.0, "min_vol_ratio": 1.8, "bb_level": 2.5, "min_wick_ratio": 0.30, "sl_buffer_pips": 4.0, "target_mode": "RETRACE_70"},
        {"min_bar0_atr": 2.2, "min_vol_ratio": 2.0, "bb_level": 2.5, "min_wick_ratio": 0.35, "sl_buffer_pips": 5.0, "target_mode": "RETRACE_70"}
    ]
    
    results = []
    for i, p in enumerate(param_grid):
        res = simulate_fade_engine(df, symbol, p, end_date=IS_SPLIT_DATE)
        res["param_idx"] = i
        res["params"] = p
        results.append(res)
        print(f"  Candidate {i+1}: Trades={res['total_trades']:3d} | WR={res['win_rate']:5.1f}% | Net={res['net_pips']:+6.1f}p | R={res['total_r']:+5.1f}R | PF={res['profit_factor']:4.2f}")
        
    # Sort by Profit Factor and Net Pips
    results.sort(key=lambda x: (x["profit_factor"], x["net_pips"]), reverse=True)
    champion = results[0]
    print(f"[{symbol}] Champion In-Sample Config: #{champion['param_idx']+1} (PF: {champion['profit_factor']}, WR: {champion['win_rate']}%)")
    return champion

def evaluate_on_out_of_sample(df: pd.DataFrame, symbol: str, champion_params: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluates the champion parameters strictly on the Out-of-Sample (OOS: Jun 2025 - Oct 2026) dataset."""
    print(f"[{symbol}] Running Untouched Out-of-Sample (OOS: Jun 2025 - Oct 2026) Evaluation...")
    oos_res = simulate_fade_engine(df, symbol, champion_params, start_date=IS_SPLIT_DATE)
    print(f"  OOS Result: Trades={oos_res['total_trades']:3d} | WR={oos_res['win_rate']:5.1f}% | Net={oos_res['net_pips']:+6.1f}p | R={oos_res['total_r']:+5.1f}R | PF={oos_res['profit_factor']:4.2f}")
    return oos_res

def train_ml_fade_gate(df: pd.DataFrame, symbol: str, champion_params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Trains a LightGBM Classifier on In-Sample news fade trade setups to predict
    whether a fade will reach >= 1.0R before stopping out.
    Evaluates out-of-sample edge.
    """
    print(f"[{symbol}] Training LightGBM Machine Learning Fade Gate...")
    
    # Run full simulation to extract all trade setups
    full_res = simulate_fade_engine(df, symbol, champion_params)
    trades_df = full_res["trades_df"]
    if len(trades_df) < 50:
        return {"status": "insufficient_samples"}
        
    # Merge setup features at entry_time
    feat_cols = [
        "bar_range_atr", "vol_ratio", "upper_wick_ratio", "lower_wick_ratio",
        "dist_sma20_atr", "dist_ema200_atr", "rsi_14", "hour"
    ]
    
    merged = pd.merge(trades_df, df[["time"] + feat_cols], left_on="entry_time", right_on="time", how="left")
    merged["target"] = (merged["r_mult"] >= 0.8).astype(int)
    
    is_trades = merged[merged["entry_time"] < IS_SPLIT_DATE].copy()
    oos_trades = merged[merged["entry_time"] >= IS_SPLIT_DATE].copy()
    
    print(f"  ML Train Set: {len(is_trades)} trades | ML OOS Test Set: {len(oos_trades)} trades")
    
    X_train = is_trades[feat_cols]
    y_train = is_trades["target"]
    X_test = oos_trades[feat_cols]
    y_test = oos_trades["target"]
    
    clf = lgb.LGBMClassifier(
        n_estimators=60,
        learning_rate=0.03,
        max_depth=3,
        num_leaves=7,
        random_state=42,
        verbose=-1
    )
    clf.fit(X_train, y_train)
    
    is_preds = clf.predict_proba(X_train)[:, 1]
    oos_preds = clf.predict_proba(X_test)[:, 1]
    
    is_trades["ml_prob"] = is_preds
    oos_trades["ml_prob"] = oos_preds
    
    # Test applying ML Gate Threshold >= 0.52
    gated_oos = oos_trades[oos_trades["ml_prob"] >= 0.52]
    
    if len(gated_oos) > 0:
        raw_wr = (oos_trades["pips"] > 0).mean() * 100
        gated_wr = (gated_oos["pips"] > 0).mean() * 100
        raw_pf = oos_trades[oos_trades["pips"] > 0]["pips"].sum() / (abs(oos_trades[oos_trades["pips"] < 0]["pips"].sum()) + 1e-9)
        gated_pf = gated_oos[gated_oos["pips"] > 0]["pips"].sum() / (abs(gated_oos[gated_oos["pips"] < 0]["pips"].sum()) + 1e-9)
        print(f"  ML Gating Impact on OOS:")
        print(f"    Raw OOS:   Trades={len(oos_trades):3d} | WR={raw_wr:5.1f}% | PF={raw_pf:4.2f}")
        print(f"    Gated OOS: Trades={len(gated_oos):3d} | WR={gated_wr:5.1f}% | PF={gated_pf:4.2f}")
    
    return {
        "model": clf,
        "feat_cols": feat_cols,
        "is_trades_len": len(is_trades),
        "oos_trades_len": len(oos_trades),
        "gated_oos_len": len(gated_oos)
    }

def run_full_research_analysis():
    print("=========================================================================")
    print("RESEARCH: EXTREME NEWS LIQUIDITY EXHAUSTION FADE (ELEF) SYSTEM")
    print("Pairs: USD/CAD and AUD/USD | Timeframe: M15 | News Window: 12:00-16:00 UTC")
    print("=========================================================================\n")
    
    summary_report = {}
    
    for symbol in ["USDCAD", "AUDUSD"]:
        print(f"\n>>> PROCESSING {symbol} <<<")
        raw_df = load_pair_data(symbol)
        df_feat = calculate_exhaustion_features(raw_df, symbol)
        
        # 1. In-Sample Optimization
        champ_is = run_grid_search_in_sample(df_feat, symbol)
        
        # 2. Out-of-Sample Validation
        champ_oos = evaluate_on_out_of_sample(df_feat, symbol, champ_is["params"])
        
        # 3. Full 4-Year Benchmark
        champ_full = simulate_fade_engine(df_feat, symbol, champ_is["params"])
        
        # 4. Optional LightGBM Gate Evaluation
        ml_res = train_ml_fade_gate(df_feat, symbol, champ_is["params"])
        
        summary_report[symbol] = {
            "params": champ_is["params"],
            "IS": {
                "trades": champ_is["total_trades"],
                "win_rate": champ_is["win_rate"],
                "net_pips": champ_is["net_pips"],
                "profit_factor": champ_is["profit_factor"],
                "total_r": champ_is["total_r"]
            },
            "OOS": {
                "trades": champ_oos["total_trades"],
                "win_rate": champ_oos["win_rate"],
                "net_pips": champ_oos["net_pips"],
                "profit_factor": champ_oos["profit_factor"],
                "total_r": champ_oos["total_r"]
            },
            "Full_4Y": {
                "trades": champ_full["total_trades"],
                "win_rate": champ_full["win_rate"],
                "net_pips": champ_full["net_pips"],
                "profit_factor": champ_full["profit_factor"],
                "total_r": champ_full["total_r"]
            }
        }
        
    print("\n=========================================================================")
    print("FINAL SUMMARY COMPARISON (IN-SAMPLE VS OUT-OF-SAMPLE)")
    print("=========================================================================")
    for sym, res in summary_report.items():
        is_d = res["IS"]
        oos_d = res["OOS"]
        full_d = res["Full_4Y"]
        print(f"\n{sym}:")
        print(f"  Parameters: {res['params']}")
        print(f"  In-Sample (Sep 2022 - May 2025):  {is_d['trades']} trades | WR: {is_d['win_rate']}% | Pips: {is_d['net_pips']:+6.1f}p | R: {is_d['total_r']:+5.1f}R | PF: {is_d['profit_factor']}")
        print(f"  Out-of-Sample (Jun 2025 - Oct 2026): {oos_d['trades']} trades | WR: {oos_d['win_rate']}% | Pips: {oos_d['net_pips']:+6.1f}p | R: {oos_d['total_r']:+5.1f}R | PF: {oos_d['profit_factor']}")
        print(f"  Combined 4-Year Performance:       {full_d['trades']} trades | WR: {full_d['win_rate']}% | Pips: {full_d['net_pips']:+6.1f}p | R: {full_d['total_r']:+5.1f}R | PF: {full_d['profit_factor']}")

    # Save summary report to research artifact directory
    out_json = PROJECT_ROOT / "research" / "news_fade_backtest_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        # Convert non-serializable objects
        clean_rep = {}
        for s, d in summary_report.items():
            clean_rep[s] = {
                "params": d["params"],
                "IS": d["IS"],
                "OOS": d["OOS"],
                "Full_4Y": d["Full_4Y"]
            }
        json.dump(clean_rep, f, indent=4)
    print(f"\nSummary successfully persisted to: {out_json}")

if __name__ == "__main__":
    run_full_research_analysis()
