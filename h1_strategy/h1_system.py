"""
H1 Strategy System Simulator & Evaluator (EUR/USD)
Executes end-to-end multi-tier trading simulation on 1-Hour candles using:
1. Model 1 (Directional LightGBM with 540d Decay)
2. Model 2 (Meta-Gate P(Success) Quality Filter)
3. Model 3 (Cross-Asset & Triangular Confluence Gate)
"""

import sys
import os
import json
import time
import argparse
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import pandas as pd
import joblib

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
H1_DIR = Path(__file__).resolve().parent
DATA_DIR = H1_DIR / "data"
MODELS_DIR = H1_DIR / "models"
RESULTS_DIR = H1_DIR / "results"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from features import build_h1_features
from model2_trainer import extract_meta_features
from data.triangular_features import build_triangular_features

PIP_MULT = 10000.0


class H1TradingSystem:
    def __init__(self):
        self.m1_payload = joblib.load(MODELS_DIR / "lgbm_model1_h1.joblib")
        self.m2_payload = joblib.load(MODELS_DIR / "lgbm_model2_h1.joblib")
        self.m3_payload = joblib.load(MODELS_DIR / "lgbm_model3_h1.joblib")

        self.m1_model = self.m1_payload["model"]
        self.m1_cols = self.m1_payload["feature_cols"]

        self.m2_model = self.m2_payload["model"]
        self.m2_cols = self.m2_payload["feature_cols"]

        self.m3_model = self.m3_payload["model"]
        self.m3_cols = self.m3_payload["feature_cols"]

    def run_backtest(
        self,
        df_h1: pd.DataFrame,
        sl_atr_mult: float = 3.5,
        tp_atr_mult: float = 5.0,
        max_hold_bars: int = 24,
        long_thresh: float = 0.55,
        short_thresh: float = 0.45,
        meta_threshold: float = 0.50,
        model3_threshold: float = 0.50,
        spread_pips: float = 1.0,
        capital: float = 100000.0,
        lot_size: float = 0.20,
        session_filter: bool = True
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Executes zero-lookahead backtest across H1 candles.
        """
        df = df_h1.copy()
        df["time"] = pd.to_datetime(df["time"], utc=True)
        df.sort_values("time", inplace=True)
        df.reset_index(drop=True, inplace=True)

        # 1. Primary Features & Model 1 Probs
        X_primary, _ = build_h1_features(df, include_macro=True)
        m1_probs = self.m1_model.predict_proba(X_primary[self.m1_cols])[:, 1]

        # 2. Meta Features & Model 2 Probs
        meta_df, _ = extract_meta_features(df, m1_probs, X_primary)
        m2_probs = self.m2_model.predict_proba(meta_df[self.m2_cols])[:, 1]

        # 3. Triangular Features for Model 3
        tri_df, _ = build_triangular_features(df, symbol="EURUSD", timeframe="H1")

        high_arr = df["high"].values
        low_arr = df["low"].values
        open_arr = df["open"].values
        close_arr = df["close"].values
        time_arr = df["time"].values
        hours = df["time"].dt.hour.values
        spread = spread_pips / PIP_MULT
        dollar_per_pip = 10.0 * lot_size

        prev_close = df["close"].shift(1)
        tr = np.maximum(df["high"] - df["low"], np.maximum((df["high"] - prev_close).abs(), (df["low"] - prev_close).abs())) * PIP_MULT
        atr_arr = tr.ewm(span=14).mean().fillna(15.0).values

        trades = []
        n = len(df)
        i = 50

        while i < n - max_hold_bars - 2:
            h = hours[i]
            # Core London & NY session filter (07:00 - 18:00 UTC)
            if session_filter and not (7 <= h <= 18):
                i += 1
                continue

            p1 = m1_probs[i]
            p2 = m2_probs[i]

            direction = 0
            if p1 >= long_thresh and p2 >= meta_threshold:
                direction = 1
            elif p1 <= short_thresh and p2 >= meta_threshold:
                direction = -1

            if direction == 0:
                i += 1
                continue

            # Model 3 Confluence Gate
            tri_row = tri_df.iloc[i].copy()
            tri_row["trade_direction"] = direction
            m3_feat_df = pd.DataFrame([tri_row[self.m3_cols].fillna(0.0).values], columns=self.m3_cols)
            p3 = float(self.m3_model.predict_proba(m3_feat_df)[0, 1])

            if p3 < model3_threshold:
                i += 1
                continue

            # Execute at open of next candle
            entry_idx = i + 1
            entry_price = open_arr[entry_idx]
            cur_atr = max(atr_arr[i], 3.0)
            sl_dist = (sl_atr_mult * cur_atr) / PIP_MULT
            tp_dist = (tp_atr_mult * cur_atr) / PIP_MULT

            if direction == 1:
                sl_price = entry_price - sl_dist - spread
                tp_price = entry_price + tp_dist
            else:
                sl_price = entry_price + sl_dist + spread
                tp_price = entry_price - tp_dist

            held_bars = max_hold_bars
            exit_price = None
            exit_reason = "Max-Hold Time"

            for bar_offset in range(1, max_hold_bars + 1):
                cur_bar = entry_idx + bar_offset
                h_p = high_arr[cur_bar]
                l_p = low_arr[cur_bar]

                if direction == 1:
                    if l_p <= sl_price:
                        exit_price = sl_price
                        exit_reason = "Stop-Loss"
                        held_bars = bar_offset
                        break
                    elif h_p >= tp_price:
                        exit_price = tp_price
                        exit_reason = "Take-Profit"
                        held_bars = bar_offset
                        break
                else:
                    if h_p >= sl_price:
                        exit_price = sl_price
                        exit_reason = "Stop-Loss"
                        held_bars = bar_offset
                        break
                    elif l_p <= tp_price:
                        exit_price = tp_price
                        exit_reason = "Take-Profit"
                        held_bars = bar_offset
                        break
            else:
                exit_price = close_arr[entry_idx + max_hold_bars]

            if direction == 1:
                raw_pips = (exit_price - entry_price) * PIP_MULT
            else:
                raw_pips = (entry_price - exit_price) * PIP_MULT

            net_pips = raw_pips - spread_pips
            pnl = net_pips * dollar_per_pip
            ret_pct = pnl / capital

            trades.append({
                "entry_time": time_arr[entry_idx],
                "exit_time": time_arr[entry_idx + held_bars],
                "direction": "BUY" if direction == 1 else "SELL",
                "entry_price": entry_price,
                "exit_price": exit_price,
                "pips": round(net_pips, 1),
                "pnl": round(pnl, 2),
                "return": ret_pct,
                "reason": exit_reason,
                "held_bars": held_bars,
                "m1_prob": round(float(p1), 3),
                "m2_prob": round(float(p2), 3),
                "m3_prob": round(float(p3), 3)
            })

            i = entry_idx + held_bars

        trades_df = pd.DataFrame(trades)
        if trades_df.empty:
            return trades_df, {"trades": 0, "win_rate_pct": 0, "profit_factor": 0, "total_pips": 0}

        n_t = len(trades_df)
        wins = (trades_df["pips"] > 0).sum()
        wr = (wins / n_t * 100.0) if n_t > 0 else 0.0
        gw = trades_df.loc[trades_df["pips"] > 0, "pips"].sum()
        gl = abs(trades_df.loc[trades_df["pips"] <= 0, "pips"].sum())
        pf = (gw / gl) if gl > 0 else (25.0 if gw > 0 else 0.0)
        total_pips = trades_df["pips"].sum()
        total_pnl = trades_df["pnl"].sum()

        cum_pips = trades_df["pips"].cumsum()
        peak = cum_pips.cummax()
        dd = peak - cum_pips
        max_dd_pips = float(dd.max()) if len(dd) > 0 else 0.0

        metrics = {
            "trades": n_t,
            "win_rate_pct": round(wr, 2),
            "profit_factor": round(pf, 2),
            "total_pips": round(total_pips, 1),
            "net_pnl": round(total_pnl, 2),
            "max_dd_pips": round(max_dd_pips, 1)
        }
        return trades_df, metrics


def run_benchmark():
    parquet_path = DATA_DIR / "EURUSD_H1.parquet"
    if not parquet_path.exists():
        print("Data not found. Run data_pipeline.py first.")
        return

    df_all = pd.read_parquet(parquet_path)
    df_all["time"] = pd.to_datetime(df_all["time"], utc=True)
    df_all.sort_values("time", inplace=True)
    df_all.reset_index(drop=True, inplace=True)

    # 1-Year Slice
    one_year_ago = df_all["time"].max() - pd.Timedelta(days=365)
    df_1y = df_all[df_all["time"] >= one_year_ago].copy().reset_index(drop=True)

    system = H1TradingSystem()

    print(f"\n========================================================")
    print(f"📊 [EUR/USD H1 SYSTEM] Production Benchmark Evaluation")
    print(f"========================================================")

    # 1. 1-Year Production Horizon
    trades_1y, metrics_1y = system.run_backtest(
        df_1y,
        sl_atr_mult=3.5,
        tp_atr_mult=5.0,
        max_hold_bars=24,
        long_thresh=0.55,
        short_thresh=0.45,
        meta_threshold=0.55,
        model3_threshold=0.51,
        spread_pips=1.0,
        session_filter=True
    )

    print(f"\n📈 [HORIZON 1: RECENT 1 YEAR (~6,200 H1 Candles)]")
    print(f"   Trades:         {metrics_1y['trades']}")
    print(f"   Win Rate:       {metrics_1y['win_rate_pct']}%")
    print(f"   Profit Factor:  {metrics_1y['profit_factor']}")
    print(f"   Total Net Pips: {metrics_1y['total_pips']:+,.1f} pips")
    print(f"   Max Drawdown:   {metrics_1y['max_dd_pips']:.1f} pips")

    # Month by month breakdown for 1-year
    if not trades_1y.empty:
        trades_1y["month"] = pd.to_datetime(trades_1y["entry_time"]).dt.strftime("%Y-%m")
        monthly = trades_1y.groupby("month").agg(
            trades=("pips", "count"),
            wins=("pips", lambda x: (x > 0).sum()),
            pips=("pips", "sum")
        ).reset_index()
        monthly["wr"] = (monthly["wins"] / monthly["trades"] * 100.0).round(1)
        print(f"\n   Monthly Performance Breakdown:")
        print(f"   {'Month':<10} | {'Trades':<6} | {'Win Rate':<8} | {'Net Pips':<12}")
        print(f"   {'-'*45}")
        for _, row in monthly.iterrows():
            print(f"   {row['month']:<10} | {int(row['trades']):<6} | {row['wr']:>6.1f}% | {row['pips']:>+9.1f}p")

    # 2. All-History Horizon (9.7 Years, ~60,000 Candles)
    trades_all, metrics_all = system.run_backtest(
        df_all,
        sl_atr_mult=3.5,
        tp_atr_mult=5.0,
        max_hold_bars=24,
        long_thresh=0.55,
        short_thresh=0.45,
        meta_threshold=0.55,
        model3_threshold=0.51,
        spread_pips=1.0,
        session_filter=True
    )

    print(f"\n📈 [HORIZON 2: ALL HISTORY (9.7 YEARS, 59,999 H1 Candles)]")
    print(f"   Trades:         {metrics_all['trades']:,}")
    print(f"   Win Rate:       {metrics_all['win_rate_pct']}%")
    print(f"   Profit Factor:  {metrics_all['profit_factor']}")
    print(f"   Total Net Pips: {metrics_all['total_pips']:+,.1f} pips")
    print(f"   Max Drawdown:   {metrics_all['max_dd_pips']:.1f} pips")
    print(f"========================================================\n")

    # Save benchmark JSON
    benchmark_payload = {
        "one_year": metrics_1y,
        "all_history": metrics_all,
        "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S UTC")
    }
    with open(RESULTS_DIR / "h1_system_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(benchmark_payload, f, indent=2)
    print(f"💾 Saved master benchmark to: {RESULTS_DIR / 'h1_system_benchmark.json'}")


if __name__ == "__main__":
    run_benchmark()
