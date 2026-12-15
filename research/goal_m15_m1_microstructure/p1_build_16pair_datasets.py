r"""
Phase 1: Build Synchronized 16-Pair M15, M5, and M1 Dataset & Data Integrity Audit
================================================================================
Locked Universe:
  - 8 Development Pairs: EURUSD, GBPUSD, USDJPY, AUDUSD, USDCAD, GBPJPY, EURJPY, AUDJPY
  - 8 Untouched Holdout Pairs: USDCHF, NZDUSD, EURGBP, CADJPY, NZDJPY, CHFJPY, EURAUD, AUDNZD

Downloads 99,000 bars of M15, M5, and M1 from MT5, stores specs, and runs spread, bad-tick,
and second-source (Yahoo Finance) price verification checks.
"""

import json
import sys
import time
import warnings
from pathlib import Path

import MetaTrader5 as mt5
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.mt5_feed import initialize_mt5, mt5_server_ts_to_utc_series

DEV_PAIRS = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "GBPJPY", "EURJPY", "AUDJPY"]
HOLDOUT_PAIRS = ["USDCHF", "NZDUSD", "EURGBP", "CADJPY", "NZDJPY", "CHFJPY", "EURAUD", "AUDNZD"]
ALL_PAIRS = DEV_PAIRS + HOLDOUT_PAIRS

OUT_DIR = PROJECT_ROOT / "data" / "goal_m15_m1_micro"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def connect_mt5() -> None:
    for _ in range(10):
        if initialize_mt5():
            return
        time.sleep(0.5)
    raise RuntimeError("Failed to initialize MT5 after retries.")


def pip_multiplier(sym: str) -> float:
    return 100.0 if sym.endswith("JPY") else 10000.0


def main():
    connect_mt5()
    specs = {}
    tfs = [
        ("M15", mt5.TIMEFRAME_M15, 99000),
        ("M5", mt5.TIMEFRAME_M5, 99000),
        ("M1", mt5.TIMEFRAME_M1, 99000),
    ]

    print("=" * 124, flush=True)
    print("PHASE 1: BUILDING 16-PAIR M15/M5/M1 DATASETS & SPREAD / BAD-TICK AUDIT", flush=True)
    print("=" * 124, flush=True)

    m15_for_yf = {}

    for sym in ALL_PAIRS:
        if not mt5.symbol_select(sym, True):
            raise RuntimeError(f"MT5 failed to select symbol {sym}")
        info = mt5.symbol_info(sym)
        if info is None:
            raise RuntimeError(f"No symbol_info for {sym}")

        specs[sym] = {
            "group": "DEV" if sym in DEV_PAIRS else "HOLDOUT",
            "digits": int(info.digits),
            "point": float(info.point),
            "spread_pts": int(info.spread),
            "swap_long": float(info.swap_long),
            "swap_short": float(info.swap_short),
            "contract_size": float(info.trade_contract_size),
        }

        pm = pip_multiplier(sym)
        pt = float(info.point)
        summary_parts = []
        bad_m15 = 0
        bad_m1 = 0
        sp_stats_m15 = {}

        for tf_nm, tf_c, nb in tfs:
            rates = mt5.copy_rates_from_pos(sym, tf_c, 0, nb)
            if rates is None or len(rates) == 0:
                raise RuntimeError(f"Empty rates for {sym} {tf_nm}")
            df = pd.DataFrame(rates)[["time", "open", "high", "low", "close", "tick_volume", "spread"]].copy()
            df["time"] = pd.to_datetime(mt5_server_ts_to_utc_series(df["time"]), utc=True).astype("datetime64[ns, UTC]")
            df = df.dropna(subset=["time"]).sort_values("time").drop_duplicates("time", keep="last").reset_index(drop=True)
            for col in ["open", "high", "low", "close"]:
                df[col] = df[col].astype(np.float64)
            df["tick_volume"] = df["tick_volume"].astype(np.int64)
            df["spread"] = df["spread"].astype(np.int64)
            df.to_parquet(OUT_DIR / f"{sym}_{tf_nm}.parquet")

            lr = np.log(df["close"] / df["close"].shift(1)).abs()
            if tf_nm == "M15":
                bad_m15 = int((lr > 0.015).sum())
                m15_for_yf[sym] = df[["time", "close"]].copy()
                sp_pips = df["spread"].to_numpy(dtype=np.float64) * pt * pm
                hrs = df["time"].dt.hour.to_numpy()
                liq_m = (hrs >= 7) & (hrs <= 20)
                rol_m = (hrs >= 21) & (hrs <= 23)
                sp_stats_m15 = {
                    "all_p50": float(np.percentile(sp_pips, 50)),
                    "all_p90": float(np.percentile(sp_pips, 90)),
                    "all_p99": float(np.percentile(sp_pips, 99)),
                    "liq_p50": float(np.percentile(sp_pips[liq_m], 50)),
                    "liq_p90": float(np.percentile(sp_pips[liq_m], 90)),
                    "rol_p50": float(np.percentile(sp_pips[rol_m], 50)),
                    "rol_p90": float(np.percentile(sp_pips[rol_m], 90)),
                }
            elif tf_nm == "M1":
                bad_m1 = int((lr > 0.005).sum())

            t0 = str(df["time"].iloc[0])[:16]
            t1 = str(df["time"].iloc[-1])[:16]
            summary_parts.append(f"{tf_nm}:{len(df):,} ({t0}..{t1})")

        grp_tag = "DEV " if sym in DEV_PAIRS else "HOLD"
        print(
            f"[{grp_tag}] {sym:<7} | {' | '.join(summary_parts)}",
            flush=True,
        )
        print(
            f"       M15 Spread (pips) All(50/90/99)={sp_stats_m15['all_p50']:.2f}/{sp_stats_m15['all_p90']:.2f}/{sp_stats_m15['all_p99']:.2f} "
            f"| Liq(07-20)={sp_stats_m15['liq_p50']:.2f}/{sp_stats_m15['liq_p90']:.2f} "
            f"| Roll(21-23)={sp_stats_m15['rol_p50']:.2f}/{sp_stats_m15['rol_p90']:.2f} "
            f"| BadTicks(M15>1.5%,M1>0.5%)=({bad_m15},{bad_m1})",
            flush=True,
        )

    with open(OUT_DIR / "mt5_16pair_specs.json", "w", encoding="utf-8") as f:
        json.dump(specs, f, indent=2)
    print(f"\nSaved specs -> {OUT_DIR / 'mt5_16pair_specs.json'}", flush=True)

    print("\n" + "=" * 124, flush=True)
    print("SECOND-SOURCE PRICE VERIFICATION: MT5 00:00 UTC vs YAHOO FINANCE (2023-2026)", flush=True)
    print("=" * 124, flush=True)
    yf_map = {
        "EURUSD": "EURUSD=X",
        "GBPUSD": "GBPUSD=X",
        "USDJPY": "USDJPY=X",
        "AUDUSD": "AUDUSD=X",
    }
    raw_yf = yf.download(list(yf_map.values()), start="2023-01-01", end="2026-11-21", progress=False)["Close"]
    for sym, tk in yf_map.items():
        df_m = m15_for_yf[sym]
        mt5_00 = df_m[(df_m["time"].dt.hour == 0) & (df_m["time"].dt.minute == 0)].copy()
        mt5_00["date"] = mt5_00["time"].dt.tz_localize(None).dt.normalize()
        s_mt5 = mt5_00.groupby("date")["close"].last()

        s_yf = raw_yf[tk].dropna().copy()
        s_yf.index = pd.to_datetime(s_yf.index).tz_localize(None).normalize()

        joined = pd.concat([s_mt5.rename("mt5"), s_yf.rename("yf")], axis=1).dropna()
        pct_diff = ((joined["mt5"] - joined["yf"]).abs() / joined["yf"]) * 100.0
        print(
            f"  {sym:<7} vs {tk:<9} | MatchedDays={len(joined):4d} | "
            f"Median={pct_diff.median():.4f}% | 95th={pct_diff.quantile(0.95):.4f}% | "
            f"Max={pct_diff.max():.4f}% | Days>0.5%={int((pct_diff > 0.5).sum())}",
            flush=True,
        )


if __name__ == "__main__":
    main()
