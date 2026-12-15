r"""
Phase 1: Build Split-Adjusted 22-ETF Dataset (D1, M15, M5, Dividends, VIX) & Integrity Audit
=============================================================================================
Locked Universe:
  - 12 Development ETFs : VOO, IWM, XLK, XLE, XLV, XLP, TLT, IEF, LQD, GLD, EEM, EFA
  - 10 Holdout ETFs     : VTI, VTV, VUG, VFH, VIS, VCR, SOXX, TIP, SLV, EWJ

Steps:
  1. Download MT5 D1 (3,500), M15 (99,000), and M5 (99,000) bars + symbol_info specs.
     Assert trade_mode == 4 on every ETF.
  2. Download Yahoo Finance unadjusted daily OHLC, Dividends, Stock Splits, plus daily ^VIX.
  3. Causally detect and back-adjust any unadjusted MT5 splits on D1, M15, and M5 using
     Yahoo Finance Stock Splits ex-dates.
  4. Re-verify alignment against Yahoo Finance Close across 2013-01-01 -> 2026-11-19
     (assert Median diff < 0.05% and 95th pct diff < 0.25%).
  5. Audit regular-session (09:30-15:45 NY) M15 spreads and single-bar spike counts.
"""

import json
import sys
import time
import warnings
from pathlib import Path
from zoneinfo import ZoneInfo

import MetaTrader5 as mt5
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.mt5_feed import initialize_mt5, mt5_server_ts_to_utc_series

DEV_ETFS = ["VOO", "IWM", "XLK", "XLE", "XLV", "XLP", "TLT", "IEF", "LQD", "GLD", "EEM", "EFA"]
HOLDOUT_ETFS = ["VTI", "VTV", "VUG", "VFH", "VIS", "VCR", "SOXX", "TIP", "SLV", "EWJ"]
ALL_ETFS = DEV_ETFS + HOLDOUT_ETFS

DATA_DIR = PROJECT_ROOT / "data" / "etf_strategy_study"
DATA_DIR.mkdir(parents=True, exist_ok=True)
NY_TZ = ZoneInfo("America/New_York")
CUTOFF_DATE = "2026-11-19"


def connect_mt5() -> None:
    for _ in range(10):
        if initialize_mt5():
            return
        time.sleep(0.5)
    raise RuntimeError("Failed to initialize MT5 after retries.")


def fetch_mt5_df(sym: str, timeframe: int, n_bars: int, is_daily: bool = False) -> pd.DataFrame:
    rates = mt5.copy_rates_from_pos(sym, timeframe, 0, n_bars)
    if rates is None or len(rates) == 0:
        raise RuntimeError(f"Empty MT5 rates for {sym} tf={timeframe}")
    df = pd.DataFrame(rates)[["time", "open", "high", "low", "close", "tick_volume", "spread"]].copy()
    if is_daily:
        df["ny_date"] = pd.to_datetime(df["time"], unit="s").dt.strftime("%Y-%m-%d")
        df = df[df["ny_date"] <= CUTOFF_DATE].drop_duplicates("ny_date", keep="last").sort_values("ny_date").reset_index(drop=True)
    else:
        df["time"] = pd.to_datetime(mt5_server_ts_to_utc_series(df["time"]), utc=True).astype("datetime64[ns, UTC]")
        df = df.dropna(subset=["time"]).sort_values("time").drop_duplicates("time", keep="last").reset_index(drop=True)
        ny_ts = df["time"].dt.tz_convert(NY_TZ)
        df["ny_date"] = ny_ts.dt.strftime("%Y-%m-%d")
        df = df[df["ny_date"] <= CUTOFF_DATE].reset_index(drop=True)
    for col in ["open", "high", "low", "close"]:
        df[col] = df[col].astype(np.float64)
    df["tick_volume"] = df["tick_volume"].astype(np.int64)
    df["spread"] = df["spread"].astype(np.int64)
    return df


def main():
    t0 = time.time()
    connect_mt5()

    print("=" * 128, flush=True)
    print("PHASE 1: BUILDING 22-ETF SPLIT-ADJUSTED DATASET (D1, M15, M5, DIVIDENDS, VIX) & INTEGRITY AUDIT", flush=True)
    print("=" * 128, flush=True)

    # Download ^VIX first
    vix_raw = yf.Ticker("^VIX").history(start="2011-01-01", end="2026-11-21", auto_adjust=False)
    vix_df = pd.DataFrame({
        "ny_date": pd.to_datetime(vix_raw.index).tz_localize(None).strftime("%Y-%m-%d"),
        "vix_open": vix_raw["Open"].to_numpy(dtype=np.float64),
        "vix_high": vix_raw["High"].to_numpy(dtype=np.float64),
        "vix_low": vix_raw["Low"].to_numpy(dtype=np.float64),
        "vix_close": vix_raw["Close"].to_numpy(dtype=np.float64),
    })
    vix_df = vix_df[vix_df["ny_date"] <= CUTOFF_DATE].drop_duplicates("ny_date", keep="last").sort_values("ny_date").reset_index(drop=True)
    vix_df.to_parquet(DATA_DIR / "VIX_D1.parquet")
    print(f"Saved VIX_D1.parquet ({len(vix_df):,} rows: {vix_df['ny_date'].iloc[0]}..{vix_df['ny_date'].iloc[-1]})", flush=True)

    specs = {}
    failed_syms = []

    print(
        f"\n{'Grp':<4} | {'Sym':<5} | {'Mode':>4} | {'D1_N':>4} | {'M15_N':>6} | {'M5_N':>6} | "
        f"{'SplitsAdj':<16} | {'YF_Med%':>7} | {'YF_95%':>7} | {'YF_Max%':>7} | {'RegSprBps(50/90)':<17} | {'Spikes(D1/M15)':<14}",
        flush=True,
    )
    print("-" * 128, flush=True)

    for sym in ALL_ETFS:
        if not mt5.symbol_select(sym, True):
            raise RuntimeError(f"MT5 failed to select {sym}")
        info = mt5.symbol_info(sym)
        if info is None:
            raise RuntimeError(f"No symbol_info for {sym}")
        assert int(info.trade_mode) == 4, f"{sym} trade_mode={info.trade_mode} != 4"

        df_d1 = fetch_mt5_df(sym, mt5.TIMEFRAME_D1, 3500, is_daily=True)
        df_m15 = fetch_mt5_df(sym, mt5.TIMEFRAME_M15, 99000, is_daily=False)
        df_m5 = fetch_mt5_df(sym, mt5.TIMEFRAME_M5, 99000, is_daily=False)

        hy = yf.Ticker(sym).history(start="2011-01-01", end="2026-11-21", auto_adjust=False, actions=True)
        hy["ny_date"] = pd.to_datetime(hy.index).tz_localize(None).strftime("%Y-%m-%d")
        hy = hy[hy["ny_date"] <= CUTOFF_DATE].drop_duplicates("ny_date", keep="last").set_index("ny_date")

        # Save split-adjusted Yahoo Finance dividends (already split-adjusted per share by yfinance)
        div_rows = hy[hy["Dividends"] > 0][["Dividends"]].reset_index()
        div_df = pd.DataFrame({
            "ex_date_ny": div_rows["ny_date"].astype(str),
            "dividend": div_rows["Dividends"].astype(np.float64),
        }).sort_values("ex_date_ny").reset_index(drop=True)
        div_df.to_parquet(DATA_DIR / f"{sym}_dividends.parquet")

        # Construct daily close reference across full M15/D1 span for split detection
        m15_ny_ts = df_m15["time"].dt.tz_convert(NY_TZ)
        m15_min = m15_ny_ts.dt.hour * 60 + m15_ny_ts.dt.minute
        reg_m15 = df_m15[(m15_min >= 570) & (m15_min <= 960)]
        m15_daily = reg_m15.groupby("ny_date")["close"].last()

        splits = hy[hy["Stock Splits"] != 0]["Stock Splits"].sort_index(ascending=False)
        applied_splits = []

        for split_dt, sp_factor in splits.items():
            sp_factor = float(sp_factor)
            if abs(sp_factor - 1.0) <= 1e-4:
                continue
            # Combine D1 close where present, else regular-session M15 daily close
            ref_ser = m15_daily.copy()
            d1_ser = df_d1.set_index("ny_date")["close"]
            ref_ser.update(d1_ser)
            for dt_k, val_k in d1_ser.items():
                ref_ser.loc[dt_k] = val_k
            ref_ser = ref_ser.sort_index()

            joined = pd.concat([ref_ser.rename("mt5"), hy["Close"].rename("yf")], axis=1).dropna()
            pre = joined[joined.index < split_dt].tail(15)
            post = joined[joined.index >= split_dt].head(15)
            if len(pre) < 3 or len(post) < 3:
                continue
            r_pre = float((pre["mt5"] / pre["yf"]).median())
            r_post = float((post["mt5"] / post["yf"]).median())
            step_ratio = r_pre / max(r_post, 1e-9)

            if 0.85 * sp_factor <= step_ratio <= 1.15 * sp_factor:
                for frame in (df_d1, df_m15, df_m5):
                    mask = frame["ny_date"] < split_dt
                    if mask.any():
                        for col in ["open", "high", "low", "close"]:
                            frame.loc[mask, col] = frame.loc[mask, col] / sp_factor
                applied_splits.append(f"{split_dt}:/{sp_factor:.2f}")

        # Verify post-adjustment D1 alignment against Yahoo Finance Close over 2013-01-01 -> 2026-11-19
        d1_cmp = df_d1[df_d1["ny_date"] >= "2013-01-01"].set_index("ny_date")[["close"]].join(hy[["Close"]], how="inner")
        pct_diff = ((d1_cmp["close"] - d1_cmp["Close"]).abs() / d1_cmp["Close"]) * 100.0
        med_d = float(pct_diff.median())
        p95_d = float(pct_diff.quantile(0.95))
        max_d = float(pct_diff.max())
        n_gt15 = int((pct_diff > 1.5).sum())

        if med_d >= 0.05 or p95_d >= 0.25:
            failed_syms.append((sym, med_d, p95_d, max_d))

        # Regular session (09:30 <= t <= 15:45 NY) spread distribution & spike counts
        m15_ny_ts = df_m15["time"].dt.tz_convert(NY_TZ)
        m15_min = m15_ny_ts.dt.hour * 60 + m15_ny_ts.dt.minute
        reg_bars = df_m15[(df_min_ok := (m15_min >= 570) & (m15_min <= 945)) & (df_m15["ny_date"] >= "2013-01-01")]
        pt = float(info.point)
        reg_sp_bps = (reg_bars["spread"].to_numpy(dtype=np.float64) * pt / np.maximum(reg_bars["close"].to_numpy(dtype=np.float64), 1e-9)) * 10000.0
        sp50 = float(np.percentile(reg_sp_bps, 50)) if len(reg_sp_bps) else 0.0
        sp90 = float(np.percentile(reg_sp_bps, 90)) if len(reg_sp_bps) else 0.0

        d1_lr = np.log(df_d1["close"] / df_d1["close"].shift(1)).abs()
        m15_lr = np.log(df_m15["close"] / df_m15["close"].shift(1)).abs()
        spk_d1 = int((d1_lr > 0.12).sum())
        spk_m15 = int((m15_lr > 0.05).sum())

        df_d1.to_parquet(DATA_DIR / f"{sym}_D1.parquet")
        df_m15.to_parquet(DATA_DIR / f"{sym}_M15.parquet")
        df_m5.to_parquet(DATA_DIR / f"{sym}_M5.parquet")

        specs[sym] = {
            "group": "DEV" if sym in DEV_ETFS else "HOLDOUT",
            "digits": int(info.digits),
            "point": pt,
            "spread_pts": int(info.spread),
            "trade_mode": int(info.trade_mode),
            "trade_calc_mode": int(info.trade_calc_mode),
            "volume_min": float(info.volume_min),
            "volume_step": float(info.volume_step),
            "contract_size": float(info.trade_contract_size),
            "swap_mode": int(info.swap_mode),
            "swap_long": float(info.swap_long),
            "swap_short": float(info.swap_short),
            "d1_start": str(df_d1["ny_date"].iloc[0]),
            "d1_end": str(df_d1["ny_date"].iloc[-1]),
            "m15_start": str(df_m15["ny_date"].iloc[0]),
            "m15_end": str(df_m15["ny_date"].iloc[-1]),
            "m5_start": str(df_m5["ny_date"].iloc[0]),
            "m5_end": str(df_m5["ny_date"].iloc[-1]),
            "splits_adjusted": applied_splits,
            "yf_med_diff_pct": med_d,
            "yf_p95_diff_pct": p95_d,
            "yf_max_diff_pct": max_d,
            "yf_days_gt_1_5pct": n_gt15,
            "reg_spread_bps_p50": sp50,
            "reg_spread_bps_p90": sp90,
            "d1_spikes_gt12pct": spk_d1,
            "m15_spikes_gt5pct": spk_m15,
        }

        grp_lbl = "DEV " if sym in DEV_ETFS else "HOLD"
        sp_lbl = ",".join(applied_splits) if applied_splits else "None"
        print(
            f"{grp_lbl} | {sym:<5} | {int(info.trade_mode):4d} | {len(df_d1):4d} | {len(df_m15):6,} | {len(df_m5):6,} | "
            f"{sp_lbl:<16} | {med_d:6.4f}% | {p95_d:6.4f}% | {max_d:6.3f}% | {sp50:5.2f} / {sp90:5.2f} bps | {spk_d1:3d} / {spk_m15:3d}",
            flush=True,
        )

    with open(DATA_DIR / "etf_22_specs.json", "w", encoding="utf-8") as f:
        json.dump(specs, f, indent=2)

    print(f"\nSaved metadata -> {DATA_DIR / 'etf_22_specs.json'} in {time.time() - t0:.1f}s.", flush=True)
    if failed_syms:
        print(f"ERROR: Reconciliation failed for: {failed_syms}", flush=True)
        sys.exit(2)
    print("ALL 22 ETFs PASSED YAHOO FINANCE RECONCILIATION (Median < 0.05%, 95th < 0.25%).", flush=True)


if __name__ == "__main__":
    main()
