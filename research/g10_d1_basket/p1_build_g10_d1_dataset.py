"""
Phase 1: Build Verified 10-Pair G10 FX D1 Dataset, Official BIS Policy Rates & Live MT5 Swap Calibration
====================================================================================================
Universe (10 pairs covering all 8 G10 currencies: USD, EUR, GBP, JPY, AUD, NZD, CAD, CHF):
  EURUSD, GBPUSD, AUDUSD, NZDUSD, USDCAD, USDCHF, USDJPY, EURJPY, GBPJPY, AUDJPY

Outputs in `data/g10_d1_basket/`:
  - g10_d1_ohlcv_2013_2026.parquet
  - bis_policy_rates_2013_2026.parquet
  - g10_d1_panel_features.parquet
  - dataset_manifest.json (allow_nan=False)

Causality Guarantees:
  - Daily bars indexed by broker FX trading day (`fx_date`, `fx_dow` 0=Mon..4=Fri).
  - BIS central bank policy rates (`WS_CBPOL`) forward-filled strictly causally and lagged
    by +1 calendar day (`avail_date = obs_date + 1d`) before joining to `fx_date`, so bar `t`
    close never sees day `t` central bank rate changes prematurely.
  - Macro risk-off series (`macro_vix_level`, `macro_vix_z20`, `macro_credit_hyg_ief_z20`)
    aligned strictly on `avail_time < fx_date 21:00 UTC` (prior US close < bar `t` close).
  - `--test-causality` asserts `max|diff| == 0.0` between `end_date="2023-06-30"` and `"2024-07-01"`.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import MetaTrader5 as mt5
import numpy as np
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "g10_d1_basket"
DATA_DIR.mkdir(parents=True, exist_ok=True)

USD_MR_DIR = PROJECT_ROOT / "data" / "usd_mean_reversion"

G10_PAIRS: List[Tuple[str, str, str]] = [
    ("EURUSD", "EUR", "USD"),
    ("GBPUSD", "GBP", "USD"),
    ("AUDUSD", "AUD", "USD"),
    ("NZDUSD", "NZD", "USD"),
    ("USDCAD", "USD", "CAD"),
    ("USDCHF", "USD", "CHF"),
    ("USDJPY", "USD", "JPY"),
    ("EURJPY", "EUR", "JPY"),
    ("GBPJPY", "GBP", "JPY"),
    ("AUDJPY", "AUD", "JPY"),
]
PAIRS: List[str] = [p[0] for p in G10_PAIRS]

BIS_AREA_MAP: Dict[str, str] = {
    "US": "USD",
    "XM": "EUR",
    "GB": "GBP",
    "JP": "JPY",
    "AU": "AUD",
    "NZ": "NZD",
    "CA": "CAD",
    "CH": "CHF",
}

BIS_URL = (
    "https://stats.bis.org/api/v2/data/dataflow/BIS/WS_CBPOL/1.0/"
    "D.US+XM+GB+JP+AU+NZ+CA+CH?startPeriod=2013-01-01&format=csv"
)


def fetch_bis_policy_rates() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Fetch official daily central bank policy rates from BIS SDMX API."""
    resp = requests.get(BIS_URL, timeout=30)
    resp.raise_for_status()
    raw = pd.read_csv(io.StringIO(resp.text), usecols=["REF_AREA", "TIME_PERIOD", "OBS_VALUE"])
    raw["ccy"] = raw["REF_AREA"].map(BIS_AREA_MAP)
    raw = raw.dropna(subset=["ccy", "TIME_PERIOD", "OBS_VALUE"]).copy()
    raw["obs_date"] = pd.to_datetime(raw["TIME_PERIOD"], format="%Y-%m-%d", errors="coerce")
    raw = raw.dropna(subset=["obs_date"])
    raw["rate"] = pd.to_numeric(raw["OBS_VALUE"], errors="coerce")
    raw = raw.dropna(subset=["rate"])

    wide = raw.pivot_table(index="obs_date", columns="ccy", values="rate", aggfunc="last").sort_index()
    full_idx = pd.date_range("2013-01-01", "2026-12-05", freq="D")
    wide = wide.reindex(full_idx).ffill()

    # Check completeness from 2013-06-01 onward
    post = wide.loc["2013-06-01":]
    if post.isna().any().any():
        bad = post.columns[post.isna().any()].tolist()
        raise RuntimeError(f"BIS policy rates contain NaNs post 2013-06-01 for: {bad}")

    # Lag +1 day for causal availability on FX trading date `fx_date`
    out = wide.copy()
    out.index.name = "obs_date"
    out = out.reset_index()
    out["avail_date"] = out["obs_date"] + pd.Timedelta(days=1)

    summary = {
        ccy: {
            "raw_obs": int((raw["ccy"] == ccy).sum()),
            "raw_min": str(raw.loc[raw["ccy"] == ccy, "obs_date"].min().date()),
            "raw_max": str(raw.loc[raw["ccy"] == ccy, "obs_date"].max().date()),
            "latest_rate_pct": float(wide[ccy].iloc[-1]),
        }
        for ccy in sorted(BIS_AREA_MAP.values())
    }
    meta = {
        "url": BIS_URL,
        "http_status": int(resp.status_code),
        "bytes": int(len(resp.content)),
        "per_currency": summary,
    }
    return out, meta


def fetch_mt5_d1_and_specs() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Fetch D1 OHLCV (2013-06-01..2026-12-04) and live specs from MT5."""
    if not mt5.initialize():
        raise RuntimeError(f"MT5 initialization failed: {mt5.last_error()}")

    try:
        t0 = datetime(2013, 6, 1, tzinfo=timezone.utc)
        t1 = datetime(2026, 12, 5, tzinfo=timezone.utc)
        frames: List[pd.DataFrame] = []
        raw_specs: Dict[str, Any] = {}
        bids: Dict[str, float] = {}

        for sym, base, quote in G10_PAIRS:
            if not mt5.symbol_select(sym, True):
                raise RuntimeError(f"Failed to select symbol {sym}")
            info = mt5.symbol_info(sym)
            if info is None:
                raise RuntimeError(f"symbol_info returned None for {sym}")
            bids[sym] = float(info.bid)
            raw_specs[sym] = {
                "symbol": sym,
                "base": base,
                "quote": quote,
                "digits": int(info.digits),
                "point": float(info.point),
                "pip_size": float(info.point * 10.0),
                "spread_pts_live": int(info.spread),
                "spread_pips_live": float(info.spread * 0.1),
                "trade_contract_size": float(info.trade_contract_size),
                "swap_mode": int(info.swap_mode),
                "swap_long_pts": float(info.swap_long),
                "swap_short_pts": float(info.swap_short),
                "swap_rollover3days": int(info.swap_rollover3days),
                "bid_live": float(info.bid),
            }

            rates = mt5.copy_rates_range(sym, mt5.TIMEFRAME_D1, t0, t1)
            if rates is None or len(rates) == 0:
                raise RuntimeError(f"No D1 bars returned for {sym}")
            df = pd.DataFrame(rates)
            # MT5 copy_rates_range D1 stamps bar date at 00:00 server time (which IS fx_date)
            dt = pd.to_datetime(df["time"], unit="s", utc=True)
            df["fx_date"] = dt.dt.tz_localize(None).dt.normalize()
            df["fx_dow"] = df["fx_date"].dt.dayofweek
            df["symbol"] = sym
            df["spread_pts"] = df["spread"].astype(np.float64)
            df = df[["symbol", "fx_date", "fx_dow", "open", "high", "low", "close", "tick_volume", "spread_pts"]].copy()
            df = df[df["fx_date"] <= pd.Timestamp("2026-12-04")].copy()
            # Filter any anomalous zero/weekend bars if any (FX broker days are Mon..Fri 0..4)
            df = df[df["fx_dow"].isin([0, 1, 2, 3, 4])].copy()
            df = df.drop_duplicates(subset=["fx_date"]).sort_values("fx_date").reset_index(drop=True)

            assert (df[["open", "high", "low", "close"]] > 0).all().all(), f"Non-positive OHLC in {sym}"
            assert df["fx_date"].is_monotonic_increasing, f"Non-monotonic dates in {sym}"
            frames.append(df)

        # Compute exact annualized broker swap & vig vs current BIS rates
        for sym, base, quote in G10_PAIRS:
            sp = raw_specs[sym]
            q_usd = 1.0 if quote == "USD" else bids[f"USD{quote}"]
            b_usd = 1.0 if base == "USD" else bids[f"{base}USD"]
            notional_usd = sp["trade_contract_size"] * b_usd
            swL_usd_night = sp["swap_long_pts"] * sp["point"] * sp["trade_contract_size"] / q_usd
            swS_usd_night = sp["swap_short_pts"] * sp["point"] * sp["trade_contract_size"] / q_usd
            swL_ann = 365.0 * swL_usd_night / notional_usd * 100.0
            swS_ann = 365.0 * swS_usd_night / notional_usd * 100.0
            vig_ann = -0.5 * (swL_ann + swS_ann)
            sp["mt5_swap_long_ann_pct"] = float(swL_ann)
            sp["mt5_swap_short_ann_pct"] = float(swS_ann)
            sp["mt5_swap_vig_ann_pct"] = float(vig_ann)
            sp["mt5_imp_rate_diff_pct"] = float(0.5 * (swL_ann - swS_ann))
            sp["q_usd_live"] = float(q_usd)
            sp["b_usd_live"] = float(b_usd)

        ohlcv = pd.concat(frames, ignore_index=True).sort_values(["symbol", "fx_date"]).reset_index(drop=True)
        return ohlcv, raw_specs
    finally:
        mt5.shutdown()


def verify_overlap_with_usd_mr_cache(ohlcv: pd.DataFrame) -> Dict[str, Any]:
    """Cross-check EURUSD, GBPUSD, AUDUSD, USDCAD D1 bars against verified phase-1 cache."""
    checks: Dict[str, Any] = {}
    for sym in ["EURUSD", "GBPUSD", "AUDUSD", "USDCAD"]:
        p = USD_MR_DIR / f"{sym}_D1.parquet"
        if not p.exists():
            continue
        ref = pd.read_parquet(p)
        ref_t = pd.to_datetime(ref["time"], utc=True)
        ref["fx_date"] = (ref_t + pd.Timedelta(hours=3)).dt.tz_localize(None).dt.normalize()
        cur = ohlcv[ohlcv["symbol"] == sym][["fx_date", "close"]].rename(columns={"close": "close_mt5"})
        m = cur.merge(ref[["fx_date", "close"]].rename(columns={"close": "close_ref"}), on="fx_date", how="inner")
        diff = (m["close_mt5"] - m["close_ref"]).abs()
        checks[sym] = {
            "overlap_rows": int(len(m)),
            "median_abs_close_diff": float(diff.median()) if len(m) else 0.0,
            "p95_abs_close_diff": float(diff.quantile(0.95)) if len(m) else 0.0,
        }
    return checks


def build_causal_pair_features(
    ohlcv: pd.DataFrame,
    bis_df: pd.DataFrame,
    macro_df: pd.DataFrame,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    """
    Build unified 10-pair causal D1 feature panel.
    Truncating input OHLCV + BIS + macro at `end_date` (inclusive) guarantees bit-for-bit identical
    rows for all dates <= earlier cutoff.
    """
    cutoff = pd.Timestamp(end_date).normalize() if end_date is not None else None

    df_all = ohlcv.copy()
    bis_use = bis_df.copy()
    mac_use = macro_df.copy()

    if cutoff is not None:
        df_all = df_all[df_all["fx_date"] <= cutoff].copy()
        bis_use = bis_use[bis_use["avail_date"] <= cutoff].copy()
        # Macro avail_time must precede cutoff's close; conservative cutoff filter
        mac_cutoff = pd.Timestamp(cutoff).tz_localize("UTC") + pd.Timedelta(hours=22)
        mac_use = mac_use[mac_use["avail_time"] <= mac_cutoff].copy()

    bis_use = bis_use.sort_values("avail_date").reset_index(drop=True)
    mac_use = mac_use.sort_values("avail_time").reset_index(drop=True)

    # Align macro to each fx_date conservatively: require macro avail_time <= (fx_date 20:55 UTC),
    # which falls before ANY D1 FX broker close (21:00 UTC DST or 22:00 UTC winter).
    unique_dates = pd.DataFrame({"fx_date": np.sort(df_all["fx_date"].unique())})
    unique_dates["fx_date"] = pd.to_datetime(unique_dates["fx_date"]).astype("datetime64[ns]")
    unique_dates["fx_close_guard"] = (
        pd.to_datetime(unique_dates["fx_date"]).dt.tz_localize("UTC") + pd.Timedelta(hours=20, minutes=55)
    ).astype("datetime64[ns, UTC]")
    unique_dates = unique_dates.sort_values("fx_close_guard")

    bis_use["avail_date"] = pd.to_datetime(bis_use["avail_date"]).astype("datetime64[ns]")
    mac_use["avail_time"] = pd.to_datetime(mac_use["avail_time"], utc=True).astype("datetime64[ns, UTC]")
    df_all["fx_date"] = pd.to_datetime(df_all["fx_date"]).astype("datetime64[ns]")

    mac_cols = [c for c in ["macro_vix_level", "macro_vix_z5", "macro_vix_z20", "macro_credit_hyg_ief_z20", "macro_dxy_z20"] if c in mac_use.columns]
    mac_aligned = pd.merge_asof(
        unique_dates,
        mac_use[["avail_time"] + mac_cols].sort_values("avail_time"),
        left_on="fx_close_guard",
        right_on="avail_time",
        direction="backward",
        allow_exact_matches=True,
    )

    bis_ccys = sorted(BIS_AREA_MAP.values())
    bis_aligned = pd.merge_asof(
        unique_dates[["fx_date"]].sort_values("fx_date"),
        bis_use[["avail_date"] + bis_ccys].sort_values("avail_date"),
        left_on="fx_date",
        right_on="avail_date",
        direction="backward",
        allow_exact_matches=True,
    )

    pair_frames: List[pd.DataFrame] = []
    for sym, base, quote in G10_PAIRS:
        sub = df_all[df_all["symbol"] == sym].sort_values("fx_date").reset_index(drop=True).copy()
        c = sub["close"].to_numpy(dtype=np.float64, copy=True)
        h = sub["high"].to_numpy(dtype=np.float64, copy=True)
        l = sub["low"].to_numpy(dtype=np.float64, copy=True)
        o = sub["open"].to_numpy(dtype=np.float64, copy=True)

        prev_c = np.roll(c, 1)
        prev_c[0] = o[0]
        tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
        sub["tr"] = tr
        sub["atr14"] = pd.Series(tr).rolling(14, min_periods=14).mean().to_numpy(dtype=np.float64, copy=True)
        sub["ret_1d"] = pd.Series(c).pct_change(1).to_numpy(dtype=np.float64, copy=True)
        sub["log_ret_1d"] = np.log(c / prev_c)
        sub.loc[0, "log_ret_1d"] = np.nan

        # 20d realized annualized volatility (used for inverse-vol weighting)
        sub["vol20_ann"] = (
            pd.Series(sub["log_ret_1d"]).rolling(20, min_periods=20).std().to_numpy(dtype=np.float64, copy=True)
            * np.sqrt(252.0)
        )
        # Multi-horizon trend & overextension features (strictly <= bar t close)
        for k in [5, 10, 20, 60, 120]:
            sub[f"ret_{k}d"] = pd.Series(c).pct_change(k).to_numpy(dtype=np.float64, copy=True)

        sub["mom60_vol_adj"] = sub["ret_60d"] / np.maximum(sub["vol20_ann"] * np.sqrt(60.0 / 252.0), 1e-6)
        # 10d ATR-normalized move for overextension mean-reversion
        c_shift10 = pd.Series(c).shift(10).to_numpy(dtype=np.float64, copy=True)
        sub["move_10d_atr"] = (c - c_shift10) / np.maximum(sub["atr14"], 1e-9)
        sub["z20"] = (c - pd.Series(c).rolling(20).mean().to_numpy(dtype=np.float64, copy=True)) / np.maximum(
            pd.Series(c).rolling(20).std().to_numpy(dtype=np.float64, copy=True), 1e-9
        )
        # Merge causal BIS rates & Macro
        sub = sub.merge(bis_aligned[["fx_date"] + bis_ccys], on="fx_date", how="left")
        sub = sub.merge(mac_aligned[["fx_date"] + mac_cols], on="fx_date", how="left")

        sub["rate_base"] = sub[base].astype(np.float64)
        sub["rate_quote"] = sub[quote].astype(np.float64)
        sub["rate_diff_pct"] = sub["rate_base"] - sub["rate_quote"]
        # 60d rate-diff momentum (macro policy direction)
        sub["rate_diff_chg_60d"] = sub["rate_diff_pct"] - sub["rate_diff_pct"].shift(60)
        sub["base_ccy"] = base
        sub["quote_ccy"] = quote
        pair_frames.append(sub)

    panel = pd.concat(pair_frames, ignore_index=True).sort_values(["fx_date", "symbol"]).reset_index(drop=True)
    return panel


def run_causality_test(ohlcv: pd.DataFrame, bis_df: pd.DataFrame, macro_df: pd.DataFrame) -> Dict[str, Any]:
    """Verify exact 0.0 difference on <= 2023-06-30 when truncating at 2023-06-30 vs 2024-07-01."""
    p1 = build_causal_pair_features(ohlcv, bis_df, macro_df, end_date="2023-06-30")
    p2 = build_causal_pair_features(ohlcv, bis_df, macro_df, end_date="2024-07-01")
    p2_cut = p2[p2["fx_date"] <= pd.Timestamp("2023-06-30")].sort_values(["fx_date", "symbol"]).reset_index(drop=True)
    p1_s = p1.sort_values(["fx_date", "symbol"]).reset_index(drop=True)

    assert len(p1_s) == len(p2_cut), f"Row count mismatch: {len(p1_s)} vs {len(p2_cut)}"
    num_cols = p1_s.select_dtypes(include=[np.number]).columns.tolist()
    max_diff = 0.0
    worst_col = ""
    for col in num_cols:
        a = p1_s[col].to_numpy(dtype=np.float64, copy=True)
        b = p2_cut[col].to_numpy(dtype=np.float64, copy=True)
        # Check identical NaN masks
        nan_match = bool(np.array_equal(np.isnan(a), np.isnan(b)))
        if not nan_match:
            raise AssertionError(f"NaN mask mismatch in column {col}")
        m = ~np.isnan(a)
        d = float(np.max(np.abs(a[m] - b[m]))) if np.any(m) else 0.0
        if d > max_diff:
            max_diff = d
            worst_col = col

    # Also verify zero NaNs on >= 2014-01-01 across full build
    p_full = build_causal_pair_features(ohlcv, bis_df, macro_df, end_date=None)
    p_14 = p_full[p_full["fx_date"] >= pd.Timestamp("2014-01-01")]
    n_nan_14 = int(p_14[num_cols].isna().sum().sum())
    assert max_diff == 0.0, f"Causality leak detected: max_diff={max_diff} in {worst_col}"
    assert n_nan_14 == 0, f"Unexpected NaNs >= 2014-01-01: {n_nan_14}"
    return {
        "rows_2023_06_30": int(len(p1_s)),
        "numeric_cols_checked": int(len(num_cols)),
        "max_abs_diff": float(max_diff),
        "nans_post_2014_01_01": int(n_nan_14),
        "passed": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Phase 1 G10 D1 dataset & BIS policy rates")
    parser.add_argument("--test-causality", action="store_true", help="Run truncation causality test only")
    args = parser.parse_args()

    macro_path = USD_MR_DIR / "usd_macro_inventory_cot_2014_2026.parquet"
    macro_df = pd.read_parquet(macro_path)
    macro_df["avail_time"] = pd.to_datetime(macro_df["avail_time"], utc=True)

    if args.test_causality and (DATA_DIR / "g10_d1_ohlcv_2013_2026.parquet").exists():
        ohlcv = pd.read_parquet(DATA_DIR / "g10_d1_ohlcv_2013_2026.parquet")
        bis_df = pd.read_parquet(DATA_DIR / "bis_policy_rates_2013_2026.parquet")
        res = run_causality_test(ohlcv, bis_df, macro_df)
        print(json.dumps(res, indent=2))
        return

    print("=== Phase 1: Building 10-Pair G10 D1 Dataset + Official BIS Policy Rates ===")
    bis_df, bis_meta = fetch_bis_policy_rates()
    print(f"BIS WS_CBPOL downloaded: HTTP {bis_meta['http_status']} ({bis_meta['bytes']:,} bytes, 8/8 G10 currencies)")

    ohlcv, mt5_specs = fetch_mt5_d1_and_specs()
    overlap_checks = verify_overlap_with_usd_mr_cache(ohlcv)
    print("MT5 D1 bars fetched across all 10 pairs:", ohlcv.groupby("symbol")["fx_date"].agg(["count", "min", "max"]).to_string())

    panel = build_causal_pair_features(ohlcv, bis_df, macro_df, end_date=None)
    causality = run_causality_test(ohlcv, bis_df, macro_df)
    print(f"Causality Audit: {causality}")

    # Annotate MT5 specs with latest BIS rate differential & exact broker haircut
    latest_bis = bis_df.sort_values("obs_date").iloc[-1]
    for sym, base, quote in G10_PAIRS:
        sp = mt5_specs[sym]
        inst_diff = float(latest_bis[base] - latest_bis[quote])
        sp["bis_rate_base_pct"] = float(latest_bis[base])
        sp["bis_rate_quote_pct"] = float(latest_bis[quote])
        sp["bis_rate_diff_pct"] = inst_diff
        sp["broker_haircut_long_ann_pct"] = float(inst_diff - sp["mt5_swap_long_ann_pct"])
        sp["broker_haircut_short_ann_pct"] = float(-inst_diff - sp["mt5_swap_short_ann_pct"])

    ohlcv.to_parquet(DATA_DIR / "g10_d1_ohlcv_2013_2026.parquet", index=False)
    bis_df.to_parquet(DATA_DIR / "bis_policy_rates_2013_2026.parquet", index=False)
    panel.to_parquet(DATA_DIR / "g10_d1_panel_features.parquet", index=False)

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "pairs": PAIRS,
        "ohlcv_rows_total": int(len(ohlcv)),
        "per_pair_coverage": {
            sym: {
                "rows": int((ohlcv["symbol"] == sym).sum()),
                "start": str(ohlcv.loc[ohlcv["symbol"] == sym, "fx_date"].min().date()),
                "end": str(ohlcv.loc[ohlcv["symbol"] == sym, "fx_date"].max().date()),
                "rows_ge_2014": int(((ohlcv["symbol"] == sym) & (ohlcv["fx_date"] >= "2014-01-01")).sum()),
            }
            for sym in PAIRS
        },
        "overlap_vs_usd_mr_cache": overlap_checks,
        "bis_policy_rates": bis_meta,
        "mt5_broker_specs_and_swap_audit": mt5_specs,
        "causality_audit": causality,
    }
    with open(DATA_DIR / "dataset_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, allow_nan=False)
    print(f"Saved manifest & parquets to {DATA_DIR}")


if __name__ == "__main__":
    main()
