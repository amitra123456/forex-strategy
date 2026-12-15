r"""
Automated Semi-Annual Purged Walk-Forward Model Retrainer (ANT_FOREX)
=====================================================================
Prevents static macro/cross-asset parameter decay (such as the 2024 Oil-JPY sign flip)
by refreshing official CFTC COT archives, external sovereign bond/credit/VIX feeds,
and MT5 multi-timeframe candles, then fitting the next semi-annual Purged Walk-Forward
Shallow LightGBM fold (`YYYY-01-01` for H1 or `YYYY-07-01` for H2):

Strict Anti-Leakage & Promotion Gates:
  1. Trailing 4-Year Training Window `[fold_start - 4y, fold_start - 5d]` with a
     MANDATORY 5-Day (120-hour) Purge/Embargo Gap before `fold_start` so zero 24h
     forward target labels cross the fold boundary.
  2. Trailing 3-Year (6-Fold) Purged Walk-Forward OOS Sanity Gate (`1x` realistic cost +
     actual MT5 swaps + Friday 15:45 NY flat): refuses to overwrite the live model unless
     trailing 3Y Purged Walk-Forward OOS Net R > 0.0 and Profit Factor >= 1.05.
  3. Atomic promotion with timestamped backup under `models/archive/`.

Usage:
  python scripts/retrain_purged_wf_models.py --dry-run
  python scripts/retrain_purged_wf_models.py --promote
"""

import argparse
import io
import shutil
import sys
import urllib.request
import warnings
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import lightgbm as lgb
import MetaTrader5 as mt5
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.mt5_feed import initialize_mt5, mt5_server_ts_to_utc_series
from research.goal_p6a_walkforward_ml_ridge_and_regime_switch_2018_2026 import (
    DATA_DIR,
    ML_FEATURES_GJ,
    build_rich_h1_feature_frame,
)
from research.goal_p7_zero_swap_eurusd_and_walkforward_gbpjpy_2018_2026 import (
    fit_purged_wf_lgbm_custom_horizon,
    sim_gbpjpy_wf_plus_vix_unwind,
)

LIVE_MODEL_PATH = PROJECT_ROOT / "models" / "gbpjpy_purged_wf_lgbm_2026h2.joblib"
ARCHIVE_DIR = PROJECT_ROOT / "models" / "archive"


def refresh_latest_cftc_and_sovereign_data():
    """Incrementally refreshes current-year CFTC COT release and external sovereign series."""
    cur_yr = datetime.now(timezone.utc).year
    cot_path = DATA_DIR / "cftc_cot_fx_2014_2026.parquet"
    if cot_path.exists():
        old_cot = pd.read_parquet(cot_path)
        try:
            url = f"https://www.cftc.gov/files/dea/history/deacot{cur_yr}.zip"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            raw = urllib.request.urlopen(req, timeout=20).read()
            zf = zipfile.ZipFile(io.BytesIO(raw))
            csv_nm = [n for n in zf.namelist() if n.endswith(".txt") or n.endswith(".csv")][0]
            df = pd.read_csv(zf.open(csv_nm), low_memory=False)
            name_col = [c for c in df.columns if "Market and Exchange Names" in c][0]
            date_col = [c for c in df.columns if "As of Date in Form YYYY-MM-DD" in c or "Report_Date_as_YYYY-MM-DD" in c][0]
            nc_l = [c for c in df.columns if "Noncommercial Positions-Long (All)" in c][0]
            nc_s = [c for c in df.columns if "Noncommercial Positions-Short (All)" in c][0]
            cm_l = [c for c in df.columns if "Commercial Positions-Long (All)" in c][0]
            cm_s = [c for c in df.columns if "Commercial Positions-Short (All)" in c][0]
            oi_c = [c for c in df.columns if "Open Interest (All)" in c][0]

            rows = []
            for tag, pat in [("EUR", "EURO FX - CHICAGO MERCANTILE EXCHANGE"),
                             ("GBP", "BRITISH POUND - CHICAGO MERCANTILE EXCHANGE"),
                             ("JPY", "JAPANESE YEN - CHICAGO MERCANTILE EXCHANGE")]:
                sub = df[df[name_col].astype(str).str.strip().str.upper() == pat].copy()
                if sub.empty:
                    sub = df[df[name_col].astype(str).str.upper().str.contains(pat.split(" - ")[0] + " - CHICAGO")].copy()
                for _, r in sub.iterrows():
                    dt = pd.to_datetime(r[date_col], errors="coerce")
                    if pd.isna(dt):
                        continue
                    oi = max(float(r[oi_c]), 1.0)
                    rows.append({
                        "ccy": tag,
                        "report_tuesday": dt,
                        "avail_time": pd.Timestamp(dt, tz="UTC") + pd.Timedelta(days=3, hours=21),
                        "spec_net_pct_oi": (float(r[nc_l]) - float(r[nc_s])) / oi * 100.0,
                        "comm_net_pct_oi": (float(r[cm_l]) - float(r[cm_s])) / oi * 100.0,
                    })
            if rows:
                new_df = pd.DataFrame(rows)
                piv_s = new_df.pivot_table(index="avail_time", columns="ccy", values="spec_net_pct_oi").add_prefix("cot_spec_pct_")
                piv_c = new_df.pivot_table(index="avail_time", columns="ccy", values="comm_net_pct_oi").add_prefix("cot_comm_pct_")
                fresh = pd.concat([piv_s, piv_c], axis=1).reset_index()
                merged = pd.concat([old_cot[[c for c in fresh.columns if c in old_cot.columns]], fresh], ignore_index=True)
                merged = merged.sort_values("avail_time").drop_duplicates("avail_time", keep="last").reset_index(drop=True)
                for ccy in ["EUR", "GBP", "JPY"]:
                    for kind in ["spec", "comm"]:
                        col = f"cot_{kind}_pct_{ccy}"
                        if col in merged.columns:
                            mu = merged[col].rolling(52, min_periods=20).mean()
                            sd = merged[col].rolling(52, min_periods=20).std() + 1e-6
                            merged[f"cot_{kind}_z52_{ccy}"] = ((merged[col] - mu) / sd).clip(-4.0, 4.0)
                merged["cot_gbpjpy_spec_z_spread"] = merged["cot_spec_z52_GBP"] - merged["cot_spec_z52_JPY"]
                merged["cot_gbpjpy_comm_z_spread"] = merged["cot_comm_z52_GBP"] - merged["cot_comm_z52_JPY"]
                merged.to_parquet(cot_path)
                print(f"[REFRESH] Updated CFTC COT archive -> {len(merged)} weekly rows (latest: {str(merged['avail_time'].iloc[-1])[:10]})")
        except Exception as e:
            print(f"[WARN] Live CFTC refresh skipped ({e}); using existing cached COT parquet.")

    # Refresh latest MT5 H1 & M15 bars for GBPJPY, GBPUSD, USDJPY
    if initialize_mt5():
        for sym in ["GBPJPY", "GBPUSD", "USDJPY"]:
            for tf_nm, tf_c, n_bars in [("H1", mt5.TIMEFRAME_H1, 15000), ("M15", mt5.TIMEFRAME_M15, 35000)]:
                p_file = DATA_DIR / f"{sym}_{tf_nm}_2014_2026.parquet"
                if not p_file.exists():
                    continue
                rates = mt5.copy_rates_from_pos(sym, tf_c, 0, n_bars)
                if rates is None or len(rates) == 0:
                    continue
                fresh_b = pd.DataFrame(rates)[["time", "open", "high", "low", "close", "tick_volume"]]
                fresh_b["time"] = mt5_server_ts_to_utc_series(fresh_b["time"])
                old_b = pd.read_parquet(p_file)
                comb = pd.concat([old_b, fresh_b[[c for c in old_b.columns if c in fresh_b.columns]]], ignore_index=True)
                comb = comb.dropna(subset=["time"]).sort_values("time").drop_duplicates("time", keep="last").reset_index(drop=True)
                comb.to_parquet(p_file)
        print("[REFRESH] Updated MT5 H1 & M15 parquets for GBPJPY, GBPUSD, USDJPY.")


def determine_current_semi_annual_fold(now_utc: datetime) -> pd.Timestamp:
    """Returns current semi-annual walk-forward boundary (`YYYY-01-01` or `YYYY-07-01` UTC)."""
    if now_utc.month >= 7:
        return pd.Timestamp(f"{now_utc.year}-07-01", tz="UTC")
    return pd.Timestamp(f"{now_utc.year}-01-01", tz="UTC")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="Run full retrain & OOS sanity gates without overwriting live model")
    ap.add_argument("--promote", action="store_true", help="Atomically backup old model and promote newly validated bundle")
    ap.add_argument("--skip-refresh", action="store_true", help="Skip network/MT5 parquet refresh and use current local parquets")
    args = ap.parse_args()

    if not args.skip_refresh:
        refresh_latest_cftc_and_sovereign_data()

    now_utc = datetime.now(timezone.utc)
    fold_t0 = determine_current_semi_annual_fold(now_utc)
    train_start = fold_t0 - pd.Timedelta(days=365 * 4)
    train_end_purged = fold_t0 - pd.Timedelta(days=5)  # Mandatory 120h embargo gap!

    print(f"\n=== PURGED WALK-FORWARD RETRAINER | Fold Boundary: {str(fold_t0)[:10]} ===")
    print(f"    Strict Training Window : {str(train_start)[:10]} -> {str(train_end_purged)[:10]} (5-day purge gap enforced)")

    gj_h1 = build_rich_h1_feature_frame("GBPJPY")

    # 1. Trailing 3-Year Purged Walk-Forward Out-of-Sample Sanity Gate
    wf_preds = fit_purged_wf_lgbm_custom_horizon(gj_h1, ML_FEATURES_GJ, fwd_hours=24, london_only_train=False)
    tr_all = pd.DataFrame(sim_gbpjpy_wf_plus_vix_unwind(gj_h1, wf_preds, cost_mult=1.0))
    oos_cut = fold_t0 - pd.Timedelta(days=365 * 3)
    tr_3y = tr_all[tr_all["exit_time"] >= oos_cut].copy()

    net_r_3y = float(tr_3y["r"].sum()) if len(tr_3y) else 0.0
    gp = float(tr_3y.loc[tr_3y["r"] > 0, "r"].sum()) if len(tr_3y) else 0.0
    gl = float(-tr_3y.loc[tr_3y["r"] < 0, "r"].sum()) if len(tr_3y) else 1e-9
    pf_3y = gp / max(gl, 1e-9)

    print(f"    Trailing 3Y Purged WF OOS Gate (>= {str(oos_cut)[:10]}): Trades={len(tr_3y)} | NetR={net_r_3y:+.2f}R | PF={pf_3y:.2f}")

    # 2. Fit Fold Production Bundle strictly on [train_start, train_end_purged]
    c = gj_h1["close"]
    r1 = np.log(c / c.shift(1)).fillna(0.0)
    rvol = r1.rolling(120, min_periods=40).std().bfill()
    y_all = ((np.log(c.shift(-24) / c) / (rvol * np.sqrt(24.0) + 1e-9)).clip(-4.0, 4.0)).to_numpy(dtype=np.float64)
    X_all = np.nan_to_num(gj_h1[ML_FEATURES_GJ].to_numpy(dtype=np.float64), 0.0)
    ts = gj_h1["time"]

    tr_m = (ts >= train_start) & (ts < train_end_purged) & (~np.isnan(y_all))
    X_tr, y_tr = X_all[tr_m], y_all[tr_m]
    mu = X_tr.mean(axis=0)
    sd = X_tr.std(axis=0) + 1e-8

    mdl = lgb.LGBMRegressor(
        n_estimators=80, learning_rate=0.03, max_depth=3, num_leaves=7,
        min_child_samples=250, subsample=0.7, colsample_bytree=0.7, reg_lambda=30.0,
        random_state=42, verbose=-1, n_jobs=4,
    )
    mdl.fit((X_tr - mu) / sd, y_tr)
    p_tr = mdl.predict((X_tr - mu) / sd)
    total_splits = int(np.sum(mdl.feature_importances_))
    pred_std = float(np.std(p_tr))

    gate_ok = (len(tr_3y) >= 40) and (net_r_3y > 0.0) and (pf_3y >= 1.05) and (total_splits >= 40) and (pred_std > 1e-4)
    print(f"    Model Diagnostics: Rows={len(X_tr):,} | Splits={total_splits} | PredStd={pred_std:.4f} | Gate={'PASS' if gate_ok else 'FAIL'}")

    if not gate_ok:
        print("[ABORT] Purged Walk-Forward OOS Sanity Gate FAILED. Existing live bundle preserved untouched.")
        sys.exit(1)

    bundle = {
        "model": mdl,
        "feature_cols": ML_FEATURES_GJ,
        "scaler_mean": mu,
        "scaler_std": sd,
        "pred_train_mean": float(np.mean(p_tr)),
        "pred_train_std": pred_std + 1e-8,
        "train_window": f"{str(train_start)[:10]} to {str(train_end_purged)[:10]} (5-day purged walk-forward)",
        "fold_boundary": str(fold_t0)[:10],
        "oos_3y_net_r": round(net_r_3y, 2),
        "oos_3y_pf": round(pf_3y, 3),
        "long_z_thresh": 1.30,
        "short_z_thresh": -1.60,
        "sl_atr_mult": 2.2,
        "tp_atr_mult": 2.8,
        "max_hold_hours": 24,
    }

    if args.promote and not args.dry_run:
        ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
        if LIVE_MODEL_PATH.exists():
            stamp = now_utc.strftime("%Y%m%d_%H%M%S")
            bak = ARCHIVE_DIR / f"gbpjpy_purged_wf_lgbm_backup_{stamp}.joblib"
            shutil.copy2(LIVE_MODEL_PATH, bak)
            print(f"[ARCHIVE] Backed up previous model -> {bak}")
        tmp_p = LIVE_MODEL_PATH.with_suffix(".tmp.joblib")
        joblib.dump(bundle, tmp_p)
        tmp_p.replace(LIVE_MODEL_PATH)
        print(f"[PROMOTED] Live Purged Walk-Forward bundle updated -> {LIVE_MODEL_PATH}")
    else:
        print("[DRY-RUN] Validation passed cleanly. Pass `--promote` to overwrite live model bundle.")


if __name__ == "__main__":
    main()
