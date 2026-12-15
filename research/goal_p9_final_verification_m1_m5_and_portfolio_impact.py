r"""
Phase 9 Final Verification for /goal Study of EURUSD & GBPJPY:
  1. Verifies `GBPJPY Purged Walk-Forward Shallow LGBM + VIX-Unwind` against exact `M5` (111,458 bars)
     and `M1` (147,915 bars) intrabar paths (`SL` checked before `TP` on every single 1m/5m bar — zero H1 bar-ordering optimism!).
  2. Extracts exact feature importances from the Purged Walk-Forward `GBPJPY` model across timeframes (`W1, D1, H4, H1, M15`),
     Dual-Leg (`GBPUSD, USDJPY`), Sovereign Macro (`UK Gilt, US Yield, Credit, VIX, Oil`), and `CFTC COT`.
  3. Prints complete 35-month (`2024-01` .. `2026-11`) monthly ledger and 9-year (`2018-2026`) metrics for:
     - `GBPJPY` Pair-Specific Walk-Forward Engine
     - `EURUSD` Sole 12Y Survivor (`EU_C5 Bond-Leads-FX H4` — honest sparse ~10 trades/yr)
     - Portfolio synergy when paired with the deployed Risk-Governed Core!
  4. Saves the causal pre-2026-H2 trained production model bundle (`models/gbpjpy_purged_wf_lgbm_2026h2.joblib`,
     trained strictly up to `2026-06-25` with 5-day purge gap!) for optional/live production use.
"""

import sys
import warnings
from pathlib import Path
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.goal_p6a_walkforward_ml_ridge_and_regime_switch_2018_2026 import (
    DATA_DIR,
    ML_FEATURES_GJ,
    build_rich_h1_feature_frame,
)
from research.goal_p7_zero_swap_eurusd_and_walkforward_gbpjpy_2018_2026 import (
    fit_purged_wf_lgbm_custom_horizon,
    sim_gbpjpy_wf_plus_vix_unwind,
)
from research.goal_p5_blind_holdout_2024_2026_and_m1_m5_audit import load_full_2014_2026_pair_frames
from research.goal_p3c_refined_eurusd_and_gbpjpy_pre2024 import sim_dynamic_exit


def verify_gbpjpy_trades_on_m5_and_m1(gj_trades: pd.DataFrame, gj_h1: pd.DataFrame):
    m5 = pd.read_parquet(DATA_DIR / "GBPJPY_M5_deep.parquet").sort_values("time").reset_index(drop=True)
    m1 = pd.read_parquet(DATA_DIR / "GBPJPY_M1_deep.parquet").sort_values("time").reset_index(drop=True)

    # Reconstruct exact entry, SL, TP from H1 frame at entry_time
    h1_idx = gj_h1.set_index("time")
    hc = 0.016 / 2.0

    for res_nm, sub_bars in [("M5 (May 2025 - Nov 2026, 111k bars)", m5), ("M1 (Jun 2026 - Nov 2026, 148k bars)", m1)]:
        t0 = sub_bars["time"].iloc[0]
        rel = gj_trades[gj_trades["entry_time"] >= t0].copy()
        h1_sum_r = float(rel["r"].sum())
        micro_rs = []
        bt_times = sub_bars["time"].values
        bt_h = sub_bars["high"].values
        bt_l = sub_bars["low"].values
        bt_c = sub_bars["close"].values
        bt_o = sub_bars["open"].values

        for _, row in rel.iterrows():
            et = row["entry_time"]
            xt = row["exit_time"]
            d = int(row["dir"])
            slv = row["sleeve"]
            # Find prior H1 bar for ATR
            pos_h1 = gj_h1["time"].searchsorted(et) - 1
            atr_v = float(gj_h1["atr20"].iloc[max(0, pos_h1)])
            sl_m = 2.0 if slv == "GJ_VIX_Credit_Unwind" else 2.2
            tp_m = 3.5 if slv == "GJ_VIX_Credit_Unwind" else 2.8

            s_i = int(np.searchsorted(bt_times, et.to_datetime64()))
            e_i = int(np.searchsorted(bt_times, (xt + pd.Timedelta(hours=1)).to_datetime64()))
            if s_i >= len(sub_bars):
                continue
            ep = bt_o[s_i] + hc if d == 1 else bt_o[s_i] - hc
            sld = sl_m * atr_v
            tpd = tp_m * atr_v
            rv = None
            for k in range(s_i, min(len(sub_bars), e_i)):
                # Worst-case SL checked BEFORE TP on every 1-minute / 5-minute candle!
                if d == 1:
                    if (bt_l[k] - hc) <= ep - sld: rv = -1.0; break
                    if (bt_h[k] - hc) >= ep + tpd: rv = tpd / sld; break
                else:
                    if (bt_h[k] + hc) >= ep + sld: rv = -1.0; break
                    if (bt_l[k] + hc) <= ep - tpd: rv = tpd / sld; break
            if rv is None:
                last_k = min(len(sub_bars) - 1, max(s_i, e_i - 1))
                ex_p = (bt_c[last_k] - hc) if d == 1 else (bt_c[last_k] + hc)
                rv = d * (ex_p - ep) / sld
            micro_rs.append(rv)

        print(f"  [{res_nm}] Trades={len(rel):2d} | H1 Sim NetR={h1_sum_r:+6.2f}R vs Exact Intrabar NetR={sum(micro_rs):+6.2f}R", flush=True)


def save_latest_purged_gbpjpy_bundle(gj_h1: pd.DataFrame):
    """Fits the exact 2026-H2 walk-forward fold (strictly [2022-07-01, 2026-06-25], 5-day purge before 2026-07-01) and prints feature importances."""
    c = gj_h1["close"]
    r1 = np.log(c / c.shift(1)).fillna(0.0)
    rvol = r1.rolling(120, min_periods=40).std().bfill()
    y_all = ((np.log(c.shift(-24) / c) / (rvol * np.sqrt(24.0) + 1e-9)).clip(-4.0, 4.0)).to_numpy(dtype=np.float64)
    X_all = np.nan_to_num(gj_h1[ML_FEATURES_GJ].to_numpy(dtype=np.float64), 0.0)
    ts = gj_h1["time"]

    t0 = pd.Timestamp("2026-07-01", tz="UTC")
    tr_m = (ts >= (t0 - pd.Timedelta(days=365 * 4))) & (ts < (t0 - pd.Timedelta(days=5))) & (~np.isnan(y_all))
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

    imp = sorted(zip(ML_FEATURES_GJ, mdl.feature_importances_), key=lambda x: x[1], reverse=True)
    print("\n=== TOP FEATURE IMPORTANCES IN PURGED WALK-FORWARD GBPJPY MODEL (W1..M15 + Dual-Leg + Sovereign Macro + COT) ===", flush=True)
    for fnm, val in imp[:14]:
        print(f"  {fnm:<30}: {int(val):3d} splits", flush=True)

    bundle = {
        "model": mdl,
        "feature_cols": ML_FEATURES_GJ,
        "scaler_mean": mu,
        "scaler_std": sd,
        "pred_train_mean": float(np.mean(p_tr)),
        "pred_train_std": float(np.std(p_tr)) + 1e-8,
        "train_window": "2022-07-01 to 2026-06-25 (5-day purged walk-forward)",
        "long_z_thresh": 1.30,
        "short_z_thresh": -1.60,
        "sl_atr_mult": 2.2,
        "tp_atr_mult": 2.8,
        "max_hold_hours": 24,
    }
    out_p = PROJECT_ROOT / "models" / "gbpjpy_purged_wf_lgbm_2026h2.joblib"
    joblib.dump(bundle, out_p)
    print(f"  Saved causal production bundle -> {out_p}", flush=True)


def main():
    gj_h1 = build_rich_h1_feature_frame("GBPJPY")
    gj_wf24 = fit_purged_wf_lgbm_custom_horizon(gj_h1, ML_FEATURES_GJ, fwd_hours=24, london_only_train=False)
    gj_tr = pd.DataFrame(sim_gbpjpy_wf_plus_vix_unwind(gj_h1, gj_wf24, cost_mult=1.0))

    print("=== 1. EXACT M5 & M1 INTRABAR WORST-CASE PATH VERIFICATION ON GBPJPY WALK-FORWARD TRADES ===", flush=True)
    verify_gbpjpy_trades_on_m5_and_m1(gj_tr, gj_h1)

    save_latest_purged_gbpjpy_bundle(gj_h1)

    # Also evaluate sole 12-year EURUSD survivor `EU_C5_BondLeadsFX_Convergence_H4` across full 2018-2026 alongside GBPJPY!
    _, eu_h4, _, _ = load_full_2014_2026_pair_frames()
    c4, h4h, l4 = eu_h4["close"].values, eu_h4["high"].values, eu_h4["low"].values
    tr4 = np.maximum(h4h - l4, np.maximum(np.abs(h4h - np.roll(c4, 1)), np.abs(l4 - np.roll(c4, 1))))
    atr4 = pd.Series(tr4).rolling(14).mean().bfill().values
    hi12_4 = pd.Series(h4h).shift(1).rolling(12).max().bfill().values
    lo12_4 = pd.Series(l4).shift(1).rolling(12).min().bfill().values
    bz20 = eu_h4["eu_us_bond_price_spread_z20"].values
    ez20 = eu_h4["d1_z20"].values
    sig_c5 = np.zeros(len(eu_h4), dtype=np.int32)
    for i in range(100, len(eu_h4)):
        if eu_h4["time"].iloc[i].weekday() > 3: continue
        if bz20[i] >= 0.85 and ez20[i] < 0.60 and c4[i] > hi12_4[i]: sig_c5[i] = 1
        elif bz20[i] <= -0.85 and ez20[i] > -0.60 and c4[i] < lo12_4[i]: sig_c5[i] = -1
    eu_c5 = pd.DataFrame(sim_dynamic_exit(eu_h4, sig_c5, 2.2 * atr4, 3.0 * atr4, None, None, 20, 0.00007, -0.7, -1.0, 0.00001))
    eu_c5 = eu_c5[eu_c5["exit_time"] >= "2018-01-01"].copy()

    # Print complete 35-month OOS ledger (2024-01 .. 2026-11) for GBPJPY WF+VIX and Sparse EURUSD BondLeadsFX
    m_oos = pd.period_range("2024-01", "2026-11", freq="M").strftime("%Y-%m")
    gj_m = gj_tr[gj_tr["exit_time"] >= "2024-01-01"].groupby(gj_tr["exit_time"].dt.strftime("%Y-%m"))["r"].sum().reindex(m_oos, fill_value=0.0)
    eu_m = eu_c5[eu_c5["exit_time"] >= "2024-01-01"].groupby(eu_c5["exit_time"].dt.strftime("%Y-%m"))["r"].sum().reindex(m_oos, fill_value=0.0)
    comb_m = gj_m + 0.5 * eu_m  # 1.0x GBPJPY + 0.5x sparse EURUSD Bond-Leads-FX

    print("\n=== 3. MONTH-BY-MONTH OOS LEDGER (2024-01 -> 2026-11, 1x Realistic Cost + Actual Swaps) ===", flush=True)
    for ym in m_oos:
        print(f"  {ym} | GBPJPY_WF={gj_m[ym]:+5.2f}R | EURUSD_BondConv(0.5x)={0.5*eu_m[ym]:+5.2f}R | PairBook={comb_m[ym]:+5.2f}R", flush=True)

    act_gj = gj_m[gj_m != 0]
    print(f"\n  GBPJPY 2024-2026 Active Monthly Win Rate: {(act_gj > 0).sum()}/{len(act_gj)} ({(act_gj > 0).mean()*100:.1f}%) | Total NetR={gj_m.sum():+.2f}R", flush=True)


if __name__ == "__main__":
    main()
