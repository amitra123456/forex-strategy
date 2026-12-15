r"""
Inspects exact training split metadata for EEI bundles and Centurion models,
and evaluates Centurion + M1_M3 + EEI on strictly post-freeze forward MT5 bars (>= 2026-10-24).
"""

import glob
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import MetaTrader5 as mt5

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.mt5_feed import initialize_mt5, mt5_server_ts_to_utc_series
from research.new_100pips_system.atr_adaptive_engine import engineer_features


def main():
    print("=== 1. EEI BUNDLE METADATA ===")
    for p in sorted(glob.glob(str(PROJECT_ROOT / "models" / "*early_detection*.joblib"))):
        fp = Path(p)
        mtime = datetime.fromtimestamp(fp.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%d")
        b = joblib.load(fp)
        info = {k: v for k, v in b.items() if k not in ("model", "feature_cols", "dir_sensitive_cols")}
        print(f"  {fp.name:48s} | mtime={mtime} | meta_keys={list(info.keys())}")
        for k in ("train_split", "oos_start", "train_end", "metrics", "oos_metrics", "option_2_geometry", "target_parameters"):
            if k in info:
                print(f"    {k}: {info[k]}")

    print("\n=== 2. CENTURION POST-FREEZE FORWARD TEST (>= 2026-10-24 to 2026-11-17) ===")
    if not initialize_mt5():
        return

    cmeta = json.load(open(PROJECT_ROOT / "trading" / "centurion_models" / "centurion_metadata.json", "r", encoding="utf-8"))
    cutoff_utc = pd.Timestamp("2026-10-24 00:00:00", tz="UTC")

    cent_1x, cent_2x = [], []
    for sym, cfg in cmeta.items():
        mt5.symbol_select(sym, True)
        rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_M15, 0, 2500)
        if rates is None or len(rates) < 400:
            continue
        df = pd.DataFrame(rates)
        df["time"] = mt5_server_ts_to_utc_series(df["time"])
        df = df.sort_values("time").reset_index(drop=True)

        m_l = joblib.load(PROJECT_ROOT / "trading" / "centurion_models" / f"{sym}_long.joblib")
        m_s = joblib.load(PROJECT_ROOT / "trading" / "centurion_models" / f"{sym}_short.joblib")

        X_df = engineer_features(df, sym)
        p_l = m_l.predict_proba(X_df.values)[:, 1]
        p_s = m_s.predict_proba(X_df.values)[:, 1]

        closes = df["close"].to_numpy()
        opens = df["open"].to_numpy()
        highs = df["high"].to_numpy()
        lows = df["low"].to_numpy()
        ema200 = pd.Series(closes).ewm(span=200, adjust=False).mean().to_numpy()
        ema9 = pd.Series(closes).ewm(span=9, adjust=False).mean().to_numpy()
        ema21 = pd.Series(closes).ewm(span=21, adjust=False).mean().to_numpy()

        th_l, th_s = cfg["threshold_long"], cfg["threshold_short"]
        pip_m = cfg["pip_mult"]
        tp_d = cfg["tp_pips"] / pip_m
        sl_d = cfg["sl_pips"] / pip_m
        spr_d = cfg["spread_pips"] / pip_m

        l_sig = (p_l >= th_l) & (p_l > p_s + 0.02) & (closes > ema200) & (ema9 > ema21)
        s_sig = (p_s >= th_s) & (p_s > p_l + 0.02) & (closes < ema200) & (ema9 < ema21)

        next_free = 250
        n = len(df)
        sym_tr = 0
        for t in range(250, n - 34):
            if df["time"].iloc[t] < cutoff_utc or t < next_free:
                continue
            if not (l_sig[t] or s_sig[t]):
                continue
            d = 1 if l_sig[t] else -1
            ep = opens[t + 1]
            cost_r = spr_d / sl_d
            gr = None
            exit_b = t + 33
            if d == 1:
                for k in range(t + 1, min(n, t + 33)):
                    if lows[k] <= ep - sl_d:
                        gr = -1.0; exit_b = k + 1; break
                    if highs[k] >= ep + tp_d:
                        gr = tp_d / sl_d; exit_b = k + 1; break
                if gr is None:
                    gr = (closes[min(n - 1, t + 32)] - ep) / sl_d
            else:
                for k in range(t + 1, min(n, t + 33)):
                    if highs[k] >= ep + sl_d:
                        gr = -1.0; exit_b = k + 1; break
                    if lows[k] <= ep - tp_d:
                        gr = tp_d / sl_d; exit_b = k + 1; break
                if gr is None:
                    gr = (ep - closes[min(n - 1, t + 32)]) / sl_d
            cent_1x.append(gr - cost_r)
            cent_2x.append(gr - 2.0 * cost_r)
            next_free = exit_b
            sym_tr += 1
        print(f"  {sym:8s}: {sym_tr:3d} signals post-2026-10-24")

    if cent_1x:
        a1, a2 = np.array(cent_1x), np.array(cent_2x)
        pf1 = a1[a1 > 0].sum() / abs(a1[a1 <= 0].sum()) if np.any(a1 <= 0) else 99.0
        print(f"  CENTURION TOTAL: N={len(a1)} | WR(1x)={100*np.mean(a1>0):.1f}% | PF(1x)={pf1:.2f} | AvgR(1x)={a1.mean():+.4f} | TotR(1x)={a1.sum():+.2f} | TotR(2x)={a2.sum():+.2f}")
    else:
        print("  CENTURION TOTAL: 0 signals post-2026-10-24")


if __name__ == "__main__":
    main()
