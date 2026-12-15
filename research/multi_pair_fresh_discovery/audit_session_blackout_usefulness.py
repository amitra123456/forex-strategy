"""
Empirical Audit: Usefulness of Session Blackout Periods Under New Production Models
==================================================================================
Strictly Data-Driven Analysis across EURUSD, GBPUSD, GBPJPY, USDCAD:
1. Compares Current Restricted Session Window vs Blocked/Off-Session Hours vs 24H.
2. Evaluates full trade logs, Win Rate, Profit Factor, Net Pips, Max Drawdown.
3. Computes 24-hour UTC hourly attribution matrix for every pair.
"""

import sys
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.simulation_engine import run_forex_simulation

PAIRS = ["EURUSD", "GBPUSD", "GBPJPY", "USDCAD"]

# Exact session windows from trading/dual_config.json and trading/market_hours.py
PAIR_SETTINGS = {
    "EURUSD": {
        "current_session": [(8, 16)],  # 08:00 - 16:00 UTC
        "blocked_session": [(0, 8), (16, 24)],  # Off-session hours
        "sl_atr": 2.6, "tp_atr": 1.5, "hold": 16, "spread": 1.0, "long_th": 0.60, "short_th": 0.40,
        "alt_long_th": 0.56, "alt_short_th": 0.44
    },
    "GBPUSD": {
        "current_session": [(9, 15)],  # 09:00 - 15:00 UTC
        "blocked_session": [(0, 9), (15, 24)],  # Off-session hours
        "sl_atr": 2.8, "tp_atr": 1.5, "hold": 18, "spread": 1.0, "long_th": 0.60, "short_th": 0.40,
        "alt_long_th": 0.56, "alt_short_th": 0.44
    },
    "GBPJPY": {
        "current_session": [(7, 17)],  # 07:00 - 17:00 UTC
        "blocked_session": [(0, 7), (17, 24)],  # Off-session hours
        "sl_atr": 2.8, "tp_atr": 1.5, "hold": 18, "spread": 1.0, "long_th": 0.60, "short_th": 0.40,
        "alt_long_th": 0.54, "alt_short_th": 0.46
    },
    "USDCAD": {
        "current_session": [(12, 17)],  # 12:00 - 17:00 UTC
        "blocked_session": [(0, 12), (17, 24)],  # Off-session hours
        "sl_atr": 2.8, "tp_atr": 1.6, "hold": 18, "spread": 1.0, "long_th": 0.60, "short_th": 0.40,
        "alt_long_th": 0.56, "alt_short_th": 0.44
    },
}

def run_audit():
    results = {}

    for sym in PAIRS:
        cfg = PAIR_SETTINGS[sym]
        df_path = PROJECT_ROOT / "data" / "historical" / f"{sym}_M15.parquet"
        model_path = PROJECT_ROOT / "models" / f"lgbm_m1_{sym.lower()}_11pillar_research.joblib"

        raw = pd.read_parquet(df_path)
        raw["time"] = pd.to_datetime(raw["time"], utc=True)

        m1_pay = joblib.load(model_path)
        wf_tbl = m1_pay["wf_table"].copy()
        wf_tbl["time"] = pd.to_datetime(wf_tbl["time_dt"], utc=True)

        merged = pd.merge(raw, wf_tbl[["time", "wf_prob"]], on="time", how="inner")
        merged = merged.sort_values("time").reset_index(drop=True)
        prob_arr = merged["wf_prob"].values

        # 1. Simulate 24H Full Trade Log to get granular trade-by-trade timestamp data
        tdf_24, eq_24, met_24 = run_forex_simulation(
            merged, sym, target_mode="ATR Multipliers",
            sl_atr_mult=cfg["sl_atr"], tp_atr_mult=cfg["tp_atr"], max_hold_bars=cfg["hold"],
            long_thresh=cfg["long_th"], short_thresh=cfg["short_th"], enable_breakeven=False,
            spread_pips=cfg["spread"], session_allowed=[(0, 24)], ml_probs_custom=prob_arr
        )

        # 2. Simulate Current Restricted Session
        tdf_cur, eq_cur, met_cur = run_forex_simulation(
            merged, sym, target_mode="ATR Multipliers",
            sl_atr_mult=cfg["sl_atr"], tp_atr_mult=cfg["tp_atr"], max_hold_bars=cfg["hold"],
            long_thresh=cfg["long_th"], short_thresh=cfg["short_th"], enable_breakeven=False,
            spread_pips=cfg["spread"], session_allowed=cfg["current_session"], ml_probs_custom=prob_arr
        )

        # 3. Simulate Off-Session Hours Only
        tdf_off, eq_off, met_off = run_forex_simulation(
            merged, sym, target_mode="ATR Multipliers",
            sl_atr_mult=cfg["sl_atr"], tp_atr_mult=cfg["tp_atr"], max_hold_bars=cfg["hold"],
            long_thresh=cfg["long_th"], short_thresh=cfg["short_th"], enable_breakeven=False,
            spread_pips=cfg["spread"], session_allowed=cfg["blocked_session"], ml_probs_custom=prob_arr
        )

        # 4. Hourly Attribution breakdown (0 - 23 UTC) from the 24H trade log
        tdf_24["entry_dt"] = pd.to_datetime(tdf_24["entry_time"], utc=True)
        tdf_24["entry_hour_utc"] = tdf_24["entry_dt"].dt.hour
        tdf_24["is_win"] = (tdf_24["pips"] > 0).astype(int)

        hourly_stats = []
        for h in range(24):
            sub = tdf_24[tdf_24["entry_hour_utc"] == h]
            n = len(sub)
            if n > 0:
                w = int(sub["is_win"].sum())
                l = n - w
                wr = float(w / n * 100.0)
                net_p = float(sub["pips"].sum())
                gross_w = float(sub[sub["pips"] > 0]["pips"].sum())
                gross_l = abs(float(sub[sub["pips"] < 0]["pips"].sum()))
                pf = float(gross_w / gross_l) if gross_l > 0 else (99.0 if gross_w > 0 else 0.0)
                avg_pip = float(net_p / n)
            else:
                w, l, wr, net_p, pf, avg_pip = 0, 0, 0.0, 0.0, 0.0, 0.0

            # Check if hour is in current session
            is_in_cur = any(start <= h < end for start, end in cfg["current_session"])

            hourly_stats.append({
                "hour_utc": h,
                "in_current_session": is_in_cur,
                "trades": n,
                "wins": w,
                "losses": l,
                "win_rate": wr,
                "net_pips": net_p,
                "profit_factor": pf,
                "avg_pip_per_trade": avg_pip
            })

        results[sym] = {
            "current_session": met_cur,
            "off_session": met_off,
            "unlocked_24h": met_24,
            "hourly_breakdown": hourly_stats
        }

    return results

if __name__ == "__main__":
    res = run_audit()
    out_file = PROJECT_ROOT / "research" / "multi_pair_fresh_discovery" / "session_blackout_audit_results.json"
    out_file.write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    print(f"Audit completed successfully. Results saved to {out_file}")
