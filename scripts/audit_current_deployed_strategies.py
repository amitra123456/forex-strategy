r"""
Fact-checks all currently deployed strategy families in ANT_FOREX:
1. Active vs Disabled status in dual_config.json + Centurion metadata
2. Model artifact file dates & embedded training metadata (checking lookahead / training cutoff)
3. Full live MT5 closed-trade performance broken down by Strategy Family (M1_M3, SM1, SNIPER, EEI, VACUUM, CENTURION)
"""

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import MetaTrader5 as mt5

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.mt5_feed import initialize_mt5, mt5_ts_to_utc_epoch
from trading.bot_manager import get_engine_family


def main():
    # 1. Config inventory
    with open(PROJECT_ROOT / "trading" / "dual_config.json", "r", encoding="utf-8") as f:
        dcfg = json.load(f)

    print("=== 1. DEPLOYED CONFIG INVENTORY (dual_config.json) ===")
    fam_enabled = {"M1_M3": [], "M15_SNIPER": [], "SM1": [], "EEI": [], "VACUUM": []}
    for sym, scfg in dcfg.items():
        if not isinstance(scfg, dict):
            continue
        if scfg.get("M1_M3", {}).get("ENABLED", scfg.get("M1_M3", {}).get("M1_ACTIVE", False)):
            fam_enabled["M1_M3"].append(f"{sym}({scfg['M1_M3'].get('RISK_PCT', 1.0)}%)")
        if scfg.get("M15_SNIPER", {}).get("ENABLED", False):
            fam_enabled["M15_SNIPER"].append(sym)
        for sm_key in ("SM1", "SM1_SM3", "SM1_SWING"):
            if sm_key in scfg and scfg[sm_key].get("ENABLED", scfg[sm_key].get("SM1_ACTIVE", False)):
                fam_enabled["SM1"].append(sym)
        for eei_key in ("EEI_EARLY_IGNITION", "EEI"):
            if eei_key in scfg and scfg[eei_key].get("ENABLED", False):
                fam_enabled["EEI"].append(sym)
        for vac_key in ("LIQUIDITY_VACUUM", "POST_FIX_VACUUM"):
            if vac_key in scfg and scfg[vac_key].get("ENABLED", False):
                fam_enabled["VACUUM"].append(sym)

    for k, v in fam_enabled.items():
        print(f"  {k:12s}: {len(v)} pairs enabled -> {', '.join(v) if v else 'NONE'}")

    cent_meta_path = PROJECT_ROOT / "trading" / "centurion_models" / "centurion_metadata.json"
    if cent_meta_path.exists():
        cmeta = json.load(open(cent_meta_path, "r", encoding="utf-8"))
        print(f"  {'CENTURION':12s}: {len(cmeta)} pairs enabled -> {', '.join(cmeta.keys())}")
        for sym, m in list(cmeta.items())[:2]:
            print(f"    Centurion sample meta ({sym}): { {k: m[k] for k in m if k != 'features'} }")

    # 2. Check model file mtimes & training scripts for EEI / SM1 / Sniper / Centurion / M1_M3
    print("\n=== 2. MODEL ARTIFACT DATES & METADATA ===")
    sample_files = [
        "models/lgbm_eurusd_m15.joblib",
        "models/lgbm_model3_eurusd_m15.joblib",
        "models/live/EURUSD_MTF_models.joblib",
        "models/live/USDJPY_SM1_LONG.pkl",
        "trading/centurion_models/EURUSD_long.joblib",
    ]
    # Also find any EEI model files
    for p in sorted((PROJECT_ROOT / "models").rglob("*eei*"))[:3]:
        sample_files.append(str(p.relative_to(PROJECT_ROOT)))
    for p in sorted((PROJECT_ROOT / "trading").rglob("*eei*.joblib"))[:3]:
        sample_files.append(str(p.relative_to(PROJECT_ROOT)))

    for rel in sample_files:
        fp = PROJECT_ROOT / rel
        if fp.exists():
            mtime = datetime.fromtimestamp(fp.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%d")
            extra = ""
            try:
                obj = joblib.load(fp)
                if isinstance(obj, dict):
                    keys = [k for k in obj.keys() if k not in ("model", "clf_d1", "clf_h4", "clf_h1", "clf_m15")]
                    extra = f"dict keys={keys[:6]}"
                    for k in ("train_end", "cutoff", "trained_at", "date", "oos_start"):
                        if k in obj:
                            extra += f" {k}={obj[k]}"
            except Exception:
                pass
            print(f"  {rel:48s} | mtime={mtime} | {extra}")

    # 3. Full MT5 Account Closed Deal History by Strategy Family
    if initialize_mt5():
        deals = mt5.history_deals_get(0, int(datetime.now(timezone.utc).timestamp()) + 86400) or []
        by_pos = {}
        for d in deals:
            if d.position_id:
                by_pos.setdefault(d.position_id, []).append(d)

        fam_trades = {}
        first_dt, last_dt = None, None
        for pid, dlist in by_pos.items():
            ins = [d for d in dlist if d.entry == mt5.DEAL_ENTRY_IN]
            outs = [d for d in dlist if d.entry in (mt5.DEAL_ENTRY_OUT, mt5.DEAL_ENTRY_OUT_BY)]
            if not ins or not outs:
                continue
            d_in = min(ins, key=lambda x: x.time)
            dt_open = datetime.fromtimestamp(mt5_ts_to_utc_epoch(d_in.time), tz=timezone.utc)
            if first_dt is None or dt_open < first_dt:
                first_dt = dt_open
            if last_dt is None or dt_open > last_dt:
                last_dt = dt_open
            fam = get_engine_family(d_in.magic)
            pnl = sum(d.profit + d.commission + d.swap + getattr(d, "fee", 0.0) for d in dlist)
            fam_trades.setdefault(fam, []).append((dt_open, d_in.symbol, pnl))

        print(f"\n=== 3. FULL MT5 ACCOUNT LIVE TRADE HISTORY ({first_dt} to {last_dt}) ===")
        print(f"{'Family':14s} | {'Trades':>6s} | {'Wins':>5s} | {'WR%':>6s} | {'PF':>6s} | {'Avg Trade ($)':>14s} | {'Total Net ($)':>14s}")
        print("-" * 82)
        all_pnls = []
        for fam in sorted(fam_trades.keys()):
            pnls = np.array([x[2] for x in fam_trades[fam]])
            all_pnls.extend(pnls.tolist())
            wins = pnls[pnls > 0]
            losses = pnls[pnls <= 0]
            pf = wins.sum() / abs(losses.sum()) if abs(losses.sum()) > 0 else float("inf")
            print(
                f"{fam:14s} | {len(pnls):6d} | {len(wins):5d} | {100.0*len(wins)/len(pnls):5.1f}% | "
                f"{pf:6.2f} | {pnls.mean():+14.2f} | {pnls.sum():+14.2f}"
            )
        if all_pnls:
            ap = np.array(all_pnls)
            w = ap[ap > 0].sum()
            l = abs(ap[ap <= 0].sum())
            print("-" * 82)
            print(f"{'TOTAL':14s} | {len(ap):6d} | {int(np.sum(ap>0)):5d} | {100.0*np.mean(ap>0):5.1f}% | {w/l if l>0 else 0:6.2f} | {ap.mean():+14.2f} | {ap.sum():+14.2f}")


if __name__ == "__main__":
    main()
