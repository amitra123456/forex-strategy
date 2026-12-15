r"""
Applies Item 1 & Item 2 configuration updates:
1. Disables all negative-expectancy M15 churn engines (M1_M3, SM1, SM1_SM3, M15_SNIPER, LIQUIDITY_VACUUM, ASIAN_SCALPER)
   and the 7 FX EEI bundles that failed the zero-leakage 2x-spread 2022-2026 OOS test.
2. Keeps ONLY verified zero-leakage XAUUSD EEI enabled (1.0% risk, M1_EDGE_CUTOFF=0.0, ENABLE_H1_FILTER=False,
   gated by causal H4 EMA50 alignment).
3. Creates trading/cross_asset_config.json for Engine 2 (Cross-Asset 80h H1 Breakout + 20d/60d Trend + Live MT5 Swap Gate).
"""

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DUAL_CFG_PATH = PROJECT_ROOT / "trading" / "dual_config.json"
CROSS_CFG_PATH = PROJECT_ROOT / "trading" / "cross_asset_config.json"


def main():
    with open(DUAL_CFG_PATH, "r", encoding="utf-8") as f:
        dcfg = json.load(f)

    for sym, scfg in dcfg.items():
        if not isinstance(scfg, dict):
            continue
        # Top-level legacy flags if present
        if "M1_ACTIVE" in scfg:
            scfg["M1_ACTIVE"] = False
        if "SM1_ACTIVE" in scfg:
            scfg["SM1_ACTIVE"] = False

        for eng_key, ecfg in scfg.items():
            if not isinstance(ecfg, dict):
                continue
            if eng_key in ("M1_M3", "SM1", "SM1_SM3", "M15_SNIPER", "LIQUIDITY_VACUUM", "ASIAN_SCALPER"):
                ecfg["ENABLED"] = False
                if "M1_ACTIVE" in ecfg:
                    ecfg["M1_ACTIVE"] = False
                if "SM1_ACTIVE" in ecfg:
                    ecfg["SM1_ACTIVE"] = False
            elif eng_key == "EEI_EARLY_IGNITION":
                if sym == "XAUUSD":
                    ecfg["ENABLED"] = True
                    ecfg["RISK_PCT"] = 1.0
                    ecfg["M1_EDGE_CUTOFF"] = 0.0
                    ecfg["ENABLE_H1_FILTER"] = False
                else:
                    ecfg["ENABLED"] = False

    with open(DUAL_CFG_PATH, "w", encoding="utf-8") as f:
        json.dump(dcfg, f, indent=2)
    print(f"Updated {DUAL_CFG_PATH} cleanly.")

    cross_cfg = {
        "ENGINE_NAME": "CROSS_ASSET_80H_DONCHIAN_TREND",
        "ENABLED": True,
        "MAGIC_BASE": 777880,
        "RISK_PCT_PER_TRADE": 1.0,
        "MAX_CONCURRENT_POSITIONS": 5,
        "MAX_TOTAL_MARGIN_FRAC": 0.60,
        "ETF_MAX_NOTIONAL_FRAC": 0.18,
        "TREND_Z_THRESH": 0.30,
        "SL_ATR_MULT": 2.5,
        "TRAIL_ATR_MULT": 4.0,
        "SWAP_VETO_MIN_R_PER_NIGHT": -0.020,
        "SWAP_OVERRIDE_EXTREME_TREND_Z": 1.25,
        "CARRY_PRIORITY_WEIGHT": 15.0,
        "BREAKEVEN_PROTECTION": "PERMANENTLY_DISABLED_BY_DESIGN",
        "ASSETS": {
            "XAUUSD": {"enabled": True, "class": "24H", "group": "METAL", "group_max": 2, "chan_bars": 80, "atr_bars": 20, "m20_bars": 480, "m60_bars": 1440},
            "XAUEUR": {"enabled": True, "class": "24H", "group": "METAL", "group_max": 2, "chan_bars": 80, "atr_bars": 20, "m20_bars": 480, "m60_bars": 1440},
            "USDJPY": {"enabled": True, "class": "24H", "group": "JPY",   "group_max": 2, "chan_bars": 80, "atr_bars": 20, "m20_bars": 480, "m60_bars": 1440},
            "EURJPY": {"enabled": True, "class": "24H", "group": "JPY",   "group_max": 2, "chan_bars": 80, "atr_bars": 20, "m20_bars": 480, "m60_bars": 1440},
            "GBPJPY": {"enabled": True, "class": "24H", "group": "JPY",   "group_max": 2, "chan_bars": 80, "atr_bars": 20, "m20_bars": 480, "m60_bars": 1440},
            "AUDJPY": {"enabled": True, "class": "24H", "group": "JPY",   "group_max": 2, "chan_bars": 80, "atr_bars": 20, "m20_bars": 480, "m60_bars": 1440},
            "IVV":    {"enabled": True, "class": "ETF", "group": "EQUITY","group_max": 2, "chan_bars": 24, "atr_bars": 14, "m20_bars": 140, "m60_bars": 420},
            "XLK":    {"enabled": True, "class": "ETF", "group": "EQUITY","group_max": 2, "chan_bars": 24, "atr_bars": 14, "m20_bars": 140, "m60_bars": 420},
            "TLT":    {"enabled": True, "class": "ETF", "group": "RATES", "group_max": 1, "chan_bars": 24, "atr_bars": 14, "m20_bars": 140, "m60_bars": 420},
            "USO":    {"enabled": True, "class": "ETF", "group": "COMMOD","group_max": 1, "chan_bars": 24, "atr_bars": 14, "m20_bars": 140, "m60_bars": 420}
        }
    }
    with open(CROSS_CFG_PATH, "w", encoding="utf-8") as f:
        json.dump(cross_cfg, f, indent=2)
    print(f"Created {CROSS_CFG_PATH} cleanly.")


if __name__ == "__main__":
    main()
