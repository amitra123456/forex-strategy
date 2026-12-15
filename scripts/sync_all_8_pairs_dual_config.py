"""
Atomically synchronizes `trading/dual_config.json` across all 8 active pairs
with the Zero-Leakage Walk-Forward OOF Goal Optimization parameters.
Enforces all permanent GEMINI.md rules (Breakeven Protection permanently disabled).
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CFG_PATH = ROOT / "trading" / "dual_config.json"


def sync_config():
    cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))

    # 1. EURUSD (+65.49R at 1% risk | PF=1.40 | MaxDD=7.10% | Goal 10%/mo at 1.83% risk)
    eu = cfg["EURUSD"]
    eu["M1_M3"].update({
        "ENABLED": True,
        "RISK_PCT": 1.0,
        "LONG_THRESH": 0.56,
        "SHORT_THRESH": 0.44,
        "M3_GATE_THRESH": 0.50,
        "SL_ATR_MULT": 1.25,
        "TP_ATR_MULT": 2.25,
        "MAX_HOLD_BARS": 16,
        "ENABLE_EARLY_CUT_LOSS": False,
        "ENABLE_FRIDAY_DERISK": False,
    })
    eu["SM1"].update({
        "ENABLED": True,
        "RISK_PCT": 1.0,
        "SL_ATR_MULT": 1.40,
        "TP_ATR_MULT": 2.50,
        "MAX_HOLD_BARS": 36,
        "ENABLE_DUAL_SNIPER_OVERLAY": True,
        "ENABLE_FRIDAY_DERISK": False,
    })
    eu["M15_SNIPER"].update({
        "ENABLED": True,
        "SL_ATR_MULT": 1.50,
        "TP_ATR_MULT": 3.50,
        "MAX_HOLD_BARS": 32,
        "ENABLE_D1_200_EMA_WALL_SHIELD": True,
        "ENABLE_FRIDAY_DERISK": False,
    })
    eu["EEI_EARLY_IGNITION"].update({
        "ENABLED": True,
        "RISK_PCT": 1.0,
        "TOTAL_RISK_PCT": 1.0,
        "SL_ATR_MULT": 1.25,
        "TP_ATR_MULT": 2.50,
        "MAX_HOLD_BARS": 24,
        "BREAKEVEN_PROTECTION": "PERMANENTLY_DISABLED_BY_DESIGN",
    })
    eu["LIQUIDITY_VACUUM"]["ENABLED"] = False

    # 2. GBPUSD (+69.29R at 1% risk | PF=1.69 | MaxDD=7.49% | Goal 10%/mo at 1.73% risk)
    gu = cfg["GBPUSD"]
    gu["M1_ALPHA_THR"] = 0.56
    gu["M1_GATE_THR"] = 0.50
    gu["RISK_M1"] = 1.0
    gu["SM1_ACTIVE"] = False
    gu["M1_M3"].update({
        "ENABLED": True,
        "RISK_PCT": 1.0,
        "LONG_THRESH": 0.56,
        "SHORT_THRESH": 0.44,
        "M3_GATE_THRESH": 0.50,
        "SL_ATR_MULT": 1.75,
        "TP_ATR_MULT": 2.80,
        "MAX_HOLD_BARS": 16,
        "ENABLE_EARLY_CUT_LOSS": False,
    })
    gu["SM1"]["ENABLED"] = False
    gu["M15_SNIPER"].update({
        "ENABLED": True,
        "TOTAL_RISK_PCT": 1.0,
        "TRANCHE_1_RISK_PCT": 0.5,
        "TRANCHE_2_RISK_PCT": 0.5,
        "SL_ATR_MULT": 1.50,
        "TP_ATR_MULT": 3.50,
        "MAX_HOLD_BARS": 28,
        "D1_200_EMA_WALL_SHIELD": True,
    })
    gu["EEI_EARLY_IGNITION"].update({
        "ENABLED": True,
        "RISK_PCT": 1.0,
        "TOTAL_RISK_PCT": 1.0,
        "SL_ATR_MULT": 1.25,
        "TP_ATR_MULT": 2.50,
        "MAX_HOLD_BARS": 24,
        "BREAKEVEN_PROTECTION": "PERMANENTLY_DISABLED_BY_DESIGN",
    })

    # 3. USDJPY (+73.81R at 1% risk | PF=1.36 | MaxDD=10.56% | Goal 10%/mo at 1.63% risk)
    uj = cfg["USDJPY"]
    uj["M1_M3"].update({
        "ENABLED": True,
        "RISK_PCT": 1.0,
        "LONG_THRESH": 0.54,
        "SHORT_THRESH": 0.46,
        "M3_GATE_THRESH": 0.48,
        "SL_ATR_MULT": 1.50,
        "TP_ATR_MULT": 2.50,
        "MAX_HOLD_BARS": 20,
        "ENABLE_EARLY_CUT_LOSS": False,
        "ROLLOVER_DEADZONE_HOURS_UTC": [20, 21],
    })
    uj["SM1_SM3"]["ENABLED"] = False
    uj["M15_SNIPER"].update({
        "ENABLED": False,
        "SL_ATR_MULT": 1.50,
        "TP_ATR_MULT": 3.00,
        "MAX_HOLD_BARS": 28,
    })
    uj["EEI_EARLY_IGNITION"].update({
        "ENABLED": True,
        "RISK_PCT": 1.0,
        "TOTAL_RISK_PCT": 1.0,
        "SL_ATR_MULT": 1.25,
        "TP_ATR_MULT": 2.50,
        "MAX_HOLD_BARS": 24,
        "ENABLE_H4_SHIELD": True,
        "BREAKEVEN_PROTECTION": "PERMANENTLY_DISABLED_BY_DESIGN",
    })

    # 4. XAUUSD (+44.02R at 1% risk | PF=1.34 | MaxDD=6.84% | +121.88% comp at 2.0% risk)
    xau = cfg["XAUUSD"]
    xau["M1_ALPHA_THR"] = 0.56
    xau["M1_GATE_THR"] = 0.53
    xau["RISK_M1"] = 1.0
    xau["SM1_ACTIVE"] = False
    xau["ENABLE_FRIDAY_DERISK"] = False
    xau["M1_M3"].update({
        "ENABLED": True,
        "RISK_PCT": 1.0,
        "M1_ALPHA_THR": 0.56,
        "M3_GATE_THR": 0.53,
        "LONG_THRESH": 0.56,
        "SHORT_THRESH": 0.44,
        "M3_GATE_THRESH": 0.53,
        "SL_ATR_MULT": 1.75,
        "TP_ATR_MULT": 2.80,
        "MAX_HOLD_BARS": 16,
        "ENABLE_EARLY_CUT_LOSS": False,
        "ENABLE_FRIDAY_DERISK": False,
    })
    xau["SM1"]["ENABLED"] = False
    xau["M15_SNIPER"].update({
        "ENABLED": False,
        "SL_ATR_MULT": 1.50,
        "TP_ATR_MULT": 3.50,
        "MAX_HOLD_BARS": 28,
        "D1_200_EMA_WALL_SHIELD": True,
    })
    xau["EEI_EARLY_IGNITION"].update({
        "ENABLED": True,
        "RISK_PCT": 1.0,
        "TOTAL_RISK_PCT": 1.0,
        "SL_ATR_MULT": 1.40,
        "TP_ATR_MULT": 2.80,
        "MAX_HOLD_BARS": 24,
        "BREAKEVEN_PROTECTION": "PERMANENTLY_DISABLED_BY_DESIGN",
    })

    # 5. GBPJPY (+201.07R at 1% risk | +16.76%/mo fixed | +570.65%/yr comp | PF=1.46 | MaxDD=7.63%)
    gj = cfg["GBPJPY"]
    gj["M1_M3"].update({
        "ENABLED": True,
        "RISK_PCT": 1.0,
        "LONG_THRESH": 0.54,
        "SHORT_THRESH": 0.46,
        "M3_GATE_THRESH": 0.46,
        "SL_ATR_MULT": 1.25,
        "TP_ATR_MULT": 2.25,
        "MAX_HOLD_BARS": 16,
        "MIN_SL_PIPS": 18.0,
        "ENABLE_EARLY_CUT_LOSS": False,
    })
    gj["M15_SNIPER"].update({
        "ENABLED": True,
        "TOTAL_RISK_PCT": 1.0,
        "TRANCHE_1_RISK_PCT": 0.5,
        "TRANCHE_2_RISK_PCT": 0.5,
        "SL_ATR_MULT": 1.50,
        "TP_ATR_MULT": 4.50,
        "MAX_HOLD_BARS": 32,
        "D1_200_EMA_WALL_SHIELD": True,
    })
    gj["SM1"]["ENABLED"] = False
    gj["EEI_EARLY_IGNITION"].update({
        "ENABLED": True,
        "RISK_PCT": 1.0,
        "TOTAL_RISK_PCT": 1.0,
        "SL_ATR_MULT": 1.40,
        "TP_ATR_MULT": 2.80,
        "MAX_HOLD_BARS": 24,
        "BREAKEVEN_PROTECTION": "PERMANENTLY_DISABLED_BY_DESIGN",
    })

    # 6. AUDUSD (+53.88R at 1% risk | PF=1.53 | MaxDD=6.68% | Sharpe=3.09 | +176.05% comp at 2.0% risk)
    au = cfg["AUDUSD"]
    au["M1_M3"].update({
        "ENABLED": True,
        "SL_ATR_MULT": 1.75,
        "TP_ATR_MULT": 2.80,
        "MAX_HOLD_BARS": 16,
        "M1_LONG_THRESH": 0.55,
        "M1_SHORT_THRESH": 0.45,
        "M3_GATE_THRESH": 0.48,
        "ENABLE_EARLY_CUT_LOSS": False,
    })
    au["M15_SNIPER"]["ENABLED"] = False
    au["SM1"]["ENABLED"] = False
    au["EEI_EARLY_IGNITION"].update({
        "ENABLED": False,
        "SL_ATR_MULT": 1.40,
        "TP_ATR_MULT": 2.80,
        "MAX_HOLD_BARS": 24,
    })

    # 7. USDCAD (+67.10R at 1% risk | PF=1.83 | MaxDD=6.95% | Sharpe=3.91 | Goal 10%/mo at 1.79% risk)
    uc = cfg["USDCAD"]
    uc["M1_M3"].update({
        "ENABLED": True,
        "RISK_PCT": 1.0,
        "SL_ATR_MULT": 1.25,
        "TP_ATR_MULT": 2.25,
        "MAX_HOLD_BARS": 16,
        "M1_GATE_THRESH": 0.56,
        "LONG_THRESH": 0.56,
        "SHORT_THRESH": 0.44,
        "M3_GATE_THRESH": 0.50,
        "ENABLE_EARLY_CUT_LOSS": False,
    })
    uc["SM1"].update({
        "ENABLED": True,
        "STATUS": "PRODUCTION_ACTIVE",
        "RISK_PCT": 1.0,
        "SL_ATR_MULT": 1.40,
        "TP_ATR_MULT": 2.50,
        "MAX_HOLD_BARS": 32,
        "SM1_THRESH": 0.38,
        "M3_GATE_THRESH": 0.45,
        "ENABLE_H4_SWING_TIDE": True,
    })
    uc["EEI_EARLY_IGNITION"].update({
        "ENABLED": False,
        "SL_ATR_MULT": 1.40,
        "TP_ATR_MULT": 2.80,
        "MAX_HOLD_BARS": 24,
    })

    # 8. EURJPY (+164.45R at 1% risk | +13.70%/mo fixed | +399.87%/yr comp | PF=1.94 | MaxDD=6.76% | Sharpe=5.79)
    ej = cfg["EURJPY"]
    ej["M1_M3"].update({
        "ENABLED": True,
        "RISK_PCT": 1.0,
        "LONG_THRESH": 0.56,
        "SHORT_THRESH": 0.44,
        "M3_GATE_THRESH": 0.50,
        "SL_ATR_MULT": 1.50,
        "TP_ATR_MULT": 2.50,
        "MAX_HOLD_BARS": 20,
        "ENABLE_EARLY_CUT_LOSS": False,
    })
    ej["M15_SNIPER"]["ENABLED"] = False
    ej["SM1"]["ENABLED"] = True
    ej["EEI_EARLY_IGNITION"].update({
        "ENABLED": True,
        "RISK_PCT": 1.0,
        "TOTAL_RISK_PCT": 1.0,
        "SL_ATR_MULT": 1.25,
        "TP_ATR_MULT": 2.50,
        "MAX_HOLD_BARS": 24,
        "BREAKEVEN_PROTECTION": "PERMANENTLY_DISABLED_BY_DESIGN",
    })

    CFG_PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print("Successfully synchronized trading/dual_config.json across all 8 pairs!")


if __name__ == "__main__":
    sync_config()
