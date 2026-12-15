"""
Bridge Utility: Apply GA Champion Chromosome to Live Database (ANT_FOREX Research)
Reads the latest research JSON results and safely updates data/forex_params.db.
"""

import sys
import json
import argparse
from pathlib import Path
from datetime import datetime, timezone

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from data.db_manager import get_pair_parameters, save_pair_parameters

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def apply_champion(symbol: str = "EURUSD", timeframe: str = "M15", mode: str = "balanced"):
    norm_sym = symbol.replace("_", "").upper()
    json_path = RESULTS_DIR / f"{norm_sym.lower()}_{timeframe.lower()}_{mode}_ga_experiment.json"
    if not json_path.exists():
        json_path = RESULTS_DIR / f"{norm_sym.lower()}_{timeframe.lower()}_ga_experiment.json"

    if not json_path.exists():
        print(f"❌ Error: No GA experiment results found for {norm_sym} ({timeframe}, mode={mode})")
        print("   Please run research/genetic_algorithm/run_experiment.py first.")
        return False

    with open(json_path, "r") as f:
        data = json.load(f)

    genes = data.get("champion_genes", {})
    in_sample = data.get("in_sample_metrics", {})
    oos = data.get("out_of_sample_metrics", {})

    current_db = get_pair_parameters(norm_sym)

    # Merge winning genes into current parameter structure
    updated_params = current_db.copy()
    updated_params["target_mode"] = "Dynamic ATR Multipliers"
    updated_params["sl_atr_mult"] = float(genes["sl_atr_mult"])
    updated_params["tp_atr_mult"] = float(genes["tp_atr_mult"])
    updated_params["max_hold_bars"] = int(genes["max_hold_bars"])
    updated_params["long_thresh"] = float(genes["long_thresh"])
    updated_params["short_thresh"] = float(genes["short_thresh"])
    updated_params["meta_threshold"] = float(genes["meta_threshold"])
    updated_params["model3_threshold"] = float(genes["model3_threshold"])
    updated_params["use_model3"] = True
    updated_params["enable_breakeven"] = bool(genes["enable_breakeven"])
    updated_params["breakeven_trigger_pips"] = float(genes["breakeven_trigger_pips"])
    updated_params["notes"] = f"GA Champion (IS WR: {in_sample.get('win_rate_pct', 0)}%, OOS WR: {oos.get('win_rate_pct', 0)}%)"

    success = save_pair_parameters(norm_sym, updated_params)
    if success:
        print("\n" + "=" * 80)
        print(f"🚀 [LIVE SYNC SUCCESSFUL] Applied GA Champion Parameters for {norm_sym} ({timeframe})")
        print("=" * 80)
        print("Updated Live DB Settings:")
        for k in ["sl_atr_mult", "tp_atr_mult", "max_hold_bars", "long_thresh", "short_thresh", "meta_threshold", "model3_threshold", "breakeven_trigger_pips", "enable_breakeven"]:
            print(f"   • {k:<25}: {updated_params[k]}")
        print(f"\n✅ The live MT5 execution loop and Streamlit UI will now trade with these settings.")
        print("=" * 80 + "\n")
        return True
    else:
        print(f"❌ Failed to update SQLite database.")
        return False


ALL_PAIRS = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "GBPJPY", "EURJPY", "USDCAD", "XAUUSD"]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Apply GA Champion to Live Trading Database")
    parser.add_argument("--symbol", type=str, default="EURUSD", help="Currency pair (e.g. EURUSD)")
    parser.add_argument("--timeframe", type=str, default="M15", help="Timeframe (e.g. M15)")
    parser.add_argument("--mode", type=str, choices=["balanced", "sniper"], default="balanced", help="Champion mode: 'balanced' or 'sniper'")
    parser.add_argument("--all", action="store_true", help="Apply champions for all 8 active pairs")
    args = parser.parse_args()

    if args.all:
        for sym in ALL_PAIRS:
            apply_champion(symbol=sym, timeframe=args.timeframe, mode=args.mode)
    else:
        apply_champion(symbol=args.symbol, timeframe=args.timeframe, mode=args.mode)
