"""
Forex Currency Pairs Configuration Registry & Institutional Profiles (ANT_FOREX)
Defines major currency pairs, pip values, session windows, and calibrated trading parameters.
Supports core majors, high-trend crosses (GBPJPY, EURJPY), commodity pairs (USDCAD, AUDUSD), and Gold (XAUUSD).
"""

from pathlib import Path
from typing import Dict, Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent

FOREX_PAIRS = {
    "EURUSD": {
        "symbol": "EURUSD",
        "display_name": "EUR/USD",
        "base_currency": "EUR",
        "quote_currency": "USD",
        "pip_size": 0.0001,
        "pip_location": 4,
        "macro_drivers": ["DXY", "US10Y", "EU10Y", "ECB_RATE"],
        "primary_sessions": [("03:00", "11:30"), ("08:00", "12:00")],
        "default_spread_pips": 0.8,
        "lot_step": 0.01,
        "leverage": "1:100",
        "rationale": "Highest liquidity pair in global finance; ideal for London trend-continuation and NY morning volatility breakouts.",
        "params": {
            "sl_pips": 15.0,
            "tp_pips": 30.0,
            "max_hold": 12,
            "filter_chop": True,
            "recommended_window": "London & NY Overlap (08:00 – 12:00 ET)",
            "lot_size": 0.20,
            "spread_pips": 0.8,
            "breakeven_pips": 10.0,
            "engine": "LightGBM ML Conviction"
        }
    },
    "GBPUSD": {
        "symbol": "GBPUSD",
        "display_name": "GBP/USD",
        "base_currency": "GBP",
        "quote_currency": "USD",
        "pip_size": 0.0001,
        "pip_location": 4,
        "macro_drivers": ["DXY", "UK10Y", "US10Y", "BOE_RATE"],
        "primary_sessions": [("03:00", "11:30"), ("08:00", "12:00")],
        "default_spread_pips": 1.0,
        "lot_step": 0.01,
        "leverage": "1:100",
        "rationale": "High-volatility major with aggressive London morning breakout expansions and strong central bank sensitivity.",
        "params": {
            "sl_pips": 20.0,
            "tp_pips": 45.0,
            "max_hold": 12,
            "filter_chop": True,
            "recommended_window": "London & NY Session (03:00 – 12:00 ET)",
            "lot_size": 0.20,
            "spread_pips": 1.0,
            "breakeven_pips": 12.0,
            "engine": "LightGBM ML Conviction"
        }
    },
    "USDJPY": {
        "symbol": "USDJPY",
        "display_name": "USD/JPY",
        "base_currency": "USD",
        "quote_currency": "JPY",
        "pip_size": 0.01,
        "pip_location": 2,
        "macro_drivers": ["DXY", "US10Y", "BOJ_YCC", "NIKKEI"],
        "primary_sessions": [("19:00", "02:00"), ("08:00", "12:00")],
        "default_spread_pips": 0.9,
        "lot_step": 0.01,
        "leverage": "1:100",
        "rationale": "Strong macro-interest rate differential proxy with distinct Asian range trading followed by sharp NY session trends.",
        "params": {
            "sl_pips": 20.0,
            "tp_pips": 45.0,
            "max_hold": 12,
            "filter_chop": True,
            "recommended_window": "Tokyo Open & NY Session (19:00–02:00 & 08:00–12:00 ET)",
            "lot_size": 0.20,
            "spread_pips": 0.9,
            "breakeven_pips": 14.0,
            "engine": "LightGBM ML Conviction"
        }
    },
    "AUDUSD": {
        "symbol": "AUDUSD",
        "display_name": "AUD/USD",
        "base_currency": "AUD",
        "quote_currency": "USD",
        "pip_size": 0.0001,
        "pip_location": 4,
        "macro_drivers": ["DXY", "COPPER", "CHINA_PMI", "IRON_ORE"],
        "primary_sessions": [("19:00", "03:00"), ("08:00", "12:00")],
        "default_spread_pips": 1.0,
        "lot_step": 0.01,
        "leverage": "1:100",
        "rationale": "Commodity currency tied to Asian growth cycles, iron ore demand, and China macro indicators.",
        "params": {
            "sl_pips": 20.0,
            "tp_pips": 38.0,
            "max_hold": 8,
            "filter_chop": True,
            "recommended_window": "Asian Trading Window (19:00 – 03:00 ET)",
            "lot_size": 0.20,
            "spread_pips": 1.0,
            "breakeven_pips": 10.0,
            "engine": "LightGBM ML Conviction"
        }
    },
    "GBPJPY": {
        "symbol": "GBPJPY",
        "display_name": "GBP/JPY",
        "base_currency": "GBP",
        "quote_currency": "JPY",
        "pip_size": 0.01,
        "pip_location": 2,
        "macro_drivers": ["BOJ_YCC", "UK10Y", "RISK_SENTIMENT", "NIKKEI"],
        "primary_sessions": [("03:00", "11:30"), ("08:00", "12:00")],
        "default_spread_pips": 1.4,
        "lot_step": 0.01,
        "leverage": "1:100",
        "rationale": "Premier high-beta currency cross with extreme trend persistence, massive ATR expansions, and London breakout follow-through.",
        "params": {
            "sl_pips": 35.0,
            "tp_pips": 80.0,
            "max_hold": 24,
            "filter_chop": True,
            "recommended_window": "London & NY Session (03:00 – 12:00 ET)",
            "lot_size": 0.15,
            "spread_pips": 1.4,
            "breakeven_pips": 25.0,
            "engine": "LightGBM ML Conviction"
        }
    },
    "EURJPY": {
        "symbol": "EURJPY",
        "display_name": "EUR/JPY",
        "base_currency": "EUR",
        "quote_currency": "JPY",
        "pip_size": 0.01,
        "pip_location": 2,
        "macro_drivers": ["BOJ_YCC", "EU10Y", "ECB_RATE", "NIKKEI"],
        "primary_sessions": [("03:00", "11:30"), ("08:00", "12:00")],
        "default_spread_pips": 1.1,
        "lot_step": 0.01,
        "leverage": "1:100",
        "rationale": "Clean monetary policy carry cross with smooth, prolonged multi-session directional trends and high yield sensitivity.",
        "params": {
            "sl_pips": 25.0,
            "tp_pips": 60.0,
            "max_hold": 24,
            "filter_chop": True,
            "recommended_window": "London & NY Session (03:00 – 12:00 ET)",
            "lot_size": 0.20,
            "spread_pips": 1.1,
            "breakeven_pips": 20.0,
            "engine": "LightGBM ML Conviction"
        }
    },
    "USDCAD": {
        "symbol": "USDCAD",
        "display_name": "USD/CAD",
        "base_currency": "USD",
        "quote_currency": "CAD",
        "pip_size": 0.0001,
        "pip_location": 4,
        "macro_drivers": ["DXY", "CRUDE_OIL_WTI", "BOC_RATE", "US10Y"],
        "primary_sessions": [("08:00", "16:00")],
        "default_spread_pips": 1.0,
        "lot_step": 0.01,
        "leverage": "1:100",
        "rationale": "Pure North American commodity-major trend machine driven by Dollar liquidity, Fed-BoC rate spreads, and WTI oil momentum.",
        "params": {
            "sl_pips": 20.0,
            "tp_pips": 45.0,
            "max_hold": 16,
            "filter_chop": True,
            "recommended_window": "North American Session (08:00 – 16:00 ET)",
            "lot_size": 0.20,
            "spread_pips": 1.0,
            "breakeven_pips": 14.0,
            "engine": "LightGBM ML Conviction"
        }
    },
    "XAUUSD": {
        "symbol": "XAUUSD",
        "display_name": "XAU/USD",
        "base_currency": "XAU",
        "quote_currency": "USD",
        "pip_size": 0.10,
        "pip_location": 1,
        "macro_drivers": ["DXY", "US_REAL_YIELDS", "INFLATION_EXPECTATIONS", "SAFE_HAVEN"],
        "primary_sessions": [("03:00", "11:30"), ("08:00", "16:00")],
        "default_spread_pips": 4.0,
        "lot_step": 0.01,
        "leverage": "1:50",
        "rationale": "Undisputed king of trend momentum; enormous ATR expansions, institutional flight to quality, and persistent directional continuation.",
        "params": {
            "sl_pips": 50.0,
            "tp_pips": 120.0,
            "max_hold": 24,
            "filter_chop": True,
            "recommended_window": "London & NY Active Market (03:00 – 16:00 ET)",
            "lot_size": 0.10,
            "spread_pips": 4.0,
            "breakeven_pips": 35.0,
            "engine": "LightGBM ML Conviction"
        }
    },
    "AUDNZD": {
        "symbol": "AUDNZD",
        "display_name": "AUD/NZD",
        "base_currency": "AUD",
        "quote_currency": "NZD",
        "pip_size": 0.0001,
        "pip_location": 4,
        "macro_drivers": ["RBA_RATE", "RBNZ_RATE", "IRON_ORE", "DAIRY_GDT", "CHINA_PMI"],
        "primary_sessions": [("20:00", "06:00"), ("03:00", "11:30")],
        "default_spread_pips": 1.2,
        "lot_step": 0.01,
        "leverage": "1:100",
        "rationale": "Australasian cross pair with high mean-reverting stability driven by RBA-RBNZ monetary policy divergence, commodity terms of trade, and Pacific session order flow.",
        "params": {
            "sl_pips": 15.0,
            "tp_pips": 30.0,
            "max_hold": 12,
            "filter_chop": True,
            "recommended_window": "Global (24 Hours)",
            "lot_size": 0.20,
            "spread_pips": 1.2,
            "breakeven_pips": 10.0,
            "engine": "LightGBM ML Conviction"
        }
    }
}


def get_pip_multiplier(symbol: str) -> float:
    s = symbol.upper()
    if "XAU" in s or "GOLD" in s:
        return 10.0
    return 100.0 if "JPY" in s else 10000.0


def get_pair_config(symbol: str) -> Dict[str, Any]:
    norm_symbol = symbol.replace("_", "").upper()
    return FOREX_PAIRS.get(norm_symbol, FOREX_PAIRS["EURUSD"])
