"""
Session Window Definitions & NY Wall Clock Profiles (ANT_FOREX)
Defines high-liquidity trading windows represented strictly in
New York Local Wall Clock (America/New_York) hours (0–23) for backtesting,
live strategy studio, and autonomous MT5 execution.
"""

import zoneinfo
from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional

NY_TZ = zoneinfo.ZoneInfo("America/New_York")


def get_current_ny_hour() -> int:
    """Returns the current New York local wall-clock hour (0-23), accounting for Daylight Saving Time."""
    return datetime.now(NY_TZ).hour


PAIR_SESSIONS_CONFIG: Dict[str, Dict[str, Any]] = {
    "EURUSD": {
        "display_name": "EUR/USD",
        "combined_label": "🌟 EUR/USD Best: NY Afternoon & London Fix (11:00 AM – 4:00 PM NY)",
        "combined_tuples": [(11, 16)],
        "primary_label": "🔹 EUR/USD Primary: NY Afternoon (11:00 AM – 4:00 PM NY)",
        "primary_tuples": [(11, 16)],
        "secondary_label": "🔹 EUR/USD Secondary: NY Full Session (7:00 AM – 4:00 PM NY)",
        "secondary_tuples": [(7, 16)],
    },
    "GBPUSD": {
        "display_name": "GBP/USD",
        "combined_label": "🌟 GBP/USD Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM NY)",
        "combined_tuples": [(3, 7), (11, 16), (17, 24), (0, 1)],
        "primary_label": "🔹 GBP/USD Primary: NY Afternoon (11:00 AM – 4:00 PM NY)",
        "primary_tuples": [(11, 16)],
        "secondary_label": "🔹 GBP/USD Secondary: London Morning (3:00 AM – 7:00 AM NY)",
        "secondary_tuples": [(3, 7)],
    },
    "GBPJPY": {
        "display_name": "GBP/JPY",
        "combined_label": "🌟 GBP/JPY Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM NY)",
        "combined_tuples": [(3, 7), (11, 16), (17, 24), (0, 1)],
        "primary_label": "🔹 GBP/JPY Primary: NY Afternoon & Tokyo Fix (11:00 AM – 4:00 PM & 5:00 PM – 1:00 AM NY)",
        "primary_tuples": [(11, 16), (17, 24), (0, 1)],
        "secondary_label": "🔹 GBP/JPY Secondary: London Core Expansion (3:00 AM – 7:00 AM NY)",
        "secondary_tuples": [(3, 7)],
    },
    "AUDUSD": {
        "display_name": "AUD/USD",
        "combined_label": "🌟 AUD/USD Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM NY)",
        "combined_tuples": [(3, 7), (11, 16), (17, 24), (0, 1)],
        "primary_label": "🔹 AUD/USD Primary: NY Afternoon (11:00 AM – 4:00 PM NY)",
        "primary_tuples": [(11, 16)],
        "secondary_label": "🔹 AUD/USD Secondary: Sydney & Tokyo Session (5:00 PM – 1:00 AM NY)",
        "secondary_tuples": [(17, 24), (0, 1)],
    },
    "USDJPY": {
        "display_name": "USD/JPY",
        "combined_label": "🌟 USD/JPY Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM NY)",
        "combined_tuples": [(3, 7), (11, 16), (17, 24), (0, 1)],
        "primary_label": "🔹 USD/JPY Primary: NY Afternoon & Tokyo Pre-Fix (11:00 AM – 4:00 PM & 5:00 PM – 1:00 AM NY)",
        "primary_tuples": [(11, 16), (17, 24), (0, 1)],
        "secondary_label": "🔹 USD/JPY Secondary: London Morning (3:00 AM – 7:00 AM NY)",
        "secondary_tuples": [(3, 7)],
    },
    "EURJPY": {
        "display_name": "EUR/JPY",
        "combined_label": "🌟 EUR/JPY Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM NY)",
        "combined_tuples": [(3, 7), (11, 16), (17, 24), (0, 1)],
        "primary_label": "🔹 EUR/JPY Primary: US Afternoon & Tokyo Core (11:00 AM – 4:00 PM & 5:00 PM – 1:00 AM NY)",
        "primary_tuples": [(11, 16), (17, 24), (0, 1)],
        "secondary_label": "🔹 EUR/JPY Secondary: London Core Expansion (3:00 AM – 7:00 AM NY)",
        "secondary_tuples": [(3, 7)],
    },
    "USDCAD": {
        "display_name": "USD/CAD",
        "combined_label": "🌟 USD/CAD Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM NY)",
        "combined_tuples": [(3, 7), (11, 16), (17, 24), (0, 1)],
        "primary_label": "🔹 USD/CAD Primary: NY Afternoon & London Overlap (11:00 AM – 4:00 PM NY)",
        "primary_tuples": [(11, 16)],
        "secondary_label": "🔹 USD/CAD Secondary: London Core & Asian (3:00 AM – 7:00 AM & 5:00 PM – 1:00 AM NY)",
        "secondary_tuples": [(3, 7), (17, 24), (0, 1)],
    },
    "EURGBP": {
        "display_name": "EUR/GBP",
        "combined_label": "🌟 EUR/GBP Best: European Financial Day (2:00 AM – 1:00 PM NY)",
        "combined_tuples": [(2, 13)],
        "primary_label": "🔹 EUR/GBP Primary: London Core Session (2:00 AM – 11:00 AM NY)",
        "primary_tuples": [(2, 11)],
        "secondary_label": "🔹 EUR/GBP Secondary: London Morning Peak (2:00 AM – 6:00 AM NY)",
        "secondary_tuples": [(2, 6)],
    },
    "XAUUSD": {
        "display_name": "XAU/USD",
        "combined_label": "🌟 XAU/USD Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM NY)",
        "combined_tuples": [(3, 7), (11, 16), (17, 24), (0, 1)],
        "primary_label": "🔹 XAU/USD Primary: London Core & NY Afternoon (3:00 AM – 7:00 AM & 11:00 AM – 4:00 PM NY)",
        "primary_tuples": [(3, 7), (11, 16)],
        "secondary_label": "🔹 XAU/USD Secondary: Asian Physical & Tokyo Open (5:00 PM – 1:00 AM NY)",
        "secondary_tuples": [(17, 24), (0, 1)],
    },
    "AUDNZD": {
        "display_name": "AUD/NZD",
        "combined_label": "🌟 AUD/NZD Best: Pacific & NY Afternoon (5:00 PM – 1:00 AM & 11:00 AM – 4:00 PM NY)",
        "combined_tuples": [(17, 24), (0, 1), (11, 16)],
        "primary_label": "🔹 AUD/NZD Primary: Australasian Golden Pacific (5:00 PM – 2:00 AM NY)",
        "primary_tuples": [(17, 24), (0, 2)],
        "secondary_label": "🔹 AUD/NZD Secondary: NY Afternoon (11:00 AM – 4:00 PM NY)",
        "secondary_tuples": [(11, 16)],
    }
}

COMMON_SESSIONS: Dict[str, List[Tuple[int, int]]] = {
    "🌐 All Sessions (24/5 Global)": [(0, 24)],
    "🏛️ London & New York Core (2:00 AM – 4:00 PM NY)": [(2, 16)],
    "🏛️ New York Session Only (7:00 AM – 4:00 PM NY)": [(7, 16)],
    "🏛️ London Session Only (2:00 AM – 11:00 AM NY)": [(2, 11)],
    "🏛️ Asian (Tokyo/Sydney) Session (7:00 PM – 3:00 AM NY)": [(19, 24), (0, 3)],
    "⚠️ London / NY Peak Overlap (7:00 AM – 11:00 AM NY)": [(7, 11)]
}

# Legacy and prior strings for 100% backward compatibility with database records and UI options
LEGACY_SESSION_MAP: Dict[str, List[Tuple[int, int]]] = {
    "All Sessions (24/5 Global)": [(0, 24)],
    "London (UK) & New York (US) Highest Volume (07:00 – 21:00 UTC)": [(2, 16)],
    "London / NY Peak Overlap (12:00 – 16:00 UTC)": [(7, 11)],
    "London (UK) Session Only (07:00 – 16:00 UTC)": [(2, 11)],
    "New York (US) Session Only (12:00 – 21:00 UTC)": [(7, 16)],
    "Asian (Tokyo/Sydney) Session (00:00 – 08:00 UTC)": [(19, 24), (0, 3)],
    "London + NY Core (07:00 – 21:00 UTC)": [(2, 16)],
    "London Session (07:00 – 16:00 UTC)": [(2, 11)],
    "New York Session (12:00 – 21:00 UTC)": [(7, 16)],
    "London / NY Overlap (12:00 – 16:00 UTC)": [(7, 11)],
    "Asian Session (00:00 – 08:00 UTC)": [(19, 24), (0, 3)],
    "09:00 - 15:00 UTC (London Core & NY Overlap)": [(5, 11)],
    "09:00 - 15:00 UTC": [(5, 11)],
    "06:00 - 14:00 UTC (London & NY Overlap)": [(2, 10)],
    "06:00 - 14:00 UTC": [(2, 10)],

    # EST labels stored in DB
    "🌟 EUR/USD Best: NY Afternoon & London Fix (11:00 AM – 4:00 PM NY)": [(11, 16)],
    "EUR/USD Best: NY Afternoon & London Fix (11:00 AM – 4:00 PM NY)": [(11, 16)],
    "🔹 EUR/USD Primary: NY Afternoon (11:00 AM – 4:00 PM NY)": [(11, 16)],
    "🔹 EUR/USD Secondary: NY Full Session (7:00 AM – 4:00 PM NY)": [(7, 16)],
    "🌟 EUR/USD Best: London & NY Golden Windows (3:00–7:00 AM & 11:00 AM–4:00 PM NY)": [(3, 7), (11, 16)],
    "EUR/USD Best: London & NY Golden Windows (3:00–7:00 AM & 11:00 AM–4:00 PM NY)": [(3, 7), (11, 16)],
    "🌟 EUR/USD Best: London & NY (2:00–6:00 AM & 11:00 AM–3:00 PM EST)": [(2, 6), (11, 16)],
    "EUR/USD Best: London & NY (2:00–6:00 AM & 11:00 AM–3:00 PM EST)": [(2, 6), (11, 16)],
    "🌟 EUR/USD Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM NY)": [(3, 7), (11, 16), (17, 24), (0, 1)],
    "EUR/USD Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM NY)": [(3, 7), (11, 16), (17, 24), (0, 1)],
    "🌟 EUR/USD Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM EST)": [(3, 7), (11, 16), (17, 24), (0, 1)],
    "EUR/USD Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM EST)": [(3, 7), (11, 16), (17, 24), (0, 1)],
    "🌟 EUR/USD Best: NY Afternoon (11:00 AM – 3:00 PM EST)": [(11, 16)],
    "EUR/USD Best: NY Afternoon (11:00 AM – 3:00 PM EST)": [(11, 16)],

    "🌟 GBP/USD Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM NY)": [(3, 7), (11, 16), (17, 24), (0, 1)],
    "GBP/USD Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM NY)": [(3, 7), (11, 16), (17, 24), (0, 1)],
    "🌟 GBP/USD Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM EST)": [(3, 7), (11, 16), (17, 24), (0, 1)],
    "GBP/USD Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM EST)": [(3, 7), (11, 16), (17, 24), (0, 1)],
    "🌟 GBP/USD Best: London & NY (2:00–5:00 AM & 11:00 AM–3:00 PM EST)": [(2, 5), (11, 16)],
    "GBP/USD Best: London & NY (2:00–5:00 AM & 11:00 AM–3:00 PM EST)": [(2, 5), (11, 16)],
    "🌟 GBP/USD Best: NY Afternoon (11:00 AM – 3:00 PM EST)": [(11, 16)],
    "GBP/USD Best: NY Afternoon (11:00 AM – 3:00 PM EST)": [(11, 16)],

    "🌟 GBP/JPY Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM NY)": [(3, 7), (11, 16), (17, 24), (0, 1)],
    "GBP/JPY Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM NY)": [(3, 7), (11, 16), (17, 24), (0, 1)],
    "🌟 GBP/JPY Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM EST)": [(3, 7), (11, 16), (17, 24), (0, 1)],
    "GBP/JPY Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM EST)": [(3, 7), (11, 16), (17, 24), (0, 1)],
    "🌟 GBP/JPY Best: NY & Tokyo Fix (11:00 AM – 9:00 PM EST)": [(11, 21)],
    "GBP/JPY Best: NY & Tokyo Fix (11:00 AM – 9:00 PM EST)": [(11, 21)],
    "🌟 GBP/JPY Best: NY Afternoon Drift (11:00 AM – 5:00 PM EST)": [(11, 17)],
    "GBP/JPY Best: NY Afternoon Drift (11:00 AM – 5:00 PM EST)": [(11, 17)],

    "🌟 AUD/USD Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM NY)": [(3, 7), (11, 16), (17, 24), (0, 1)],
    "AUD/USD Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM NY)": [(3, 7), (11, 16), (17, 24), (0, 1)],
    "🌟 AUD/USD Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM EST)": [(3, 7), (11, 16), (17, 24), (0, 1)],
    "AUD/USD Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM EST)": [(3, 7), (11, 16), (17, 24), (0, 1)],
    "🌟 AUD/USD Best: Asian & NY (7:00 PM–2:00 AM & 11:00 AM–3:00 PM EST)": [(11, 16), (19, 24), (0, 2)],
    "AUD/USD Best: Asian & NY (7:00 PM–2:00 AM & 11:00 AM–3:00 PM EST)": [(11, 16), (19, 24), (0, 2)],
    "🌟 AUD/USD Best: NY Afternoon (11:00 AM – 3:00 PM EST)": [(11, 16)],
    "AUD/USD Best: NY Afternoon (11:00 AM – 3:00 PM EST)": [(11, 16)],

    "🌟 USD/JPY Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM NY)": [(3, 7), (11, 16), (17, 24), (0, 1)],
    "USD/JPY Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM NY)": [(3, 7), (11, 16), (17, 24), (0, 1)],
    "🌟 USD/JPY Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM EST)": [(3, 7), (11, 16), (17, 24), (0, 1)],
    "USD/JPY Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM EST)": [(3, 7), (11, 16), (17, 24), (0, 1)],
    "🌟 USD/JPY Best: NY & Tokyo Pre-Fix (1:00 PM–3:00 PM & 5:00 PM–9:00 PM EST)": [(11, 16), (17, 21)],
    "USD/JPY Best: NY & Tokyo Pre-Fix (1:00 PM–3:00 PM & 5:00 PM–9:00 PM EST)": [(11, 16), (17, 21)],
    "🌟 USD/JPY Best: NY & Tokyo Pre-Fix (11:00 AM–3:00 PM & 5:00 PM–9:00 PM EST)": [(11, 16), (17, 21)],
    "🌟 USD/JPY Best: NY Afternoon (11:00 AM – 3:00 PM EST)": [(11, 16)],
    "USD/JPY Best: NY Afternoon (11:00 AM – 3:00 PM EST)": [(11, 16)],
    "🔹 USD/JPY Primary: NY Afternoon (11:00 AM – 3:00 PM EST)": [(11, 16)],

    "🌟 EUR/JPY Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM NY)": [(3, 7), (11, 16), (17, 24), (0, 1)],
    "EUR/JPY Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM NY)": [(3, 7), (11, 16), (17, 24), (0, 1)],
    "🌟 EUR/JPY Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM EST)": [(3, 7), (11, 16), (17, 24), (0, 1)],
    "EUR/JPY Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM EST)": [(3, 7), (11, 16), (17, 24), (0, 1)],
    "🌟 EUR/JPY Best: Tokyo Post-Fix & London Core (4:00–7:00 PM, 8:00–10:00 PM & 3:00–7:00 AM EST)": [(3, 7), (16, 22)],
    "EUR/JPY Best: Tokyo Post-Fix & London Core (4:00–7:00 PM, 8:00–10:00 PM & 3:00–7:00 AM EST)": [(3, 7), (16, 22)],
    "🌟 EUR/JPY Best: NY Afternoon (11:00 AM – 5:00 PM EST)": [(11, 17)],

    "🌟 USD/CAD Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM NY)": [(3, 7), (11, 16), (17, 24), (0, 1)],
    "USD/CAD Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM NY)": [(3, 7), (11, 16), (17, 24), (0, 1)],
    "🌟 USD/CAD Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM EST)": [(3, 7), (11, 16), (17, 24), (0, 1)],
    "USD/CAD Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM EST)": [(3, 7), (11, 16), (17, 24), (0, 1)],
    "🌟 USD/CAD Best: NA Morning & Afternoon (7:00 AM – 1:00 PM & 2:00 – 4:00 PM EST)": [(7, 13), (14, 16)],
    "USD/CAD Best: NA Morning & Afternoon (7:00 AM – 1:00 PM & 2:00 – 4:00 PM EST)": [(7, 13), (14, 16)],
    "🌟 USD/CAD Best: NY Day Session (7:00 AM – 3:00 PM EST)": [(7, 15)],

    "🌟 EUR/GBP Best: European Financial Day (2:00 AM – 1:00 PM EST)": [(2, 13)],
    "🌟 EUR/GBP Best: London Core Session (2:00 AM – 11:00 AM EST)": [(2, 11)],

    "🌟 XAU/USD Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM NY)": [(3, 7), (11, 16), (17, 24), (0, 1)],
    "XAU/USD Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM NY)": [(3, 7), (11, 16), (17, 24), (0, 1)],
    "🌟 XAU/USD Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM EST)": [(3, 7), (11, 16), (17, 24), (0, 1)],
    "XAU/USD Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM EST)": [(3, 7), (11, 16), (17, 24), (0, 1)],
    "🌟 XAU/USD Best: London & NY Gold Cash (3:00–10:45 AM & 1:00–4:00 PM EST)": [(3, 11), (13, 16)],
    "XAU/USD Best: London & NY Gold Cash (3:00–10:45 AM & 1:00–4:00 PM EST)": [(3, 11), (13, 16)],
    "🌟 XAU/USD Best: London & NY Gold Cash (3:00–11:00 AM & 1:00–4:00 PM EST)": [(3, 11), (13, 16)],
    "🔹 XAU/USD Primary: London Cash Session (3:00 AM – 11:00 AM EST)": [(3, 11)],
    "🌟 XAU/USD Best: London & NY Cash Session (3:00 AM – 1:00 PM EST)": [(3, 13)],
    "🌟 XAU/USD Best: London & NY Gold Hours (3:00 AM – 4:00 PM EST)": [(3, 16)],
    "XAU/USD Best: London & NY Gold Hours (3:00 AM – 4:00 PM EST)": [(3, 16)],

    # Generic primary labels
    "🌟 Primary: NY Afternoon (11:00 AM – 3:00 PM EST)": [(11, 16)],
    "🌟 Primary: NY Afternoon Drift (11:00 AM – 5:00 PM EST)": [(11, 17)],
    "🌟 Primary: London Core Session (2:00 AM – 11:00 AM EST)": [(2, 11)],
    "🌟 Primary: NY Morning & Afternoon (7:00 AM – 3:00 PM EST)": [(7, 15)],
    "🌟 Primary: London & NY Cash Session (3:00 AM – 1:00 PM EST)": [(3, 13)],
}

# Master dictionary containing all known session labels
MASTER_SESSION_WINDOWS: Dict[str, List[Tuple[int, int]]] = dict(COMMON_SESSIONS)
for p_data in PAIR_SESSIONS_CONFIG.values():
    MASTER_SESSION_WINDOWS[p_data["combined_label"]] = p_data["combined_tuples"]
    MASTER_SESSION_WINDOWS[p_data["primary_label"]] = p_data["primary_tuples"]
    MASTER_SESSION_WINDOWS[p_data["secondary_label"]] = p_data["secondary_tuples"]
MASTER_SESSION_WINDOWS.update(LEGACY_SESSION_MAP)


def get_pair_session_options(symbol: str) -> Dict[str, List[Tuple[int, int]]]:
    """Returns the ordered session dropdown options for the pair."""
    norm = symbol.replace("_", "").upper()
    options = {}
    if norm in PAIR_SESSIONS_CONFIG:
        info = PAIR_SESSIONS_CONFIG[norm]
        options[info["combined_label"]] = info["combined_tuples"]
        options[info["primary_label"]] = info["primary_tuples"]
        options[info["secondary_label"]] = info["secondary_tuples"]
    options.update(COMMON_SESSIONS)
    return options


def get_pair_default_session(symbol: str) -> str:
    """Returns the default auto-selected session: the combined Primary + Secondary window."""
    norm = symbol.replace("_", "").upper()
    if norm in PAIR_SESSIONS_CONFIG:
        return PAIR_SESSIONS_CONFIG[norm]["combined_label"]
    return "🌐 All Sessions (24/5 Global)"


def is_in_session(hour: Optional[int] = None, sess_choice: str = "") -> bool:
    """
    Evaluates whether a given New York local wall-clock hour or UTC window falls within the selected session window.
    If sess_choice specifies a UTC range (e.g. '09:00 - 15:00 UTC'), evaluates against current UTC hour directly.
    Otherwise resolves against New York local clock hour.
    """
    if sess_choice and "UTC" in sess_choice.upper():
        import re
        from datetime import timezone
        m = re.search(r"(\d{1,2}):\d{2}\s*[-–]\s*(\d{1,2}):\d{2}\s*UTC", sess_choice, re.IGNORECASE)
        if m:
            u_start, u_end = int(m.group(1)), int(m.group(2))
            u_now = datetime.now(timezone.utc).hour
            if u_start < u_end:
                return u_start <= u_now < u_end
            else:
                return u_now >= u_start or u_now < u_end

    if hour is None:
        hour = get_current_ny_hour()
    allowed = MASTER_SESSION_WINDOWS.get(sess_choice, [(0, 24)])
    for start, end in allowed:
        if start < end:
            if start <= hour < end:
                return True
        else:  # wraps around midnight e.g. (19, 2)
            if hour >= start or hour < end:
                return True
    return False


# Backward compatibility aliases
PAIR_BEST_WINDOWS = PAIR_SESSIONS_CONFIG
PAIR_OPTIMAL_SESSIONS = PAIR_SESSIONS_CONFIG
