import sys
from pathlib import Path
PROJECT_ROOT = Path("c:/Users/amitr/OneDrive/Documents/ANT_FOREX")

# Let's inspect the entire replacement block
test_code = '''
# Test syntax
import streamlit as st
import json
import os
import psutil
import pandas as pd
import sqlite3
from datetime import datetime, timezone
import MetaTrader5 as mt5

PAIR_METADATA = {
    "USDCAD": {"name": "USD/CAD", "flag": "🇨🇦", "desc": "Petrocurrency Macro Portfolio", "bot": "usdcad_bot.py"},
    "EURUSD": {"name": "EUR/USD", "flag": "🇪🇺", "desc": "Triple-Engine Macro Portfolio", "bot": "eurusd_bot.py"},
    "GBPUSD": {"name": "GBP/USD", "flag": "🇬🇧", "desc": "Triple-Engine Cross Alpha", "bot": "gbpusd_bot.py"},
    "USDJPY": {"name": "USD/JPY", "flag": "🇯🇵", "desc": "Yield Divergence Portfolio", "bot": "usdjpy_bot.py"},
    "GBPJPY": {"name": "GBP/JPY", "flag": "🇬🇧🇯🇵", "desc": "Dragon Cross Volatility Portfolio", "bot": "gbpjpy_bot.py"},
    "XAUUSD": {"name": "XAU/USD", "flag": "🥇", "desc": "Precious Metals Breakout & Swing", "bot": "xauusd_bot.py"},
    "AUDUSD": {"name": "AUD/USD", "flag": "🇦🇺", "desc": "Commodity Currency Portfolio", "bot": "audusd_bot.py"}
}
'''
exec(test_code)
print("Syntax OK.")
