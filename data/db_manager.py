"""
Database Manager for ANT_FOREX Parameters & Optimization History
Stores active strategy parameters in SQLite so the Streamlit UI and 
the background MT5 execution loop stay in continuous synchronization.
"""

import sqlite3
import json
from pathlib import Path
from typing import Dict, Any, Optional, List
from datetime import datetime, timezone

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_DIR = PROJECT_ROOT / "data"
DB_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = DB_DIR / "forex_params.db"

# Default baseline parameter profiles
DEFAULT_PROFILES = {
    "EURUSD": {
        "timeframe": "M15",
        "sl_pips": 15.0,
        "tp_pips": 30.0,
        "max_hold_bars": 12,
        "filter_chop": 1,
        "engine_mode": "LightGBM ML Conviction",
        "enable_breakeven": 0,
        "breakeven_trigger_pips": 10.0,
        "enable_trailing": 0,
        "trail_dist_pips": 10.0,
        "half_life_days": 90,
        "use_meta_model": 1,
        "meta_threshold": 0.08,
        "max_spread_pips": 1.2,
        "block_rollover": 1,
        "midpoint_tp_pct": 0.55,
        "notes": "Optimized M15 profile with LightGBM + Meta-Model"
    },
    "GBPUSD": {
        "timeframe": "M15",
        "sl_pips": 20.0,
        "tp_pips": 40.0,
        "max_hold_bars": 12,
        "filter_chop": 1,
        "engine_mode": "LightGBM ML Conviction",
        "enable_breakeven": 0,
        "breakeven_trigger_pips": 12.0,
        "enable_trailing": 0,
        "trail_dist_pips": 15.0,
        "half_life_days": 90,
        "use_meta_model": 1,
        "meta_threshold": 0.08,
        "max_spread_pips": 1.8,
        "block_rollover": 1,
        "midpoint_tp_pct": 0.50,
        "notes": "Cable high-beta volatility profile"
    },
    "USDJPY": {
        "timeframe": "M15",
        "sl_pips": 18.0,
        "tp_pips": 38.0,
        "max_hold_bars": 14,
        "filter_chop": 1,
        "engine_mode": "LightGBM ML Conviction",
        "long_thresh": 0.64,
        "short_thresh": 0.36,
        "use_model3": 1,
        "model3_threshold": 0.68,
        "enable_breakeven": 0,
        "breakeven_trigger_pips": 10.0,
        "enable_trailing": 0,
        "trail_dist_pips": 12.0,
        "half_life_days": 60,
        "use_meta_model": 1,
        "meta_threshold": 0.08,
        "max_spread_pips": 1.4,
        "block_rollover": 1,
        "midpoint_tp_pct": 0.50,
        "enable_london_fix_filter": 1,
        "enable_tokyo_postfix_shield": 1,
        "enable_friday_derisk": 1,
        "enable_ny_close_shield": 1,
        "notes": "Yen US10Y macro-carry profile with Calibrated Rule 4 (0.64/0.36/0.68)"
    },
    "AUDUSD": {
        "timeframe": "M15",
        "sl_pips": 14.0,
        "tp_pips": 28.0,
        "max_hold_bars": 10,
        "filter_chop": 1,
        "engine_mode": "LightGBM ML Conviction",
        "enable_breakeven": 0,
        "breakeven_trigger_pips": 8.0,
        "enable_trailing": 0,
        "trail_dist_pips": 10.0,
        "half_life_days": 180,
        "use_meta_model": 1,
        "meta_threshold": 0.08,
        "max_spread_pips": 1.5,
        "block_rollover": 1,
        "enable_china_macro_pause": 1,
        "midpoint_tp_pct": 0.50,
        "notes": "Aussie commodity & Asian growth profile"
    },
    "GBPJPY": {
        "timeframe": "M15",
        "sl_pips": 35.0,
        "tp_pips": 80.0,
        "max_hold_bars": 24,
        "filter_chop": 1,
        "engine_mode": "LightGBM ML Conviction",
        "enable_breakeven": 0,
        "breakeven_trigger_pips": 25.0,
        "enable_trailing": 0,
        "trail_dist_pips": 25.0,
        "half_life_days": 90,
        "use_meta_model": 0,
        "use_model3": 1,
        "meta_threshold": 0.52,
        "model3_threshold": 0.52,
        "max_spread_pips": 2.5,
        "block_rollover": 1,
        "midpoint_tp_pct": 0.60,
        "enable_rolling_alpha_exit": 1,
        "alpha_exit_min_r": 1.2,
        "alpha_exit_flip_thr": 0.48,
        "enable_uj_momentum_filter": 1,
        "uj_momentum_thr": -0.0005,
        "enable_falling_knife_guard": 1,
        "max_h1_ema50_dist_atr": -2.0,
        "max_d1_ema50_dist_atr": -1.5,
        "notes": "The Dragon high-trend carry momentum profile with Calibrated UJ Drag Gate, Alpha Exit & Master Anti-Knife Shield"
    },
    "EURJPY": {
        "timeframe": "M15",
        "sl_pips": 25.0,
        "tp_pips": 60.0,
        "max_hold_bars": 24,
        "filter_chop": 1,
        "engine_mode": "LightGBM ML Conviction",
        "enable_breakeven": 0,
        "breakeven_trigger_pips": 20.0,
        "enable_trailing": 0,
        "trail_dist_pips": 20.0,
        "half_life_days": 90,
        "use_meta_model": 0,
        "use_model3": 1,
        "meta_threshold": 0.52,
        "model3_threshold": 0.52,
        "max_spread_pips": 2.0,
        "block_rollover": 1,
        "midpoint_tp_pct": 0.50,
        "notes": "Euro-Yen monetary policy divergence profile"
    },
    "USDCAD": {
        "timeframe": "M15",
        "sl_pips": 20.0,
        "tp_pips": 45.0,
        "max_hold_bars": 16,
        "filter_chop": 1,
        "engine_mode": "LightGBM ML Conviction",
        "enable_breakeven": 0,
        "breakeven_trigger_pips": 14.0,
        "enable_trailing": 0,
        "trail_dist_pips": 15.0,
        "half_life_days": 90,
        "use_meta_model": 0,
        "use_model3": 1,
        "meta_threshold": 0.52,
        "model3_threshold": 0.52,
        "max_spread_pips": 1.8,
        "block_rollover": 1,
        "midpoint_tp_pct": 0.50,
        "notes": "The Loonie North American oil-macro profile"
    },
    "XAUUSD": {
        "timeframe": "M15",
        "sl_pips": 50.0,
        "tp_pips": 120.0,
        "max_hold_bars": 16,
        "filter_chop": 1,
        "engine_mode": "M1+M3 Momentum & SM1 Swing Alpha Dual Portfolio",
        "enable_breakeven": 0,
        "breakeven_trigger_pips": 0.0,
        "enable_trailing": 0,
        "trail_dist_pips": 0.0,
        "half_life_days": 90,
        "use_meta_model": 0,
        "use_model3": 1,
        "meta_threshold": 0.45,
        "model3_threshold": 0.45,
        "max_spread_pips": 3.5,
        "block_rollover": 1,
        "midpoint_tp_pct": 0.50,
        "target_mode": "Dynamic ATR Multipliers",
        "sl_atr_mult": 1.2,
        "tp_atr_mult": 2.5,
        "enable_rolling_alpha_exit": 1,
        "alpha_exit_min_r": 0.8,
        "enable_alpha_decay_exit": 1,
        "alpha_decay_min_r": 1.0,
        "alpha_decay_long_thr": 0.52,
        "alpha_decay_short_thr": 0.48,
        "enable_friday_derisk": 1,
        "friday_cutoff_utc": 14,
        "enable_h1_sniper_overlay": 1,
        "h1_bull_thresh": 0.50,
        "h1_bear_thresh": 0.50,
        "notes": "Full Enhanced Dual Portfolio (M1+M3 1.2x/2.5x with 2-Tier Alpha Exit & Friday 14:00 Cutoff + SM1 1.0x/3.0x with H1 TrendNet Alignment Gate)"
    },
    "AUDNZD": {
        "timeframe": "M15",
        "sl_pips": 15.0,
        "tp_pips": 30.0,
        "max_hold_bars": 12,
        "filter_chop": 1,
        "engine_mode": "LightGBM ML Conviction",
        "enable_breakeven": 0,
        "breakeven_trigger_pips": 10.0,
        "enable_trailing": 0,
        "trail_dist_pips": 10.0,
        "half_life_days": 90,
        "use_meta_model": 0,
        "use_model3": 1,
        "meta_threshold": 0.50,
        "model3_threshold": 0.65,
        "long_thresh": 0.55,
        "short_thresh": 0.45,
        "target_mode": "Dynamic ATR Multipliers",
        "sl_atr_mult": 1.8,
        "tp_atr_mult": 2.8,
        "max_spread_pips": 2.2,
        "block_rollover": 1,
        "midpoint_tp_pct": 0.50,
        "long_slope_filter": "Continuous 2-Bar (-10m <= -5m <= T0)",
        "short_slope_filter": "Continuous 2-Bar (-10m >= -5m >= T0)",
        "entry_delay_min": 0,
        "enable_rolling_15m": 0,
        "session_window": "Global (24 Hours)",
        "notes": "Australasian monetary policy & terms-of-trade cross profile"
    }
}


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), timeout=10.0)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Initializes SQLite tables and default pair parameters if not already present."""
    with get_connection() as conn:
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS pair_parameters (
                symbol TEXT PRIMARY KEY,
                timeframe TEXT DEFAULT 'M15',
                sl_pips REAL NOT NULL,
                tp_pips REAL NOT NULL,
                max_hold_bars INTEGER NOT NULL,
                filter_chop INTEGER DEFAULT 1,
                engine_mode TEXT DEFAULT 'LightGBM ML Conviction',
                enable_breakeven INTEGER DEFAULT 0,
                breakeven_trigger_pips REAL DEFAULT 10.0,
                enable_trailing INTEGER DEFAULT 0,
                trail_dist_pips REAL DEFAULT 10.0,
                half_life_days INTEGER DEFAULT 90,
                use_meta_model INTEGER DEFAULT 1,
                meta_threshold REAL DEFAULT 0.52,
                updated_at TEXT NOT NULL,
                notes TEXT
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS optimization_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                run_timestamp TEXT NOT NULL,
                date_range TEXT NOT NULL,
                best_params_json TEXT NOT NULL,
                win_rate REAL,
                profit_factor REAL,
                net_return REAL,
                total_pips REAL,
                trades_count INTEGER
            )
        """)

        # Ensure schema migrations for ATR and lot size
        cursor.execute("PRAGMA table_info(pair_parameters)")
        existing_cols = [col[1] for col in cursor.fetchall()]
        if "target_mode" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN target_mode TEXT DEFAULT 'ATR Multipliers'")
        if "sl_atr_mult" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN sl_atr_mult REAL DEFAULT 1.5")
        if "tp_atr_mult" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN tp_atr_mult REAL DEFAULT 3.0")
        if "lot_size" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN lot_size REAL DEFAULT 0.20")
        if "spread_pips" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN spread_pips REAL DEFAULT 1.0")
        if "long_thresh" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN long_thresh REAL DEFAULT 0.53")
        if "short_thresh" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN short_thresh REAL DEFAULT 0.47")
        if "filter_smc" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN filter_smc INTEGER DEFAULT 0")
        if "session_window" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN session_window TEXT DEFAULT 'All Sessions (24/5 Global)'")
        if "use_model3" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN use_model3 INTEGER DEFAULT 0")
        if "model3_threshold" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN model3_threshold REAL DEFAULT 0.50")
        if "enable_midpoint_check" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN enable_midpoint_check INTEGER DEFAULT 0")
        if "max_spread_pips" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN max_spread_pips REAL DEFAULT 1.8")
        if "block_rollover" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN block_rollover INTEGER DEFAULT 1")
        if "midpoint_tp_pct" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN midpoint_tp_pct REAL DEFAULT 0.50")
        if "enable_spread_armor" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN enable_spread_armor INTEGER DEFAULT 1")
        if "enable_china_macro_pause" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN enable_china_macro_pause INTEGER DEFAULT 0")
        if "sl_buffer_pips" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN sl_buffer_pips REAL DEFAULT 0.0")
        if "long_slope_filter" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN long_slope_filter TEXT DEFAULT 'Off'")
        if "short_slope_filter" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN short_slope_filter TEXT DEFAULT 'Off'")
        if "entry_delay_min" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN entry_delay_min INTEGER DEFAULT 0")
        if "enable_rolling_15m" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN enable_rolling_15m INTEGER DEFAULT 0")
        if "breakeven_trigger_atr_mult" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN breakeven_trigger_atr_mult REAL DEFAULT 0.65")
        if "breakeven_offset_pips" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN breakeven_offset_pips REAL DEFAULT 0.5")
        if "enable_rolling_alpha_exit" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN enable_rolling_alpha_exit INTEGER DEFAULT 0")
        if "enable_rolling_grace_10m" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN enable_rolling_grace_10m INTEGER DEFAULT 1")
        if "enable_macro_news_armor" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN enable_macro_news_armor INTEGER DEFAULT 1")
        if "enable_london_fix_filter" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN enable_london_fix_filter INTEGER DEFAULT 0")
        if "enable_asian_range_filter" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN enable_asian_range_filter INTEGER DEFAULT 0")
        if "enable_long_macro_wick_armor" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN enable_long_macro_wick_armor INTEGER DEFAULT 0")
        if "max_tp_pips_cap" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN max_tp_pips_cap REAL DEFAULT NULL")
        if "enable_london_open_buffer" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN enable_london_open_buffer INTEGER DEFAULT 1")
        if "post_exit_cooldown_bars" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN post_exit_cooldown_bars INTEGER DEFAULT 1")
        if "enable_tokyo_postfix_shield" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN enable_tokyo_postfix_shield INTEGER DEFAULT 1")
        if "enable_friday_derisk" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN enable_friday_derisk INTEGER DEFAULT 0")
        if "enable_ny_close_shield" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN enable_ny_close_shield INTEGER DEFAULT 0")
        if "enable_m15_sniper_overlay" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN enable_m15_sniper_overlay INTEGER DEFAULT 1")
        if "m15_sniper_bull_thr" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN m15_sniper_bull_thr REAL DEFAULT 0.52")
        if "m15_sniper_bear_thr" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN m15_sniper_bear_thr REAL DEFAULT 0.48")
        if "enable_h1_sniper_overlay" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN enable_h1_sniper_overlay INTEGER DEFAULT 1")
        if "h1_sniper_bull_thr" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN h1_sniper_bull_thr REAL DEFAULT 0.52")
        if "h1_sniper_bear_thr" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN h1_sniper_bear_thr REAL DEFAULT 0.48")
        if "portfolio_config_json" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN portfolio_config_json TEXT")
        if "alpha_exit_flip_thr" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN alpha_exit_flip_thr REAL DEFAULT 0.48")
        if "enable_uj_momentum_filter" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN enable_uj_momentum_filter INTEGER DEFAULT 1")
        if "uj_momentum_thr" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN uj_momentum_thr REAL DEFAULT -0.0005")
        if "enable_falling_knife_guard" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN enable_falling_knife_guard INTEGER DEFAULT 1")
        if "max_h1_ema50_dist_atr" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN max_h1_ema50_dist_atr REAL DEFAULT -2.0")
        if "max_d1_ema50_dist_atr" not in existing_cols:
            cursor.execute("ALTER TABLE pair_parameters ADD COLUMN max_d1_ema50_dist_atr REAL DEFAULT -1.5")

        # Seed default parameters if table is empty
        for sym, params in DEFAULT_PROFILES.items():
            cursor.execute("SELECT symbol FROM pair_parameters WHERE symbol = ?", (sym,))
            if not cursor.fetchone():
                now_str = datetime.now(timezone.utc).isoformat()
                cursor.execute("""
                    INSERT INTO pair_parameters (
                        symbol, timeframe, sl_pips, tp_pips, max_hold_bars, filter_chop,
                        engine_mode, enable_breakeven, breakeven_trigger_pips, enable_trailing,
                        trail_dist_pips, half_life_days, use_meta_model, meta_threshold, updated_at, notes
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    sym, params["timeframe"], params["sl_pips"], params["tp_pips"], params["max_hold_bars"],
                    params["filter_chop"], params["engine_mode"], params["enable_breakeven"],
                    params["breakeven_trigger_pips"], params["enable_trailing"], params["trail_dist_pips"],
                    params["half_life_days"], params["use_meta_model"], params["meta_threshold"],
                    now_str, params["notes"]
                ))
        conn.commit()


def get_pair_parameters(symbol: str) -> Dict[str, Any]:
    """Retrieves the active parameters for a currency pair."""
    init_db()
    norm_sym = symbol.replace("_", "").upper()
    pair_spread_defaults = {
        "EURUSD": 1.2, "GBPUSD": 1.8, "USDJPY": 1.4, "AUDUSD": 1.5,
        "GBPJPY": 2.5, "EURJPY": 2.0, "USDCAD": 1.8, "XAUUSD": 3.5
    }
    pair_midpoint_defaults = {
        "EURUSD": 0.55, "GBPJPY": 0.60
    }

    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM pair_parameters WHERE symbol = ?", (norm_sym,))
        row = cursor.fetchone()
        if row:
            d = dict(row)
            d["filter_chop"] = bool(d["filter_chop"])
            d["enable_breakeven"] = bool(d["enable_breakeven"])
            d["enable_trailing"] = bool(d["enable_trailing"])
            d["use_meta_model"] = bool(d["use_meta_model"])
            if "spread_pips" not in d or d["spread_pips"] is None:
                d["spread_pips"] = 1.0
            if "target_mode" not in d or not d["target_mode"]:
                d["target_mode"] = "Dynamic ATR Multipliers"
            if "long_thresh" not in d or d["long_thresh"] is None:
                d["long_thresh"] = 0.53
            if "short_thresh" not in d or d["short_thresh"] is None:
                d["short_thresh"] = 0.47
            d["filter_smc"] = bool(d.get("filter_smc", 0))
            d["session_window"] = d.get("session_window", "All Sessions (24/5 Global)")
            d["use_model3"] = bool(d.get("use_model3", 0))
            d["model3_threshold"] = float(d.get("model3_threshold", 0.50))
            d["enable_midpoint_check"] = bool(d.get("enable_midpoint_check", 0))
            d["max_spread_pips"] = float(d["max_spread_pips"]) if ("max_spread_pips" in d and d["max_spread_pips"] is not None) else pair_spread_defaults.get(norm_sym, 1.8)
            d["block_rollover"] = bool(d["block_rollover"]) if ("block_rollover" in d and d["block_rollover"] is not None) else True
            d["midpoint_tp_pct"] = float(d["midpoint_tp_pct"]) if ("midpoint_tp_pct" in d and d["midpoint_tp_pct"] is not None) else pair_midpoint_defaults.get(norm_sym, 0.50)
            d["enable_spread_armor"] = bool(d["enable_spread_armor"]) if ("enable_spread_armor" in d and d["enable_spread_armor"] is not None) else True
            d["enable_china_macro_pause"] = bool(d["enable_china_macro_pause"]) if ("enable_china_macro_pause" in d and d["enable_china_macro_pause"] is not None) else (norm_sym == "AUDUSD")
            d["sl_buffer_pips"] = float(d["sl_buffer_pips"]) if ("sl_buffer_pips" in d and d["sl_buffer_pips"] is not None) else 0.0
            d["long_slope_filter"] = str(d.get("long_slope_filter", "Off") or "Off")
            d["short_slope_filter"] = str(d.get("short_slope_filter", "Off") or "Off")
            d["entry_delay_min"] = int(d.get("entry_delay_min", 0) or 0)
            d["enable_rolling_15m"] = bool(d.get("enable_rolling_15m", 0))
            d["breakeven_trigger_atr_mult"] = float(d["breakeven_trigger_atr_mult"]) if ("breakeven_trigger_atr_mult" in d and d["breakeven_trigger_atr_mult"] is not None) else 0.65
            d["breakeven_offset_pips"] = float(d["breakeven_offset_pips"]) if ("breakeven_offset_pips" in d and d["breakeven_offset_pips"] is not None) else 0.5
            d["enable_rolling_alpha_exit"] = bool(d.get("enable_rolling_alpha_exit", 0))
            d["enable_rolling_grace_10m"] = bool(d.get("enable_rolling_grace_10m", 1))
            d["enable_macro_news_armor"] = bool(d.get("enable_macro_news_armor", 1))
            d["enable_london_fix_filter"] = bool(d.get("enable_london_fix_filter", 1 if norm_sym == "EURUSD" else 0))
            d["enable_asian_range_filter"] = bool(d.get("enable_asian_range_filter", 1 if norm_sym == "EURUSD" else 0))
            d["enable_long_macro_wick_armor"] = bool(d.get("enable_long_macro_wick_armor", 1 if norm_sym == "EURUSD" else 0))
            d["max_tp_pips_cap"] = float(d["max_tp_pips_cap"]) if ("max_tp_pips_cap" in d and d["max_tp_pips_cap"] is not None) else (24.0 if norm_sym == "EURUSD" else None)
            d["enable_london_open_buffer"] = bool(d.get("enable_london_open_buffer", 1))
            d["post_exit_cooldown_bars"] = int(d.get("post_exit_cooldown_bars", 1) or 1)
            d["alpha_exit_min_r"] = float(d.get("alpha_exit_min_r", 0.0) or 0.0)
            d["alpha_exit_flip_thr"] = float(d.get("alpha_exit_flip_thr", 0.48) or 0.48)
            d["enable_uj_momentum_filter"] = bool(d.get("enable_uj_momentum_filter", 1 if norm_sym == "GBPJPY" else 0))
            d["uj_momentum_thr"] = float(d.get("uj_momentum_thr", -0.0005) or -0.0005)
            d["enable_falling_knife_guard"] = bool(d.get("enable_falling_knife_guard", 1 if norm_sym == "GBPJPY" else 0))
            d["max_h1_ema50_dist_atr"] = float(d.get("max_h1_ema50_dist_atr", -2.0) or -2.0)
            d["max_d1_ema50_dist_atr"] = float(d.get("max_d1_ema50_dist_atr", -1.5) or -1.5)
            return d
            
    # Fallback to default
    fallback = DEFAULT_PROFILES.get(norm_sym, DEFAULT_PROFILES["EURUSD"]).copy()
    fallback["symbol"] = norm_sym
    fallback["enable_london_open_buffer"] = True
    fallback["post_exit_cooldown_bars"] = 1
    fallback["filter_chop"] = bool(fallback["filter_chop"])
    fallback["enable_breakeven"] = bool(fallback.get("enable_breakeven", False))
    fallback["breakeven_trigger_atr_mult"] = 0.65
    fallback["breakeven_trigger_pips"] = 10.0
    fallback["breakeven_offset_pips"] = 0.5
    fallback["enable_trailing"] = bool(fallback["enable_trailing"])
    fallback["use_meta_model"] = bool(fallback["use_meta_model"])
    fallback["target_mode"] = "Dynamic ATR Multipliers"
    fallback["sl_atr_mult"] = 1.5
    fallback["tp_atr_mult"] = 3.0
    fallback["sl_buffer_pips"] = 0.0
    fallback["lot_size"] = 0.20
    fallback["spread_pips"] = 1.0
    fallback["long_thresh"] = 0.53
    fallback["short_thresh"] = 0.47
    fallback["filter_smc"] = False
    fallback["session_window"] = "All Sessions (24/5 Global)"
    fallback["use_model3"] = False
    fallback["model3_threshold"] = 0.50
    fallback["enable_midpoint_check"] = False
    fallback["max_spread_pips"] = pair_spread_defaults.get(norm_sym, 1.8)
    fallback["block_rollover"] = True
    fallback["midpoint_tp_pct"] = pair_midpoint_defaults.get(norm_sym, 0.50)
    fallback["enable_spread_armor"] = True
    fallback["enable_china_macro_pause"] = (norm_sym == "AUDUSD")
    fallback["enable_macro_news_armor"] = True
    fallback["enable_london_fix_filter"] = (norm_sym == "EURUSD")
    fallback["enable_asian_range_filter"] = (norm_sym == "EURUSD")
    fallback["enable_long_macro_wick_armor"] = (norm_sym == "EURUSD")
    fallback["max_tp_pips_cap"] = 24.0 if norm_sym == "EURUSD" else None
    fallback["long_slope_filter"] = "Off"
    fallback["short_slope_filter"] = "Off"
    fallback["entry_delay_min"] = 0
    fallback["enable_rolling_15m"] = False
    fallback["enable_rolling_alpha_exit"] = True
    fallback["enable_rolling_grace_10m"] = True
    fallback["alpha_exit_min_r"] = 0.0
    fallback["alpha_exit_flip_thr"] = 0.48
    fallback["enable_uj_momentum_filter"] = (norm_sym == "GBPJPY")
    fallback["uj_momentum_thr"] = -0.0005
    fallback["enable_falling_knife_guard"] = (norm_sym == "GBPJPY")
    fallback["max_h1_ema50_dist_atr"] = -2.0
    fallback["max_d1_ema50_dist_atr"] = -1.5
    fallback["updated_at"] = datetime.now(timezone.utc).isoformat()
    return fallback


def save_pair_parameters(symbol: str, params: Dict[str, Any]) -> bool:
    """Updates active parameters in SQLite DB."""
    init_db()
    norm_sym = symbol.replace("_", "").upper()
    now_str = datetime.now(timezone.utc).isoformat()
    
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO pair_parameters (
                symbol, timeframe, sl_pips, tp_pips, max_hold_bars, filter_chop,
                engine_mode, enable_breakeven, breakeven_trigger_pips, enable_trailing,
                trail_dist_pips, half_life_days, use_meta_model, meta_threshold, updated_at, notes,
                target_mode, sl_atr_mult, tp_atr_mult, lot_size, spread_pips, long_thresh, short_thresh, filter_smc, session_window,
                use_model3, model3_threshold, enable_midpoint_check,
                max_spread_pips, block_rollover, midpoint_tp_pct, enable_spread_armor, enable_china_macro_pause,
                sl_buffer_pips, long_slope_filter, short_slope_filter, entry_delay_min, enable_rolling_15m,
                breakeven_trigger_atr_mult, breakeven_offset_pips, enable_rolling_alpha_exit, enable_rolling_grace_10m,
                enable_macro_news_armor, enable_london_fix_filter, enable_asian_range_filter, enable_long_macro_wick_armor, max_tp_pips_cap,
                alpha_exit_min_r, alpha_exit_flip_thr, enable_uj_momentum_filter, uj_momentum_thr,
                enable_falling_knife_guard, max_h1_ema50_dist_atr, max_d1_ema50_dist_atr
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(symbol) DO UPDATE SET
                timeframe=excluded.timeframe,
                sl_pips=excluded.sl_pips,
                tp_pips=excluded.tp_pips,
                max_hold_bars=excluded.max_hold_bars,
                filter_chop=excluded.filter_chop,
                engine_mode=excluded.engine_mode,
                enable_breakeven=excluded.enable_breakeven,
                breakeven_trigger_pips=excluded.breakeven_trigger_pips,
                enable_trailing=excluded.enable_trailing,
                trail_dist_pips=excluded.trail_dist_pips,
                half_life_days=excluded.half_life_days,
                use_meta_model=excluded.use_meta_model,
                meta_threshold=excluded.meta_threshold,
                updated_at=excluded.updated_at,
                notes=excluded.notes,
                target_mode=excluded.target_mode,
                sl_atr_mult=excluded.sl_atr_mult,
                tp_atr_mult=excluded.tp_atr_mult,
                lot_size=excluded.lot_size,
                spread_pips=excluded.spread_pips,
                long_thresh=excluded.long_thresh,
                short_thresh=excluded.short_thresh,
                filter_smc=excluded.filter_smc,
                session_window=excluded.session_window,
                use_model3=excluded.use_model3,
                model3_threshold=excluded.model3_threshold,
                enable_midpoint_check=excluded.enable_midpoint_check,
                max_spread_pips=excluded.max_spread_pips,
                block_rollover=excluded.block_rollover,
                midpoint_tp_pct=excluded.midpoint_tp_pct,
                enable_spread_armor=excluded.enable_spread_armor,
                enable_china_macro_pause=excluded.enable_china_macro_pause,
                sl_buffer_pips=excluded.sl_buffer_pips,
                long_slope_filter=excluded.long_slope_filter,
                short_slope_filter=excluded.short_slope_filter,
                entry_delay_min=excluded.entry_delay_min,
                enable_rolling_15m=excluded.enable_rolling_15m,
                breakeven_trigger_atr_mult=excluded.breakeven_trigger_atr_mult,
                breakeven_offset_pips=excluded.breakeven_offset_pips,
                enable_rolling_alpha_exit=excluded.enable_rolling_alpha_exit,
                enable_rolling_grace_10m=excluded.enable_rolling_grace_10m,
                enable_macro_news_armor=excluded.enable_macro_news_armor,
                enable_london_fix_filter=excluded.enable_london_fix_filter,
                enable_asian_range_filter=excluded.enable_asian_range_filter,
                enable_long_macro_wick_armor=excluded.enable_long_macro_wick_armor,
                max_tp_pips_cap=excluded.max_tp_pips_cap,
                alpha_exit_min_r=excluded.alpha_exit_min_r,
                alpha_exit_flip_thr=excluded.alpha_exit_flip_thr,
                enable_uj_momentum_filter=excluded.enable_uj_momentum_filter,
                uj_momentum_thr=excluded.uj_momentum_thr,
                enable_falling_knife_guard=excluded.enable_falling_knife_guard,
                max_h1_ema50_dist_atr=excluded.max_h1_ema50_dist_atr,
                max_d1_ema50_dist_atr=excluded.max_d1_ema50_dist_atr
        """, (
            norm_sym,
            params.get("timeframe", "M15"),
            float(params.get("sl_pips", 15.0)),
            float(params.get("tp_pips", 30.0)),
            int(params.get("max_hold_bars", 12)),
            1 if params.get("filter_chop", True) else 0,
            params.get("engine_mode", "LightGBM ML Conviction"),
            1 if params.get("enable_breakeven", False) else 0,
            float(params.get("breakeven_trigger_pips", 10.0)),
            1 if params.get("enable_trailing", False) else 0,
            float(params.get("trail_dist_pips", 10.0)),
            int(params.get("half_life_days", 90)),
            1 if params.get("use_meta_model", True) else 0,
            float(params.get("meta_threshold", 0.08)),
            now_str,
            params.get("notes", "Updated from UI Strategy Studio"),
            params.get("target_mode", "ATR Multipliers"),
            float(params.get("sl_atr_mult", 1.5)),
            float(params.get("tp_atr_mult", 3.0)),
            float(params.get("lot_size", 0.20)),
            float(params.get("spread_pips", 1.0)),
            float(params.get("long_thresh", 0.53)),
            float(params.get("short_thresh", 0.47)),
            1 if params.get("filter_smc", False) else 0,
            params.get("session_window", "All Sessions (24/5 Global)"),
            1 if params.get("use_model3", False) else 0,
            float(params.get("model3_threshold", 0.50)),
            1 if params.get("enable_midpoint_check", False) else 0,
            float(params.get("max_spread_pips", 1.8)),
            1 if params.get("block_rollover", True) else 0,
            float(params.get("midpoint_tp_pct", 0.50)),
            1 if params.get("enable_spread_armor", True) else 0,
            1 if params.get("enable_china_macro_pause", norm_sym == "AUDUSD") else 0,
            float(params.get("sl_buffer_pips", 0.0)),
            str(params.get("long_slope_filter", "Off")),
            str(params.get("short_slope_filter", "Off")),
            int(params.get("entry_delay_min", 0)),
            1 if params.get("enable_rolling_15m", False) else 0,
            float(params.get("breakeven_trigger_atr_mult", 0.65)),
            float(params.get("breakeven_offset_pips", 0.5)),
            1 if params.get("enable_rolling_alpha_exit", False) else 0,
            1 if params.get("enable_rolling_grace_10m", True) else 0,
            1 if params.get("enable_macro_news_armor", True) else 0,
            1 if params.get("enable_london_fix_filter", False) else 0,
            1 if params.get("enable_asian_range_filter", False) else 0,
            1 if params.get("enable_long_macro_wick_armor", False) else 0,
            float(params["max_tp_pips_cap"]) if (params.get("max_tp_pips_cap") is not None) else None,
            float(params.get("alpha_exit_min_r", 0.0) or 0.0),
            float(params.get("alpha_exit_flip_thr", 0.48) or 0.48),
            1 if params.get("enable_uj_momentum_filter", (norm_sym == "GBPJPY")) else 0,
            float(params.get("uj_momentum_thr", -0.0005) or -0.0005),
            1 if params.get("enable_falling_knife_guard", (norm_sym == "GBPJPY")) else 0,
            float(params.get("max_h1_ema50_dist_atr", -2.0) or -2.0),
            float(params.get("max_d1_ema50_dist_atr", -1.5) or -1.5)
        ))
        conn.commit()
    return True


def record_optimization_run(
    symbol: str,
    date_range: str,
    best_params: Dict[str, Any],
    win_rate: float,
    profit_factor: float,
    net_return: float,
    total_pips: float,
    trades_count: int
):
    """Logs an optimization search run into SQLite audit history."""
    init_db()
    norm_sym = symbol.replace("_", "").upper()
    now_str = datetime.now(timezone.utc).isoformat()
    
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO optimization_history (
                symbol, run_timestamp, date_range, best_params_json,
                win_rate, profit_factor, net_return, total_pips, trades_count
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            norm_sym, now_str, date_range, json.dumps(best_params),
            win_rate, profit_factor, net_return, total_pips, trades_count
        ))
        conn.commit()


def get_latest_optimizations(limit: int = 20) -> List[Dict[str, Any]]:
    """Retrieves recent parameter optimization records."""
    init_db()
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM optimization_history ORDER BY id DESC LIMIT ?", (limit,))
        rows = cursor.fetchall()
        return [dict(r) for r in rows]


def sync_portfolio_configs_to_db():
    """Syncs trading/dual_config.json into the SQLite database pair_parameters."""
    init_db()
    cfg_file = PROJECT_ROOT / "trading" / "dual_config.json"
    if not cfg_file.exists():
        return
    with open(cfg_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    with get_connection() as conn:
        cursor = conn.cursor()
        for sym, cfg in data.items():
            if not isinstance(cfg, dict):
                continue
            cursor.execute("SELECT symbol FROM pair_parameters WHERE symbol = ?", (sym,))
            now_str = datetime.now(timezone.utc).isoformat()
            cfg_str = json.dumps(cfg)
            if cursor.fetchone():
                cursor.execute("""
                    UPDATE pair_parameters 
                    SET portfolio_config_json = ?, updated_at = ?
                    WHERE symbol = ?
                """, (cfg_str, now_str, sym))
            else:
                cursor.execute("""
                    INSERT INTO pair_parameters (symbol, timeframe, sl_pips, tp_pips, max_hold_bars, filter_chop, portfolio_config_json, updated_at)
                    VALUES (?, 'M15', 20.0, 40.0, 16, 1, ?, ?)
                """, (sym, cfg_str, now_str))
        conn.commit()


def get_portfolio_config(symbol: str) -> Dict[str, Any]:
    """Retrieves portfolio config from SQLite with dual_config.json fallback."""
    init_db()
    norm_sym = symbol.replace("_", "").upper()
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT portfolio_config_json FROM pair_parameters WHERE symbol = ?", (norm_sym,))
        row = cursor.fetchone()
        if row and row["portfolio_config_json"]:
            try:
                return json.loads(row["portfolio_config_json"])
            except Exception:
                pass
    # Fallback to dual_config.json
    cfg_file = PROJECT_ROOT / "trading" / "dual_config.json"
    if cfg_file.exists():
        with open(cfg_file, "r", encoding="utf-8") as f:
            return json.load(f).get(norm_sym, {})
    return {}


if __name__ == "__main__":
    init_db()
    sync_portfolio_configs_to_db()
    print("Database initialized at:", DB_PATH)
    eur = get_pair_parameters("EURUSD")
    print("EURUSD Active Parameters from DB:")
    for k, v in eur.items():
        print(f"  {k}: {v}")
    gbp_cfg = get_portfolio_config("GBPUSD")
    print("\nGBPUSD Portfolio Config from DB:")
    print(json.dumps(gbp_cfg.get("M1_M3", {}), indent=2))

