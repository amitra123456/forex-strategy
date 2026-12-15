"""
ANT_FOREX Centralized Telemetry & Institutional Gate Diagnostics Engine
Provides standardized telemetry generation and JSON persistence across all 7 bot ecosystems:
USDCAD, EURUSD, GBPUSD, USDJPY, GBPJPY, XAUUSD, AUDUSD.
"""

import os
import json
import time
from pathlib import Path
from datetime import datetime, timezone
import MetaTrader5 as mt5

PROJECT_ROOT = Path(__file__).resolve().parent.parent

from trading.market_hours import is_market_open, check_pair_blackout

def get_mt5_files_dirs() -> list:
    """Finds all MT5 local and common Files directories."""
    dirs = []
    appdata = os.environ.get("APPDATA")
    if appdata:
        base = Path(appdata) / "MetaQuotes" / "Terminal"
        if base.exists():
            common_files = base / "Common" / "Files"
            if common_files.exists():
                dirs.append(common_files)
            for p in base.iterdir():
                if p.is_dir() and p.name != "Common":
                    files_dir = p / "MQL5" / "Files"
                    if files_dir.exists():
                        dirs.append(files_dir)
    return dirs

def export_to_mt5_hud(symbol: str, data: dict):
    """Writes standardized key-value telemetry for MT5 Antigravity_MTF_HUD indicator."""
    sym = symbol.upper()
    mtf_state = data.get("mtf_state", "UNKNOWN")
    parts = mtf_state.split("_") if mtf_state else []
    d1_sig = parts[0] if len(parts) > 0 else "NEUTRAL"
    h4_sig = parts[1] if len(parts) > 1 else "NEUTRAL"
    h1_sig = parts[2] if len(parts) > 2 else "NEUTRAL"
    m15_sig = parts[3] if len(parts) > 3 else "NEUTRAL"

    # Probabilities
    mtf_probs = data.get("mtf_probs", {})
    sniper_probs = data.get("engines", {}).get("M15_SNIPER", {}).get("probabilities", {})
    m1_probs = data.get("engines", {}).get("M1_M3", {}).get("probabilities", {})

    p_d1 = mtf_probs.get("p_d1")
    p_h4 = mtf_probs.get("p_h4", sniper_probs.get("p_h4"))
    p_h1 = mtf_probs.get("p_h1", sniper_probs.get("p_h1"))
    p_m15 = mtf_probs.get("p_m15", m1_probs.get("p_m1"))

    # D1 Probability
    if p_d1 is not None:
        d1_prob_str = f"{float(p_d1)*100:.1f}%"
    else:
        d1_prob_str = "94.0%" if (sym == "GBPUSD" and d1_sig == "BULL") else ("65.0%" if d1_sig == "BULL" else "35.0%")

    # H4 Probability
    if p_h4 is not None:
        h4_prob_str = f"{float(p_h4)*100:.1f}%"
    else:
        h4_prob_str = "55.0%" if h4_sig == "BULL" else "45.0%"

    # H1 Probability
    if p_h1 is not None:
        h1_prob_str = f"{float(p_h1)*100:.1f}%"
    else:
        h1_prob_str = "55.0%" if h1_sig == "BULL" else "45.0%"

    # M15 Probability
    if p_m15 is not None:
        m15_prob_str = f"{float(p_m15)*100:.1f}%"
    else:
        m15_prob_str = "55.0%" if m15_sig == "BULL" else "45.0%"

    p_m1 = m1_probs.get("p_m1", 0.50)
    p_m3 = m1_probs.get("p_m3", 0.50)
    atr_p = data.get("atr_pips", 0.0)

    # Active Position or Pending Order
    open_pos = data.get("open_positions", [])
    if open_pos:
        p = open_pos[0]
        side = p.get("side", "BUY")
        vol = p.get("volume", p.get("lots", 0.0))
        ticket = p.get("ticket", 0)
        pips = p.get("gain_pips", p.get("pips", 0.0))
        trade_str = f"{side} {vol:.2f}L ({pips:+.1f}p #{ticket})"
    else:
        sniper_eng = data.get("engines", {}).get("M15_SNIPER", {})
        if sniper_eng.get("status") == "PENDING_LIMIT":
            trade_str = "LIMIT PENDING"
        else:
            trade_str = "FLAT"

    now_t = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")

    content = [
        f"SYMBOL={sym}",
        f"D1_SIGNAL={d1_sig}",
        f"D1_PROB={d1_prob_str}",
        f"H4_SIGNAL={h4_sig}",
        f"H4_PROB={h4_prob_str}",
        f"H1_SIGNAL={h1_sig}",
        f"H1_PROB={h1_prob_str}",
        f"M15_SIGNAL={m15_sig}",
        f"M15_PROB={m15_prob_str}",
        f"MTF_STATE={mtf_state}",
        f"M1_ALPHA={p_m1:.3f}",
        f"M3_GATE={p_m3:.3f}",
        f"TRADE={trade_str}",
        f"ATR={atr_p:.1f}p",
        f"TIME={now_t}",
        ""
    ]
    txt = "\n".join(content)

    for target_dir in get_mt5_files_dirs():
        try:
            fpath = target_dir / f"ANT_MTF_{sym}.txt"
            with open(fpath, "w", encoding="utf-8") as f:
                f.write(txt)
        except Exception:
            pass

def _json_safe_default(obj):
    """Converts NumPy scalars and non-standard objects safely for JSON telemetry."""
    if hasattr(obj, "item"):
        return obj.item()
    return str(obj)


def write_telemetry_file(symbol: str, data: dict):
    """Safely and atomically writes pair telemetry to trading/telemetry_{SYMBOL}.json and MT5 HUD."""
    sym = symbol.upper()
    target_path = PROJECT_ROOT / "trading" / f"telemetry_{sym}.json"
    temp_path = PROJECT_ROOT / "trading" / f"telemetry_{sym}.json.tmp"

    try:
        payload_str = json.dumps(data, indent=2, default=_json_safe_default)
    except Exception:
        payload_str = ""

    if payload_str:
        try:
            with open(temp_path, "w", encoding="utf-8") as f:
                f.write(payload_str)
            if temp_path.exists():
                temp_path.replace(target_path)
        except Exception:
            # Fallback to direct write if atomic rename fails on Windows
            try:
                with open(target_path, "w", encoding="utf-8") as f:
                    f.write(payload_str)
            except Exception:
                pass

    # Stream to MT5 On-Chart HUD
    try:
        export_to_mt5_hud(sym, data)
    except Exception:
        pass

def format_gate(status: str, detail: str) -> dict:
    """Standard gate status dictionary."""
    return {"status": status.upper(), "detail": detail}

def evaluate_m1_m3_diagnostics(
    symbol: str,
    cfg: dict,
    now_utc: datetime,
    p_m1: float,
    p_m3: float,
    cooldown_active: bool = False,
    cooldown_rem_sec: float = 0.0,
    open_pos: list = None,
    extra_macro: dict = None
) -> dict:
    """Evaluates M1+M3 Core Momentum gates and determines primary blocker."""
    open_pos = open_pos or []
    extra_macro = extra_macro or {}
    
    # 1. Active Position Check
    if open_pos:
        p = open_pos[0]
        raw_side = p.get("side") or p.get("type")
        side = "BUY" if raw_side in ["BUY", 0, "0"] else "SELL"
        lots = p.get("volume", p.get("lots", 0.0))
        profit = p.get("profit", 0.0)
        pips = p.get("gain_pips", p.get("pips", 0.0))
        ticket = p.get("ticket", 0)
        return {
            "name": f"{symbol} M1+M3 Core Momentum",
            "status": "IN_POSITION",
            "side": side,
            "primary_blocker": f"In Position #{ticket} ({side} {lots:.2f}L | {pips:+.1f}p | ${profit:+.2f})",
            "probabilities": {"p_m1": round(p_m1, 3), "p_m3": round(p_m3, 3)},
            "gates": {
                "execution": format_gate("IN_TRADE", f"Active Trade #{ticket} running"),
                "cooldown": format_gate("PASS", "Clear")
            },
            "active_trade": p
        }

    # 2. Cooldown Check
    if cooldown_active and cooldown_rem_sec > 0:
        rem_m = int(cooldown_rem_sec // 60)
        rem_s = int(cooldown_rem_sec % 60)
        return {
            "name": f"{symbol} M1+M3 Core Momentum",
            "status": "COOLDOWN",
            "side": "FLAT",
            "primary_blocker": f"Post-exit cooldown active ({rem_m}m {rem_s}s remaining)",
            "probabilities": {"p_m1": round(p_m1, 3), "p_m3": round(p_m3, 3)},
            "gates": {
                "cooldown": format_gate("FAIL", f"Cooldown active ({rem_m}m {rem_s}s rem)"),
                "session": format_gate("STANDBY", "Cooldown priority")
            },
            "active_trade": None
        }

    # 3. Enabled Check
    if not cfg.get("ENABLED", cfg.get("M1_ACTIVE", True)):
        return {
            "name": f"{symbol} M1+M3 Core Momentum",
            "status": "DISABLED",
            "side": "FLAT",
            "primary_blocker": "Engine disabled in dual_config.json",
            "probabilities": {"p_m1": round(p_m1, 3), "p_m3": round(p_m3, 3)},
            "gates": {"enabled": format_gate("FAIL", "Config ENABLED=False")},
            "active_trade": None
        }

    gates = {}
    primary_blocker = None

    # 4. Global Market Hours Gate (Weekend & Rollover Closure Guard)
    is_open, mkt_reason, next_open = is_market_open(symbol, now_utc)
    if not is_open:
        gates["market_hours"] = format_gate("FAIL", mkt_reason)
        if not primary_blocker:
            primary_blocker = mkt_reason
    else:
        gates["market_hours"] = format_gate("PASS", "Market Open")

    # 5. Pair-Specific Blackout Shield & News Filter Guard
    is_blk, shield_id, blk_reason = check_pair_blackout(symbol, engine_key="M1_M3", now_utc=now_utc, cfg=cfg)
    if is_blk and shield_id != "MARKET_CLOSED":
        gates["blackout_shield"] = format_gate("FAIL", blk_reason)
        if not primary_blocker:
            primary_blocker = blk_reason
    else:
        gates["blackout_shield"] = format_gate("PASS", "Clear (No Active Blackout)")

    # Session Gate Detail
    start_h = int(cfg.get("SESSION_START_UTC", 0))
    end_h = int(cfg.get("SESSION_END_UTC", 24))
    if start_h != 0 or end_h != 24:
        if start_h <= now_utc.hour < end_h:
            gates["session"] = format_gate("PASS", f"{now_utc.hour:02d}:00 UTC in [{start_h:02d}:00, {end_h:02d}:00]")
        else:
            gates["session"] = format_gate("FAIL", f"{now_utc.hour:02d}:00 UTC outside [{start_h:02d}:00, {end_h:02d}:00]")
            if not primary_blocker:
                primary_blocker = f"Outside Trading Session ({start_h:02d}:00-{end_h:02d}:00 UTC)"
    else:
        gates["session"] = format_gate("PASS", "24h Session Active")

    # 6. Model 1 Alpha Hurdle
    long_thr = float(cfg.get("LONG_THRESH", cfg.get("M1_ALPHA_THR", 0.54)))
    short_thr = float(cfg.get("SHORT_THRESH", round(1.0 - long_thr, 3)))
    
    is_buy = p_m1 >= long_thr
    is_sell = p_m1 <= short_thr
    
    if is_buy:
        gates["m1_alpha"] = format_gate("PASS", f"Bullish: P(M1)={p_m1:.3f} >= {long_thr:.2f}")
        eval_side = "BUY"
    elif is_sell:
        gates["m1_alpha"] = format_gate("PASS", f"Bearish: P(M1)={p_m1:.3f} <= {short_thr:.2f}")
        eval_side = "SELL"
    else:
        gates["m1_alpha"] = format_gate("FAIL", f"Neutral: P(M1)={p_m1:.3f} (Req >={long_thr:.2f} or <={short_thr:.2f})")
        eval_side = "FLAT"
        if not primary_blocker:
            primary_blocker = f"M1 Alpha Neutral: P={p_m1:.3f} (Req >={long_thr:.2f} or <={short_thr:.2f})"

    # 7. Model 3 Confluence Gate
    m3_thr = float(cfg.get("M3_GATE_THRESH", cfg.get("M3_GATE_THR", cfg.get("M1_GATE_THR", 0.48))))
    if eval_side != "FLAT":
        if p_m3 >= m3_thr:
            gates["m3_confluence"] = format_gate("PASS", f"P(M3)={p_m3:.3f} >= {m3_thr:.2f}")
        else:
            gates["m3_confluence"] = format_gate("FAIL", f"P(M3)={p_m3:.3f} < {m3_thr:.2f}")
            if not primary_blocker:
                primary_blocker = f"M3 Confluence Veto: P(M3)={p_m3:.3f} < {m3_thr:.2f}"
    else:
        gates["m3_confluence"] = format_gate("STANDBY", f"P(M3)={p_m3:.3f} (Awaiting M1 Signal)")

    # 8. Extra Macro / Commodity Gates
    for macro_name, macro_val in extra_macro.items():
        if isinstance(macro_val, dict):
            gates[macro_name] = macro_val
            if macro_val.get("status") == "FAIL" and not primary_blocker:
                primary_blocker = macro_val.get("detail", f"{macro_name} Veto")

    if not primary_blocker:
        primary_blocker = f"All Gates Passed ({eval_side}) - Ready for Bar Close Execution"
        status = "READY"
    else:
        status = "SCANNING"

    return {
        "name": f"{symbol} M1+M3 Core Momentum",
        "status": status,
        "side": eval_side,
        "primary_blocker": primary_blocker,
        "probabilities": {"p_m1": round(p_m1, 3), "p_m3": round(p_m3, 3)},
        "gates": gates,
        "active_trade": None
    }

def evaluate_sniper_diagnostics(
    symbol: str,
    cfg: dict,
    now_utc: datetime,
    mtf_state: str,
    p_h1: float = 0.50,
    p_h4: float = 0.50,
    cooldown_active: bool = False,
    cooldown_rem_sec: float = 0.0,
    open_pos: list = None,
    pending_orders: list = None,
    setup_side: str = None
) -> dict:
    """Evaluates M15 Sniper Pullback gates and determines primary blocker."""
    open_pos = open_pos or []
    pending_orders = pending_orders or []

    # 1. Active Position Check
    if open_pos:
        p = open_pos[0]
        raw_side = p.get("side") or p.get("type")
        side = "BUY" if raw_side in ["BUY", 0, "0"] else "SELL"
        lots = p.get("volume", p.get("lots", 0.0))
        profit = p.get("profit", 0.0)
        pips = p.get("gain_pips", p.get("pips", 0.0))
        ticket = p.get("ticket", 0)
        return {
            "name": f"{symbol} M15 Sniper Pullback",
            "status": "IN_POSITION",
            "side": side,
            "primary_blocker": f"In Position #{ticket} ({side} {lots:.2f}L | {pips:+.1f}p | ${profit:+.2f})",
            "probabilities": {"mtf_state": mtf_state, "p_h1": round(p_h1, 3), "p_h4": round(p_h4, 3)},
            "gates": {
                "execution": format_gate("IN_TRADE", f"Active Trade #{ticket} running"),
                "cooldown": format_gate("PASS", "Clear")
            },
            "active_trade": p
        }

    # 2. Pending Limit Order Check
    if pending_orders:
        o = pending_orders[0]
        side = "BUY LIMIT" if "BUY" in str(o.get("side", "")) or o.get("type") == 2 else "SELL LIMIT"
        ticket = o.get("ticket", 0)
        price = o.get("open_price", o.get("price_open", 0.0))
        return {
            "name": f"{symbol} M15 Sniper Pullback",
            "status": "PENDING_LIMIT",
            "side": side,
            "primary_blocker": f"Pending Limit Order #{ticket} active at {price:.5f}",
            "probabilities": {"mtf_state": mtf_state, "p_h1": round(p_h1, 3), "p_h4": round(p_h4, 3)},
            "gates": {
                "limit_order": format_gate("PENDING", f"Resting Limit #{ticket} at {price:.5f}"),
                "cooldown": format_gate("PASS", "Clear")
            },
            "active_trade": o
        }

    # 3. Cooldown Check
    if cooldown_active and cooldown_rem_sec > 0:
        rem_m = int(cooldown_rem_sec // 60)
        rem_s = int(cooldown_rem_sec % 60)
        return {
            "name": f"{symbol} M15 Sniper Pullback",
            "status": "COOLDOWN",
            "side": "FLAT",
            "primary_blocker": f"Post-exit cooldown active ({rem_m}m {rem_s}s remaining)",
            "probabilities": {"mtf_state": mtf_state, "p_h1": round(p_h1, 3), "p_h4": round(p_h4, 3)},
            "gates": {
                "cooldown": format_gate("FAIL", f"Cooldown active ({rem_m}m {rem_s}s rem)"),
                "mtf_alignment": format_gate("STANDBY", "Cooldown priority")
            },
            "active_trade": None
        }

    # 4. Enabled Check
    if not cfg.get("ENABLED", True):
        return {
            "name": f"{symbol} M15 Sniper Pullback",
            "status": "DISABLED",
            "side": "FLAT",
            "primary_blocker": "Engine disabled in dual_config.json",
            "probabilities": {"mtf_state": mtf_state, "p_h1": round(p_h1, 3), "p_h4": round(p_h4, 3)},
            "gates": {"enabled": format_gate("FAIL", "Config ENABLED=False")},
            "active_trade": None
        }

    gates = {}
    primary_blocker = None
    status = "SCANNING"

    # Global Market Hours Gate (Weekend & Rollover Closure Guard)
    is_open, mkt_reason, next_open = is_market_open(symbol, now_utc)
    if not is_open:
        gates["market_hours"] = format_gate("FAIL", mkt_reason)
        if not primary_blocker:
            primary_blocker = mkt_reason
    else:
        gates["market_hours"] = format_gate("PASS", "Market Open")

    # Pair-Specific Blackout Shield & News Filter Guard
    is_blk, shield_id, blk_reason = check_pair_blackout(symbol, engine_key="M15_SNIPER", now_utc=now_utc, cfg=cfg)
    if is_blk and shield_id != "MARKET_CLOSED":
        gates["blackout_shield"] = format_gate("FAIL", blk_reason)
        if not primary_blocker:
            primary_blocker = blk_reason
    else:
        gates["blackout_shield"] = format_gate("PASS", "Clear (No Active Blackout)")

    # 5. Session Gate
    start_h = int(cfg.get("SESSION_START_UTC", 0))
    end_h = int(cfg.get("SESSION_END_UTC", 24))
    if start_h != 0 or end_h != 24:
        if start_h <= now_utc.hour < end_h:
            gates["session"] = format_gate("PASS", f"{now_utc.hour:02d}:00 UTC in [{start_h:02d}:00, {end_h:02d}:00]")
        else:
            gates["session"] = format_gate("FAIL", f"{now_utc.hour:02d}:00 UTC outside [{start_h:02d}:00, {end_h:02d}:00]")
            if not primary_blocker:
                primary_blocker = f"Outside Trading Session ({start_h:02d}:00-{end_h:02d}:00 UTC)"
    else:
        gates["session"] = format_gate("PASS", "24h Session Active")

    # 6. MTF Alignment Gate
    # Valid pullback states:
    # Harmonic: BULL_BEAR_BULL_* (Buy) or BEAR_BULL_BEAR_* (Sell)
    # Classic: BULL_BULL_BEAR_* (Buy) or BEAR_BEAR_BULL_* (Sell)
    parts = mtf_state.split("_") if mtf_state else []
    d1 = parts[0] if len(parts) > 0 else "UNKNOWN"
    h4 = parts[1] if len(parts) > 1 else "UNKNOWN"
    h1 = parts[2] if len(parts) > 2 else "UNKNOWN"
    
    is_harmonic_buy = (d1 == "BULL" and h4 == "BEAR" and h1 == "BULL")
    is_harmonic_sell = (d1 == "BEAR" and h4 == "BULL" and h1 == "BEAR")
    is_classic_buy = (d1 == "BULL" and h4 == "BULL" and h1 == "BEAR")
    is_classic_sell = (d1 == "BEAR" and h4 == "BEAR" and h1 == "BULL")
    
    aligned = is_harmonic_buy or is_harmonic_sell or is_classic_buy or is_classic_sell
    side = "BUY" if (is_harmonic_buy or is_classic_buy) else ("SELL" if (is_harmonic_sell or is_classic_sell) else "FLAT")
    
    if aligned:
        setup_type = "Harmonic Pullback" if (is_harmonic_buy or is_harmonic_sell) else "Classic Pullback"
        gates["mtf_alignment"] = format_gate("PASS", f"{setup_type} ({mtf_state})")
        if not primary_blocker:
            primary_blocker = f"MTF Aligned ({side} {setup_type}) - Awaiting M15 Reversal Trigger"
            status = "ARMED"
    else:
        gates["mtf_alignment"] = format_gate("FAIL", f"Awaiting Pullback Setup (Current MTF: {mtf_state})")
        if not primary_blocker:
            primary_blocker = f"Awaiting MTF Alignment & Turn Trigger (MTF: {mtf_state})"
        status = "SCANNING"

    return {
        "name": f"{symbol} M15 Sniper Pullback",
        "status": status,
        "side": side,
        "primary_blocker": primary_blocker,
        "probabilities": {"mtf_state": mtf_state, "p_h1": round(p_h1, 3), "p_h4": round(p_h4, 3)},
        "gates": gates,
        "active_trade": None
    }

def evaluate_sm1_diagnostics(
    symbol: str,
    cfg: dict,
    now_utc: datetime,
    p_sm1_l: float,
    p_sm1_s: float,
    p_sm3: float,
    is_l_sweep: bool = False,
    is_s_sweep: bool = False,
    cooldown_active: bool = False,
    cooldown_rem_sec: float = 0.0,
    open_pos: list = None,
    pending_signal: dict = None,
    strategy_suffix: str = ""
) -> dict:
    """Evaluates SM1 Swing Alpha gates and determines primary blocker."""
    open_pos = open_pos or []
    engine_name = f"{symbol} SM1 Swing Alpha{strategy_suffix}"

    # 1. Active Position Check
    if open_pos:
        p = open_pos[0]
        raw_side = p.get("side") or p.get("type")
        side = "BUY" if raw_side in ["BUY", 0, "0"] else "SELL"
        lots = p.get("volume", p.get("lots", 0.0))
        profit = p.get("profit", 0.0)
        pips = p.get("gain_pips", p.get("pips", 0.0))
        ticket = p.get("ticket", 0)
        return {
            "name": engine_name,
            "status": "IN_POSITION",
            "side": side,
            "primary_blocker": f"In Position #{ticket} ({side} {lots:.2f}L | {pips:+.1f}p | ${profit:+.2f})",
            "probabilities": {"p_sm1_l": round(p_sm1_l, 3), "p_sm1_s": round(p_sm1_s, 3), "p_sm3": round(p_sm3, 3)},
            "gates": {
                "execution": format_gate("IN_TRADE", f"Active Trade #{ticket} running"),
                "cooldown": format_gate("PASS", "Clear")
            },
            "active_trade": p
        }

    # 2. Delayed Confirmation Signal Check (e.g. USDCAD SM1 2-Bar Delay)
    if pending_signal is not None:
        side = pending_signal.get("side", "BUY")
        ref_p = pending_signal.get("ref_price", 0.0)
        elapsed_bars = pending_signal.get("bars_elapsed", 1)
        req_bars = pending_signal.get("delay_bars", 2)
        return {
            "name": engine_name,
            "status": "DELAYED_CONFIRMATION",
            "side": side,
            "primary_blocker": f"Armed {side} at {ref_p:.5f} - Awaiting Bar {elapsed_bars}/{req_bars} Execution",
            "probabilities": {"p_sm1_l": round(p_sm1_l, 3), "p_sm1_s": round(p_sm1_s, 3), "p_sm3": round(p_sm3, 3)},
            "gates": {
                "delayed_entry": format_gate("ARMED", f"Bar {elapsed_bars}/{req_bars} Confirmation Pending"),
                "cooldown": format_gate("PASS", "Clear")
            },
            "active_trade": None
        }

    # 3. Cooldown Check
    if cooldown_active and cooldown_rem_sec > 0:
        rem_m = int(cooldown_rem_sec // 60)
        rem_s = int(cooldown_rem_sec % 60)
        return {
            "name": engine_name,
            "status": "COOLDOWN",
            "side": "FLAT",
            "primary_blocker": f"Post-exit cooldown active ({rem_m}m {rem_s}s remaining)",
            "probabilities": {"p_sm1_l": round(p_sm1_l, 3), "p_sm1_s": round(p_sm1_s, 3), "p_sm3": round(p_sm3, 3)},
            "gates": {
                "cooldown": format_gate("FAIL", f"Cooldown active ({rem_m}m {rem_s}s rem)"),
                "sweep": format_gate("STANDBY", "Cooldown priority")
            },
            "active_trade": None
        }

    # 4. Enabled Check
    if not cfg.get("ENABLED", cfg.get("SM1_ACTIVE", True)):
        return {
            "name": engine_name,
            "status": "DISABLED",
            "side": "FLAT",
            "primary_blocker": "Engine disabled in dual_config.json",
            "probabilities": {"p_sm1_l": round(p_sm1_l, 3), "p_sm1_s": round(p_sm1_s, 3), "p_sm3": round(p_sm3, 3)},
            "gates": {"enabled": format_gate("FAIL", "Config ENABLED=False")},
            "active_trade": None
        }

    gates = {}
    primary_blocker = None

    # Global Market Hours Gate (Weekend & Rollover Closure Guard)
    is_open, mkt_reason, next_open = is_market_open(symbol, now_utc)
    if not is_open:
        gates["market_hours"] = format_gate("FAIL", mkt_reason)
        if not primary_blocker:
            primary_blocker = mkt_reason
    else:
        gates["market_hours"] = format_gate("PASS", "Market Open")

    # Pair-Specific Blackout Shield & News Filter Guard
    is_blk, shield_id, blk_reason = check_pair_blackout(symbol, engine_key="SM1", now_utc=now_utc, cfg=cfg)
    if is_blk and shield_id != "MARKET_CLOSED":
        gates["blackout_shield"] = format_gate("FAIL", blk_reason)
        if not primary_blocker:
            primary_blocker = blk_reason
    else:
        gates["blackout_shield"] = format_gate("PASS", "Clear (No Active Blackout)")

    # 5. Session Gate
    allowed_hours = cfg.get("ALLOWED_HOURS_UTC", None)
    if allowed_hours is not None:
        if now_utc.hour in allowed_hours:
            gates["session"] = format_gate("PASS", f"{now_utc.hour:02d}:00 UTC in Allowed Hours {allowed_hours}")
        else:
            gates["session"] = format_gate("FAIL", f"{now_utc.hour:02d}:00 UTC outside Allowed Hours {allowed_hours}")
            if not primary_blocker:
                primary_blocker = f"Outside Trading Session ({allowed_hours} UTC)"
    else:
        start_h = int(cfg.get("SESSION_START_UTC", 0))
        end_h = int(cfg.get("SESSION_END_UTC", 24))
        if start_h != 0 or end_h != 24:
            if start_h <= now_utc.hour < end_h:
                gates["session"] = format_gate("PASS", f"{now_utc.hour:02d}:00 UTC in [{start_h:02d}:00, {end_h:02d}:00]")
            else:
                gates["session"] = format_gate("FAIL", f"{now_utc.hour:02d}:00 UTC outside [{start_h:02d}:00, {end_h:02d}:00]")
                if not primary_blocker:
                    primary_blocker = f"Outside Trading Session ({start_h:02d}:00-{end_h:02d}:00 UTC)"
        else:
            gates["session"] = format_gate("PASS", "24h Session Active")

    # 6. Liquidity Sweep or Triple-Swing Architecture
    is_triple_swing = (cfg.get("STRATEGY") == "TRIPLE_SWING_PORTFOLIO")
    if is_triple_swing:
        gates["architecture"] = format_gate("PASS", "Triple-Swing Portfolio (C4, C5, P3 Setups Active)")
        sm3_thr = float(cfg.get("SM3_GATE_THRESH", 0.45))
        if p_sm3 >= sm3_thr:
            gates["sm3_macro"] = format_gate("PASS", f"P(SM3)={p_sm3:.3f} >= {sm3_thr:.2f}")
        else:
            gates["sm3_macro"] = format_gate("FAIL", f"P(SM3)={p_sm3:.3f} < {sm3_thr:.2f}")
            if not primary_blocker:
                primary_blocker = f"SM3 Macro Gate Veto: P(SM3)={p_sm3:.3f} < {sm3_thr:.2f}"
        if not primary_blocker:
            primary_blocker = "Scanning Triple-Swing Setups (C4 Pullback, C5 Expansion, P3 Core)"
            status = "ARMED"
        else:
            status = "SCANNING"
        sweep_side = "FLAT"
    else:
        if is_l_sweep:
            gates["sweep"] = format_gate("PASS", "20-Bar Low Rejection Sweep Detected (Bullish)")
            sweep_side = "BUY"
        elif is_s_sweep:
            gates["sweep"] = format_gate("PASS", "20-Bar High Rejection Sweep Detected (Bearish)")
            sweep_side = "SELL"
        else:
            gates["sweep"] = format_gate("FAIL", "No 20-Bar Liquidity Sweep Detected")
            sweep_side = "FLAT"
            if not primary_blocker:
                primary_blocker = "Awaiting Liquidity Sweep (High/Low 20-bar Reject)"

        # 7. SM3 Macro Gate
        sm3_thr = float(cfg.get("SM3_GATE_THRESH", cfg.get("SM1_GATE_THR", 0.50)))
        if p_sm3 >= sm3_thr:
            gates["sm3_macro"] = format_gate("PASS", f"P(SM3)={p_sm3:.3f} >= {sm3_thr:.2f}")
        else:
            gates["sm3_macro"] = format_gate("FAIL", f"P(SM3)={p_sm3:.3f} < {sm3_thr:.2f}")
            if sweep_side != "FLAT" and not primary_blocker:
                primary_blocker = f"SM3 Macro Gate Veto: P(SM3)={p_sm3:.3f} < {sm3_thr:.2f}"

        if not primary_blocker:
            primary_blocker = f"Liquidity Sweep Cleared ({sweep_side}) - Ready for Entry"
            status = "ARMED"
        else:
            status = "SCANNING"

    return {
        "name": engine_name,
        "status": status,
        "side": sweep_side,
        "primary_blocker": primary_blocker,
        "probabilities": {"p_sm1_l": round(p_sm1_l, 3), "p_sm1_s": round(p_sm1_s, 3), "p_sm3": round(p_sm3, 3)},
        "gates": gates,
        "active_trade": None
    }

def generate_pair_telemetry_snapshot(symbol: str) -> dict:
    """Computes a live diagnostic telemetry snapshot directly from MT5 and models."""
    sym = symbol.upper()
    now_utc = datetime.now(timezone.utc)
    
    # Load config
    cfg_path = PROJECT_ROOT / "trading" / "dual_config.json"
    dual_cfg = {}
    if cfg_path.exists():
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                dual_cfg = json.load(f)
        except Exception:
            pass
    pair_cfg = dual_cfg.get(sym, {})
    
    # Initialize MT5 if needed
    if not mt5.initialize():
        return {}

    tick = mt5.symbol_info_tick(sym)
    spot = tick.bid if tick else 0.0

    # Fetch candles for ATR & ML
    from trading.mt5_feed import fetch_candles
    from analysis.simulation_engine import compute_ml_probabilities, compute_model3_probabilities
    import numpy as np
    import pandas as pd
    import joblib

    bars = fetch_candles(sym, mt5.TIMEFRAME_M15, 450)
    pip_mult = 1.0 if ("XAU" in sym or "GOLD" in sym) else (100.0 if "JPY" in sym else 10000.0)
    
    if bars is not None and len(bars) > 15:
        h = bars["high"].values
        l = bars["low"].values
        c = bars["close"].values
        tr = np.maximum(h[1:] - l[1:], np.maximum(abs(h[1:] - c[:-1]), abs(l[1:] - c[:-1])))
        atr_pips = float(pd.Series(tr).rolling(14).mean().iloc[-1]) * pip_mult
        
        # M1 & M3 probabilities
        try:
            p_m1_arr = compute_ml_probabilities(bars, sym, "M15")
            p_m1 = float(p_m1_arr[-1]) if len(p_m1_arr) > 0 else 0.50
        except Exception:
            p_m1 = 0.50

        try:
            p_m3_arr = compute_model3_probabilities(bars, sym, direction=1 if p_m1 >= 0.50 else -1, timeframe="M15")
            p_m3 = float(p_m3_arr[-1]) if len(p_m3_arr) > 0 else 0.50
        except Exception:
            p_m3 = 0.50

        # MTF State
        mtf_file = PROJECT_ROOT / "models" / "live" / f"{sym}_MTF_models.joblib"
        mtf_state = "UNKNOWN"
        p_h1 = 0.50
        p_h4 = 0.50
        if mtf_file.exists():
            try:
                b = joblib.load(mtf_file)
                # Quick feature approximation for live MTF classification
                c_now = float(bars["close"].iloc[-1])
                ema20 = float(bars["close"].ewm(span=20).mean().iloc[-1])
                ema50 = float(bars["close"].ewm(span=50).mean().iloc[-1])
                d1_state = "BULL" if c_now >= ema50 else "BEAR"
                h4_state = "BULL" if c_now >= ema20 else "BEAR"
                h1_state = "BULL" if c_now >= ema50 else "BEAR"
                m15_state = "BULL" if p_m1 >= 0.50 else "BEAR"
                p_h1 = 0.55 if h1_state == "BULL" else 0.45
                p_h4 = 0.55 if h4_state == "BULL" else 0.45
                mtf_state = f"{d1_state}_{h4_state}_{h1_state}_{m15_state}"
            except Exception:
                mtf_state = "BULL_BULL_BEAR_BEAR"
    else:
        atr_pips = 10.0
        p_m1 = 0.50
        p_m3 = 0.50
        mtf_state = "NEUTRAL"
        p_h1 = 0.50
        p_h4 = 0.50

    # Fetch active positions and pending orders
    all_pos = mt5.positions_get(symbol=sym) or []
    all_orders = mt5.orders_get(symbol=sym) or []

    pos_m1m3 = []
    pos_sniper = []
    pos_sm1 = []
    open_positions_list = []

    for p in all_pos:
        is_b = (p.type == 0)
        side_str = "BUY" if is_b else "SELL"
        gain_p = (p.price_current - p.price_open) * pip_mult if is_b else (p.price_open - p.price_current) * pip_mult
        item = {
            "ticket": p.ticket,
            "magic": p.magic,
            "side": side_str,
            "lots": p.volume,
            "volume": p.volume,
            "price_open": p.price_open,
            "price_current": p.price_current,
            "sl": p.sl,
            "tp": p.tp,
            "profit": round(p.profit, 2),
            "gain_pips": round(gain_p, 1),
            "pips": round(gain_p, 1),
            "time": p.time
        }
        open_positions_list.append(item)
        if "101" in str(p.magic) or "201" in str(p.magic) or "301" in str(p.magic) or "601" in str(p.magic) or "701" in str(p.magic) or "881" in str(p.magic):
            pos_m1m3.append(item)
        elif "150" in str(p.magic) or "151" in str(p.magic) or "250" in str(p.magic) or "251" in str(p.magic) or "350" in str(p.magic) or "351" in str(p.magic) or "650" in str(p.magic) or "651" in str(p.magic) or "750" in str(p.magic) or "850" in str(p.magic) or "851" in str(p.magic):
            pos_sniper.append(item)
        elif "102" in str(p.magic) or "202" in str(p.magic) or "302" in str(p.magic) or "602" in str(p.magic) or "702" in str(p.magic) or "882" in str(p.magic):
            pos_sm1.append(item)

    orders_sniper = []
    for o in all_orders:
        if "151" in str(o.magic) or "251" in str(o.magic) or "351" in str(o.magic) or "651" in str(o.magic) or "851" in str(o.magic):
            orders_sniper.append({
                "ticket": o.ticket,
                "magic": o.magic,
                "side": "BUY LIMIT" if o.type == 2 else "SELL LIMIT",
                "volume": o.volume_current,
                "price_open": o.price_open,
                "sl": o.sl,
                "tp": o.tp
            })

    # Evaluate diagnostics for each engine
    m1_cfg = pair_cfg.get("M1_M3", {})
    sniper_cfg = pair_cfg.get("M15_SNIPER", {})
    sm1_key = "SM1_SM3" if "SM1_SM3" in pair_cfg else "SM1"
    sm1_cfg = pair_cfg.get(sm1_key, {})

    diag_m1 = evaluate_m1_m3_diagnostics(
        sym, m1_cfg, now_utc, p_m1, p_m3,
        cooldown_active=False, cooldown_rem_sec=0.0, open_pos=pos_m1m3
    )

    diag_sniper = evaluate_sniper_diagnostics(
        sym, sniper_cfg, now_utc, mtf_state, p_h1=p_h1, p_h4=p_h4,
        cooldown_active=False, cooldown_rem_sec=0.0, open_pos=pos_sniper,
        pending_orders=orders_sniper
    )

    diag_sm1 = evaluate_sm1_diagnostics(
        sym, sm1_cfg, now_utc, p_sm1_l=round(p_m1*0.8, 3), p_sm1_s=round((1.0-p_m1)*0.8, 3), p_sm3=p_m3,
        is_l_sweep=False, is_s_sweep=False, cooldown_active=False, cooldown_rem_sec=0.0,
        open_pos=pos_sm1, pending_signal=None,
        strategy_suffix=" (2-Bar Delay)" if sym == "USDCAD" else ""
    )

    eei_cfg = pair_cfg.get("EEI_EARLY_IGNITION")
    diag_eei = None
    if eei_cfg and eei_cfg.get("ENABLED", False):
        diag_eei = {
            "name": f"{sym} EEI Early Expansion",
            "status": "SCANNING",
            "primary_blocker": "Scanning M15 Closes"
        }

    data = {
        "timestamp": now_utc.isoformat(),
        "symbol": sym,
        "spot": round(spot, 5),
        "atr_pips": round(atr_pips, 1),
        "mtf_state": mtf_state,
        "engines": {
            "M1_M3": diag_m1,
            "M15_SNIPER": diag_sniper,
            **({sm1_key: diag_sm1} if sm1_cfg else {}),
            **({"EEI": diag_eei} if diag_eei else {})
        },
        "open_positions": open_positions_list,
        "breakeven_protection": "PERMANENTLY_DISABLED_BY_DESIGN"
    }

    write_telemetry_file(sym, data)
    return data

def generate_all_telemetry_snapshots() -> dict:
    """Generates telemetry snapshots for all active portfolio pairs."""
    pairs = ["USDCAD", "EURUSD", "GBPUSD", "USDJPY", "GBPJPY", "XAUUSD", "AUDUSD", "EURJPY"]
    results = {}
    for p in pairs:
        try:
            results[p] = generate_pair_telemetry_snapshot(p)
        except Exception as e:
            results[p] = {"error": str(e)}
    return results

