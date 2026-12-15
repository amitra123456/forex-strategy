import os
import sys
import time
import json
import argparse
from pathlib import Path
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import MetaTrader5 as mt5

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOG_FILE = PROJECT_ROOT / "logs" / "execution.log"
DESK_ACTIONS_FILE = PROJECT_ROOT / "logs" / "desk_actions.json"
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

class SafeLogWriter:
    """Safely duplicates output to execution.log while tolerating closed parent stdout."""
    def __init__(self, filepath, stream):
        self.filepath = filepath
        self.stream = stream

    def write(self, text):
        if self.stream:
            try:
                self.stream.write(text)
                self.stream.flush()
            except Exception:
                pass
        try:
            with open(self.filepath, "a", encoding="utf-8", errors="replace") as f:
                f.write(text)
                f.flush()
        except Exception:
            pass

    def flush(self):
        if self.stream:
            try:
                self.stream.flush()
            except Exception:
                pass

sys.stdout = SafeLogWriter(LOG_FILE, sys.stdout)
sys.stderr = SafeLogWriter(LOG_FILE, sys.stderr)

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from trading.mt5_feed import initialize_mt5, shutdown_mt5, get_live_tick, fetch_candles
from trading.bot_manager import close_mt5_position, get_filling_mode
from models.hmm_detector import get_pair_model, ForexRegimeHMM
from data.trade_experience import log_closed_position

def get_pip_multiplier(symbol: str) -> float:
    s = symbol.upper()
    if "XAU" in s or "GOLD" in s:
        return 10.0
    return 100.0 if "JPY" in s else 10000.0

def calculate_features(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Computes necessary features for HMM inference dynamically."""
    pip_mult = get_pip_multiplier(symbol)
    df = df.copy()
    df['pip_return'] = df['close'].diff() * pip_mult
    df['pip_volatility'] = (df['high'] - df['low']) * pip_mult
    df.dropna(inplace=True)
    return df

def is_et_rollover_window() -> bool:
    """Checks if current time falls within 16:45 - 17:30 Eastern Time (forex interbank rollover)."""
    try:
        now_ny = datetime.now(ZoneInfo("America/New_York"))
        ny_time_min = now_ny.hour * 60 + now_ny.minute
        # 16:45 = 16*60 + 45 = 1005 min; 17:30 = 17*60 + 30 = 1050 min
        return 1005 <= ny_time_min <= 1050
    except Exception:
        # Fallback using UTC hour (21:00 UTC)
        return datetime.now(timezone.utc).hour == 21

def place_order(symbol: str, order_type: int, volume: float, sl_pips: float, tp_pips: float):
    """Executes a market order with SL and TP guards."""
    tick = mt5.symbol_info_tick(symbol)
    if not tick:
        print(f"[{datetime.now().strftime('%H:%M:%S')}] [{symbol}] Tick data unavailable.")
        return None

    pip_mult = get_pip_multiplier(symbol)
    is_jpy = "JPY" in symbol
    digits = 3 if is_jpy else 5
    
    if order_type == mt5.ORDER_TYPE_BUY:
        price = tick.ask
        sl = round(price - (sl_pips / pip_mult), digits) if sl_pips > 0 else 0.0
        tp = round(price + (tp_pips / pip_mult), digits) if tp_pips > 0 else 0.0
    elif order_type == mt5.ORDER_TYPE_SELL:
        price = tick.bid
        sl = round(price + (sl_pips / pip_mult), digits) if sl_pips > 0 else 0.0
        tp = round(price - (tp_pips / pip_mult), digits) if tp_pips > 0 else 0.0
    else:
        return None

    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": volume,
        "type": order_type,
        "price": price,
        "sl": sl,
        "tp": tp,
        "deviation": 10,
        "magic": 123456,
        "comment": "ANT_FOREX Quant",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": get_filling_mode(symbol),
    }
    
    result = mt5.order_send(request)
    now_str = datetime.now().strftime('%H:%M:%S')
    if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
        err = result.comment if result else mt5.last_error()
        print(f"[{now_str}] [{symbol}] [FAIL] Order failed: {err}")
    else:
        print(f"[{now_str}] [{symbol}] [OK] Order executed! Ticket: #{result.order} | Price: {price} | SL: {sl} | TP: {tp}")
        
    return result

def manage_breakeven_stops(symbol: str, trigger_pips: float = 10.0, offset_pips: float = 0.5):
    """Breakeven protection is completely disabled by design per architecture directive."""
    return
    pip_mult = get_pip_multiplier(symbol)
    digits = 3 if "JPY" in symbol else 5
    for pos in positions:
        entry = pos.price_open
        cur_price = pos.price_current
        sl = pos.sl
        pos_type = pos.type
        if pos_type == mt5.ORDER_TYPE_BUY:
            gain_pips = (cur_price - entry) * pip_mult
            if gain_pips >= trigger_pips and (sl < entry or sl == 0.0):
                new_sl = round(entry + (offset_pips / pip_mult), digits)
                req = {
                    "action": mt5.TRADE_ACTION_SLTP,
                    "position": pos.ticket,
                    "symbol": symbol,
                    "sl": new_sl,
                    "tp": pos.tp
                }
                res = mt5.order_send(req)
                if res and res.retcode == mt5.TRADE_RETCODE_DONE:
                    now_str = datetime.now().strftime('%H:%M:%S')
                    print(f"[{now_str}] [{symbol}] [BREAKEVEN] BUY position ticket #{pos.ticket} SL moved to {new_sl} (+{gain_pips:.1f}p gain, locked +{offset_pips}p)")
        elif pos_type == mt5.ORDER_TYPE_SELL:
            gain_pips = (entry - cur_price) * pip_mult
            if gain_pips >= trigger_pips and (sl > entry or sl == 0.0):
                new_sl = round(entry - (offset_pips / pip_mult), digits)
                req = {
                    "action": mt5.TRADE_ACTION_SLTP,
                    "position": pos.ticket,
                    "symbol": symbol,
                    "sl": new_sl,
                    "tp": pos.tp
                }
                res = mt5.order_send(req)
                if res and res.retcode == mt5.TRADE_RETCODE_DONE:
                    now_str = datetime.now().strftime('%H:%M:%S')
                    print(f"[{now_str}] [{symbol}] [BREAKEVEN] SELL position ticket #{pos.ticket} SL moved to {new_sl} (+{gain_pips:.1f}p gain, locked +{offset_pips}p)")


def run_trading_loop(models: dict, trade_symbols: list, lot_size: float, sl_pips: float, tp_pips: float, sleep_seconds: int, default_timeframe: str = "M15"):
    from analysis.simulation_engine import compute_ml_probabilities
    from data.db_manager import get_pair_parameters
    from models.meta_model import predict_meta_probability
    
    mt5_tf_map = {
        "M1": mt5.TIMEFRAME_M1,
        "M5": mt5.TIMEFRAME_M5,
        "M15": mt5.TIMEFRAME_M15,
        "H1": mt5.TIMEFRAME_H1
    }

    now_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    print(f"[{now_str}] [ONLINE] ANT_FOREX Autonomous Execution Engine Active.")
    print(f"[{now_str}] Universe: {trade_symbols} | Timeframe: {default_timeframe} | Polling Cadence: {sleep_seconds}s")
    print(f"[{now_str}] [RISK ENGINE] Sourcing dynamic ATR risk geometries & Model 3 gates exclusively from forex_params.db:")
    for s in trade_symbols:
        m_status = "Dedicated HMM" if s in models else "Default HMM"
        db_p = get_pair_parameters(s)
        pair_tf = db_p.get("timeframe", default_timeframe)
        t_mode = db_p.get("target_mode", "Dynamic ATR Multipliers")
        if "ATR" in t_mode:
            buf_val = float(db_p.get('sl_buffer_pips', 0.0))
            buf_str = f" +{buf_val:.1f}p" if buf_val > 0 else ""
            target_desc = f"Dyn ATR ({db_p.get('sl_atr_mult', 1.85)}x{buf_str} SL / {db_p.get('tp_atr_mult', 2.85)}x TP)"
        else:
            target_desc = f"Fixed ({db_p.get('sl_pips', 20.0)}p SL / {db_p.get('tp_pips', 40.0)}p TP)"
        m3_gate = f"M3 >={db_p.get('model3_threshold', 0.70)}" if db_p.get("use_model3") else "M3: Off"
        roll_tag = " | Rolling15m" if db_p.get("enable_rolling_15m") else ""
        slope_tag = f" | Slope: {db_p.get('long_slope_filter')}" if (db_p.get("long_slope_filter") and db_p.get("long_slope_filter") != "Off") else ""
        be_tag = f" | BE: ON (>={db_p.get('breakeven_trigger_atr_mult', 0.65)}x ATR -> +{db_p.get('breakeven_offset_pips', 0.5)}p)" if db_p.get('enable_breakeven') else " | BE: Off"
        print(f"   [{s:6s}] {pair_tf} | {target_desc} | {m3_gate} | Hold: {db_p.get('max_hold_bars', 12)}b{roll_tag}{slope_tag}{be_tag} | Window: {db_p.get('session_window', 'Global')[:35]}...")
    
    reversal_standby = {}
    active_tracker = {}
    ticket_peak_r = {}
    post_exit_cooldown = {}

    # Pre-seed post-exit cooldown from recent closed deals in MT5 (persists across bot restarts)
    try:
        from datetime import timedelta
        init_deals = mt5.history_deals_get(datetime.now() - timedelta(minutes=45), datetime.now() + timedelta(minutes=5))
        if init_deals:
            for d in sorted(init_deals, key=lambda x: x.time):
                if d.entry == 1:
                    s_sym = d.symbol
                    s_tick = mt5.symbol_info_tick(s_sym)
                    if s_tick:
                        elapsed_s = max(0, s_tick.time - d.time)
                        if elapsed_s < 1800:
                            c_side = "SELL" if d.type == mt5.ORDER_TYPE_BUY else "BUY"
                            r_lbl = "SL" if "[sl" in (d.comment or "").lower() else ("TP" if "[tp" in (d.comment or "").lower() else "EXIT")
                            post_exit_cooldown[s_sym] = {
                                "side": c_side,
                                "exit_time": time.time() - elapsed_s,
                                "reason": r_lbl
                            }
    except Exception as e:
        print(f"[COOLDOWN INIT] Warning: {e}")

    try:
        init_pos = mt5.positions_get()
        if init_pos:
            for p in init_pos:
                active_tracker[p.ticket] = {
                    "symbol": p.symbol,
                    "side": "BUY" if p.type == mt5.ORDER_TYPE_BUY else "SELL",
                    "lots": p.volume,
                    "open_time": p.time
                }
    except Exception:
        pass

    while True:
        try:
            # Autonomous Feedback Loop: Detect closed positions and store ground truth experience
            try:
                cur_live = mt5.positions_get()
                live_ids = {p.ticket for p in cur_live} if cur_live else set()
                closed_ids = [t for t in list(active_tracker.keys()) if t not in live_ids]
                for t in closed_ids:
                    p_info = active_tracker.get(t, {})
                    c_sym = p_info.get("symbol") if isinstance(p_info, dict) else p_info
                    c_side = p_info.get("side") if isinstance(p_info, dict) else "UNKNOWN"
                    r_type = "EXIT"
                    try:
                        deals = mt5.history_deals_get(position=t)
                        if deals:
                            for d in deals:
                                if d.entry == 1:
                                    comm = (d.comment or "").lower()
                                    if "[sl" in comm:
                                        r_type = "SL"
                                    elif "[tp" in comm:
                                        r_type = "TP"
                                    elif "manual" in comm:
                                        r_type = "ALPHA_EXIT"
                        if c_sym:
                            post_exit_cooldown[c_sym] = {
                                "side": c_side,
                                "exit_time": time.time(),
                                "reason": r_type
                            }
                            print(f"[{datetime.now().strftime('%H:%M:%S')}] [{c_sym}] [POST-EXIT COOLDOWN] {c_side} closed via {r_type}. Cooldown buffer activated.")
                    except Exception as e:
                        print(f"[COOLDOWN ERROR] #{t}: {e}")

                    try:
                        log_closed_position(t)
                    except Exception as e:
                        print(f"[FEEDBACK LOGGER] Error logging #{t}: {e}")
                    active_tracker.pop(t, None)

                for p in (cur_live or []):
                    if p.ticket not in active_tracker:
                        active_tracker[p.ticket] = {
                            "symbol": p.symbol,
                            "side": "BUY" if p.type == mt5.ORDER_TYPE_BUY else "SELL",
                            "lots": p.volume,
                            "open_time": p.time
                        }
            except Exception:
                pass

            desk_actions_summary = {}

            for symbol in trade_symbols:
                norm_sym = symbol.replace("m", "").replace(".", "").upper()
                # Explicit safeguard: Never execute on excluded/research pairs
                if norm_sym in ("EURGBP",):
                    continue

                # 0. Poll latest parameters from SQLite DB
                db_params = get_pair_parameters(symbol)
                target_mode = db_params.get("target_mode", "Dynamic ATR Multipliers")
                active_sl = float(db_params.get("sl_pips", sl_pips if sl_pips else 20.0))
                active_tp = float(db_params.get("tp_pips", tp_pips if tp_pips else 40.0))
                active_lot = float(db_params.get("lot_size", lot_size if lot_size else 0.1))
                filter_chop = bool(db_params.get("filter_chop", True))
                enable_be = False  # Breakeven protection completely disabled by design per architecture directive
                be_pips = float(db_params.get("breakeven_trigger_pips", 10.0))
                use_meta = bool(db_params.get("use_meta_model", True))
                meta_thresh = float(db_params.get("meta_threshold", 0.08))
                tf_str = str(db_params.get("timeframe", default_timeframe))
                engine_mode = db_params.get("engine_mode", "LightGBM ML Conviction")
                long_thresh = float(db_params.get("long_thresh", 0.53))
                short_thresh = float(db_params.get("short_thresh", 0.47))
                filter_smc = bool(db_params.get("filter_smc", False))

                enable_rolling = bool(db_params.get("enable_rolling_15m", False))

                # 1. Fetch candles for feature computation and regime classification
                cand_tf = mt5_tf_map.get(tf_str.upper(), mt5.TIMEFRAME_M15)
                bars = fetch_candles(symbol, timeframe=cand_tf, count=250)

                # Synthesize rolling 15m candles from M5 stream if rolling cadence enabled
                if enable_rolling and tf_str.upper() == "M15":
                    m5_raw = fetch_candles(symbol, timeframe=mt5.TIMEFRAME_M5, count=350)
                    if m5_raw is not None and len(m5_raw) >= 60:
                        roll_records = []
                        for end_idx in range(2, len(m5_raw)):
                            start_idx = end_idx - 2
                            roll_records.append({
                                "time": m5_raw["time"].iloc[end_idx],
                                "open": m5_raw["open"].iloc[start_idx],
                                "high": m5_raw["high"].iloc[start_idx:end_idx+1].max(),
                                "low": m5_raw["low"].iloc[start_idx:end_idx+1].min(),
                                "close": m5_raw["close"].iloc[end_idx],
                                "volume": m5_raw["volume"].iloc[start_idx:end_idx+1].sum() if "volume" in m5_raw.columns else 100.0,
                            })
                        if len(roll_records) >= 60:
                            bars = pd.DataFrame(roll_records)

                if bars is None or len(bars) < 60:
                    desk_actions_summary[symbol] = {
                        "action": "DATA_ERROR", "badge": "⚠️ DATA ERROR", "reason": "Insufficient candles",
                        "badge_type": "warn", "color": "#ef4444", "timestamp": datetime.now(timezone.utc).isoformat()
                    }
                    continue

                # Dynamic ATR Target Calculation if configured in DB
                sl_mult = float(db_params.get("sl_atr_mult", 1.85))
                tp_mult = float(db_params.get("tp_atr_mult", 2.85))
                sl_buffer = float(db_params.get("sl_buffer_pips", 0.0))
                be_atr_mult = float(db_params.get("breakeven_trigger_atr_mult", 0.65))
                be_offset = float(db_params.get("breakeven_offset_pips", 0.5))
                if "ATR" in target_mode:
                    pip_mult = get_pip_multiplier(symbol)
                    prev_c = bars['close'].shift(1)
                    tr = np.maximum(bars['high'] - bars['low'], np.maximum((bars['high'] - prev_c).abs(), (bars['low'] - prev_c).abs())) * pip_mult
                    latest_atr = float(tr.ewm(span=14).mean().iloc[-1])
                    active_sl = max(round(latest_atr * sl_mult + sl_buffer, 1), 3.5)
                    active_tp = max(round(latest_atr * tp_mult, 1), 6.0)
                    be_pips = max(round(latest_atr * be_atr_mult, 1), 3.0)
                else:
                    active_sl = float(db_params.get("sl_pips", sl_pips if sl_pips else 20.0)) + sl_buffer
                    be_pips = float(db_params.get("breakeven_trigger_pips", 10.0))

                # Manage active position breakeven guards using DB trigger & offset
                if enable_be:
                    manage_breakeven_stops(symbol, trigger_pips=be_pips, offset_pips=be_offset)
                    
                df_features = calculate_features(bars, symbol)
                if df_features.empty:
                    desk_actions_summary[symbol] = {
                        "action": "DATA_ERROR", "badge": "⚠️ FEATURE ERROR", "reason": "Feature calculation failed",
                        "badge_type": "warn", "color": "#ef4444", "timestamp": datetime.now(timezone.utc).isoformat()
                    }
                    continue
                
                # Fetch regime using dedicated pair model (4 states)
                model = models.get(symbol)
                regime = model.get_latest_regime(df_features) if model else "London Trend (Med Vol)"
                
                # Compute ML bullish probability for the active candle timeframe
                ml_probs = compute_ml_probabilities(bars, symbol, timeframe=tf_str)
                latest_prob = float(ml_probs[-1]) if len(ml_probs) > 0 else 0.50

                now_t = datetime.now().strftime('%H:%M:%S')
                target_str = f"Dyn SL:{active_sl:.1f}p ({sl_mult}x +{sl_buffer:.1f}p) TP:{active_tp:.1f}p ({tp_mult}x)" if ("ATR" in target_mode and sl_buffer > 0) else (f"Dyn SL:{active_sl:.1f}p ({sl_mult}x) TP:{active_tp:.1f}p ({tp_mult}x)" if "ATR" in target_mode else f"Fixed SL:{active_sl:.1f}p TP:{active_tp:.1f}p")
                print(f"[{now_t}] {symbol:7s} | {tf_str:3s} | Regime: {regime:26s} | ML Prob: {latest_prob:.3f} | {target_str} | Last: {bars['close'].iloc[-1]:.5f}")


                # Dynamic Position Sizing (1% Pip-Risk default)
                sizing_mode = db_params.get("sizing_mode", "Pip-Risk % of Capital")
                if sizing_mode != "Fixed Lot Size":
                    acct_info = mt5.account_info()
                    acct_bal = float(acct_info.balance) if acct_info else float(db_params.get("capital", 1000.0))
                    risk_pct = float(db_params.get("risk_pct", 1.0))
                    risk_dollar = acct_bal * (risk_pct / 100.0)
                    pip_val_per_lot = 10.0 if ("JPY" not in symbol and "XAU" not in symbol) else (1000.0 / bars['close'].iloc[-1] if "JPY" in symbol else 10.0)
                    calc_lot = risk_dollar / (max(active_sl, 1.0) * pip_val_per_lot)
                    active_lot = round(max(0.01, min(calc_lot, 20.0)), 2)

                # Session filter & Regime filter for new entry evaluation
                sess_choice = db_params.get("session_window", "All Sessions (24/5 Global)")
                from config.sessions import is_in_session, get_current_ny_hour
                import zoneinfo
                ny_now_dt = datetime.now(zoneinfo.ZoneInfo("America/New_York"))
                cur_ny_hour = ny_now_dt.hour
                in_session = is_in_session(cur_ny_hour, sess_choice)
                is_chop = (filter_chop and "Chop" in regime)

                # First-30-Minute London Open Buffer Gate (02:00 - 02:30 AM NY / 07:00 UTC Auction)
                # Eliminates fading initial opening order flow while European desks establish positioning
                enable_london_buffer = bool(db_params.get("enable_london_open_buffer", True))
                utc_now_hour = datetime.now(timezone.utc).hour
                is_london_buffer = (enable_london_buffer and (utc_now_hour == 7 or (ny_now_dt.hour == 2 and ny_now_dt.minute < 30)))

                # Macro 200 EMA Trend Guard (Pre-compute distance from 200 EMA)
                c_arr_all = bars['close'].values
                h_arr_all = bars['high'].values
                l_arr_all = bars['low'].values
                dist_ema_atr = 0.0
                if len(c_arr_all) >= 200:
                    ema_200 = pd.Series(c_arr_all).ewm(span=200, adjust=False).mean().values[-1]
                    tr = np.maximum(h_arr_all[1:] - l_arr_all[1:], np.maximum(abs(h_arr_all[1:] - c_arr_all[:-1]), abs(l_arr_all[1:] - c_arr_all[:-1])))
                    atr_14 = np.mean(tr[-14:]) if len(tr) >= 14 else 1e-4
                    dist_ema_atr = (c_arr_all[-1] - ema_200) / (atr_14 + 1e-9)

                # Mandatory Post-Exit Cooldown Gate (1 to 2 Bars / 15-30m buffer)
                cooldown_bars = int(db_params.get("post_exit_cooldown_bars", 1) or 1)
                bar_sec = 900 if "15" in tf_str else (300 if "5" in tf_str else 3600)
                cooldown_sec = max(600, cooldown_bars * bar_sec) # 15 mins (900s) default
                
                is_cooldown_active = False
                cooldown_rem_sec = 0
                cooldown_reason_str = ""
                if symbol in post_exit_cooldown:
                    info_cd = post_exit_cooldown[symbol]
                    elapsed_cd = time.time() - info_cd["exit_time"]
                    if elapsed_cd < cooldown_sec:
                        is_cooldown_active = True
                        cooldown_rem_sec = int(cooldown_sec - elapsed_cd)
                        cooldown_reason_str = info_cd["reason"]

                # Execution Strategy Signal Evaluation (Alpha Engine)
                cand_signal = None
                if latest_prob >= long_thresh:
                    cand_signal = mt5.ORDER_TYPE_BUY
                elif latest_prob <= short_thresh:
                    cand_signal = mt5.ORDER_TYPE_SELL

                signal = None
                vetoed_badge = None
                vetoed_reason = None
                badge_type = "neutral"

                if cand_signal is not None:
                    cand_str = "BUY" if cand_signal == mt5.ORDER_TYPE_BUY else "SELL"
                    is_ema_overextended = False
                    ema_guard_reason = ""
                    max_ema_sell_dist = float(db_params.get("max_ema200_sell_dist_atr", 13.0 if "JPY" in norm_sym else 5.0))
                    max_ema_buy_dist = float(db_params.get("max_ema200_buy_dist_atr", 5.0))
                    if cand_signal == mt5.ORDER_TYPE_BUY and dist_ema_atr < -max_ema_buy_dist:
                        is_ema_overextended = True
                        ema_guard_reason = f"BUY blocked: knife-catching ({dist_ema_atr:.1f} ATR below 200 EMA)"
                    elif cand_signal == mt5.ORDER_TYPE_SELL and dist_ema_atr > max_ema_sell_dist:
                        is_ema_overextended = True
                        ema_guard_reason = f"SELL blocked: runaway rally ({dist_ema_atr:.1f} ATR above 200 EMA > {max_ema_sell_dist:.1f})"
                    # 1. Post-Exit Cooldown Gate (Prevents revenge chaining on SL & re-entry at TP exhaustion)
                    if is_cooldown_active and (cand_str == post_exit_cooldown[symbol]["side"] or post_exit_cooldown[symbol]["reason"] == "SL"):
                        vetoed_badge = "⏳ COOLDOWN"
                        vetoed_reason = f"Post-{cooldown_reason_str} ({cooldown_rem_sec//60}m {cooldown_rem_sec%60}s left)"
                        badge_type = "warn"
                        print(f"[{now_t}] [{symbol}] [COOLDOWN VETO] {cand_str} blocked: {cooldown_reason_str} exit occurred {cooldown_sec - cooldown_rem_sec:.0f}s ago ({cooldown_rem_sec}s remaining).")
                    # 2. London Open Auction Settle Gate (07:00 UTC / 02:00 - 02:30 AM NY)
                    elif is_london_buffer:
                        vetoed_badge = "⏳ LONDON BUFFER"
                        vetoed_reason = "07:00 UTC Opening Auction Settle"
                        badge_type = "warn"
                        print(f"[{now_t}] [{symbol}] [LONDON OPEN BUFFER] {cand_str} blocked during opening auction liquidity establishment.")
                    # 2b. Macro 200 EMA Trend Guard (Blocks severe counter-trend overextension)
                    elif is_ema_overextended:
                        vetoed_badge = "🛡️ EMA200 GUARD"
                        vetoed_reason = ema_guard_reason
                        badge_type = "warn"
                        print(f"[{now_t}] [{symbol}] [EMA200 GUARD] {cand_str} blocked: {ema_guard_reason}")
                    # 3. Session Window Gate
                    elif not in_session:
                        vetoed_badge = "🌙 OUT OF SESSION"
                        vetoed_reason = f"Outside {sess_choice.split('(')[0].strip()}"
                        badge_type = "warn"
                    # 4. Regime Gates
                    elif is_chop:
                        vetoed_badge = "🌊 CHOP VETO"
                        vetoed_reason = f"Regime {regime} is Chop"
                        badge_type = "warn"
                    elif cand_signal == mt5.ORDER_TYPE_BUY and filter_chop and "Bear" in regime:
                        vetoed_badge = "🛡️ REGIME VETO"
                        vetoed_reason = f"BUY vs {regime}"
                        badge_type = "warn"
                    elif cand_signal == mt5.ORDER_TYPE_SELL and filter_chop and "Bull" in regime:
                        vetoed_badge = "🛡️ REGIME VETO"
                        vetoed_reason = f"SELL vs {regime}"
                        badge_type = "warn"
                    else:
                        signal = cand_signal

                # Institutional Confluence Gate: Smart Money Concepts (SMC & Sweeps)
                if signal is not None and filter_smc:
                    c_arr = bars['close'].values
                    o_arr = bars['open'].values
                    h_arr = bars['high'].values
                    l_arr = bars['low'].values
                    c0 = c_arr[-1]
                    rng_arr = np.maximum(h_arr - l_arr, 1e-5)
                    lower_wicks = np.minimum(c_arr, o_arr) - l_arr
                    upper_wicks = h_arr - np.maximum(c_arr, o_arr)

                    swing_l20 = pd.Series(l_arr).rolling(20).min().shift(2).bfill().values
                    swing_h20 = pd.Series(h_arr).rolling(20).max().shift(2).bfill().values

                    swept_low_arr = ((l_arr < swing_l20) & (c_arr > swing_l20) & ((lower_wicks / rng_arr) >= 0.25))
                    swept_high_arr = ((h_arr > swing_h20) & (c_arr < swing_h20) & ((upper_wicks / rng_arr) >= 0.25))

                    fvg_bull_recent = np.any(l_arr[-3:] > h_arr[-5:-2]) if len(bars) >= 5 else False
                    fvg_bear_recent = np.any(h_arr[-3:] < l_arr[-5:-2]) if len(bars) >= 5 else False

                    recent_bull_sweep = np.any(swept_low_arr[-5:])
                    recent_bear_sweep = np.any(swept_high_arr[-5:])

                    ema20_val = pd.Series(c_arr).ewm(span=20).mean().values[-1] if len(bars) >= 20 else c0
                    fast_ema = pd.Series(c_arr).ewm(span=12).mean()
                    slow_ema = pd.Series(c_arr).ewm(span=26).mean()
                    macd_hist_val = ((fast_ema - slow_ema) - (fast_ema - slow_ema).ewm(span=9).mean()).iloc[-1] if len(bars) >= 30 else 0

                    if signal == mt5.ORDER_TYPE_BUY:
                        if not ((recent_bull_sweep or fvg_bull_recent) and c0 > ema20_val and macd_hist_val > 0):
                            print(f"[{now_t}] [{symbol}] [SMC FILTER] BUY vetoed: No liquidity sweep / FVG confluence.")
                            signal = None
                            vetoed_badge = "🛡️ SMC VETO"
                            vetoed_reason = "No Liquidity Sweep / FVG"
                            badge_type = "warn"
                    elif signal == mt5.ORDER_TYPE_SELL:
                        if not ((recent_bear_sweep or fvg_bear_recent) and c0 < ema20_val and macd_hist_val < 0):
                            print(f"[{now_t}] [{symbol}] [SMC FILTER] SELL vetoed: No liquidity sweep / FVG confluence.")
                            signal = None
                            vetoed_badge = "🛡️ SMC VETO"
                            vetoed_reason = "No Liquidity Sweep / FVG"
                            badge_type = "warn"

                # Secondary Meta-Model Execution Gate
                if signal is not None and use_meta:
                    p_meta = predict_meta_probability(bars, symbol, latest_prob, regime)
                    print(f"[{now_t}] [{symbol}] Meta-Model Score: {p_meta:.3f} (Required: >={meta_thresh:.2f})")
                    if p_meta < meta_thresh:
                        signal = None  # Filtered by Secondary Meta-Model
                        vetoed_badge = "🛡️ META VETO"
                        vetoed_reason = f"Meta {p_meta:.2f} < {meta_thresh:.2f}"
                        badge_type = "warn"

                # Model 3 Cross-Asset & Triangular Confluence Gate
                use_model3 = db_params.get("use_model3", False)
                m3_thresh = float(db_params.get("model3_threshold", 0.50))
                p_m3 = None
                if signal is not None and use_model3:
                    try:
                        from analysis.simulation_engine import compute_model3_probabilities
                        trade_dir = 1 if signal == mt5.ORDER_TYPE_BUY else -1
                        m3_probs = compute_model3_probabilities(bars, symbol=symbol, direction=trade_dir, timeframe=tf_str)
                        p_m3 = float(m3_probs[-1]) if len(m3_probs) > 0 else 0.50
                        print(f"[{now_t}] [{symbol}] Model 3 Cross-Asset Score: {p_m3:.3f} (Required: >={m3_thresh:.2f})")
                        if p_m3 < m3_thresh:
                            print(f"[{now_t}] [{symbol}] [MODEL 3 VETO] Order cancelled due to cross-asset / DXY contradiction.")
                            signal = None
                            vetoed_badge = "🛡️ M3 VETO"
                            vetoed_reason = f"M3 {p_m3:.0%} < {m3_thresh:.0%}"
                            badge_type = "warn"
                    except Exception as e:
                        print(f"[{now_t}] [{symbol}] Model 3 check error: {e}")

                # Pre-Signal Slope Gate (M1 Conviction Velocity at T-5m / T-10m)
                l_slope_cfg = str(db_params.get("long_slope_filter", "Off"))
                s_slope_cfg = str(db_params.get("short_slope_filter", "Off"))
                if signal is not None and (l_slope_cfg != "Off" or s_slope_cfg != "Off"):
                    try:
                        m5_bars = fetch_candles(symbol, timeframe=mt5.TIMEFRAME_M5, count=10)
                        if m5_bars is not None and len(m5_bars) >= 4:
                            m5_probs = compute_ml_probabilities(m5_bars, symbol=symbol, timeframe="M5")
                            if len(m5_probs) >= 3:
                                c0 = float(m5_probs[-1])
                                c_m5 = float(m5_probs[-2])
                                c_m10 = float(m5_probs[-3])
                                if signal == mt5.ORDER_TYPE_BUY and l_slope_cfg != "Off":
                                    if "T-5m" in l_slope_cfg and c0 < c_m5:
                                        print(f"[{now_t}] [{symbol}] [SLOPE VETO] BUY cancelled: M1 fading into close (c0={c0:.3f} < c-5m={c_m5:.3f})")
                                        signal = None
                                        vetoed_badge = "🛡️ SLOPE VETO"
                                        vetoed_reason = f"T-5m Fading ({c0:.2f} < {c_m5:.2f})"
                                        badge_type = "warn"
                                    elif "T-10m" in l_slope_cfg and c0 < c_m10:
                                        print(f"[{now_t}] [{symbol}] [SLOPE VETO] BUY cancelled: M1 below T-10m level (c0={c0:.3f} < c-10m={c_m10:.3f})")
                                        signal = None
                                        vetoed_badge = "🛡️ SLOPE VETO"
                                        vetoed_reason = f"T-10m Fading ({c0:.2f} < {c_m10:.2f})"
                                        badge_type = "warn"
                                    elif "Both" in l_slope_cfg and (c0 < c_m5 or c0 < c_m10):
                                        print(f"[{now_t}] [{symbol}] [SLOPE VETO] BUY cancelled: Both T-5m and T-10m slope required.")
                                        signal = None
                                        vetoed_badge = "🛡️ SLOPE VETO"
                                        vetoed_reason = "Slope < T-5m/T-10m"
                                        badge_type = "warn"
                                    elif "Continuous 2-Bar" in l_slope_cfg and not (c0 >= c_m5 >= c_m10):
                                        print(f"[{now_t}] [{symbol}] [SLOPE VETO] BUY cancelled: Continuous 2-Bar rise not met.")
                                        signal = None
                                        vetoed_badge = "🛡️ SLOPE VETO"
                                        vetoed_reason = f"2-Bar Rise not met ({c_m10:.2f}→{c_m5:.2f}→{c0:.2f})"
                                        badge_type = "warn"
                                elif signal == mt5.ORDER_TYPE_SELL and s_slope_cfg != "Off":
                                    if "T-5m" in s_slope_cfg and c0 > c_m5:
                                        print(f"[{now_t}] [{symbol}] [SLOPE VETO] SELL cancelled: Bearish M1 fading into close (c0={c0:.3f} > c-5m={c_m5:.3f})")
                                        signal = None
                                        vetoed_badge = "🛡️ SLOPE VETO"
                                        vetoed_reason = f"T-5m Fading ({c0:.2f} > {c_m5:.2f})"
                                        badge_type = "warn"
                                    elif "T-10m" in s_slope_cfg and c0 > c_m10:
                                        print(f"[{now_t}] [{symbol}] [SLOPE VETO] SELL cancelled: Bearish M1 above T-10m level (c0={c0:.3f} > c-10m={c_m10:.3f})")
                                        signal = None
                                        vetoed_badge = "🛡️ SLOPE VETO"
                                        vetoed_reason = f"T-10m Fading ({c0:.2f} > {c_m10:.2f})"
                                        badge_type = "warn"
                                    elif "Both" in s_slope_cfg and (c0 > c_m5 or c0 > c_m10):
                                        print(f"[{now_t}] [{symbol}] [SLOPE VETO] SELL cancelled: Both T-5m and T-10m bearish slope required.")
                                        signal = None
                                        vetoed_badge = "🛡️ SLOPE VETO"
                                        vetoed_reason = "Slope > T-5m/T-10m"
                                        badge_type = "warn"
                                    elif "Continuous 2-Bar" in s_slope_cfg and not (c0 <= c_m5 <= c_m10):
                                        print(f"[{now_t}] [{symbol}] [SLOPE VETO] SELL cancelled: Continuous 2-Bar descent not met.")
                                        signal = None
                                        vetoed_badge = "🛡️ SLOPE VETO"
                                        vetoed_reason = f"2-Bar Descent not met ({c_m10:.2f}→{c_m5:.2f}→{c0:.2f})"
                                        badge_type = "warn"
                    except Exception as e:
                        print(f"[{now_t}] [{symbol}] Slope check warning: {e}")

                # 17:00 ET Rollover Shield Gate (Interbank Liquidity Freeze Protection)
                block_rollover = bool(db_params.get("block_rollover", True))
                if signal is not None and block_rollover and is_et_rollover_window():
                    print(f"[{now_t}] [{symbol}] [17:00 ET SHIELD] Blocked new entry between 16:45–17:30 ET rollover liquidity gap.")
                    signal = None
                    vetoed_badge = "🛑 17:00 SHIELD"
                    vetoed_reason = "16:45–17:30 ET Rollover Gap"
                    badge_type = "shield"

                # Rule 1: London 4 PM Fix & NY Rebalancing Noise Shield Gate (14:00–16:45 UTC Block)
                enable_london_fix = bool(db_params.get("enable_london_fix_filter", False)) or (norm_sym == "USDJPY")
                if signal is not None and enable_london_fix:
                    cur_u_dt = datetime.now(timezone.utc)
                    cur_u_h = cur_u_dt.hour
                    cur_u_m = cur_u_dt.minute
                    if norm_sym == "USDJPY":
                        if (cur_u_h == 14 or cur_u_h == 15 or (cur_u_h == 16 and cur_u_m < 45)):
                            print(f"[{now_t}] [{symbol}] [RULE 1 SHIELD] Blocked entry between 14:00–16:45 UTC (London Fix & NY Rebalancing Noise).")
                            signal = None
                            vetoed_badge = "🛡️ LONDON FIX SHIELD"
                            vetoed_reason = "14:00–16:45 UTC Fix Noise"
                            badge_type = "shield"
                    else:
                        if (cur_u_h == 15 and cur_u_m >= 45) or (cur_u_h == 16 and cur_u_m <= 15):
                            print(f"[{now_t}] [{symbol}] [RULE 1 SHIELD] Blocked entry between 15:45–16:15 UTC (London 4 PM WMR Fix).")
                            signal = None
                            vetoed_badge = "🛡️ LONDON FIX SHIELD"
                            vetoed_reason = "15:45–16:15 UTC WMR Fix"
                            badge_type = "shield"

                # Rule 2: Tokyo Post-Fix Long Exhaustion Shield Gate (Ban BUY 01:00–02:30 UTC)
                enable_tokyo_postfix_shield = bool(db_params.get("enable_tokyo_postfix_shield", True)) if "JPY" in norm_sym else False
                if signal is not None and signal == mt5.ORDER_TYPE_BUY and enable_tokyo_postfix_shield:
                    cur_u_dt = datetime.now(timezone.utc)
                    cur_u_h = cur_u_dt.hour
                    cur_u_m = cur_u_dt.minute
                    if cur_u_h == 1 or (cur_u_h == 2 and cur_u_m <= 30):
                        print(f"[{now_t}] [{symbol}] [RULE 2 SHIELD] Blocked BUY between 01:00–02:30 UTC (Tokyo Post-Fix Exhaustion Trap).")
                        signal = None
                        vetoed_badge = "🛡️ TOKYO POST-FIX SHIELD"
                        vetoed_reason = "01:00–02:30 UTC Post-Fix Trap"
                        badge_type = "shield"

                # Friday Afternoon De-risking Shield Gate (Block all entries on Friday >= 12:00 UTC)
                enable_friday_derisk = bool(db_params.get("enable_friday_derisk", True)) if norm_sym == "USDJPY" else bool(db_params.get("enable_friday_derisk", False))
                if signal is not None and enable_friday_derisk:
                    cur_u_dt = datetime.now(timezone.utc)
                    if cur_u_dt.weekday() == 4 and cur_u_dt.hour >= 12:  # 4 = Friday
                        print(f"[{now_t}] [{symbol}] [FRIDAY SHIELD] Blocked entry on Friday >= 12:00 UTC (Pre-Weekend Liquidation & De-Risking).")
                        signal = None
                        vetoed_badge = "🛡️ FRIDAY SHIELD"
                        vetoed_reason = "Friday >= 12:00 UTC De-Risk"
                        badge_type = "shield"

                # Post-London NY Liquidity Shield Gate (Close NY window at 16:45 UTC / Block Hour 17:00 UTC)
                enable_ny_close_shield = bool(db_params.get("enable_ny_close_shield", True)) if norm_sym == "USDJPY" else bool(db_params.get("enable_ny_close_shield", False))
                if signal is not None and enable_ny_close_shield:
                    cur_u_dt = datetime.now(timezone.utc)
                    if cur_u_dt.hour == 17:
                        print(f"[{now_t}] [{symbol}] [POST-LONDON SHIELD] Blocked entry during 17:00–17:59 UTC (Post-London Liquidity Void).")
                        signal = None
                        vetoed_badge = "🛡️ POST-LONDON SHIELD"
                        vetoed_reason = "17:00 UTC Liquidity Void"
                        badge_type = "shield"

                # Spread Armor Gate (Live Broker Spread Protection)
                enable_spread_armor = bool(db_params.get("enable_spread_armor", True))
                max_spread_pips = float(db_params.get("max_spread_pips", 2.0))
                if signal is not None and enable_spread_armor:
                    tick = mt5.symbol_info_tick(symbol)
                    if tick and tick.bid > 0 and tick.ask > 0:
                        live_spread = (tick.ask - tick.bid) * get_pip_multiplier(symbol)
                        if live_spread > max_spread_pips:
                            print(f"[{now_t}] [{symbol}] [SPREAD ARMOR] Live spread {live_spread:.1f}p exceeds armor threshold {max_spread_pips:.1f}p. Order blocked.")
                            signal = None
                            vetoed_badge = "🛡️ SPREAD VETO"
                            vetoed_reason = f"Spread {live_spread:.1f}p > {max_spread_pips:.1f}p"
                            badge_type = "warn"
                
                # ---------------- POSITION & REVERSAL STATE ENGINE ----------------
                positions = mt5.positions_get(symbol=symbol)
                pos_active = (positions is not None and len(positions) > 0)

                if pos_active:
                    pos = positions[0]
                    max_hold_bars = int(db_params.get("max_hold_bars", 12))
                    bar_sec = 900 if "15" in tf_str else (300 if "5" in tf_str else 3600)
                    tick_info = mt5.symbol_info_tick(symbol)
                    cur_server_ts = tick_info.time if tick_info else datetime.now(timezone.utc).timestamp()
                    pip_mult = get_pip_multiplier(symbol)
                    elapsed_sec = max(0, cur_server_ts - pos.time)
                    bars_held = int(elapsed_sec // bar_sec)
                    gain_pips = (pos.price_current - pos.price_open) * pip_mult if pos.type == mt5.ORDER_TYPE_BUY else (pos.price_open - pos.price_current) * pip_mult
                    pos_side = "BUY" if pos.type == mt5.ORDER_TYPE_BUY else "SELL"
                    print(f"[{now_t}] [{symbol}] [MONITORING] Active {pos_side} #{pos.ticket} | Bar {bars_held}/{max_hold_bars} ({elapsed_sec/60:.1f}m) | Floating: {gain_pips:+.1f}p (${pos.profit:+.2f})")

                    # 1. Max-Hold Horizon Expiry Check
                    if bars_held >= max_hold_bars:
                        desk_actions_summary[symbol] = {
                            "action": "MAX_HOLD_EXIT", "badge": "⏳ MAX-HOLD", "reason": f"Liquidated Bar {bars_held}/{max_hold_bars}",
                            "badge_type": "warn", "color": "#f59e0b", "m1_prob": latest_prob, "timestamp": datetime.now(timezone.utc).isoformat()
                        }
                        print(f"[{now_t}] [{symbol}] [MAX-HOLD EXPIRY] Ticket #{pos.ticket} held {bars_held}/{max_hold_bars} bars ({elapsed_sec/60:.1f}m). Liquidating at market.")
                        ok, c_msg = close_mt5_position(pos.ticket)
                        print(f"[{now_t}] [{symbol}] {c_msg}")
                        ticket_peak_r.pop(pos.ticket, None)
                        post_exit_cooldown[symbol] = {
                            "side": pos_side,
                            "exit_time": time.time(),
                            "reason": "MAX_HOLD"
                        }
                        continue

                    # 2. 5-Minute Rolling M1 Conviction Check (Continuous edge monitoring)
                    enable_rolling_alpha = bool(db_params.get("enable_rolling_alpha_exit", True))
                    enable_rolling_grace = bool(db_params.get("enable_rolling_grace_10m", True))
                    grace_sec = 600 if enable_rolling_grace else 0
                    alpha_exit_min_r = float(db_params.get("alpha_exit_min_r", 0.0) or 0.0)

                    # Track floating R and peak excursion for dynamic alpha protection
                    init_risk_pips = abs(pos.price_open - pos.sl) * pip_mult if pos.sl > 0 else 10.0
                    floating_r = gain_pips / init_risk_pips if init_risk_pips > 0 else 0.0
                    ticket_peak_r[pos.ticket] = max(ticket_peak_r.get(pos.ticket, 0.0), floating_r)
                    peak_r = ticket_peak_r[pos.ticket]

                    if enable_rolling_alpha and elapsed_sec >= grace_sec:
                        conviction_flipped = (pos.type == mt5.ORDER_TYPE_BUY and latest_prob < 0.50) or (pos.type == mt5.ORDER_TYPE_SELL and latest_prob > 0.50)
                        meets_r_threshold = (peak_r >= alpha_exit_min_r) if alpha_exit_min_r > 0 else True

                        if conviction_flipped and meets_r_threshold:
                            edge_val = latest_prob if pos.type == mt5.ORDER_TYPE_BUY else (1.0 - latest_prob)
                            r_note = f" | Peak: +{peak_r:.1f}R, Float: {floating_r:+.1f}R" if alpha_exit_min_r > 0 else ""
                            desk_actions_summary[symbol] = {
                                "action": "ALPHA_EXIT", "badge": "📉 ALPHA EXIT", "reason": f"Liquidated: M1 Flipped ({edge_val*100:.0f}%){r_note}",
                                "badge_type": "shield", "color": "#ef4444", "m1_prob": latest_prob, "timestamp": datetime.now(timezone.utc).isoformat()
                            }
                            print(f"[{now_t}] [{symbol}] [5M ROLLING ALPHA EXIT] Ticket #{pos.ticket} held {elapsed_sec/60:.1f}m{r_note}: M1 edge degraded below 0.50 (Edge: {edge_val*100:.1f}%). Liquidating at market to de-risk.")
                            ok, c_msg = close_mt5_position(pos.ticket)
                            print(f"[{now_t}] [{symbol}] {c_msg}")
                            ticket_peak_r.pop(pos.ticket, None)
                            post_exit_cooldown[symbol] = {
                                "side": pos_side,
                                "exit_time": time.time(),
                                "reason": "ALPHA_EXIT"
                            }
                            continue

                    # 3. New Signal Evaluation for Active Position
                    if signal is not None:
                        if signal == pos.type:
                            # SAME DIRECTION: NO ACTION (Strict single-position cap, zero pyramiding)
                            side_name = "BUY" if pos.type == mt5.ORDER_TYPE_BUY else "SELL"
                            desk_actions_summary[symbol] = {
                                "action": f"HOLD_{side_name}", "badge": f"● HOLD {side_name}", "reason": f"In Trade ({gain_pips:+.1f}p) | Bar {bars_held}",
                                "badge_type": "bull" if side_name == "BUY" else "bear", "color": "#10b981" if gain_pips >= 0 else "#38bdf8",
                                "m1_prob": latest_prob, "timestamp": datetime.now(timezone.utc).isoformat()
                            }
                            print(f"[{now_t}] [{symbol}] [STACKING PREVENTED] Active {side_name} trade running. No duplicate action.")
                            continue
                        else:
                            # OPPOSITE DIRECTION: Close Immediately to De-Risk + Set 1-Bar Confirmation Cooldown
                            cur_side = "BUY" if pos.type == mt5.ORDER_TYPE_BUY else "SELL"
                            opp_side = "BUY" if signal == mt5.ORDER_TYPE_BUY else "SELL"
                            desk_actions_summary[symbol] = {
                                "action": "REVERSAL_EXIT", "badge": "🔄 REVERSAL", "reason": f"Opposite {opp_side} Confirmed",
                                "badge_type": "warn", "color": "#f59e0b", "m1_prob": latest_prob, "timestamp": datetime.now(timezone.utc).isoformat()
                            }
                            print(f"[{now_t}] [{symbol}] [REVERSAL DETECTED] Opposite signal ({opp_side}) verified by Model 3. Liquidating active {cur_side} #{pos.ticket} immediately to de-risk.")
                            ok, c_msg = close_mt5_position(pos.ticket)
                            print(f"[{now_t}] [{symbol}] [REVERSAL DE-RISK] {c_msg}")
                            ticket_peak_r.pop(pos.ticket, None)
                            post_exit_cooldown[symbol] = {
                                "side": cur_side,
                                "exit_time": time.time(),
                                "reason": "REVERSAL"
                            }

                            reversal_standby[symbol] = {
                                "direction": signal,
                                "closed_time": time.time(),
                                "cooldown_until": time.time() + (bar_sec * 0.85),
                            }
                            print(f"[{now_t}] [{symbol}] [REVERSAL STANDBY] Trade closed to flat cash. Awaiting 1-bar ({bar_sec//60}m) confirmation before firing reverse {opp_side}.")
                            continue
                    else:
                        desk_actions_summary[symbol] = {
                            "action": f"HOLD_{pos_side}", "badge": f"● HOLD {pos_side}", "reason": f"In Trade ({gain_pips:+.1f}p) | Bar {bars_held}",
                            "badge_type": "bull" if pos_side == "BUY" else "bear", "color": "#10b981" if gain_pips >= 0 else "#38bdf8",
                            "m1_prob": latest_prob, "timestamp": datetime.now(timezone.utc).isoformat()
                        }
                        continue

                else:
                    # NO ACTIVE POSITION (FLAT STATE)
                    if symbol in reversal_standby:
                        standby = reversal_standby[symbol]
                        curr_ts = time.time()
                        if curr_ts >= standby["cooldown_until"]:
                            # 1-Bar Cooldown Matured: Check if opposite signal persisted!
                            target_dir = standby["direction"]
                            target_side = "BUY" if target_dir == mt5.ORDER_TYPE_BUY else "SELL"
                            if signal == target_dir:
                                desk_actions_summary[symbol] = {
                                    "action": f"REVERSAL_{target_side}", "badge": f"🚀 REV {target_side}", "reason": "Reversal Confirmed (1-bar)",
                                    "badge_type": "bull" if target_side == "BUY" else "bear", "color": "#10b981" if target_side == "BUY" else "#ef4444",
                                    "m1_prob": latest_prob, "timestamp": datetime.now(timezone.utc).isoformat()
                                }
                                print(f"[{now_t}] [{symbol}] [REVERSAL CONFIRMED] 1-bar confirmation verified for {target_side}. Entering reverse trade!")
                                place_order(symbol, signal, active_lot, active_sl, active_tp)
                                del reversal_standby[symbol]
                                continue
                            else:
                                desk_actions_summary[symbol] = {
                                    "action": "IDLE", "badge": "⏸️ IDLE", "reason": "Reversal Cancelled (Whipsaw Avoided)",
                                    "badge_type": "neutral", "color": "#94a3b8", "m1_prob": latest_prob, "timestamp": datetime.now(timezone.utc).isoformat()
                                }
                                print(f"[{now_t}] [{symbol}] [REVERSAL CANCELLED] Opposite signal did not persist after 1 bar. Whipsaw avoided, staying flat.")
                                del reversal_standby[symbol]
                                if signal is None:
                                    continue
                        else:
                            rem_sec = int(standby["cooldown_until"] - curr_ts)
                            desk_actions_summary[symbol] = {
                                "action": "REVERSAL_STANDBY", "badge": "⏳ STANDBY", "reason": f"Cooldown ({rem_sec}s left)",
                                "badge_type": "warn", "color": "#f59e0b", "m1_prob": latest_prob, "timestamp": datetime.now(timezone.utc).isoformat()
                            }
                            print(f"[{now_t}] [{symbol}] [REVERSAL COOLDOWN] Standing by in flat cash state ({rem_sec}s remaining before 1-bar confirmation).")
                            continue

                    # Normal Clean Entry
                    if signal is not None:
                        side_str = "BUY" if signal == mt5.ORDER_TYPE_BUY else "SELL"
                        desk_actions_summary[symbol] = {
                            "action": f"{side_str}_APPROVED", "badge": f"🚀 {side_str}", "reason": f"All Gates Passed (M1 {latest_prob:.0%})",
                            "badge_type": "bull" if side_str == "BUY" else "bear", "color": "#10b981" if side_str == "BUY" else "#ef4444",
                            "m1_prob": latest_prob, "timestamp": datetime.now(timezone.utc).isoformat()
                        }
                        print(f"[{now_t}] [SIGNAL] [{symbol}] Order Approved by Meta-Model: {side_str} (SL: {active_sl}p | TP: {active_tp}p)")
                        place_order(symbol, signal, active_lot, active_sl, active_tp)
                    elif cand_signal is not None and vetoed_badge is not None:
                        desk_actions_summary[symbol] = {
                            "action": "VETO", "badge": vetoed_badge, "reason": vetoed_reason,
                            "badge_type": badge_type, "color": "#f59e0b" if "warn" in badge_type else "#ef4444",
                            "m1_prob": latest_prob, "timestamp": datetime.now(timezone.utc).isoformat()
                        }
                    else:
                        desk_actions_summary[symbol] = {
                            "action": "IDLE", "badge": "⏸️ IDLE", "reason": f"M1 Neutral ({latest_prob:.0%})",
                            "badge_type": "neutral", "color": "#94a3b8", "m1_prob": latest_prob, "timestamp": datetime.now(timezone.utc).isoformat()
                        }
                    
            try:
                with open(DESK_ACTIONS_FILE, "w", encoding="utf-8") as f:
                    json.dump({
                        "updated_at": datetime.now(timezone.utc).isoformat(),
                        "symbols": desk_actions_summary
                    }, f, indent=2)
            except Exception as e:
                print(f"[DESK ACTIONS] Error saving desk actions: {e}")
                    
            sys.stdout.flush()
            time.sleep(sleep_seconds)
            
        except KeyboardInterrupt:
            print("\nTrading loop stopped by user.")
            break
        except Exception as e:
            import traceback
            print(f"[{datetime.now().strftime('%H:%M:%S')}] Error in execution loop: {e}")
            traceback.print_exc()
            sys.stdout.flush()
            time.sleep(10)

def main():
    parser = argparse.ArgumentParser(description="ANT_FOREX Live Trading Engine")
    parser.add_argument("--symbols", type=str, default="EURUSD,GBPUSD,USDJPY,AUDUSD,GBPJPY,EURJPY,USDCAD,XAUUSD,AUDNZD", help="Comma-separated symbols")
    parser.add_argument("--lot", type=float, default=0.1, help="Lot volume per trade")
    parser.add_argument("--sl", type=float, default=20.0, help="Stop loss in pips")
    parser.add_argument("--tp", type=float, default=40.0, help="Take profit in pips")
    parser.add_argument("--timeframe", type=str, default="M15", help="Default candle timeframe (e.g. M15)")
    parser.add_argument("--sleep", type=int, default=60, help="Poll interval in seconds")
    args = parser.parse_args()

    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]

    if not initialize_mt5():
        print("Failed to initialize MT5 terminal.")
        return
        
    # Load dedicated pair models for all requested symbols
    models = {}
    for sym in symbols:
        m = get_pair_model(sym)
        if m is not None:
            models[sym] = m
            print(f"[MODEL] Loaded dedicated HMM for {sym}: {m.state_labels}")
        else:
            print(f"[WARN] No dedicated model found for {sym}. Using fallback.")

    run_trading_loop(models, symbols, args.lot, args.sl, args.tp, args.sleep, default_timeframe=args.timeframe)
    shutdown_mt5()

if __name__ == "__main__":
    main()
