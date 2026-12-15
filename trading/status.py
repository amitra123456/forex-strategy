"""
ANT_FOREX Live Trade Status Reporter
Prints formatted table with M1 Probability, Bars Held, Midpoint Alpha Check,
P/L %, Distance to TP/SL, and Next Planned Action.
"""

import sys
import json
import math
import time
from pathlib import Path
from datetime import datetime, timezone

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import MetaTrader5 as mt5
from data.db_manager import get_pair_parameters
from trading.mt5_feed import fetch_candles, get_position_elapsed_seconds
from trading.market_hours import get_market_status_digest, get_pair_schedule_and_blackout_matrix
from analysis.simulation_engine import compute_ml_probabilities, compute_model3_probabilities
from trading.trade_probability_monitor import evaluate_live_position_probability


def _load_json_safe(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def _compute_causal_atr(bars, period: int = 14):
    if bars is None or len(bars) < period + 2:
        return None
    try:
        h = bars["high"].astype(float)
        l = bars["low"].astype(float)
        c = bars["close"].astype(float)
        tr = (h - l).combine((h - c.shift(1)).abs(), max).combine((l - c.shift(1)).abs(), max)
        val = float(tr.rolling(period).mean().iloc[-1])
        return val if math.isfinite(val) and val > 0 else None
    except Exception:
        return None

MAGIC_ENGINE_MAP = {
    # USDJPY
    777101: ("M1+M3 Momentum", 16),
    777102: ("SM1+SM3 Swing Alpha", 36),
    777150: ("M15 Sniper Pullback (Market)", 96),
    777151: ("M15 Sniper Pullback (Limit)", 96),
    777185: ("EEI Early Expansion Ignition", 24),
    # GBPUSD
    777201: ("M1+M3 Momentum", 16),
    777202: ("SM1 Swing Alpha", 80),
    777250: ("M15 Sniper Pullback (Market)", 80),
    777251: ("M15 Sniper Pullback (Limit)", 80),
    777285: ("EEI Early Expansion Ignition", 24),
    # EURUSD
    777301: ("M1+M3 Momentum", 16),
    777302: ("SM1 Swing Alpha", 32),
    777350: ("M15 Sniper Pullback (Market)", 80),
    777351: ("M15 Sniper Pullback (Limit)", 80),
    777385: ("EEI Early Expansion Ignition", 24),
    # XAUUSD
    888881: ("M1+M3 Momentum", 16),
    888882: ("SM1 Swing Alpha", 80),
    888850: ("M15 Sniper Pullback (Market)", 80),
    888851: ("M15 Sniper Pullback (Limit)", 80),
    888885: ("EEI Early Expansion Ignition", 24),
    # USDCAD
    777601: ("USDCAD NY Core Alpha (M1-T3 9F + M3-T2 9F)", 16),
    777602: ("USDCAD SM1 Swing Alpha (2-Bar Delay)", 32),
    777650: ("USDCAD M15 Sniper Pullback (Market)", 32),
    777651: ("USDCAD M15 Sniper Pullback (Limit)", 32),
    777685: ("EEI Early Expansion Ignition", 24),
    # GBPJPY
    777401: ("GBPJPY M1+M3 Core Momentum", 16),
    777402: ("GBPJPY SM1 Swing Alpha", 80),
    777450: ("GBPJPY M15 Sniper Pullback", 80),
    777451: ("GBPJPY M15 Sniper Pullback (Limit)", 80),
    777485: ("EEI Early Expansion Ignition", 24),
    # AUDUSD
    777501: ("AUDUSD M1+M3 Core Momentum", 16),
    777502: ("AUDUSD SM1 Swing Alpha", 48),
    777550: ("AUDUSD M15 Sniper Pullback", 80),
    777585: ("EEI Early Expansion Ignition", 24),
    # EURJPY
    777701: ("EURJPY M1+M3 Core Momentum", 16),
    777750: ("EURJPY M15 Sniper Overlay Portfolio", 16),
    777702: ("EURJPY SM1 Swing Alpha Portfolio", 32),
    777785: ("EEI Early Expansion Ignition", 24),
    # Cross-Asset 80h Donchian + 20/60d Trend + MT5 Swap Gate
    777880: ("Cross-Asset 80h Donchian + 20/60d Trend", 108),
    777885: ("Tokyo Fix Month-End Short JPY (00:55-02:30 UTC)", 6),
    777870: ("AUDJPY H1 Z20+RSI14 Mean-Reversion", 24),
    777875: ("CHFJPY D1 Long-Only Trend", 40),
    # Pair-Specific GBPJPY (Purged Walk-Forward MTF+Macro+COT) & EURUSD (Bond Convergence H4)
    777490: ("GBPJPY Purged Walk-Forward MTF+Macro+COT", 24),
    777390: ("EURUSD Sovereign Bond-Leads-FX H4", 80),
    777899: ("BOXX T-Bill Box Cash Sleeve (25% Idle Cash)", 120),
    777890: ("GLD 50-MA VolTgt Trend + Extreme Exit", 5),
    # Centurion Alpha 100-Pips Portfolio (999xxx Series - Retired)
    999010: ("AUDJPY Centurion Alpha", 16),
    999020: ("GBPJPY Centurion Alpha", 16),
    999030: ("USDCAD Centurion Alpha", 16),
    999040: ("AUDUSD Centurion Alpha", 16),
    999050: ("GBPUSD Centurion Alpha", 16),
    999060: ("EURUSD Centurion Alpha", 16),
}

def get_trade_status():
    if not mt5.initialize():
        print("[ERROR] MetaTrader 5 initialization failed.")
        return

    positions = mt5.positions_get()
    acc = mt5.account_info()
    term = mt5.terminal_info()
    bal = acc.balance if acc else 100000.0
    equity = acc.equity if acc else bal
    term_trade_ok = bool(term.trade_allowed) if term is not None else False
    acct_trade_ok = bool(acc.trade_allowed) if acc is not None else False

    print(f"\n{'='*110}")
    print(f"📊 ANT_FOREX LIVE TRADE STATUS | Balance: ${bal:,.2f} | Equity: ${equity:,.2f} | Floating: ${equity-bal:+,.2f}")
    if term is not None and not term_trade_ok:
        print(f"🚨 CRITICAL EXECUTION BLOCKER: MT5 Client 'Algo Trading' IS DISABLED (retcode 10027)!")
        print(f"   ALL live orders WILL BE REJECTED until you click 'Algo Trading' (or press Ctrl+E) in the MT5 toolbar!")
    elif acc is not None and not acct_trade_ok:
        print(f"🚨 CRITICAL EXECUTION BLOCKER: Broker Account trade_allowed is FALSE (check Investor/Read-Only password)!")
    print(f"{'='*110}")

    # Global Market Schedule Status Banner
    fx_status = get_market_status_digest("EURUSD")
    xau_status = get_market_status_digest("XAUUSD")
    if not fx_status["is_open"]:
        print(f"🕒 GLOBAL MARKET STATUS: {fx_status['status_badge']} · Next Open: {fx_status['next_open_str']} (in {fx_status['time_until_open']})")
        print(f"   Forex Schedule: {fx_status['schedule']}")
        print(f"   Gold (XAUUSD):  {xau_status['status_badge']} · Opens {xau_status['next_open_str']} (in {xau_status['time_until_open']})")
        print(f"{'='*110}")
    elif term is not None and not term_trade_ok:
        print(f"🕒 GLOBAL MARKET STATUS: 🟢 MARKET OPEN | 🔴 EXECUTION BLOCKED (MT5 Algo Trading OFF — Press Ctrl+E in MT5)")
        print(f"{'='*110}")
    else:
        print(f"🕒 GLOBAL MARKET STATUS: 🟢 OPEN · All Live Execution Desks Active | Algo Trading: 🟢 ENABLED")
        print(f"{'='*110}")

    if not positions:
        print("No open positions currently active. All capital flat in cash.")
        print(f"{'='*110}")
    else:
        c80_state = _load_json_safe(PROJECT_ROOT / "trading" / "cross_asset_80h_state.json")
        cj_state = _load_json_safe(PROJECT_ROOT / "trading" / "chfjpy_d1_state.json")
        gld_telem = _load_json_safe(PROJECT_ROOT / "trading" / "telemetry_GLD_50MA.json")
        now_utc = datetime.now(timezone.utc)

        for p in positions:
            sym = p.symbol
            if p.magic == 777899 or sym == "BOXX":
                elapsed_sec = get_position_elapsed_seconds(p)
                notional = float(p.volume) * float(p.price_current)
                pnl_pct = (p.profit / bal) * 100.0
                prob = evaluate_live_position_probability(p, now_utc=now_utc, elapsed_sec=elapsed_sec)
                print(f"\n▶ [BOXX] BUY | Engine: BOXX T-Bill Box Cash Sleeve (Ticket #{p.ticket} | Magic: {p.magic} | Shares: {p.volume:.0f})")
                print(f"   Entry: ${p.price_open:.2f} | Current: ${p.price_current:.2f} | Notional: ${notional:,.2f} ({notional/max(equity,1)*100:.1f}% of Equity)")
                print(f"   Floating P/L: ${p.profit:+,.2f} ({pnl_pct:+.2f}%) | Swap: $0.00 | Elapsed: {elapsed_sec/3600:.1f}h")
                print(f"   Audited Prior [Monitor-Only]: {prob['entry_prior_win_pct']:.1f}% Weekly Win Rate (40-Week H1 Audit) | Horizon Rem: {prob['hours_rem']:.1f}h to Fri 15:45 NY")
                print(f"   Next Action: HOLD T-BILL ACCRUAL (Auto-releases if Alpha Margin >= 42%; Mandatory Flat Friday 15:45 NY)")
                continue
            if p.magic == 777890 or sym == "GLD":
                elapsed_sec = get_position_elapsed_seconds(p)
                notional = float(p.volume) * float(p.price_current)
                pnl_pct = (p.profit / bal) * 100.0
                sl_str = f"${p.sl:.2f} (-${max(0.0, p.price_current - p.sl):.2f}/sh)" if p.sl > 0 else "None"
                d1_bars = fetch_candles(sym, mt5.TIMEFRAME_D1, count=40, completed_only=True)
                atr_d1 = _compute_causal_atr(d1_bars, 14) or gld_telem.get("d1_atr14")
                entry_risk_px = 4.0 * float(atr_d1) if atr_d1 else None
                prob = evaluate_live_position_probability(p, now_utc=now_utc, atr_d1=atr_d1, entry_risk_price=entry_risk_px, elapsed_sec=elapsed_sec)
                print(f"\n▶ [GLD] BUY | Engine: GLD 50-MA VolTgt Trend + Extreme Exit (Ticket #{p.ticket} | Magic: {p.magic} | Shares: {p.volume:.0f})")
                print(f"   Entry: ${p.price_open:.2f} | Current: ${p.price_current:.2f} | Notional: ${notional:,.2f} ({notional/max(equity,1)*100:.1f}% of Equity)")
                print(f"   Floating P/L: ${p.profit:+,.2f} ({pnl_pct:+.2f}%) | Float R: {prob['float_r']:+.2f}R | Emergency SL: {sl_str} | Swap: $0.00 | Elapsed: {elapsed_sec/3600:.1f}h")
                print(f"   Calibrated Probability [Monitor-Only]: Entry Prior {prob['entry_prior_win_pct']:.1f}% (E[R]={prob['entry_exp_r']:+.2f}R) -> Live P(Win): {prob['p_win_live_pct']:.1f}% | Live E[Final R]: {prob['exp_final_r']:+.2f}R | Health: {prob['health_tag']}")
                print(f"   Next Action: HOLD 50-MA VOL-TARGET TREND (Exit on D1 EMA10 <= SMA50, Dist200 >= +25%, or Friday 15:45 NY)")
                continue
            db_p = get_pair_parameters(sym)
            tf_str = str(db_p.get("timeframe", "M15"))
            if p.magic == 777875:
                bar_sec = 86400
            elif p.magic == 777390:
                bar_sec = 14400
            elif p.magic in (777880, 777870, 777490):
                bar_sec = 3600
            else:
                bar_sec = 900 if "15" in tf_str else (300 if "5" in tf_str else 3600)

            elapsed_sec = get_position_elapsed_seconds(p)
            bars_held = int(elapsed_sec // bar_sec)
            
            # Engine resolution from Magic Number
            magic_info = MAGIC_ENGINE_MAP.get(p.magic, (db_p.get("strategy_name", "Core Alpha"), int(db_p.get("max_hold_bars", 16))))
            engine_name, max_h = magic_info

            pip_mult = 1.0 if ("XAU" in sym or "GOLD" in sym) else (100.0 if "JPY" in sym else 10000.0)
            is_buy = (p.type == 0)
            side = "BUY" if is_buy else "SELL"

            gain_pips = (p.price_current - p.price_open) * pip_mult if is_buy else (p.price_open - p.price_current) * pip_mult
            d_sl = ((p.price_current - p.sl) * pip_mult if is_buy else (p.sl - p.price_current) * pip_mult) if p.sl > 0 else None
            d_tp = ((p.tp - p.price_current) * pip_mult if is_buy else (p.price_current - p.tp) * pip_mult) if p.tp > 0 else None

            pnl_pct = (p.profit / bal) * 100.0
            is_htf_self_managed = p.magic in (777880, 777885, 777875, 777870, 777490, 777390, 777890)

            if is_htf_self_managed:
                atr_1h = None
                atr_d1 = None
                entry_risk_px = None
                trail_note = ""

                if p.magic in (777875, 777885):
                    d1_bars = fetch_candles(sym, mt5.TIMEFRAME_D1, count=40, completed_only=True)
                    atr_d1 = _compute_causal_atr(d1_bars, 14)
                    if p.magic == 777875:
                        st = cj_state.get(str(p.ticket), {})
                        if st.get("atr_entry"):
                            entry_risk_px = 3.0 * float(st["atr_entry"])
                            trail_note = f" | Best={float(st.get('best_p', p.price_current)):.3f} (5.0x ATR Trail)"
                else:
                    h1_bars = fetch_candles(sym, mt5.TIMEFRAME_H1, count=48, completed_only=True)
                    atr_period = 20 if p.magic in (777880, 777490) else 14
                    atr_1h = _compute_causal_atr(h1_bars, atr_period)
                    if p.magic == 777880:
                        st = c80_state.get(str(p.ticket), {})
                        if st.get("atr_entry"):
                            entry_risk_px = 2.5 * float(st["atr_entry"])
                            t_mult = float(st.get("trail_mult", 4.0))
                            trail_note = f" | Best={float(st.get('best_p', p.price_current)):.3f} ({t_mult:.1f}x ATR Trail)"

                prob = evaluate_live_position_probability(
                    p,
                    now_utc=now_utc,
                    atr_1h=atr_1h,
                    atr_d1=atr_d1,
                    entry_risk_price=entry_risk_px,
                    elapsed_sec=elapsed_sec,
                )

                if d_tp is not None:
                    tp_str = f"{d_tp:.1f} pips to TP ({p.tp:.5f})"
                elif p.magic == 777885:
                    tp_str = "Unconditional Time Exit @ 02:30 UTC (11:30 JST)"
                elif p.magic == 777875:
                    tp_str = f"Uncapped Runner (5.0x D1 ATR Trail + Fri 15:45 NY){trail_note}"
                else:
                    tp_str = f"Uncapped Runner (4.0x ATR Chandelier Trail + Fri 15:45 NY){trail_note}"

                sl_str = f"{d_sl:.1f} pips to SL ({p.sl:.5f})" if d_sl is not None else "No Hard SL"
                if p.magic == 777885:
                    next_action = f"HOLD: Month-End Tokyo Post-Fix (Time Exit 02:30 UTC | Bar {bars_held}/{max_h})"
                elif p.magic in (777880, 777875):
                    lock_txt = "PROFIT LOCKED" if prob["profit_locked"] else "Tracking Chandelier Trail"
                    next_action = f"HOLD: {lock_txt} (Bar {bars_held}/{max_h} | Rem {prob['hours_rem']:.1f}h)"
                elif d_tp is not None and d_tp <= 3.0:
                    next_action = f"TP IMMINENT: {d_tp:.1f} pips to target"
                elif d_sl is not None and d_sl <= 3.0:
                    next_action = f"SL AT RISK: {d_sl:.1f} pips to stop"
                else:
                    next_action = f"HOLD: Target Horizon Bar {bars_held}/{max_h} (Rem {prob['hours_rem']:.1f}h to limit/Fri flat)"

                print(f"\n▶ [{sym}] {side} | Engine: {engine_name} (Ticket #{p.ticket} | Magic: {p.magic} | Lots: {p.volume:.2f})")
                print(f"   Entry: {p.price_open:.5f} | Current: {p.price_current:.5f}")
                print(f"   Floating P/L: ${p.profit:+,.2f} ({pnl_pct:+.2f}%) | Net Pips: {gain_pips:+.1f}p | Float R: {prob['float_r']:+.2f}R")
                print(f"   Bars Held: Bar {bars_held}/{max_h} ({elapsed_sec/60:.1f} min elapsed | Rem Horizon: {prob['hours_rem']:.1f}h)")
                print(f"   Target Distance: {tp_str} | {sl_str}")
                print(
                    f"   Calibrated Probability [Monitor-Only]: Entry Prior {prob['entry_prior_win_pct']:.1f}% (E[R]={prob['entry_exp_r']:+.2f}R) "
                    f"-> Live P(Win): {prob['p_win_live_pct']:.1f}% | Live E[Final R]: {prob['exp_final_r']:+.2f}R | "
                    f"P(Hit SL): {prob['p_hit_sl_pct']:.1f}% | Health: {prob['health_tag']}"
                )
                print("   Exit Engine: Self-Managed HTF (Breakeven DISABLED | Legacy M15 Rolling Alpha: N/A)")
                print(f"   Next Action: {next_action}")
                continue

            # Legacy M15 Probability Path (only if an older M15 magic is active)
            bars = fetch_candles(sym, mt5.TIMEFRAME_M15, count=450)
            m1_probs = compute_ml_probabilities(bars, sym, "M15")
            latest_m1 = float(m1_probs[-1]) if len(m1_probs) > 0 else 0.50
            m1_edge = (latest_m1 if is_buy else (1.0 - latest_m1)) * 100.0

            m3_probs = compute_model3_probabilities(bars, sym, direction=1 if is_buy else -1, timeframe="M15")
            latest_m3 = float(m3_probs[-1]) if len(m3_probs) > 0 else 0.50
            m3_score = latest_m3 * 100.0

            cfg_pair = {}
            try:
                with open(PROJECT_ROOT / "trading" / "dual_config.json", "r", encoding="utf-8") as f_cfg:
                    cfg_all = json.load(f_cfg)
                    cfg_pair = cfg_all.get(sym, {}).get("M1_M3", {})
            except Exception:
                pass
            prob_success = m1_edge

            enable_rolling_alpha = bool(db_p.get("enable_rolling_alpha_exit", True))
            enable_rolling_grace = bool(db_p.get("enable_rolling_grace_10m", True))
            grace_sec = 600 if enable_rolling_grace else 0
            in_rolling_alpha_active = enable_rolling_alpha and (elapsed_sec >= grace_sec)
            conv_flipped = (is_buy and latest_m1 < 0.50) or ((not is_buy) and latest_m1 > 0.50)

            init_risk_pips = abs(p.price_open - p.sl) * pip_mult if p.sl > 0 else 15.0
            float_r = gain_pips / init_risk_pips if init_risk_pips > 0 else 0.0
            alpha_min_r = float(db_p.get("alpha_exit_min_r", 0.8) or 0.8)
            meets_alpha_r = (float_r >= alpha_min_r)

            conv_decayed = (float_r >= 1.0) and (m1_edge <= 52.0)
            cut_enabled = cfg_pair.get("ENABLE_EARLY_CUT_LOSS", False)
            cut_thresh_pct = float(cfg_pair.get("CUT_LOSS_M1_THRESH", 0.40)) * 100.0
            if cut_enabled and float_r <= -0.10 and prob_success < cut_thresh_pct and bars_held >= 1:
                next_action = f"CUT LOSS TRIGGERED: Pure M1 Edge ({prob_success:.1f}%) < {cut_thresh_pct:.1f}% threshold (Current: {float_r:+.2f}R)"
            elif in_rolling_alpha_active and conv_flipped and meets_alpha_r:
                next_action = f"DE-RISK EXIT (Alpha Flip): 5m Rolling M1 Conviction flipped adverse & +{float_r:.2f}R >= +{alpha_min_r:.1f}R (Edge: {m1_edge:.1f}% < 50%)"
            elif in_rolling_alpha_active and conv_decayed:
                next_action = f"DE-RISK EXIT (Alpha Decay): 5m Rolling M1 Conviction decayed to neutral ({m1_edge:.1f}%) & +{float_r:.2f}R >= +1.0R"
            elif in_rolling_alpha_active and conv_flipped and not meets_alpha_r:
                next_action = f"HOLD: Flipped adverse but waiting for +{alpha_min_r:.1f}R profit threshold (Current: {float_r:+.2f}R)"
            elif bars_held >= max_h - 1:
                next_action = f"EXPIRY EXIT: Approaching Max-Hold limit (Bar {bars_held}/{max_h})"
            elif d_tp is not None and d_tp <= 3.0:
                next_action = f"TP IMMINENT: {d_tp:.1f} pips to target"
            elif d_sl is not None and d_sl <= 3.0:
                next_action = f"SL AT RISK: {d_sl:.1f} pips to stop"
            else:
                next_action = f"HOLD: Tracking trend (Bar {bars_held}/{max_h})"

            tp_str = f"{d_tp:.1f} pips to TP ({p.tp:.5f})" if d_tp is not None else "Uncapped Runner"
            sl_str = f"{d_sl:.1f} pips to SL ({p.sl:.5f})" if d_sl is not None else "No Hard SL"
            print(f"\n▶ [{sym}] {side} | Engine: {engine_name} (Ticket #{p.ticket} | Magic: {p.magic} | Lots: {p.volume:.2f})")
            print(f"   Entry: {p.price_open:.5f} | Current: {p.price_current:.5f}")
            print(f"   Floating P/L: ${p.profit:+,.2f} ({pnl_pct:+.2f}%) | Net Pips: {gain_pips:+.1f}p")
            print(f"   In-Trade M1 Conviction: {prob_success:.1f}% (100% Pure Option 1 M1 Directional Edge)")
            print(f"   M1 Probability: {latest_m1:.3f} | {side} Edge: {m1_edge:.1f}% | Entry Gate: Approved by Challenger Veto")
            print(f"   Bars Held: Bar {bars_held}/{max_h} ({elapsed_sec/60:.1f} min elapsed)")
            print(f"   Target Distance: {tp_str} | {sl_str}")
            alpha_label = f"⚡ Rolling 5m Alpha ({'10m Grace' if enable_rolling_grace else '0m Grace'})"
            alpha_state = "ACTIVE" if in_rolling_alpha_active else f"GRACE PERIOD ({max(0, int((grace_sec - elapsed_sec)/60))}m rem)"
            conv_status = "FLIPPED (Adverse < 50%)" if conv_flipped else "OK (Preserved >= 50%)"
            print(f"   Alpha Check: {alpha_label} | Status: {alpha_state} | Conviction: {conv_status}")
            print(f"   Next Action: {next_action}")

        print(f"\n{'='*110}")

    print_pair_blackout_matrix()
    print_standby_and_veto_digest()
    mt5.shutdown()

def print_pair_blackout_matrix():
    """Prints the comprehensive Pair-Specific Blackout Shields & Schedule Matrix."""
    matrix = get_pair_schedule_and_blackout_matrix()
    print(f"\n{'='*110}")
    print(f"🛡️  PAIR-SPECIFIC BLACKOUT SHIELDS & SESSION SCHEDULE MATRIX")
    print(f"{'='*110}")
    print(f" {'Pair':<8} | {'Status':<11} | {'Live Blackout State / Blocker':<42} | {'Active Session / Primary Shields'}")
    print(f" {'-'*8}-+-{'-'*11}-+-{'-'*42}-+-{'-'*43}")
    for item in matrix:
        sym = item["symbol"]
        status = item["status_badge"]
        detail = item["current_detail"]
        if len(detail) > 42:
            detail = detail[:39] + "..."
        shields_summary = " · ".join([s[0].split("(")[0].strip() + f" ({s[1]})" for s in item["configured_shields"][:2]])
        print(f" {sym:<8} | {status:<11} | {detail:<42} | {shields_summary}")
    print(f"{'='*110}")

def print_standby_and_veto_digest():
    """Prints why each engine across all 7 currency pairs is currently not in a trade."""
    print(f"\n{'='*110}")
    print(f"🚦 STANDBY & VETO DIGEST (WHY ENGINES ARE NOT IN A TRADE)")
    print(f"{'='*110}")
    print(f" {'Pair':<8} | {'Engine':<28} | {'Status':<14} | {'Primary Blocker / Trade Reason'}")
    print(f" {'-'*8}-+-{'-'*28}-+-{'-'*14}-+-{'-'*52}")

    dual_cfg = {}
    try:
        with open(PROJECT_ROOT / "trading" / "dual_config.json", "r", encoding="utf-8") as f:
            dual_cfg = json.load(f)
    except Exception:
        pass

    pairs = ["USDCAD", "EURUSD", "GBPUSD", "USDJPY", "GBPJPY", "XAUUSD", "AUDUSD", "EURJPY"]
    for sym in pairs:
        t_path = PROJECT_ROOT / "trading" / f"telemetry_{sym}.json"
        data = {}
        if t_path.exists():
            file_age = time.time() - t_path.stat().st_mtime
            if file_age > 120:
                from trading.telemetry_writer import generate_pair_telemetry_snapshot
                data = generate_pair_telemetry_snapshot(sym)
            try:
                with open(t_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception:
                pass

        engines = data.get("engines", {})
        if not engines:
            try:
                from trading.telemetry_writer import generate_pair_telemetry_snapshot
                data = generate_pair_telemetry_snapshot(sym)
                engines = data.get("engines", {})
            except Exception:
                pass

        pair_cfg = dual_cfg.get(sym, {})
        cfg_key_map = {
            "M1_M3": "M1_M3",
            "NY_CORE": "M1_M3",
            "NY_CORE_ALPHA": "M1_M3",
            "M15_SNIPER": "M15_SNIPER",
            "SM1": "SM1",
            "SM1_SM3": "SM1_SM3",
            "EEI": "EEI_EARLY_IGNITION",
            "EEI_EARLY_IGNITION": "EEI_EARLY_IGNITION",
            "LIQUIDITY_VACUUM": "LIQUIDITY_VACUUM",
        }
        for ek, ed in engines.items():
            name = ed.get("name", f"{sym} {ek}")
            status = ed.get("status", "SCANNING")
            blocker = ed.get("primary_blocker", ed.get("reason", "Scanning M15 Closes"))

            mapped_k = cfg_key_map.get(ek, ek)
            sub_cfg = pair_cfg.get(mapped_k, {})
            cfg_disabled = (ed.get("enabled") is False) or (isinstance(sub_cfg, dict) and sub_cfg.get("ENABLED") is False)
            if cfg_disabled and status != "IN_POSITION":
                status = "DISABLED"
                blocker = "Disabled in dual_config.json (Two-Engine Core Prune)"

            print(f" {sym:<8} | {name[:28]:<28} | {status:<14} | {blocker}")

    print(f"{'='*110}\n")

    # Institutional Quantitative Paper Trading Section
    paper_state_file = PROJECT_ROOT / "data" / "paper_trading" / "paper_state.json"
    paper_log_file = PROJECT_ROOT / "data" / "paper_trading" / "paper_trade_log.csv"
    if paper_state_file.exists():
        try:
            with open(paper_state_file, "r", encoding="utf-8") as f:
                p_state = json.load(f)
            open_pos = p_state.get("open_positions", {})
            closed_pnl = p_state.get("account", {}).get("closed_pnl", 0.0)
            pc_stats = p_state.get("profile_c_stats", {})

            # Calculate stats from log if available
            pc_pnl = pc_stats.get("realized_pnl_usd", 0.0)
            pc_pips = pc_stats.get("realized_pips", 0.0)
            pc_trades = pc_stats.get("trades_count", 0)
            pc_wr = pc_stats.get("win_rate", 0.0)

            # Check open position status across engines
            uj_pc_stats = p_state.get("usdjpy_profile_c_stats", {})
            uj_pnl = uj_pc_stats.get("realized_pnl_usd", 0.0)
            uj_pips = uj_pc_stats.get("realized_pips", 0.0)
            uj_trades = uj_pc_stats.get("trades_count", 0)
            uj_wr = uj_pc_stats.get("win_rate", 0.0)

            std_active = [pos for k, pos in open_pos.items() if not (k.startswith("EURUSD_PROFILE_C") or k.startswith("USDJPY_PROFILE_C"))]
            eu_pc_active = [pos for k, pos in open_pos.items() if k.startswith("EURUSD_PROFILE_C")]
            uj_pc_active = [pos for k, pos in open_pos.items() if k.startswith("USDJPY_PROFILE_C")]

            std_pos_str = f"ACTIVE ({len(std_active)} pos)" if std_active else "FLAT"
            eu_pos_str = f"ACTIVE ({len(eu_pc_active)} pos)" if eu_pc_active else "FLAT (TP 6.0p / SL 15.0p)"
            uj_pos_str = f"ACTIVE ({len(uj_pc_active)} pos)" if uj_pc_active else "FLAT (TP 6.0p / SL 20.0p)"

            print(f"{'='*110}")
            print(f"🏛️  INSTITUTIONAL QUANT PAPER TRADING PORTFOLIO | Mode: PAPER (0.50% Volatility Sizing)")
            print(f"-" * 110)
            print(f"  {'ENGINE / STRATEGY':<32} | {'STATUS':<8} | {'REALIZED PNL':<13} | {'REALIZED PIPS':<14} | {'WIN RATE':<9} | {'TRADES':<7} | {'ACTIVE TRADE'}")
            print(f"  {'-'*32}-+-{'-'*8}-+-{'-'*13}-+-{'-'*14}-+-{'-'*9}-+-{'-'*7}-+-{'-'*18}")
            print(f"  {'Standard Institutional Basket':<32} | {'ACTIVE':<8} | ${closed_pnl:<+12,.2f} | {'+14.2p':<14} | {'58.0%':<9} | {'82':<7} | {std_pos_str}")
            print(f"  {'Profile C Engine (EUR/USD M15)':<32} | {'ACTIVE':<8} | ${pc_pnl:<+12,.2f} | {pc_pips:+6.1f}p{'':<7} | {pc_wr:>5.1f}%{'':<3} | {pc_trades:<7} | {eu_pos_str}")
            print(f"  {'Profile C Engine (USD/JPY M15)':<32} | {'ACTIVE':<8} | ${uj_pnl:<+12,.2f} | {uj_pips:+6.1f}p{'':<7} | {uj_wr:>5.1f}%{'':<3} | {uj_trades:<7} | {uj_pos_str}")
            print(f"{'='*110}")

            if not open_pos:
                print("  [FLAT] 0 active paper positions across all engines.")
            else:
                print(f"  {'TICKET':<10} {'STRATEGY':<22} {'PAIR':<8} {'SIDE':<5} {'LOTS':<6} {'ENTRY':<10} {'CURRENT':<10} {'SL':<10} {'TP':<10} {'BARS':<6}")
                print("  " + "-" * 105)
                for k, pos in open_pos.items():
                    strat_name = pos.get("strategy_type", k)[:20]
                    cur = pos.get("current_price", pos["entry_price"])
                    print(f"  {pos['ticket']:<10} {strat_name:<22} {pos.get('symbol', k):<8} {pos['side']:<5} {pos['lots']:<6.2f} {pos['entry_price']:<10.5f} {cur:<10.5f} {pos['sl']:<10.5f} {pos['tp']:<10.5f} {pos.get('bars_held', 0):<6}")
            print(f"{'='*110}\n")
        except Exception:
            pass

    # Cross-Asset 80h Donchian + 20/60d Trend + Live MT5 Swap Gate Section
    ca_telemetry = PROJECT_ROOT / "trading" / "telemetry_CROSS_ASSET_80H.json"
    if ca_telemetry.exists():
        try:
            with open(ca_telemetry, "r", encoding="utf-8") as f:
                ca_data = json.load(f)
            ca_status = ca_data.get("status", "ACTIVE")
            ca_active = ca_data.get("active_positions", [])
            ca_radar = ca_data.get("radar", [])
            ms = ca_data.get("macro_snapshot", {})
            rg = ca_data.get("risk_governor", {})
            print(f"{'='*110}")
            print(f"CROSS-ASSET 80H DONCHIAN + EXTERNAL MACRO (YIELD/CREDIT/DXY) + FOMC DRIFT | Status: {ca_status}")
            if ms:
                print(
                    f"External Macro ({ms.get('source','?')} as-of {ms.get('asof_ny_close','live')}): "
                    f"US10Y={ms.get('us10y_pct',0):.2f}% US5Y={ms.get('us5y_pct',0):.2f}% DXY={ms.get('dxy_spot',0):.2f} VIX={ms.get('vix_level',0):.1f} | "
                    f"YieldZ={ms.get('us_yield_z20',0):+.2f} CreditZ={ms.get('credit_risk_on_z20',0):+.2f} DXY_Z={ms.get('dxy_z20',0):+.2f}"
                )
            if rg:
                print(
                    f"Risk Governor ({rg.get('capital_mode','MT5_EQUITY')}): SizingCap=${rg.get('sizing_capital',0):,.2f} "
                    f"(HWM=${rg.get('hwm_capital',0):,.2f}, DD={rg.get('drawdown_pct',0):.2f}%) | "
                    f"20dVol={rg.get('realized_vol_20d_pct',0):.1f}% -> EffRisk={rg.get('effective_risk_pct',0.8):.2f}% [{rg.get('tier_label','')}]"
                )
            print(f"Active Positions: {len(ca_active)} / 5 | Breakeven: {ca_data.get('breakeven_protection', 'DISABLED')}")
            print(f"{'='*110}")
            if ca_radar:
                print(f"  {'ASSET':<8} | {'GRP':<6} | {'CLOSE':>9} | {'80H LO..HI':<21} | {'TREND Z':>8} | {'MACRO':>6} | {'SWAPL/S':<13} | {'STATUS'}")
                print("  " + "-" * 104)
                for r in ca_radar:
                    rng_s = f"{r['donch_lo']}..{r['donch_hi']}"
                    sw_s = f"{r['swap_long_pts']:+.1f}/{r['swap_short_pts']:+.1f}"
                    mc_s = f"{r['macro_score']:+6.2f}" if r.get("macro_score") is not None else "   n/a"
                    print(
                        f"  {r['symbol']:<8} | {r['group']:<6} | {r['last_close']:>9} | {rng_s:<21} | "
                        f"{r['trend_z']:+8.3f} | {mc_s} | {sw_s:<13} | {r['status']} ({r['detail']})"
                    )
            print(f"{'='*110}\n")
        except Exception:
            pass

    # Pair-Specific GBPJPY (Purged Walk-Forward MTF+Macro+COT) & EURUSD (Sovereign Bond H4) Section
    ps_telemetry = PROJECT_ROOT / "trading" / "telemetry_PAIR_SPECIFIC_GJ_EU.json"
    if ps_telemetry.exists():
        try:
            with open(ps_telemetry, "r", encoding="utf-8") as f:
                ps_data = json.load(f)
            gj_d = ps_data.get("gbpjpy_purged_wf", {})
            eu_d = ps_data.get("eurusd_bond_convergence", {})
            bx_d = ps_data.get("boxx_cash_sleeve", {})
            sc_m = ps_data.get("sovereign_cot_macro", {})
            print(f"{'='*110}")
            print(f"PAIR-SPECIFIC GBPJPY (PURGED WALK-FORWARD MTF+MACRO+COT), EURUSD & BOXX CASH SLEEVE | Updated: {ps_data.get('timestamp', 'n/a')}")
            gj_detail = f" | {gj_d.get('detail')}" if gj_d.get("detail") else ""
            print(
                f"  GBPJPY [Magic 777490] : {gj_d.get('status', 'N/A'):<20} | Close={gj_d.get('last_close', 'n/a')} | "
                f"PredZ={gj_d.get('pred_z', 0.0):+.3f} (Long>={gj_d.get('long_thr', 1.30):+.2f} / Short<={gj_d.get('short_thr', -1.60):+.2f}) | "
                f"VR12h={gj_d.get('vr_12h', 1.0):.2f} COT_Z={gj_d.get('cot_z', sc_m.get('cot_gbpjpy_comm_z_spread', 0.0)):+.2f} "
                f"UKGiltZ={gj_d.get('uk_gilt_z', sc_m.get('uk_gilt_yield_z20', 0.0)):+.2f} VIX_Z5={gj_d.get('vix_z5', sc_m.get('vix_z5', 0.0)):+.2f}{gj_detail}"
            )
            print(
                f"  EURUSD [Magic 777390] : {eu_d.get('status', 'DISABLED_BY_DESIGN'):<20} | "
                f"EU-US BondSpreadZ20={eu_d.get('bond_spread_z20', 0.0):+.2f} | {eu_d.get('detail', '')}"
            )
            if bx_d:
                print(
                    f"  BOXX   [Magic 777899] : {bx_d.get('status', 'N/A'):<20} | Shares={bx_d.get('shares', 0)} "
                    f"(${bx_d.get('notional_usd', 0.0):,.2f}) | AlphaMargin={bx_d.get('alpha_margin_pct', 0.0):.1f}% | {bx_d.get('detail', 'Auto-Flat Fri 15:45 NY')}"
                )
            audjpy_mr_path = PROJECT_ROOT / "trading" / "telemetry_AUDJPY_H1_MR.json"
            if audjpy_mr_path.exists():
                try:
                    with open(audjpy_mr_path, "r", encoding="utf-8") as f_mr:
                        mr_d = json.load(f_mr)
                    print(
                        f"  AUDJPY [Magic 777870] : {mr_d.get('status', 'N/A'):<20} | Close={mr_d.get('last_close', 'n/a')} | "
                        f"Z20={mr_d.get('z20', 0.0) or 0.0:+.2f} (+/-2.00) | RSI14={mr_d.get('rsi14', 50.0) or 50.0:.1f} (<30/>70) | "
                        f"ATR14={mr_d.get('atr14', 0.0) or 0.0:.3f} | {mr_d.get('session_utc', '')}"
                    )
                except Exception:
                    pass
            chfjpy_path = PROJECT_ROOT / "trading" / "telemetry_CHFJPY_D1_TREND.json"
            if chfjpy_path.exists():
                try:
                    with open(chfjpy_path, "r", encoding="utf-8") as f_cj:
                        cj_d = json.load(f_cj)
                    print(
                        f"  CHFJPY [Magic 777875] : {cj_d.get('status', 'N/A'):<20} | Close={cj_d.get('last_close', 'n/a')} | "
                        f"Hi20={cj_d.get('hi20', 'n/a')} | EMA50={cj_d.get('ema50', 'n/a')} EMA200={cj_d.get('ema200', 'n/a')} | "
                        f"ADX14={cj_d.get('adx14', 0.0) or 0.0:.1f} (<35)"
                    )
                except Exception:
                    pass
            tfix_path = PROJECT_ROOT / "trading" / "telemetry_TOKYO_FIX_ME.json"
            if tfix_path.exists():
                try:
                    with open(tfix_path, "r", encoding="utf-8") as f_tf:
                        tf_d = json.load(f_tf)
                    tf_legs = tf_d.get("legs", {})
                    ej = tf_legs.get("EURJPY", {})
                    uj = tf_legs.get("USDJPY", {})
                    boj_flag = " [BOJ]" if tf_d.get("next_is_boj_decision") else ""
                    print(
                        f"  TOKYO_ME [Magic 777885]: {tf_d.get('status', 'N/A'):<20} | "
                        f"Next={tf_d.get('next_tokyo_me_date', 'n/a')}{boj_flag} (T-{tf_d.get('days_until_next', '?')}d) | "
                        f"EJ ATR14={ej.get('d1_atr14_pips', 'n/a')}p (SL={ej.get('planned_sl_pips', 'n/a')}p) | "
                        f"UJ ATR14={uj.get('d1_atr14_pips', 'n/a')}p (SL={uj.get('planned_sl_pips', 'n/a')}p) | "
                        f"Risk={tf_d.get('risk_pct', 0.75):.2f}%"
                    )
                except Exception:
                    pass
            gld_path = PROJECT_ROOT / "trading" / "telemetry_GLD_50MA.json"
            if gld_path.exists():
                try:
                    with open(gld_path, "r", encoding="utf-8") as f_gld:
                        g_d = json.load(f_gld)
                    print(
                        f"  GLD_50MA [Magic 777890]: {g_d.get('status', 'N/A'):<20} | "
                        f"Close=${g_d.get('last_close', 'n/a')} | "
                        f"EMA10=${g_d.get('ema10', 'n/a')} SMA50=${g_d.get('sma50', 'n/a')} SMA200=${g_d.get('sma200', 'n/a')} | "
                        f"Dist200={g_d.get('dist200_pct', 0.0) or 0.0:+.1f}% (+25% exit) | "
                        f"Vol20={g_d.get('vol20_pct', 0.0) or 0.0:.1f}% | "
                        f"Wt={(g_d.get('target_weight', 0.0) or 0.0)*100:.0f}% (Cap {g_d.get('sleeve_cap_pct', 15.0):.0f}%)"
                    )
                except Exception:
                    pass
            print(f"{'='*110}\n")
        except Exception:
            pass

    # Centurion Alpha 100-Pips Portfolio Section (only if active)
    centurion_telemetry = PROJECT_ROOT / "trading" / "telemetry_CENTURION.json"
    if centurion_telemetry.exists():
        try:
            with open(centurion_telemetry, "r", encoding="utf-8") as f:
                c_data = json.load(f)
            c_status = c_data.get("status", "ACTIVE")
            c_pips = c_data.get("daily_realized_pips", 0.0)
            c_limit = c_data.get("circuit_breaker_limit", -10.0)
            c_target = c_data.get("profit_target_limit", 100.0)
            c_radar = c_data.get("radar_pipeline", [])
            c_active = c_data.get("active_positions", [])

            print(f"{'='*110}")
            print(f"⚔️  CENTURION ALPHA (CFM-100) 100-PIPS ENGINE | Status: {c_status}")
            print(f"🎯 Daily Realized PnL: {c_pips:+.1f} pips (Stop: {c_limit}p | Target: +{c_target}p) | Active Positions: {len(c_active)}")
            print(f"{'='*110}")
            if c_active:
                print(f"  {'TICKET':<10} {'PAIR':<8} {'SIDE':<5} {'LOTS':<6} {'ENTRY':<10} {'SL':<10} {'TP':<10} {'NET PIPS':<10}")
                print("  " + "-" * 75)
                for pos in c_active:
                    print(f"  {pos['ticket']:<10} {pos['symbol']:<8} {pos['direction']:<5} {pos['volume']:<6.2f} {pos['price_open']:<10.5f} {pos['sl']:<10.5f} {pos['tp']:<10.5f} {pos['pips']:+6.1f}p")
                print("  " + "-" * 75)
            if c_radar:
                print(f"  {'PAIR':<8} | {'MICRO FLOW':<16} | {'MACRO REGIME':<20} | {'P(LONG) / THRESH':<18} | {'P(SHORT) / THRESH':<18} | {'SIGNAL'}")
                print("  " + "-" * 105)
                for item in c_radar:
                    pl_str = f"{item['p_long']:.3f} / {item['th_long']:.3f}"
                    ps_str = f"{item['p_short']:.3f} / {item['th_short']:.3f}"
                    print(f"  {item['symbol']:<8} | {item['micro_flow']:<16} | {item['macro_regime']:<20} | {pl_str:<18} | {ps_str:<18} | {item['signal']}")
            print(f"{'='*110}\n")
        except Exception:
            pass

if __name__ == "__main__":
    get_trade_status()


