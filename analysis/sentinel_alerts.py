"""
Sentinel Radar & Retraining Alert Engine (ANT_FOREX)
Monitors:
1. Central Bank & Macro Regime Pivots (DXY, US 10Y Yield, Yield curve shifts)
2. Rolling Performance Drift (The Canary Threshold: 30-day Win Rate < 72% or PF < 3.0)
3. Volatility Regime Expansion / Contraction (> 50% ATR shift from training baseline)
"""
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.data_loader import load_candles, compute_atr, get_pip_multiplier
from data.db_manager import get_pair_parameters
from data.macro_data_loader import fetch_macro_history
from analysis.simulation_engine import run_forex_simulation, get_lgbm_model, get_model3_model, MODEL_DIR
from config.sessions import MASTER_SESSION_WINDOWS

# Calibrated Baseline ATR (24h M15 rolling average) for modern volatility baselines
BASELINE_ATRS: Dict[str, float] = {
    "EURUSD": 5.2,
    "GBPUSD": 6.8,
    "USDJPY": 11.8,
    "AUDUSD": 4.8,
    "GBPJPY": 15.2,
    "EURJPY": 12.0,
    "USDCAD": 4.8,
    "XAUUSD": 85.0
}

ACTIVE_PAIRS = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "GBPJPY", "EURJPY", "USDCAD", "XAUUSD"]

def get_pair_last_trained_info(symbol: str) -> Dict[str, Any]:
    """
    Extracts the latest calibration timestamp between Model 1 (Alpha) and Model 3 (Confluence Gate).
    Returns formatted timestamp, elapsed hours/days, and user-facing relative string.
    """
    now = datetime.now(timezone.utc)
    m1 = get_lgbm_model(symbol, "M15")
    m3 = get_model3_model(symbol, "M15")

    t_candidates = []
    t_m1 = None
    if m1:
        if m1.get("trained_at"):
            t_m1 = pd.to_datetime(m1["trained_at"]).to_pydatetime()
            if t_m1.tzinfo is None:
                t_m1 = t_m1.replace(tzinfo=timezone.utc)
            else:
                t_m1 = t_m1.astimezone(timezone.utc)
        elif m1.get("model_filename"):
            p = MODEL_DIR / m1["model_filename"]
            if p.exists():
                t_m1 = datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc)
        if t_m1:
            t_candidates.append(t_m1)

    t_m3 = None
    if m3:
        if m3.get("trained_at"):
            t_m3 = pd.to_datetime(m3["trained_at"]).to_pydatetime()
            if t_m3.tzinfo is None:
                t_m3 = t_m3.replace(tzinfo=timezone.utc)
            else:
                t_m3 = t_m3.astimezone(timezone.utc)
        elif hasattr(m3, "get") and m3.get("model_filename"):
            p = MODEL_DIR / m3["model_filename"]
            if p.exists():
                t_m3 = datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc)
        if t_m3:
            t_candidates.append(t_m3)

    if not t_candidates:
        fallback = now - timedelta(days=30)
        return {
            "last_trained_at": fallback,
            "last_trained_str": fallback.strftime("%Y-%m-%d %H:%M UTC"),
            "hours_ago": 720.0,
            "days_ago": 30.0,
            "time_ago_str": ">30d ago",
            "m1_str": "N/A",
            "m3_str": "N/A"
        }

    latest = max(t_candidates)
    hours_ago = (now - latest).total_seconds() / 3600.0
    days_ago = hours_ago / 24.0

    if hours_ago < 1.0:
        mins = int(hours_ago * 60)
        time_ago_str = f"{max(1, mins)}m ago"
    elif hours_ago < 24.0:
        time_ago_str = f"{hours_ago:.1f}h ago"
    else:
        time_ago_str = f"{days_ago:.1f}d ago"

    return {
        "last_trained_at": latest,
        "last_trained_str": latest.strftime("%Y-%m-%d %H:%M UTC"),
        "hours_ago": round(hours_ago, 1),
        "days_ago": round(days_ago, 1),
        "time_ago_str": time_ago_str,
        "m1_str": t_m1.strftime("%Y-%m-%d %H:%M UTC") if t_m1 else "N/A",
        "m3_str": t_m3.strftime("%Y-%m-%d %H:%M UTC") if t_m3 else "N/A"
    }


def evaluate_macro_pivot() -> Dict[str, Any]:
    """
    Evaluates Central Bank Policy & Macro Pivots:
    - US 10Y Yield (TNX) 1-month and 3-month momentum
    - US Dollar Index (UUP / DXY) 20d vs 50d moving average & momentum
    - VIX Volatility Shock level
    """
    try:
        df_macro = fetch_macro_history()
    except Exception:
        df_macro = None

    if df_macro is None or df_macro.empty:
        return {
            "status": "UNAVAILABLE",
            "dxy_level": 101.0,
            "dxy_trend": "Neutral",
            "dxy_1m_pct": 0.0,
            "us10y_yield": 4.25,
            "us10y_1m_bps": 0.0,
            "vix": 15.0,
            "pivot_alert": False,
            "alert_message": "Macro feed temporarily unavailable."
        }

    last_row = df_macro.iloc[-1]
    
    # 1. US 10-Year Yield
    tnx_curr = float(last_row.get("tnx", 4.25))
    tnx_20d_ago = float(df_macro["tnx"].iloc[-21]) if len(df_macro) >= 21 else tnx_curr
    tnx_60d_ago = float(df_macro["tnx"].iloc[-61]) if len(df_macro) >= 61 else tnx_curr
    tnx_1m_bps = round((tnx_curr - tnx_20d_ago) * 100, 1)  # Basis points
    tnx_3m_bps = round((tnx_curr - tnx_60d_ago) * 100, 1)

    # 2. US Dollar (UUP proxy for DXY)
    uup_curr = float(last_row.get("uup", 28.5))
    uup_ma20 = float(df_macro["uup"].tail(20).mean())
    uup_ma50 = float(df_macro["uup"].tail(50).mean()) if len(df_macro) >= 50 else uup_ma20
    uup_20d_ago = float(df_macro["uup"].iloc[-21]) if len(df_macro) >= 21 else uup_curr
    uup_1m_pct = round(((uup_curr - uup_20d_ago) / uup_20d_ago) * 100.0, 2)
    
    if uup_curr > uup_ma50 and uup_ma20 > uup_ma50:
        dxy_trend = "Bullish Dollar Trend (Tightening Tailwind)"
    elif uup_curr < uup_ma50 and uup_ma20 < uup_ma50:
        dxy_trend = "Bearish Dollar Trend (Easing Tailwind)"
    else:
        dxy_trend = "Consolidation / Rangebound"

    # 3. VIX
    vix_curr = float(last_row.get("vix", 15.0))
    vix_ma20 = float(df_macro["vix"].tail(20).mean())
    vix_shock = (vix_curr > 22.0) or (vix_curr > vix_ma20 * 1.35)

    # 4. Pivot Condition Check
    # A true pivot is defined by a > 40 bps yield shift in 1 month OR > 2.5% UUP thrust OR VIX shock
    is_yield_pivot = abs(tnx_1m_bps) >= 40.0
    is_dollar_pivot = abs(uup_1m_pct) >= 2.5
    pivot_alert = is_yield_pivot or is_dollar_pivot or vix_shock

    reasons = []
    if is_yield_pivot:
        direction = "Surge (+Rate Hikes/Tightening)" if tnx_1m_bps > 0 else "Plunge (-Rate Cuts/Easing)"
        reasons.append(f"US 10Y Yield shifted {tnx_1m_bps:+.1f} bps in 30 days ({direction})")
    if is_dollar_pivot:
        direction = "Dollar Breakout" if uup_1m_pct > 0 else "Dollar Breakdown"
        reasons.append(f"US Dollar Index moved {uup_1m_pct:+.2f}% in 30 days ({direction})")
    if vix_shock:
        reasons.append(f"VIX Volatility Shock ({vix_curr:.1f} vs 20d avg {vix_ma20:.1f})")

    status = "⚠️ PIVOT ALERT" if pivot_alert else "🟢 STABLE / NOMINAL"
    msg = "; ".join(reasons) if reasons else "Central bank rate trajectory and US Dollar momentum remain stable."

    return {
        "status": status,
        "dxy_level": round(uup_curr, 2),
        "dxy_trend": dxy_trend,
        "dxy_1m_pct": uup_1m_pct,
        "us10y_yield": round(tnx_curr, 3),
        "us10y_1m_bps": tnx_1m_bps,
        "us10y_3m_bps": tnx_3m_bps,
        "vix": round(vix_curr, 2),
        "vix_shock": vix_shock,
        "pivot_alert": pivot_alert,
        "alert_message": msg
    }


def evaluate_canary_drift() -> List[Dict[str, Any]]:
    """
    Evaluates The Canary Threshold:
    Simulates recent live window (~2,500 M15 candles) for all 8 active pairs.
    Crucially evaluates Out-of-Sample performance strictly AFTER the model's last training time.
    Alert condition:
    - If model retrained recently (< 7 days ago):
        * If post-retrain trades < 15: Grace period active, status = 🟢 RECENTLY RETRAINED.
        * If post-retrain trades >= 15 and (WR < 72.0% or PF < 3.00): 🚨 RETRAIN TRIGGERED.
    - If model older (>= 7 days ago):
        * Triggers if post-retrain WR < 72% or PF < 3.0 (or rolling 30d WR < 72% / PF < 3.0).
    """
    results = []

    for sym in ACTIVE_PAIRS:
        p = get_pair_parameters(sym)
        train_info = get_pair_last_trained_info(sym)
        last_trained_at = train_info["last_trained_at"]
        time_ago_str = train_info["time_ago_str"]
        last_trained_str = train_info["last_trained_str"]
        hours_ago = train_info["hours_ago"]

        df = load_candles(sym, timeframe_str="M15", count=2500, prefer_live=True)
        if df.empty or len(df) < 200:
            results.append({
                "symbol": sym,
                "last_trained_str": last_trained_str,
                "time_ago_str": time_ago_str,
                "hours_ago": hours_ago,
                "post_trades": 0,
                "post_win_rate": 0.0,
                "post_pf": 0.0,
                "post_pips": 0.0,
                "trades_30d": 0,
                "win_rate_30d": 0.0,
                "pf_30d": 0.0,
                "pips_30d": 0.0,
                "status": "⚪ Insufficient Data",
                "canary_triggered": False,
                "reason": "Not enough candles in database."
            })
            continue

        sess_choice = p.get("session_window")
        sess_hours = MASTER_SESSION_WINDOWS.get(sess_choice, [(0, 24)])

        kw = {
            "symbol": sym,
            "target_mode": str(p.get("target_mode", "Dynamic ATR Multipliers")),
            "sl_atr_mult": float(p.get("sl_atr_mult", 2.0)),
            "sl_buffer_pips": float(p.get("sl_buffer_pips", 0.0)),
            "tp_atr_mult": float(p.get("tp_atr_mult", 2.8)),
            "max_hold_bars": int(p.get("max_hold_bars", 12)),
            "filter_chop": False,
            "filter_smc": False,
            "session_allowed": sess_hours,
            "spread_pips": float(p.get("spread_pips", 0.8)),
            "lot_size": float(p.get("lot_size", 1.0)),
            "capital": 100000.0,
            "engine_mode": "LightGBM ML Conviction",
            "long_thresh": float(p.get("long_thresh", 0.55)),
            "short_thresh": float(p.get("short_thresh", 0.45)),
            "enable_breakeven": False,
            "use_model3_gate": bool(p.get("use_model3", True)),
            "model3_threshold": float(p.get("model3_threshold", 0.70)),
            "timeframe": "M15",
            "enable_midpoint_check": bool(p.get("enable_midpoint_check", True)),
            "midpoint_tp_pct": float(p.get("midpoint_tp_pct", 0.50)),
            "block_rollover": True,
            "enable_china_macro_pause": bool(p.get("enable_china_macro_pause", sym == "AUDUSD")),
            "max_spread_pips": float(p.get("max_spread_pips", 2.5))
        }

        trades_df, _, m = run_forex_simulation(df, **kw)
        wr_30d = m["win_rate_pct"]
        pf_30d = m["profit_factor"]
        tr_30d = m["trades"]
        pips_30d = m["total_pips"]

        # Filter strictly for trades entered AFTER the last model training timestamp
        n_post = 0
        wr_post = 0.0
        pf_post = 0.0
        pips_post = 0.0

        if not trades_df.empty:
            trades_df["entry_time_utc"] = pd.to_datetime(trades_df["entry_time"])
            if trades_df["entry_time_utc"].dt.tz is None:
                trades_df["entry_time_utc"] = trades_df["entry_time_utc"].dt.tz_localize("UTC")
            else:
                trades_df["entry_time_utc"] = trades_df["entry_time_utc"].dt.tz_convert("UTC")

            post_trades = trades_df[trades_df["entry_time_utc"] >= last_trained_at]
            n_post = len(post_trades)
            if n_post > 0:
                wins_post = post_trades[post_trades["pnl"] > 0]
                losses_post = post_trades[post_trades["pnl"] <= 0]
                wr_post = round((len(wins_post) / n_post) * 100.0, 1)
                pips_post = round(float(post_trades["pips"].sum()), 1)
                gp = float(wins_post["pnl"].sum()) if not wins_post.empty else 0.0
                gl = float(abs(losses_post["pnl"].sum())) if not losses_post.empty else 0.0
                pf_post = round((gp / gl) if gl > 0 else (99.0 if gp > 0 else 0.0), 2)

        # Quantitative Canary Decision Logic
        is_recently_retrained = hours_ago < 168.0  # Retrained within 7 days
        canary_triggered = False

        if is_recently_retrained:
            if n_post < 15:
                # Model is fresh; insufficient post-retrain sample to declare drift
                status = "🟢 RECENTLY RETRAINED"
                canary_triggered = False
                if n_post == 0:
                    reason = f"Retrained {time_ago_str}. 0 forward trades since retrain (sample collecting)."
                else:
                    reason = f"Retrained {time_ago_str}. {n_post}/15 trades completed post-retrain (WR {wr_post:.1f}%, PF {pf_post:.2f}, {pips_post:+.1f}p). Grace period active."
            else:
                # >= 15 forward trades post-retrain
                is_drift = (wr_post < 72.0 or pf_post < 3.00)
                is_warning = (72.0 <= wr_post < 75.0 or 3.00 <= pf_post < 4.00)
                if is_drift:
                    status = "🚨 RETRAIN TRIGGERED"
                    canary_triggered = True
                    reason = f"Live Post-Retrain Drift: WR {wr_post:.1f}% < 72% or PF {pf_post:.2f} < 3.0 ({n_post} trades)"
                elif is_warning:
                    status = "⚠️ WATCHLIST"
                    canary_triggered = False
                    reason = f"Marginal post-retrain performance (WR {wr_post:.1f}%, PF {pf_post:.2f}, {n_post} trades)"
                else:
                    status = "🟢 NOMINAL"
                    canary_triggered = False
                    reason = f"Healthy live edge (WR {wr_post:.1f}%, PF {pf_post:.2f}, {pips_post:+.1f}p, {n_post} trades)"
        else:
            # Model is >= 7 days old
            if n_post >= 15:
                is_drift = (wr_post < 72.0 or pf_post < 3.00)
                if is_drift:
                    status = "🚨 RETRAIN TRIGGERED"
                    canary_triggered = True
                    reason = f"Post-Retrain Drift: WR {wr_post:.1f}% < 72% or PF {pf_post:.2f} < 3.0 ({n_post} trades)"
                else:
                    status = "🟢 NOMINAL"
                    reason = f"Healthy edge (WR {wr_post:.1f}%, PF {pf_post:.2f})"
            else:
                # Fallback to rolling 30d if post-retrain trades are few on older models
                is_drift = (wr_30d < 72.0 or pf_30d < 3.00) and tr_30d >= 8
                if hours_ago > 720.0:  # > 30 days without retraining
                    status = "⚠️ AGED MODEL (>30d)"
                    canary_triggered = True
                    reason = f"Model retrained {train_info['days_ago']:.0f}d ago. Scheduled retrain due."
                elif is_drift:
                    status = "🚨 RETRAIN TRIGGERED"
                    canary_triggered = True
                    reason = f"Rolling 30d WR ({wr_30d:.1f}%) < 72% or PF ({pf_30d:.2f}) < 3.0"
                else:
                    status = "🟢 NOMINAL"
                    reason = f"Nominal 30d edge (WR {wr_30d:.1f}%, PF {pf_30d:.2f})"

        results.append({
            "symbol": sym,
            "last_trained_str": last_trained_str,
            "time_ago_str": time_ago_str,
            "hours_ago": hours_ago,
            "post_trades": n_post,
            "post_win_rate": wr_post,
            "post_pf": pf_post,
            "post_pips": pips_post,
            "trades_30d": tr_30d,
            "win_rate_30d": wr_30d,
            "pf_30d": pf_30d,
            "pips_30d": pips_30d,
            "status": status,
            "canary_triggered": canary_triggered,
            "reason": reason
        })

    return results


def evaluate_volatility_expansion() -> List[Dict[str, Any]]:
    """
    Evaluates Volatility Regime Expansion (> 50% shift from Baseline 24h ATR).
    Suppresses false alarms if the model was calibrated within the last 7 days.
    """
    results = []

    for sym in ACTIVE_PAIRS:
        base_atr = BASELINE_ATRS.get(sym, 10.0)
        pip_mult = get_pip_multiplier(sym)
        df = load_candles(sym, timeframe_str="M15", count=250, prefer_live=True)
        train_info = get_pair_last_trained_info(sym)

        if df.empty or len(df) < 50:
            curr_atr = base_atr
        else:
            atr_ser = compute_atr(df, pip_mult, 96)
            curr_atr = float(atr_ser.iloc[-1])

        pct_change = round(((curr_atr - base_atr) / base_atr) * 100.0, 1)

        is_critical_expansion = pct_change > 50.0
        is_critical_contraction = pct_change < -50.0
        is_warning = abs(pct_change) > 25.0 and abs(pct_change) <= 50.0

        # If recently retrained (< 7 days), model splits and SL/TP have already calibrated to current volatility
        if train_info["hours_ago"] < 168.0:
            status = "🟢 RECENTLY CALIBRATED"
            action = f"Retrained {train_info['time_ago_str']} — Volatility baseline captured in model weights"
            alert_triggered = False
        elif is_critical_expansion:
            status = "🚨 VOL SURGE (>+50%)"
            action = "Widen SL/TP geometry via retrain"
            alert_triggered = True
        elif is_critical_contraction:
            status = "🚨 VOL COMPRESSION (>-50%)"
            action = "Chop compression; risk of false breaks"
            alert_triggered = True
        elif is_warning:
            status = "⚠️ MODERATE DRIFT (±25-50%)"
            action = "Monitor ATR trajectory"
            alert_triggered = False
        else:
            status = "🟢 NORMAL REGIME"
            action = "ATR within normal calibration bounds"
            alert_triggered = False

        results.append({
            "symbol": sym,
            "last_trained_str": train_info["last_trained_str"],
            "time_ago_str": train_info["time_ago_str"],
            "hours_ago": train_info["hours_ago"],
            "baseline_atr": base_atr,
            "current_atr": round(curr_atr, 1),
            "pct_change": pct_change,
            "status": status,
            "action": action,
            "alert_triggered": alert_triggered
        })

    return results


def get_sentinel_dashboard_summary() -> Dict[str, Any]:
    """Combines all 3 monitors into a master report with action plan."""
    macro = evaluate_macro_pivot()
    canary = evaluate_canary_drift()
    vol = evaluate_volatility_expansion()

    canary_alerts = [c for c in canary if c["canary_triggered"]]
    vol_alerts = [v for v in vol if v["alert_triggered"]]
    macro_alert = macro["pivot_alert"]

    total_alerts = len(canary_alerts) + len(vol_alerts) + (1 if macro_alert else 0)

    if total_alerts == 0:
        overall_status = "🟢 ALL SYSTEMS NOMINAL"
        overall_msg = "All 8 currency pairs are operating within calibrated bounds. No retraining required."
    else:
        overall_status = f"🚨 {total_alerts} RETRAINING ALERT(S) ACTIVE"
        reasons = []
        if macro_alert:
            reasons.append("Central Bank / Yield Pivot in progress")
        if canary_alerts:
            reasons.append(f"Canary Drift on: {', '.join([c['symbol'] for c in canary_alerts])}")
        if vol_alerts:
            reasons.append(f"Volatility Expansion on: {', '.join([v['symbol'] for v in vol_alerts])}")
        overall_msg = "Triggered: " + "; ".join(reasons)

    return {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "overall_status": overall_status,
        "overall_message": overall_msg,
        "total_alerts": total_alerts,
        "macro": macro,
        "canary": canary,
        "volatility": vol
    }

if __name__ == "__main__":
    report = get_sentinel_dashboard_summary()
    print("=" * 80)
    print(f"SENTINEL RADAR SUMMARY — {report['timestamp']}")
    print(f"Status: {report['overall_status']}")
    print(f"Details: {report['overall_message']}")
    print("=" * 80)
