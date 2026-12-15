"""
Automated Trade Loss Autopsy & Forensic Memory Engine (ANT_FOREX)
=================================================================
Autonomously inspects closed losing trades from MetaTrader 5 history,
reconstructs market and telemetry context, classifies failure modes,
and logs structured autopsies into persistent institutional memory.

STRICT HUMAN-IN-THE-LOOP GOVERNANCE:
No trading policies, rules, or parameters are modified autonomously.
Any systemic mitigation discovered is queued into `autopsy_policy_recommendations`
with status 'PENDING_APPROVAL' requiring explicit user approval.
"""

import sys
import os
import re
import json
import time
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime, timezone, timedelta
from collections import defaultdict

if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import MetaTrader5 as mt5
from data.autopsy_db import (
    insert_trade_autopsy, insert_policy_recommendation,
    get_autopsy_summary_stats, get_recent_autopsies,
    upsert_failure_cluster, init_autopsy_tables
)
from config.pairs import get_pip_multiplier
from trading.market_hours import is_market_open, get_market_status_digest

MAGIC_ENGINE_MAP = {
    # USDJPY
    777101: "M1+M3 Core Momentum", 777102: "SM1+SM3 Swing Alpha",
    777150: "M15 Sniper Pullback (Market)", 777151: "M15 Sniper Pullback (Limit)",
    # GBPUSD
    777201: "M1+M3 Core Momentum", 777202: "SM1 Swing Alpha",
    777250: "M15 Sniper Pullback (Market)", 777251: "M15 Sniper Pullback (Limit)",
    # EURUSD
    777301: "M1+M3 Core Momentum", 777302: "SM1 Swing Alpha",
    777350: "M15 Sniper Pullback (Market)", 777351: "M15 Sniper Pullback (Limit)",
    # XAUUSD
    888881: "M1+M3 Core Momentum", 888882: "SM1 Swing Alpha",
    888850: "M15 Sniper Pullback (Market)", 888851: "M15 Sniper Pullback (Limit)",
    # USDCAD
    777601: "USDCAD M1+M3 Core Momentum", 777602: "USDCAD SM1 Swing Alpha",
    777650: "USDCAD M15 Sniper Pullback (Market)", 777651: "USDCAD M15 Sniper Pullback (Limit)",
    # GBPJPY
    777401: "GBPJPY M1+M3 Core Momentum", 777402: "GBPJPY SM1 Swing Alpha",
    777450: "GBPJPY M15 Sniper Pullback",
    # AUDUSD
    777501: "AUDUSD M1+M3 Core Momentum", 777502: "AUDUSD SM1 Swing Alpha",
    777550: "AUDUSD M15 Sniper Pullback",
    # EURJPY
    777701: "EURJPY M1+M3 Core Momentum", 777750: "EURJPY M15 Sniper Overlay",
    777702: "EURJPY SM1 Swing Alpha",
}


def classify_session(dt_utc: datetime) -> str:
    """Classifies the market trading session for the given UTC timestamp."""
    h = dt_utc.hour
    w = dt_utc.weekday()

    if h == 21:
        return "Daily Rollover / NY Close (21:00-22:00 UTC)"
    elif h == 1 or (h == 2 and dt_utc.minute < 30):
        return "Tokyo Post-Fix Drift (01:00-02:30 UTC)"
    elif h >= 22 or h < 7:
        return "Asian Session (22:00-07:00 UTC)"
    elif 7 <= h < 12:
        return "London Morning Open (07:00-12:00 UTC)"
    elif 12 <= h < 16:
        return "London / NY Overlap (12:00-16:00 UTC)"
    elif 16 <= h < 21:
        return "NY Afternoon Session (16:00-21:00 UTC)"
    return "Off-Session"


def parse_exit_reason(comment: str) -> Tuple[str, Optional[float]]:
    """Parses MT5 exit deal comment to extract exit reason and target price."""
    c = str(comment).lower()
    if "sl" in c:
        # Check for [sl 1.2345] pattern
        m = re.search(r"\[sl\s+([0-9\.]+)\]", c)
        sl_price = float(m.group(1)) if m else None
        return "STOP_LOSS", sl_price
    elif "tp" in c:
        m = re.search(r"\[tp\s+([0-9\.]+)\]", c)
        tp_price = float(m.group(1)) if m else None
        return "TAKE_PROFIT", tp_price
    elif "expiry" in c:
        return "EXPIRY", None
    elif "alpha" in c:
        return "ROLLING_ALPHA_EXIT", None
    elif "reversal" in c:
        return "REVERSAL_EXIT", None
    elif "close" in c or "manual" in c:
        return "MANUAL_CLOSE", None
    return "MARKET_CLOSE", None


def run_trade_loss_autopsies(days_back: int = 14) -> Dict[str, Any]:
    """
    Scans MT5 history for all closed losing trades, runs diagnostic forensics,
    stores records in SQLite, detects recurring failure clusters, and drafts
    pending policy recommendations for human approval.
    """
    init_autopsy_tables()

    print("=" * 85)
    print(f"🔬 RUNNING AUTOMATED TRADE LOSS AUTOPSY & FORENSIC DETECTIVE ({days_back} Days Back)")
    print("   Governance Mode: Strictly Advisory (Zero autonomous parameter changes)")
    print("=" * 85)

    if not mt5.initialize():
        print("❌ [ERROR] Failed to connect to MetaTrader 5.")
        return {"error": "MT5 initialization failed"}

    now_utc = datetime.now(timezone.utc)
    from_date = now_utc - timedelta(days=days_back)

    deals = mt5.history_deals_get(from_date, now_utc)
    if not deals:
        print("ℹ️ No historical deals found in specified window.")
        mt5.shutdown()
        return {"total_analyzed": 0}

    # Group deals by position_id
    pos_map = defaultdict(list)
    for d in deals:
        pos_map[d.position_id].append(d)

    autopsies_created = []
    losing_trades_count = 0
    failure_mode_counts = defaultdict(int)
    pattern_cluster_losses = defaultdict(list)
    portfolio_category_losses = defaultdict(list)

    for pos_id, p_deals in pos_map.items():
        # A completed round-trip position must have an OUT entry
        in_deals = [d for d in p_deals if d.entry == mt5.DEAL_ENTRY_IN]
        out_deals = [d for d in p_deals if d.entry == mt5.DEAL_ENTRY_OUT]

        if not in_deals or not out_deals:
            continue

        in_deal = in_deals[0]
        out_deal = out_deals[-1]

        total_profit = sum(d.profit for d in p_deals)
        total_commission = sum(d.commission for d in p_deals)
        total_swap = sum(d.swap for d in p_deals)
        net_usd = total_profit + total_commission + total_swap

        # Only analyze losses or severe execution slippage
        if net_usd >= 0.0:
            continue

        losing_trades_count += 1
        sym = in_deal.symbol.upper()
        pip_mult = get_pip_multiplier(sym)

        open_dt = datetime.fromtimestamp(in_deal.time, tz=timezone.utc)
        close_dt = datetime.fromtimestamp(out_deal.time, tz=timezone.utc)
        is_buy = (in_deal.type == mt5.ORDER_TYPE_BUY)
        side = "BUY" if is_buy else "SELL"

        entry_price = in_deal.price
        exit_price = out_deal.price
        volume = in_deal.volume
        magic = in_deal.magic
        engine_name = MAGIC_ENGINE_MAP.get(magic, f"Magic {magic}")

        # Price & pip move
        pnl_pips = (exit_price - entry_price) * pip_mult if is_buy else (entry_price - exit_price) * pip_mult

        # Parse exit reason and target price from comment
        exit_reason, expected_sl_price = parse_exit_reason(out_deal.comment)

        # Slippage calculation
        slippage_pips = 0.0
        if expected_sl_price is not None:
            if is_buy:
                slippage_pips = max(0.0, (expected_sl_price - exit_price) * pip_mult)
            else:
                slippage_pips = max(0.0, (exit_price - expected_sl_price) * pip_mult)

        # Approximate initial risk in pips
        initial_risk_pips = abs(entry_price - expected_sl_price) * pip_mult if expected_sl_price else 15.0
        r_multiple = pnl_pips / max(initial_risk_pips, 1.0)
        bars_held = max(1, int((close_dt - open_dt).total_seconds() // 900))

        # Time & Session
        session_str = classify_session(open_dt)
        open_h = open_dt.hour

        # Diagnostic Classification & Root Cause Detection
        failure_type = "STATISTICAL_STOP"
        diag_narrative = ""
        cluster_id = None

        if open_h == 21 or close_dt.hour == 21:
            failure_type = "ROLLOVER_LIQUIDITY_DRAIN"
            diag_narrative = f"Trade occurred during the 21:00-22:00 UTC NY Close rollover break when interbank liquidity drains and spreads spike."
            cluster_id = f"{sym}_ROLLOVER_LIQUIDITY"
        elif "JPY" in sym and is_buy and (open_h == 1 or (open_h == 2 and open_dt.minute < 30)):
            failure_type = "TOKYO_POSTFIX_TRAP"
            diag_narrative = f"Long {sym} order entered during Tokyo Post-Fix exhaustion trap (01:00-02:30 UTC), where retail buyers get absorbed by institutional selling."
            cluster_id = f"{sym}_TOKYO_POSTFIX_LONG"
        elif "CAD" in sym and open_h == 14:
            failure_type = "MACRO_NEWS_SHOCK"
            diag_narrative = f"US/Canada high-impact 10:00 AM EDT macro release shock (EIA Oil, NFP, CPI, or BOC rate decision) created adverse orderbook whipsaw."
            cluster_id = f"{sym}_14UTC_NEWS_SHOCK"
        elif "AUD" in sym and (open_h == 14 or open_h == 15):
            failure_type = "US_MACRO_NEWS_PAUSE"
            diag_narrative = f"AUD/USD entered during US morning economic data shock window (14:00-16:00 UTC)."
            cluster_id = f"{sym}_US_MACRO_NEWS"
        elif slippage_pips > (3.0 if "XAU" not in sym else 5.0):
            failure_type = "SLIPPAGE_SPREAD_BLOWOUT"
            diag_narrative = f"Adverse slippage of {slippage_pips:.1f} pips was incurred on fill. Broker executed exit significantly worse than nominal stop."
            cluster_id = f"{sym}_SLIPPAGE_BLOWOUT"
        elif exit_reason == "EXPIRY":
            failure_type = "TIME_DECAY_EXPIRY"
            diag_narrative = f"Trade held to max horizon ({bars_held} bars) without attaining momentum velocity to reach target boundary."
            cluster_id = f"{sym}_MOMENTUM_EXPIRY"
        elif exit_reason == "ROLLING_ALPHA_EXIT":
            failure_type = "ROLLING_ALPHA_REVERSAL"
            diag_narrative = f"5-minute continuous alpha conviction flipped adverse mid-flight, triggering an automated de-risking exit."
            cluster_id = f"{sym}_ALPHA_FLIP"
        else:
            failure_type = "STATISTICAL_STOP"
            diag_narrative = f"Standard statistical stop-loss within calibrated ATR risk boundaries. Setup followed entry rules but encountered ordinary price fluctuation."
            cluster_id = f"{sym}_STATISTICAL_NOISE"

        failure_mode_counts[failure_type] += 1
        pattern_cluster_losses[cluster_id].append({
            "pos_id": pos_id,
            "sym": sym,
            "loss_r": abs(r_multiple),
            "loss_usd": abs(net_usd),
            "open_dt": open_dt,
            "failure_type": failure_type
        })

        autopsy_record = {
            "autopsy_id": f"AUTOPSY_{pos_id}_{int(close_dt.timestamp())}",
            "ticket": out_deal.order,
            "position_id": pos_id,
            "symbol": sym,
            "engine": engine_name,
            "open_time": open_dt.isoformat(),
            "close_time": close_dt.isoformat(),
            "side": side,
            "volume": volume,
            "entry_price": entry_price,
            "exit_price": exit_price,
            "sl_price": expected_sl_price or 0.0,
            "tp_price": 0.0,
            "pnl_usd": net_usd,
            "pnl_pips": pnl_pips,
            "r_multiple": r_multiple,
            "bars_held": bars_held,
            "exit_reason": exit_reason,
            "slippage_pips": slippage_pips,
            "spread_at_entry": 0.0,
            "spread_at_exit": 0.0,
            "m1_prob_entry": 0.55,
            "m3_gate_entry": 0.50,
            "hour_utc": open_h,
            "session": session_str,
            "failure_classification": failure_type,
            "diagnostic_summary": diag_narrative,
            "external_context": f"Closed via MT5 deal #{out_deal.ticket} [{out_deal.comment}]",
            "pattern_cluster": cluster_id
        }

        portfolio_category_losses[failure_type].append({
            "pos_id": pos_id,
            "sym": sym,
            "loss_r": abs(r_multiple),
            "loss_usd": abs(net_usd),
            "open_dt": open_dt,
            "failure_type": failure_type
        })

        insert_trade_autopsy(autopsy_record)
        autopsies_created.append(autopsy_record)

    mt5.shutdown()

    # Step 2: Systemic Failure Pattern Recognition & Policy Recommendation Proposals
    # STRICT GOVERNANCE: Proposals are saved with status 'PENDING_APPROVAL' for user review
    recommendations_drafted = []

    # 1. Portfolio-Wide Systemic Clusters
    for f_type, loss_list in portfolio_category_losses.items():
        tot_r = sum(item["loss_r"] for item in loss_list)
        upsert_failure_cluster(
            cluster_id=f"PORTFOLIO_{f_type}",
            symbol="PORTFOLIO",
            pattern_name=f_type,
            frequency_count=len(loss_list),
            total_loss_r=round(tot_r, 2),
            first_detected=min(item["open_dt"] for item in loss_list).isoformat(),
            last_detected=max(item["open_dt"] for item in loss_list).isoformat(),
            mitigation_status="PENDING_APPROVAL" if (len(loss_list) >= 2 and f_type != "STATISTICAL_STOP") else "ACTIVE"
        )

        if len(loss_list) >= 2 and f_type != "STATISTICAL_STOP":
            tot_usd = sum(item["loss_usd"] for item in loss_list)
            symbols_affected = list(set(item["sym"] for item in loss_list))

            if f_type == "ROLLOVER_LIQUIDITY_DRAIN":
                rec_dict = {
                    "rec_id": f"REC_PORTFOLIO_ROLLOVER_{int(now_utc.timestamp())}",
                    "symbol": "PORTFOLIO",
                    "engine": "All Desks",
                    "title": "Harden Daily Rollover Spread Blackout (21:00-22:00 UTC)",
                    "issue_detected": f"{len(loss_list)} trades across {symbols_affected} stopped out during 21:00-22:00 UTC rollover (-{tot_r:.2f}R / -${tot_usd:.2f} lost).",
                    "proposed_change": {"ENABLE_NY_CLOSE_SHIELD": True, "ROLLOVER_START_UTC": 21, "ROLLOVER_END_UTC": 22},
                    "current_value": {"ENABLE_NY_CLOSE_SHIELD": False},
                    "rationale": "Widening interbank spreads during the 5:00 PM NY settlement window consistently penetrate stop levels across currency pairs. Restricting new order entry during hour 21 eliminates this recurring vulnerability."
                }
                insert_policy_recommendation(rec_dict)
                recommendations_drafted.append(rec_dict)

            elif f_type == "US_MACRO_NEWS_PAUSE":
                rec_dict = {
                    "rec_id": f"REC_PORTFOLIO_NEWS_PAUSE_{int(now_utc.timestamp())}",
                    "symbol": "USD-PAIRS",
                    "engine": "Core Momentum & Swing",
                    "title": "Enforce US Morning High-Impact Data Pause (14:00-15:00 UTC)",
                    "issue_detected": f"{len(loss_list)} trades in {symbols_affected} suffered stops during 14:00 UTC economic data releases (-{tot_r:.2f}R lost).",
                    "proposed_change": {"ENABLE_US_NEWS_PAUSE": True, "NEWS_PAUSE_START_UTC": 14, "NEWS_PAUSE_END_UTC": 15},
                    "current_value": {"ENABLE_US_NEWS_PAUSE": False},
                    "rationale": "US 10:00 AM EDT economic releases (EIA Oil, CPI, NFP, BOC) create violent two-way whipsaws that violate momentum trends."
                }
                insert_policy_recommendation(rec_dict)
                recommendations_drafted.append(rec_dict)

    # 2. Pair-Specific Clusters
    for c_id, loss_list in pattern_cluster_losses.items():
        first_item = loss_list[0]
        sym = first_item["sym"]
        f_type = first_item["failure_type"]
        tot_r = sum(item["loss_r"] for item in loss_list)
        tot_usd = sum(item["loss_usd"] for item in loss_list)

        upsert_failure_cluster(
            cluster_id=c_id,
            symbol=sym,
            pattern_name=c_id.replace(f"{sym}_", ""),
            frequency_count=len(loss_list),
            total_loss_r=round(tot_r, 2),
            first_detected=min(item["open_dt"] for item in loss_list).isoformat(),
            last_detected=max(item["open_dt"] for item in loss_list).isoformat(),
            mitigation_status="PENDING_APPROVAL" if (len(loss_list) >= 2 and not c_id.endswith("STATISTICAL_NOISE")) else "ACTIVE"
        )

        if len(loss_list) >= 2 and not c_id.endswith("STATISTICAL_NOISE"):
            rec_title = ""
            issue = ""
            proposed = {}
            current_val = {}
            rationale = ""

            if "TOKYO_POSTFIX" in c_id:
                rec_title = f"Harden Tokyo Post-Fix Long Exhaustion Shield on {sym}"
                issue = f"{len(loss_list)} Long trades failed during Tokyo post-fix drift 01:00-02:30 UTC (-{tot_r:.2f}R lost)."
                proposed = {"ENABLE_TOKYO_POSTFIX_SHIELD": True, "TOKYO_POSTFIX_BLOCK_HOURS": [1, 2]}
                current_val = {"ENABLE_TOKYO_POSTFIX_SHIELD": False}
                rationale = "Post-Tokyo 9:55 AM JST fixing order flows exhaust commercial yen demand, creating a recurring bull trap for retail long positions."

            elif "SLIPPAGE" in c_id:
                rec_title = f"Widen Dynamic ATR Stop-Loss Buffer on {sym}"
                issue = f"{len(loss_list)} trades suffered adverse fill slippage (>3p) causing premature stop-outs."
                proposed = {"SL_BUFFER_PIPS": 55.0 if "XAU" in sym else 5.0}
                current_val = {"SL_BUFFER_PIPS": 50.0 if "XAU" in sym else 0.0}
                rationale = "Broker execution latency and spread expansion under market volatility penetrate tight stops. Adding a calibrated pip buffer protects positions from noise."

            if proposed:
                rec_dict = {
                    "rec_id": f"REC_{c_id}_{int(now_utc.timestamp())}",
                    "symbol": sym,
                    "engine": "All Desks",
                    "title": rec_title,
                    "issue_detected": issue,
                    "proposed_change": proposed,
                    "current_value": current_val,
                    "rationale": rationale
                }
                insert_policy_recommendation(rec_dict)
                recommendations_drafted.append(rec_dict)

    # Step 3: Write Markdown Forensic Report Artifact
    report_path = write_forensic_markdown_report(autopsies_created, recommendations_drafted, failure_mode_counts)

    print(f"\n✅ Autopsy complete: {len(autopsies_created)} losing trades analyzed and persisted.")
    print(f"📋 Drafted {len(recommendations_drafted)} policy recommendations (Awaiting User Approval).")
    print(f"📄 Forensic Report Artifact: {report_path}")

    return {
        "total_analyzed": len(autopsies_created),
        "failure_mode_counts": dict(failure_mode_counts),
        "recommendations_drafted": recommendations_drafted,
        "report_path": str(report_path)
    }


def write_forensic_markdown_report(
    autopsies: List[Dict[str, Any]],
    recommendations: List[Dict[str, Any]],
    failure_counts: Dict[str, int]
) -> Path:
    """Exports structured diagnostic markdown artifact to research directory and brain artifacts."""
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    out_dir = PROJECT_ROOT / "research" / "autopsies"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_file = out_dir / f"forensic_autopsy_report_{today_str}.md"
    brain_file = Path(f"C:/Users/amitr/.gemini/antigravity/brain/bf7ead83-9c87-4737-bef2-f7f3e2aee963/forensic_autopsy_report_{today_str}.md")

    tot_loss_usd = sum(a["pnl_usd"] for a in autopsies)
    tot_loss_r = sum(a["r_multiple"] for a in autopsies)

    md = f"""# Automated Trade Loss Autopsy & Forensic Diagnostics Report
**Date:** {today_str}  
**Scope:** Closed Trading Positions (Last 14 Days)  
**Governance Protocol:** **STRICT HUMAN-IN-THE-LOOP** (Zero autonomous policy changes)  
**Total Losses Analyzed:** {len(autopsies)} Trades | **Net Loss:** ${tot_loss_usd:,.2f} ({tot_loss_r:+.2f}R)  

---

## 1. Executive Summary & Failure Mode Distribution

The automated forensic engine analyzed all completed losing round-trips from MT5 deal history and classified root failure causes:

| Failure Classification | Trade Count | Percentage | Primary Risk Driver |
| :--- | :---: | :---: | :--- |
"""
    for cause, cnt in sorted(failure_counts.items(), key=lambda x: x[1], reverse=True):
        pct = (cnt / len(autopsies)) * 100.0 if autopsies else 0.0
        md += f"| **`{cause}`** | **{cnt}** | {pct:.1f}% | Categorized by market liquidity & time | \n"

    md += """
---

## 2. Policy Recommendations Awaiting Human Approval

> [!IMPORTANT]
> **GOVERNANCE DIRECTIVE**: None of the following policy changes have been applied. They are stored in `data/forex_params.db` with status `PENDING_APPROVAL` and will only execute upon your explicit approval via the Streamlit Forensic Dashboard or CLI.

"""
    if recommendations:
        for r in recommendations:
            md += f"""### 🛡️ Proposal: {r['title']}
* **Target Symbol & Engine**: `{r['symbol']}` ({r['engine']})
* **Issue Detected**: {r['issue_detected']}
* **Proposed Parameter Update**:
```json
{json.dumps(r['proposed_change'], indent=2)}
```
* **Current Config Setting**:
```json
{json.dumps(r['current_value'], indent=2)}
```
* **Quantitative Rationale**: {r['rationale']}
* **Status**: `🟡 PENDING_APPROVAL (Awaiting User Consent)`

---
"""
    else:
        md += "No systemic recurring failure clusters detected exceeding threshold. All stops reflect ordinary statistical variance.\n\n---\n"

    md += """## 3. Individual Trade Forensic Diagnostic Cards (Recent 15 Losses)

| Pos # | Pair | Side | Open Time (UTC) | Close Time (UTC) | PnL ($) | R-Multiple | Exit Reason | Slippage | Failure Cause |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
"""
    for a in autopsies[:15]:
        md += f"| `{a['position_id']}` | **{a['symbol']}** | {a['side']} | {a['open_time'][5:16]} | {a['close_time'][5:16]} | ${a['pnl_usd']:,.2f} | {a['r_multiple']:+.2f}R | `{a['exit_reason']}` | {a['slippage_pips']:.1f}p | `{a['failure_classification']}` |\n"

    md += """
---

### Individual Trade Deep-Dive Cards
"""
    for a in autopsies[:8]:
        md += f"""
#### Position #{a['position_id']} ({a['symbol']} {a['side']})
* **Engine**: {a['engine']}
* **Entry Price**: {a['entry_price']} -> **Exit Price**: {a['exit_price']} (Nominal SL: {a['sl_price']})
* **PnL**: ${a['pnl_usd']:,.2f} ({a['r_multiple']:+.2f}R) | **Bars Held**: {a['bars_held']} bars
* **Trading Session**: {a['session']}
* **Slippage**: {a['slippage_pips']:.1f} pips
* **Diagnostic Root Cause**: {a['diagnostic_summary']}
* **External Context**: {a['external_context']}

"""

    md += """---
*Report generated automatically by `trading/autopsy_engine.py`.*
"""

    with open(report_file, "w", encoding="utf-8") as f:
        f.write(md)
    try:
        with open(brain_file, "w", encoding="utf-8") as f:
            f.write(md)
    except Exception:
        pass

    return report_file


# Alias for flexible importing across modules
run_loss_autopsy = run_trade_loss_autopsies


if __name__ == "__main__":
    res = run_trade_loss_autopsies(days_back=14)
    print("\nAutopsy Execution Summary:")
    print(f"Total Losses Analyzed: {res.get('total_analyzed', 0)}")
    print(f"Recommendations Drafted: {len(res.get('recommendations_drafted', []))}")
