import sys
import json
from pathlib import Path

PROJECT_ROOT = Path("c:/Users/amitr/OneDrive/Documents/ANT_FOREX")
with open(PROJECT_ROOT / "trading" / "dual_config.json", "r", encoding="utf-8") as f:
    config = json.load(f)

def render_engine_html_block(pair, ek, ecfg):
    # Geometry rows
    t_mode = ecfg.get("TARGET_MODE", "Dynamic ATR" if "SL_ATR_MULT" in ecfg else "Fixed Pips")
    
    sl_str = "N/A"
    tp_str = "N/A"
    rr_str = "N/A"
    
    if "SL_PIPS" in ecfg:
        sl_str = f"{ecfg['SL_PIPS']} pips"
    elif "SL_ATR_MULT" in ecfg:
        buf = f" (+{ecfg.get('SL_BUFFER_PIPS')}p buf)" if ecfg.get('SL_BUFFER_PIPS') else ""
        sl_str = f"{ecfg['SL_ATR_MULT']}x ATR{buf}"
    elif "SL_PIPS_MKT" in ecfg:
        sl_str = f"{ecfg['SL_PIPS_MKT']}p Mkt / {ecfg.get('SL_PIPS_LMT')}p Lmt"
        
    if "TP_PIPS" in ecfg:
        atr_eq = f" ({ecfg['TARGET_ATR_EQUIV']} ATR)" if "TARGET_ATR_EQUIV" in ecfg else ""
        tp_str = f"{ecfg['TP_PIPS']} pips{atr_eq}"
    elif "TP_ATR_MULT" in ecfg:
        tp_str = f"{ecfg['TP_ATR_MULT']}x ATR"
    elif "TP_PIPS_MKT" in ecfg:
        tp_str = f"{ecfg['TP_PIPS_MKT']}p Mkt / {ecfg.get('TP_PIPS_LMT')}p Lmt"
        
    if "SL_PIPS" in ecfg and "TP_PIPS" in ecfg and float(ecfg["SL_PIPS"]) > 0:
        rr_str = f"1 : {float(ecfg['TP_PIPS']) / float(ecfg['SL_PIPS']):.2f}"
    elif "SL_ATR_MULT" in ecfg and "TP_ATR_MULT" in ecfg and float(ecfg["SL_ATR_MULT"]) > 0:
        rr_str = f"1 : {float(ecfg['TP_ATR_MULT']) / float(ecfg['SL_ATR_MULT']):.2f}"
    elif "SL_PIPS_MKT" in ecfg and "TP_PIPS_MKT" in ecfg:
        rr_str = f"1 : {float(ecfg['TP_PIPS_MKT']) / float(ecfg['SL_PIPS_MKT']):.2f}"
        
    max_h = ecfg.get("MAX_HOLD_BARS", 32)
    hold_str = f"{max_h} bars (~{int(max_h)*15/60:.1f}h)"
    cd_str = f"{ecfg.get('POST_EXIT_COOLDOWN_BARS', 1)} bar (15m)"
    
    # Execution
    strat = ecfg.get("STRATEGY", ecfg.get("DESCRIPTION", "Institutional Alpha Engine"))
    if ecfg.get("ENTRY_DELAY_BARS"):
        exec_str = f"Bar i+{ecfg['ENTRY_DELAY_BARS']} Open ({ecfg['ENTRY_DELAY_BARS']}-Candle Confirmation)"
    elif "SPLIT" in str(strat):
        offset = ecfg.get("LIMIT_OFFSET_PIPS", 5.0)
        exec_str = f"Split (50% Market + 50% Limit -{offset}p)"
    else:
        exec_str = "Bar i+1 Open (Immediate Next Bar)"
        
    session_str = f"{ecfg.get('SESSION_START_UTC', 6)}:00 - {ecfg.get('SESSION_END_UTC', 18)}:00 UTC" if "SESSION_START_UTC" in ecfg else "Non-Asia Liquid Hours"
    magic_str = str(ecfg.get("MAGIC", ecfg.get("MAGIC_MKT", "N/A")))
    
    # ML & Gates
    if "LONG_THRESH" in ecfg:
        m1_str = f"Long >= {ecfg['LONG_THRESH']} | Short <= {ecfg.get('SHORT_THRESH', 1.0 - ecfg['LONG_THRESH'])}"
    elif "SM1_THRESH" in ecfg:
        m1_str = f"SM1 Alpha >= {ecfg['SM1_THRESH']}"
    elif "SM1_ALPHA_THR" in ecfg:
        m1_str = f"SM1 Alpha >= {ecfg['SM1_ALPHA_THR']}"
    else:
        m1_str = "Model 1 Active"
        
    m3_gate = ecfg.get("M3_GATE_THRESH", ecfg.get("M3_GATE_THR", 0.45))
    m3_str = f">= {m3_gate:.2f}" if isinstance(m3_gate, (int, float)) else str(m3_gate)
    
    htf_items = []
    if ecfg.get("ENABLE_D1_MACRO_GATE"): htf_items.append("D1 Macro")
    if ecfg.get("ENABLE_H4_SNIPER_OVERLAY") or ecfg.get("ENABLE_H4_SWING_TIDE"): htf_items.append("H4 Tide")
    if ecfg.get("REQUIRE_H1_PULLBACK"): htf_items.append("H1 Pullback")
    htf_str = " + ".join(htf_items) if htf_items else "Standard M15 Alignment"
    
    # Guards
    guards = []
    if ecfg.get("ENABLE_OIL_TAILWIND_GATE"): guards.append("Oil Tailwind Gate")
    if ecfg.get("REQUIRE_M15_CANDLE_IN_DIR") or ecfg.get("REQUIRE_M15_CANDLE_TURN"): guards.append("M15 Turn Enforced")
    if ecfg.get("VETO_TRIPLE_TREND_CHASE"): guards.append("Triple-Trend Veto")
    if ecfg.get("ENABLE_DELAY_INVALIDATION_CHECK"): guards.append("Delay Invalidation Guard")
    guard_str = ", ".join(guards) if guards else "Standard Risk Envelope"
    
    # Performance
    perf = ecfg.get("PERFORMANCE_4YEAR_TOTAL", ecfg.get("PERFORMANCE_OOS_1Y", {}))
    
    return {
        "t_mode": t_mode,
        "sl": sl_str,
        "tp": tp_str,
        "rr": rr_str,
        "hold": hold_str,
        "cd": cd_str,
        "exec": exec_str,
        "session": session_str,
        "magic": magic_str,
        "m1": m1_str,
        "m3": m3_str,
        "htf": htf_str,
        "guards": guard_str,
        "perf": perf
    }

for p in ["USDCAD", "EURUSD", "GBPUSD"]:
    print(f"\nTesting {p}:")
    for ek in ["M1_M3", "M15_SNIPER", "SM1"]:
        if ek in config[p]:
            res = render_engine_html_block(p, ek, config[p][ek])
            print(f"  {ek} -> SL: {res['sl']} | TP: {res['tp']} | Exec: {res['exec'][:30]} | RR: {res['rr']}")

print("\nAll HTML blocks computed cleanly.")
