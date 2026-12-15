"""
Deploy Surgical Session Window Calibrations Across Live Forex Engines
====================================================================
Updates:
1. trading/dual_config.json
2. trading/eurusd_bot.py
3. trading/gbpusd_bot.py
4. trading/gbpjpy_bot.py
5. trading/usdcad_bot.py
"""

from pathlib import Path
import json

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

def patch_dual_config():
    p = PROJECT_ROOT / "trading" / "dual_config.json"
    data = json.loads(p.read_text(encoding="utf-8"))

    # EURUSD
    if "EURUSD" in data and "M1_M3" in data["EURUSD"]:
        data["EURUSD"]["M1_M3"]["SESSION_START_UTC"] = 0
        data["EURUSD"]["M1_M3"]["SESSION_END_UTC"] = 16
        data["EURUSD"]["M1_M3"]["SESSION_BLACKOUT_HOURS"] = [1, 2, 3, 4, 8]

    # GBPUSD
    if "GBPUSD" in data and "M1_M3" in data["GBPUSD"]:
        data["GBPUSD"]["M1_M3"]["SESSION_START_UTC"] = 0
        data["GBPUSD"]["M1_M3"]["SESSION_END_UTC"] = 19
        data["GBPUSD"]["M1_M3"]["SESSION_BLACKOUT_HOURS"] = [1, 8, 19, 20, 21, 22]

    # GBPJPY
    if "GBPJPY" in data and "M1_M3" in data["GBPJPY"]:
        data["GBPJPY"]["M1_M3"]["SESSION_START_UTC"] = 0
        data["GBPJPY"]["M1_M3"]["SESSION_END_UTC"] = 23
        data["GBPJPY"]["M1_M3"]["SESSION_BLACKOUT_HOURS"] = [19, 21, 22]

    # USDCAD
    if "USDCAD" in data and "M1_M3" in data["USDCAD"]:
        data["USDCAD"]["M1_M3"]["SESSION_START_UTC"] = 0
        data["USDCAD"]["M1_M3"]["SESSION_END_UTC"] = 17
        data["USDCAD"]["M1_M3"]["SESSION_BLACKOUT_HOURS"] = [3, 17, 18, 19, 21, 22]

    p.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print("Updated trading/dual_config.json")

def patch_eurusd_bot():
    p = PROJECT_ROOT / "trading" / "eurusd_bot.py"
    txt = p.read_text(encoding="utf-8")
    old_target = """        # Session: 08:00 - 16:00 UTC
        h_utc = now_utc.hour
        if not (8 <= h_utc <= 16):
            return"""
    new_code = """        # Surgical Session Gate: 00:00 - 01:00 (Tokyo Open) + 05:00 - 16:30 (European / NY)
        # Bypasses 01:00-05:00 Asian mid-session chop and 08:00 London open auction churn
        h_utc = now_utc.hour
        if 1 <= h_utc <= 4 or h_utc == 8:
            return
        if not (h_utc == 0 or 5 <= h_utc <= 16):
            return"""
    if old_target in txt:
        txt = txt.replace(old_target, new_code, 1)
        p.write_text(txt, encoding="utf-8")
        print("Updated trading/eurusd_bot.py")
    else:
        print("Warning: old_target not found in eurusd_bot.py")

def patch_gbpusd_bot():
    p = PROJECT_ROOT / "trading" / "gbpusd_bot.py"
    txt = p.read_text(encoding="utf-8")
    old_target = """        if h_utc == 8:
            if m1_cfg.get("LONDON_OPEN_FILTER_BLOCK", True):
                log("[M1+M3 LONDON OPEN FILTER] Skipping 08:00 UTC London Cash Open auction churn.")
                return
            # Elevated conviction requirement if not hard-blocked
            long_thr = float(m1_cfg.get("LONDON_OPEN_MIN_P_M1", 0.60))
            short_thr = 1.0 - long_thr
        elif not (9 <= h_utc < 15):
            return"""
    new_code = """        # Surgical Session Gate: 00:00 - 08:00 + 09:00 - 19:00 UTC (Bypasses 08:00 churn & 19:00-23:00 deadzone)
        if h_utc == 8:
            log("[M1+M3 LONDON OPEN FILTER] Skipping 08:00 UTC London Cash Open auction churn.")
            return
        if 19 <= h_utc <= 22 or h_utc == 1:
            return
        if not ((0 <= h_utc < 19) or h_utc == 23):
            return"""
    if old_target in txt:
        txt = txt.replace(old_target, new_code, 1)
        p.write_text(txt, encoding="utf-8")
        print("Updated trading/gbpusd_bot.py")
    else:
        print("Warning: old_target not found in gbpusd_bot.py")

def patch_gbpjpy_bot():
    p = PROJECT_ROOT / "trading" / "gbpjpy_bot.py"
    txt = p.read_text(encoding="utf-8")
    old_target = """        # Session Gate: 07:00 to 17:00 UTC with News Blackout Protection
        start_h = int(cfg.get("SESSION_START_UTC", 7))
        end_h = int(cfg.get("SESSION_END_UTC", 17))
        blackout_hours = cfg.get("SESSION_BLACKOUT_HOURS", [13, 14])
        if now_utc.hour in blackout_hours:
            log(f"[M1+M3 FILTER] Signal blocked by News Blackout Gate: Hour {now_utc.hour} in {blackout_hours} UTC.")
            return
        if not (start_h <= now_utc.hour <= end_h):
            return"""
    new_code = """        # Surgical Session Gate: 23:00 to 19:00 UTC (Tokyo, London & NY Active Flow)
        # Bypasses 19:00 NY floor close & 21:00-22:00 daily rollover spread widening
        h_utc = now_utc.hour
        blackout_hours = cfg.get("SESSION_BLACKOUT_HOURS", [19, 21, 22])
        if h_utc in blackout_hours:
            log(f"[M1+M3 FILTER] Signal blocked by Blackout Gate: Hour {h_utc} in {blackout_hours} UTC.")
            return"""
    if old_target in txt:
        txt = txt.replace(old_target, new_code, 1)
        p.write_text(txt, encoding="utf-8")
        print("Updated trading/gbpjpy_bot.py")
    else:
        print("Warning: old_target not found in gbpjpy_bot.py")

def patch_usdcad_bot():
    p = PROJECT_ROOT / "trading" / "usdcad_bot.py"
    txt = p.read_text(encoding="utf-8")
    old_target = """        # 2. Strict New York Core Window: 12:00 to 17:00 UTC
        start_h = int(cfg.get("SESSION_START_UTC", 12))
        end_h = int(cfg.get("SESSION_END_UTC", 17))
        hr = now_utc.hour
        dow = now_utc.weekday()

        if dow == 6:
            log("[NY CORE] Sunday Blackout: Trading completely blocked until Monday 00:00 UTC.")
            return

        if dow == 4 and hr >= 15:
            log("[NY CORE] Friday Cutoff Window: New positions blocked prior to 15:45 NY liquidation.")
            return

        if not (start_h <= hr < end_h):
            return"""
    new_code = """        # 2. Surgical Active Window: 00:00 - 03:00 & 04:00 - 17:00 UTC
        # Bypasses 03:00 Asian chop and 17:00-19:00 NY floor close deadzone
        hr = now_utc.hour
        dow = now_utc.weekday()

        if dow == 6:
            log("[NY CORE] Sunday Blackout: Trading completely blocked until Monday 00:00 UTC.")
            return

        if dow == 4 and hr >= 15:
            log("[NY CORE] Friday Cutoff Window: New positions blocked prior to 15:45 NY liquidation.")
            return

        if hr == 3 or hr >= 17:
            return"""
    if old_target in txt:
        txt = txt.replace(old_target, new_code, 1)

    old_telemetry = """        in_ny_session = (12 <= hr < 17) and (now_utc.weekday() != 6)"""
    new_telemetry = """        in_ny_session = (hr != 3 and hr < 17) and (now_utc.weekday() != 6)"""
    if old_telemetry in txt:
        txt = txt.replace(old_telemetry, new_telemetry, 1)

    p.write_text(txt, encoding="utf-8")
    print("Updated trading/usdcad_bot.py")

if __name__ == "__main__":
    patch_dual_config()
    patch_eurusd_bot()
    patch_gbpusd_bot()
    patch_gbpjpy_bot()
    patch_usdcad_bot()
