r"""
Compile and functional verification suite for the 4 live execution bug fixes:
1. MT5 Broker Server Time (America/New_York + 7h = UTC+2/+3) -> True UTC conversion
2. Universal DST-aware Mon-Thu 16:45-19:00 America/New_York rollover & reopen blackout
3. Symbol-level position hygiene (no cross-engine stacking, no opposing self-hedging)
4. USDCAD M1+M3 12:00-17:00 UTC NY session gate restoration

Non-destructive: mocks mt5.order_send / close_mt5_position for all order guard tests.
"""

import json
import py_compile
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


FILES_TO_COMPILE = [
    "trading/mt5_feed.py",
    "trading/market_hours.py",
    "trading/bot_manager.py",
    "trading/cooldown_manager.py",
    "trading/production_trailing_manager.py",
    "trading/centurion_engine.py",
    "trading/status.py",
    "trading/audusd_bot.py",
    "trading/eurjpy_bot.py",
    "trading/eurusd_bot.py",
    "trading/gbpjpy_bot.py",
    "trading/gbpusd_bot.py",
    "trading/usdcad_bot.py",
    "trading/usdjpy_bot.py",
    "trading/xauusd_bot.py",
]


def test_compile_and_json():
    print("=== 1. COMPILE & CONFIG CHECK ===")
    for rel in FILES_TO_COMPILE:
        p = PROJECT_ROOT / rel
        py_compile.compile(str(p), doraise=True)
        print(f"  [PASS] py_compile: {rel}")

    cfg_path = PROJECT_ROOT / "trading" / "dual_config.json"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    assert cfg["USDCAD"]["M1_M3"]["SESSION_START_UTC"] == 12, "USDCAD SESSION_START_UTC != 12"
    assert cfg["USDCAD"]["M1_M3"]["SESSION_END_UTC"] == 17, "USDCAD SESSION_END_UTC != 17"
    assert cfg["USDJPY"]["M1_M3"]["ROLLOVER_DEADZONE_HOURS_UTC"] == [21, 22, 23], "USDJPY deadzone mismatch"
    print("  [PASS] dual_config.json valid & expected parameters verified")


def test_fix1_timestamps():
    print("\n=== 2. FIX 1: MT5 UTC+2/+3 -> TRUE UTC CONVERSION ===")
    import MetaTrader5 as mt5
    from trading.mt5_feed import (
        initialize_mt5,
        mt5_ts_to_utc_epoch,
        get_position_elapsed_seconds,
        get_live_tick,
        fetch_candles,
    )

    # Winter EST test: 2026-01-15 15:00:00 UTC (10:00 EST -> 17:00 Server Time = UTC+2 = +7200s)
    true_winter_utc = int(datetime(2026, 1, 15, 15, 0, 0, tzinfo=timezone.utc).timestamp())
    mt5_winter_ts = true_winter_utc + 7200
    conv_winter = mt5_ts_to_utc_epoch(mt5_winter_ts)
    assert abs(conv_winter - true_winter_utc) < 1e-6, f"Winter offset failed: {conv_winter} vs {true_winter_utc}"

    # Summer EDT test: 2026-07-15 15:00:00 UTC (11:00 EDT -> 18:00 Server Time = UTC+3 = +10800s)
    true_summer_utc = int(datetime(2026, 7, 15, 15, 0, 0, tzinfo=timezone.utc).timestamp())
    mt5_summer_ts = true_summer_utc + 10800
    conv_summer = mt5_ts_to_utc_epoch(mt5_summer_ts)
    assert abs(conv_summer - true_summer_utc) < 1e-6, f"Summer offset failed: {conv_summer} vs {true_summer_utc}"

    # Simulated position opened 30 minutes ago in Winter EST
    fake_pos = SimpleNamespace(time=mt5_winter_ts - 1800)
    elapsed = get_position_elapsed_seconds(fake_pos, now_utc_ts=float(true_winter_utc))
    assert abs(elapsed - 1800.0) < 1e-3, f"Expected 1800s elapsed, got {elapsed}"
    print("  [PASS] Winter EST (+7200s) and Summer EDT (+10800s) deterministic conversion verified")

    if initialize_mt5():
        tick = get_live_tick("EURUSD")
        now_utc = datetime.now(timezone.utc)
        if tick:
            lag_sec = abs((now_utc - tick["time"]).total_seconds())
            print(f"  [LIVE] EURUSD get_live_tick UTC={tick['time'].strftime('%Y-%m-%d %H:%M:%S')} vs Wall UTC={now_utc.strftime('%Y-%m-%d %H:%M:%S')} (delta={lag_sec:.1f}s)")
            assert lag_sec < 120, f"Tick UTC time delta too large: {lag_sec}s"
        bars = fetch_candles("EURUSD", mt5.TIMEFRAME_M15, count=3)
        if bars is not None and len(bars) > 0:
            last_bar_utc = bars["time"].iloc[-1]
            bar_age_min = (now_utc - last_bar_utc).total_seconds() / 60.0
            print(f"  [LIVE] EURUSD latest M15 bar open UTC={last_bar_utc} (age={bar_age_min:.1f} min)")
            assert -1.0 <= bar_age_min <= 30.0, f"Bar open UTC age out of range: {bar_age_min:.1f}m"
        positions = mt5.positions_get() or []
        for p in positions:
            el_m = get_position_elapsed_seconds(p) / 60.0
            open_utc = datetime.fromtimestamp(mt5_ts_to_utc_epoch(p.time), tz=timezone.utc)
            print(f"  [LIVE POS] #{p.ticket} {p.symbol} magic={p.magic} open_utc={open_utc.strftime('%H:%M:%S UTC')} -> elapsed={el_m:.1f} min ({int(el_m // 15)} bars)")
            assert el_m >= 0.0, "Negative elapsed minutes"


def test_fix2_rollover_blackout():
    print("\n=== 3. FIX 2: MON-THU 16:45-19:00 NY ROLLOVER & REOPEN SHIELD ===")
    from trading.market_hours import is_market_open

    # Winter EST (UTC-5): 16:45 NY = 21:45 UTC, 19:00 NY = 00:00 UTC next day
    cases = [
        # (datetime_utc, symbol, expected_open, desc)
        (datetime(2026, 11, 17, 21, 44, tzinfo=timezone.utc), "EURJPY", True, "Tue 16:44 EST (open)"),
        (datetime(2026, 11, 17, 21, 45, tzinfo=timezone.utc), "EURJPY", False, "Tue 16:45 EST (rollover blackout start)"),
        (datetime(2026, 11, 17, 22, 30, tzinfo=timezone.utc), "XAUUSD", False, "Tue 17:30 EST (metals break)"),
        (datetime(2026, 11, 17, 23, 59, tzinfo=timezone.utc), "GBPUSD", False, "Tue 18:59 EST (reopen spread shield)"),
        (datetime(2026, 11, 18, 0, 0, tzinfo=timezone.utc), "GBPUSD", True, "Tue 19:00 EST / Wed 00:00 UTC (Tokyo open)"),
        # Summer EDT (UTC-4): 16:45 NY = 20:45 UTC, 19:00 NY = 23:00 UTC same UTC day
        (datetime(2026, 7, 14, 20, 44, tzinfo=timezone.utc), "EURJPY", True, "Tue 16:44 EDT (open)"),
        (datetime(2026, 7, 14, 20, 45, tzinfo=timezone.utc), "EURJPY", False, "Tue 16:45 EDT (rollover blackout start)"),
        (datetime(2026, 7, 14, 22, 59, tzinfo=timezone.utc), "AUDUSD", False, "Tue 18:59 EDT (reopen spread shield)"),
        (datetime(2026, 7, 14, 23, 0, tzinfo=timezone.utc), "AUDUSD", True, "Tue 19:00 EDT / 23:00 UTC (resumed)"),
        # Friday 15:44 vs 15:45 NY (EST: 20:44 vs 20:45 UTC)
        (datetime(2026, 11, 20, 20, 44, tzinfo=timezone.utc), "USDJPY", True, "Fri 15:44 EST (open prior to liquidation)"),
        (datetime(2026, 11, 20, 20, 45, tzinfo=timezone.utc), "USDJPY", False, "Fri 15:45 EST (weekend liquidation)"),
        # Sunday 22:30 UTC vs Monday 00:00 UTC
        (datetime(2026, 11, 15, 22, 30, tzinfo=timezone.utc), "EURUSD", False, "Sun 22:30 UTC (Sunday reopen blackout)"),
        (datetime(2026, 11, 16, 0, 0, tzinfo=timezone.utc), "EURUSD", True, "Mon 00:00 UTC (Tokyo open)"),
    ]
    for dt_utc, sym, exp_open, desc in cases:
        ok, reason, nxt = is_market_open(sym, dt_utc)
        assert ok == exp_open, f"FAIL {desc}: got {ok} ({reason}), expected {exp_open}"
        print(f"  [PASS] {desc}: is_open={ok}")


def test_fix3_position_hygiene():
    print("\n=== 4. FIX 3: SYMBOL-LEVEL POSITION HYGIENE (MOCKED MT5) ===")
    import MetaTrader5 as mt5
    import trading.bot_manager as bm

    assert bm.get_engine_family(777501) == "M1_M3" and bm.get_engine_family(777504) == "M1_M3"
    assert bm.get_engine_family(777150) == "SNIPER" and bm.get_engine_family(777151) == "SNIPER"
    assert bm.get_engine_family(777702) == "SM1" and bm.get_engine_family(777703) == "SM1"
    assert bm.get_engine_family(777785) == "EEI"
    assert bm.get_engine_family(999050) == "CENTURION"

    sent_orders = []
    closed_tickets = []

    def fake_order_send(req):
        sent_orders.append(req)
        return SimpleNamespace(retcode=mt5.TRADE_RETCODE_DONE, order=999999, deal=888888, comment="MockFilled")

    def fake_close_pos(ticket, symbol=None):
        closed_tickets.append(ticket)
        return True, "MockClosed"

    # Case A: Cross-engine duplicate same-side (M1_M3 BUY 777701 open -> SM1 BUY 777702 blocked)
    open_m1_buy = [SimpleNamespace(ticket=101, symbol="EURJPY", magic=777701, type=mt5.ORDER_TYPE_BUY, volume=1.0)]
    with patch.object(mt5, "positions_get", return_value=open_m1_buy), \
         patch.object(mt5, "orders_get", return_value=[]), \
         patch.object(mt5, "order_send", side_effect=fake_order_send), \
         patch.object(bm, "close_mt5_position", side_effect=fake_close_pos):
        res = bm.send_guarded_entry_order({
            "action": mt5.TRADE_ACTION_DEAL, "symbol": "EURJPY", "type": mt5.ORDER_TYPE_BUY, "magic": 777702, "volume": 1.0
        })
        assert res.retcode != mt5.TRADE_RETCODE_DONE and len(sent_orders) == 0, "Cross-engine duplicate was NOT blocked!"
        print(f"  [PASS] Cross-engine same-side stacking blocked ({res.comment})")

        # Case B: Split-entry companion leg (SNIPER MKT 777150 open -> SNIPER LMT 777151 allowed)
        open_sniper = [SimpleNamespace(ticket=102, symbol="USDJPY", magic=777150, type=mt5.ORDER_TYPE_BUY, volume=0.5)]
        with patch.object(mt5, "positions_get", return_value=open_sniper):
            res2 = bm.send_guarded_entry_order({
                "action": mt5.TRADE_ACTION_PENDING, "symbol": "USDJPY", "type": mt5.ORDER_TYPE_BUY_LIMIT, "magic": 777151, "volume": 0.5
            })
            assert res2.retcode == mt5.TRADE_RETCODE_DONE and len(sent_orders) == 1, "Companion split-entry limit was wrongly blocked!"
            print("  [PASS] Same-family split-entry companion limit allowed")

        # Case C: Non-EEI opposing entry (SM1 SELL 777702 against open M1_M3 BUY 777701 -> blocked, no hedge)
        sent_orders.clear()
        res3 = bm.send_guarded_entry_order({
            "action": mt5.TRADE_ACTION_DEAL, "symbol": "EURJPY", "type": mt5.ORDER_TYPE_SELL, "magic": 777702, "volume": 1.0
        })
        assert res3.retcode != mt5.TRADE_RETCODE_DONE and len(sent_orders) == 0 and len(closed_tickets) == 0
        print(f"  [PASS] Opposing lower-TF self-hedge blocked ({res3.comment})")

        # Case D: Opposing EEI swing entry (EEI SELL 777785 against stale M1_M3 BUY 777701 -> closes 101 first, then sends EEI)
        res4 = bm.send_guarded_entry_order({
            "action": mt5.TRADE_ACTION_DEAL, "symbol": "EURJPY", "type": mt5.ORDER_TYPE_SELL, "magic": 777785, "volume": 1.0
        })
        assert closed_tickets == [101] and res4.retcode == mt5.TRADE_RETCODE_DONE and len(sent_orders) == 1
        print("  [PASS] Opposing EEI swing closed stale M1_M3 leg first and executed cleanly without hedging")

        # Case E: Opposing EEI against active SNIPER (777750) -> blocked, does NOT close SNIPER
        sent_orders.clear()
        closed_tickets.clear()
        open_sn_buy = [SimpleNamespace(ticket=105, symbol="EURJPY", magic=777750, type=mt5.ORDER_TYPE_BUY, volume=1.0)]
        with patch.object(mt5, "positions_get", return_value=open_sn_buy):
            res5 = bm.send_guarded_entry_order({
                "action": mt5.TRADE_ACTION_DEAL, "symbol": "EURJPY", "type": mt5.ORDER_TYPE_SELL, "magic": 777785, "volume": 1.0
            })
            assert res5.retcode != mt5.TRADE_RETCODE_DONE and len(closed_tickets) == 0 and len(sent_orders) == 0
            print(f"  [PASS] Opposing EEI against active SNIPER blocked ({res5.comment})")


def test_fix4_usdcad_session():
    print("\n=== 5. FIX 4: USDCAD 12:00-17:00 UTC NY SESSION GATE ===")
    from trading.market_hours import check_pair_blackout

    with open(PROJECT_ROOT / "trading" / "dual_config.json", "r", encoding="utf-8") as f:
        uc_cfg = json.load(f)["USDCAD"]["M1_M3"]

    # Disable US macro 12:15-13:30 shield in isolated test dict only to isolate 12-17 window boundaries
    test_cfg = dict(uc_cfg)
    test_cfg["ENABLE_US_MACRO_NY_OPEN_SHIELD"] = False

    for hr, exp_blk in [(2, True), (9, True), (11, True), (12, False), (14, True), (15, False), (16, False), (17, True)]:
        dt = datetime(2026, 11, 17, hr, 5, tzinfo=timezone.utc)
        is_blk, sh_id, rsn = check_pair_blackout("USDCAD", engine_key="M1_M3", now_utc=dt, cfg=test_cfg)
        assert is_blk == exp_blk, f"USDCAD hour {hr:02d}:05 UTC expected blackout={exp_blk}, got {is_blk} ({sh_id}: {rsn})"
    print("  [PASS] USDCAD M1+M3 active strictly 12:00-17:00 UTC (with 14:00 UTC macro pause preserved)")


if __name__ == "__main__":
    test_compile_and_json()
    test_fix1_timestamps()
    test_fix2_rollover_blackout()
    test_fix3_position_hygiene()
    test_fix4_usdcad_session()
    print("\nALL 5 VERIFICATION SUITES PASSED.")
