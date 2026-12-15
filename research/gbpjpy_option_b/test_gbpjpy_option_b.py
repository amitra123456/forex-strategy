"""
Unit Tests for GBPJPY Purged WF Option B + Mid-Candle Guard + Live CFTC COT
============================================================================
"""

import json
from datetime import datetime, timezone
from pathlib import Path

from trading.pair_specific_gbpjpy_eurusd_engine import (
    CONFIG_PATH,
    DATA_DIR,
    PairSpecificGBPJPYEURUSDEngine,
    STATE_PATH,
    fetch_live_cftc_gbpjpy_cot_z_spread,
    is_fresh_h1_entry_window,
)


def test_option_b_config_values():
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    gj = cfg["GBPJPY_PURGED_WF"]
    assert gj["ENABLED"] is True
    assert gj["RISK_SCALE_OF_GOVERNOR"] == 0.5
    assert gj["ENABLE_LGBM_SHORT"] is False
    assert gj["VIX_UNWIND_MAX_PRED_Z"] is None
    assert gj["ENABLE_RISK_OFF_LONG_VETO"] is True
    assert gj["RISK_OFF_VIX_Z5_MAX"] == 1.0
    assert gj["RISK_OFF_CREDIT_Z5_MIN"] == -1.0
    assert gj["RISK_OFF_JPY_MACRO_MIN"] is None
    assert gj["FRESH_BAR_ENTRY_WINDOW_MINUTES"] == 5
    assert gj["COT_MAX_STALE_DAYS"] == 14
    assert cfg["BOXX_CASH_SLEEVE"]["ENABLED"] is True


def test_fresh_h1_entry_window():
    for m in (0, 1, 4):
        assert is_fresh_h1_entry_window(datetime(2026, 12, 14, 10, m, tzinfo=timezone.utc), max_minute=5) is True
    for m in (5, 8, 37, 52, 59):
        assert is_fresh_h1_entry_window(datetime(2026, 12, 14, 10, m, tzinfo=timezone.utc), max_minute=5) is False


def test_cot_archive_and_stale_guard():
    pq = DATA_DIR / "cftc_cot_fx_2014_2026.parquet"
    # On 2026-11-15, latest report in archive (2026-11-13 avail) is fresh -> ~+2.0037
    val_fresh, rdate_fresh, age_fresh = fetch_live_cftc_gbpjpy_cot_z_spread(
        pq,
        now_utc=datetime(2026, 11, 15, 12, 0, tzinfo=timezone.utc),
        max_stale_days=14,
        allow_network=False,
    )
    assert abs(val_fresh - 2.0037) < 0.01
    assert rdate_fresh == "2026-11-10"
    assert age_fresh < 5.0

    # In far future with network off -> exceeds 14d stale threshold -> neutralized to 0.0
    val_stale, rdate_stale, age_stale = fetch_live_cftc_gbpjpy_cot_z_spread(
        pq,
        now_utc=datetime(2027, 6, 1, 12, 0, tzinfo=timezone.utc),
        max_stale_days=14,
        allow_network=False,
    )
    assert val_stale == 0.0
    assert "NEUTRALIZED" in rdate_stale
    assert age_stale > 14.0


def test_cot_live_2026_network_fetch():
    pq = DATA_DIR / "cftc_cot_fx_2014_2026.parquet"
    val_live, rdate_live, age_live = fetch_live_cftc_gbpjpy_cot_z_spread(
        pq,
        now_utc=datetime(2026, 12, 14, 18, 0, tzinfo=timezone.utc),
        max_stale_days=14,
        allow_network=True,
    )
    assert age_live <= 14.0
    assert rdate_live >= "2026-12-01"
    assert abs(val_live - 2.0037) > 0.5


def test_persistent_last_eval_bar_roundtrip(tmp_path, monkeypatch):
    fake_state = tmp_path / "pair_specific_gj_state.json"
    monkeypatch.setattr("trading.pair_specific_gbpjpy_eurusd_engine.STATE_PATH", fake_state)
    eng1 = PairSpecificGBPJPYEURUSDEngine()
    eng1.last_eval_bar["GBPJPY"] = "2026-12-14 17:00:00+00:00"
    eng1._save_state()
    assert fake_state.exists()

    eng2 = PairSpecificGBPJPYEURUSDEngine()
    assert eng2.last_eval_bar.get("GBPJPY") == "2026-12-14 17:00:00+00:00"
