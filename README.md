# ANT_FOREX — Multi-Asset Quantitative Trading Desk

Systematic MetaTrader 5 (MT5) production trading desk running diversified, strictly causal FX, Precious Metals, US Equity/Treasury/Energy ETF, and Calendar Event strategies under a unified Risk Governor and mandatory weekend flat controls.

---

## Active Production Strategies

| # | Strategy | Magic | Markets | Horizon / Session | Risk / Cap | Detailed Spec |
| :-: | :--- | :---: | :--- | :--- | :--- | :--- |
| 1 | **Cross-Asset 80h Donchian + 20/60d Trend** | `777880` | `XAUUSD`, `XAUEUR`, `USDJPY`, `EURJPY`, `AUDJPY`, `IVV`, `XLK`, `TLT`, `USO` | H1 (`108h` max, `4.0× ATR` trail) | `0.80%` vol-governed (`18%` ETF cap) | [01_cross_asset_80h_donchian.md](docs/strategies/01_cross_asset_80h_donchian.md) |
| 2 | **GBPJPY Purged Walk-Forward (Option B)** | `777490` | `GBPJPY` (`Risk-On Long` + `VIX/Credit Unwind Short`) | H1 (`20–24h` hold, `2.0–2.8× ATR` brackets) | `0.50×` Risk Governor | [02_gbpjpy_purged_wf_option_b.md](docs/strategies/02_gbpjpy_purged_wf_option_b.md) |
| 3 | **BOXX T-Bill Box Cash Sleeve** | `777899` | `BOXX` (1–3M T-Bill ETF) | Weekly (`Mon–Wed` RTH entry, alpha-margin release) | `25%` idle cash cap | [03_boxx_cash_sleeve.md](docs/strategies/03_boxx_cash_sleeve.md) |
| 4 | **AUDJPY H1 Late-NY Mean-Reversion** | `777870` | `AUDJPY` (`Z20 ± 2.0 & RSI14`) | H1 (`Mon–Thu 17–22 UTC`, `24h` max hold) | `0.50%` equity / trade | [04_audjpy_h1_mean_reversion.md](docs/strategies/04_audjpy_h1_mean_reversion.md) |
| 5 | **CHFJPY Daily Long-Only Trend** | `777875` | `CHFJPY` (`20d Hi + EMA50>200 + ADX<35`) | D1 (`40` bars, `5.0× D1 ATR` trail) | `0.50%` equity / trade | [05_chfjpy_d1_trend.md](docs/strategies/05_chfjpy_d1_trend.md) |
| 6 | **Month-End Tokyo Post-Fix JPY Reversal** | `777885` | Short `EURJPY`, `USDJPY` | Event (`00:55 -> 02:30 UTC` last Tokyo Bank day) | `0.75%` split 50/50 | [06_tokyo_fix_month_end.md](docs/strategies/06_tokyo_fix_month_end.md) |
| 7 | **GLD 50-MA Vol-Targeted Trend (Variant A2)** | `777890` | `GLD` (`EMA10>SMA50`, `+25%` extreme exit + 50MA rebound) | D1 / US RTH (`09:45–15:30 NY`) | `12%` vol-tgt, `15%` equity cap | [07_gld_50ma_trend.md](docs/strategies/07_gld_50ma_trend.md) |
| — | **Risk Guards, Friday Flat, Watchdog & Prob Monitor** | *All* | Portfolio-wide guards, `trade_probability_monitor.py`, `status.py` | Continuous | Global | [08_risk_infrastructure_and_operations.md](docs/strategies/08_risk_infrastructure_and_operations.md) |

*(Note: `EURUSD Sovereign Bond-Leads-FX H4` [`777390`] and legacy M15 models are permanently disabled in production config.)*

---

## Mandatory Global Safeguards

- **Breakeven Protection Permanently Disabled:** All positions trade strictly on calibrated initial stops, trails, and horizon expiries.
- **Global Sunday Reopen Blackout:** Zero scanning or entries before Monday `00:00:00 UTC`.
- **Mandatory Friday `15:45 America/New_York` Auto-Liquidation:** All open positions are liquidated and pending orders cancelled before weekend close via [`trading/friday_auto_liquidate.py`](trading/friday_auto_liquidate.py) and every bot's own loop.

---

## Operations & Verification

```powershell
# Start / recover MT5, master_watchdog.py, all 8 worker bots, and Streamlit dashboard
python scripts/start_all_services.py

# Check live account positions, calibrated P(Win) / E[Final R], and engine radar
python trading/status.py

# Run production unit test suites
python -m pytest -v research/tokyo_fix_month_end/ research/gld_50ma_trend/ research/trade_prob_monitor/ research/gbpjpy_option_b/
```

---

## Repository Layout

- `trading/`: Live MT5 bots, execution mutex (`bot_manager.py`), market/rollover guards (`market_hours.py`), Risk Governor (`portfolio_risk_governor.py`), calibrated display-only probability monitor (`trade_probability_monitor.py`), status reporter (`status.py`), and `master_watchdog.py`.
- `scripts/`: Service recovery launcher (`start_all_services.py`) and maintenance utilities.
- `docs/strategies/`: Full production specifications (`01`–`08`).
- `research/`: Walk-forward due-diligence scripts, OOS calibration audits, and pytest unit tests.
- `models/` & `data/`: Only lightweight runtime dependencies (`models/gbpjpy_purged_wf_lgbm_2026h2.joblib`, `data/goal_eurusd_gbpjpy/cftc_cot_fx_2014_2026.parquet`, `data/forex_params.db`, and Python modules under `data/`) are tracked in Git; multi-gigabyte historical market parquets, legacy model archives, and runtime logs/telemetry are excluded via `.gitignore`.
