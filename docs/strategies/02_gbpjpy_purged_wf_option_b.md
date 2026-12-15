# Strategy 02: GBPJPY Purged Walk-Forward MTF+Macro+COT Engine (Option B)

- **Magic Number:** `777490` *(EURUSD Sovereign Bond Convergence `777390` resides in the same runner but is `DISABLED_BY_DESIGN`)*
- **Engine Family:** `GBPJPY_PURGED_WF`
- **Production Script:** [`trading/pair_specific_gbpjpy_eurusd_engine.py`](../../trading/pair_specific_gbpjpy_eurusd_engine.py)
- **Configuration:** [`trading/pair_specific_gj_eu_config.json`](../../trading/pair_specific_gj_eu_config.json)
- **Active ML Model Bundle:** [`models/gbpjpy_purged_wf_lgbm_2026h2.joblib`](../../models/gbpjpy_purged_wf_lgbm_2026h2.joblib)
- **COT Archive:** [`data/goal_eurusd_gbpjpy/cftc_cot_fx_2014_2026.parquet`](../../data/goal_eurusd_gbpjpy/cftc_cot_fx_2014_2026.parquet)
- **Status:** **ACTIVE (Pure Option B Satellite Sleeve at `0.50×` Risk)**

---

## 1. Strategy Thesis
`GBPJPY` exhibits a non-linear dual-regime structure:
1. **Risk-On Carry Regime:** Positive long MT5 swap (`+0.3` pts) combined with multi-timeframe (`M15–W1`), dual-leg (`GBPUSD` / `USDJPY`), sovereign yield (`UK Gilt`, `US 5Y/10Y`), credit (`HYG/IEF`), and CFTC Commercial COT positioning.
2. **VIX / Credit Carry-Unwind Shock Regime:** Rapid risk-off reversals overpower the `-2.2` pts short swap when `VIX` spikes or credit spreads widen while `GBPUSD` and `USDJPY` drop simultaneously.

Following a forensic audit of the November–December 2026 live drawdown (`-$2,283.68`), the production deployment runs **Pure Option B**: keeping only the **`GJ_VIX_Credit_Unwind` Short** and **`Risk-On GJ_WF` Long** legs, disabling the near-zero-edge `LGBM Short` (`PF = 1.02` after `-2.2` swap), scaling risk to `0.50×`, fixing mid-candle re-entries, and updating CFTC COT live weekly.

---

## 2. Feature Architecture (24 Strictly Causal Inputs)

The LightGBM regressor (`n_estimators=80, max_depth=3, num_leaves=7, min_child_samples=250, reg_lambda=30.0`, trained strictly `2022-07-01` to `2026-06-25` with a 5-day purge gap) predicts volatility-normalized 24-hour forward return (`PredZ`) from:
- **Multi-Horizon Returns (`GBPJPY` H1):** `ret_4h_z`, `ret_12h_z`, `ret_1d_z`, `ret_5d_z`, `ret_20d_z`, `ret_60d_z`, `ret_12w_z`.
- **Regime & Oscillators:** `live_vr_12h` (20-day `VR(12h/1h)`), `rsi2_h1`, `rsi14_h1`, `bb_z24`.
- **M15 Intraday Microstructure:** `m15_wick_norm`, `m15_rv_ratio`, `m15_up_centered`.
- **Dual-Leg Cross Drivers (`GBPUSD`, `USDJPY`):** `gu_z24`, `uj_z24`, `gu_z4`, `uj_z4`.
- **Sovereign Macro (`yfinance`, strictly completed NY closes):** `uk_gilt_yield_z20` (`IGLT.L`), `us_yield_5_10_z20` (`^FVX`/`^TNX`), `credit_hyg_ief_z20`, `vix_z5`, `oil_z20`.
- **Live CFTC Commercial Hedger Spread:** `cot_gbpjpy_comm_z_spread` — fetched live from `https://www.cftc.gov/files/dea/history/deacot{year}.zip`, merged onto historical `cftc_cot_fx_2014_2026.parquet`, computing 52-week commercial `(Long - Short)/OI` z-score difference (`GBP - JPY`), with an automatic **14-day staleness guard** that neutralizes the feature to `0.0` if updates lag.

---

## 3. Exact Entry Signals (Option B) & Execution Guards

Evaluated Mon–Thu **`06:00–16:00 UTC`** only:

1. **Priority 1 — `GJ_VIX_UNWIND` (Short):**
   - `(vix_z5 > 1.0 OR credit_hyg_ief_z5 < -1.0)`
   - **AND** `close < prior_24h_low` **AND** `gu_z4 < 0` **AND** `uj_z4 < 0` (`VIX_UNWIND_MAX_PRED_Z = null`).
   - Bracket: `2.0 × ATR(20)` SL, `3.5 × ATR(20)` TP, `20h` max hold.
2. **Priority 2 — `GJ_WF_LONG` (Risk-On Long):**
   - `PredZ >= +1.30`
   - **AND Risk-Off Long Veto Passed:** `vix_z5 <= 1.0` **AND** `credit_hyg_ief_z5 >= -1.0` (`RISK_OFF_JPY_MACRO_MIN = null`).
   - Bracket: `2.2 × ATR(20)` SL, `2.8 × ATR(20)` TP, `24h` max hold.
   - *(Note: `ENABLE_LGBM_SHORT = false` disables `GJ_WF_SHORT` permanently.)*
3. **Anti-Revenge Mid-Candle Guard:**
   - Entries are permitted **only** during the first 5 minutes of a newly opened H1 candle (`is_fresh_h1_entry_window`: `0 <= minute < 5`) and never on an already evaluated `last_eval_bar` (persisted atomically in `trading/pair_specific_gj_state.json`, updated even while a position is open).
4. **Desk Mutex & Sizing:**
   - Risk Governor scaled by **`RISK_SCALE_OF_GOVERNOR = 0.50`** (`~0.25%–0.40%` effective risk per trade).
   - Enforces single-position mutex on `GBPJPY`, JPY opposing-direction mutex, and `JPY` group concurrency cap (`< 2`).
   - Breakeven disabled; **Mandatory Friday `15:45 NY` Auto-Liquidation** & Global Sunday Blackout enforced.

---

## 4. Verification, Forensic Root Causes, & Performance

### 4.1 9-Year Purged Walk-Forward Backtest (`2018–2026`, Actual MT5 Swaps)
| Variant | `1x` Cost (`2018–2026`) | `2x` Stress Cost (`2018–2026`) | `2024–2026` (`2x` Cost) |
| :--- | :---: | :---: | :---: |
| **Old Baseline (`LGBM Long+Short + VIX`)** | `n=485` · `+29.1R` · `PF 1.13` (`7/9` yrs) | `n=486` · `+22.6R` · `PF 1.10` (`7/9` yrs) | `n=161` · `+9.7R` · `PF 1.13` |
| **Option B (`VIX Unwind + Risk-On LGBM Long`)** | `n=255` · **`+27.3R`** · **`PF 1.22`** (`7/9` yrs) | `n=256` · **`+24.9R`** · **`PF 1.20`** (**`8/9` yrs**) | `n=93` · **`+9.3R`** · **`PF 1.21`** |

### 4.2 November–December 2026 Live Post-Mortem & Replay
- **Original Live Run (`2026-11-18` to `2026-12-04`):** `10` trades (`3W / 7L`, `30%` WR, `-$2,283.68`). Root-cause forensics revealed:
  1. `4/10` trades were mid-candle stop-out revenge re-entries (`0–60s` after SL on stale H1 signals).
  2. `cftc_cot_fx_2014_2026.parquet` was frozen at `+2.0037` from `2026-11-13` while real commercial COT dropped to `-4.50` / `-4.07`.
  3. Over-sized at `1.0×` (`0.80%` base) despite thin ML PF.
- **Note on `EURUSD Bond-Leads-FX H4` (`777390`):** Remains **`DISABLED_BY_DESIGN`** (`-1.4R` over 25 trades in `2024–2026` OOS + negative dual swap).
