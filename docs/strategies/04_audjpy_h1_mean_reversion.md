# Strategy 04: AUDJPY H1 Late-NY Mean-Reversion Engine

- **Magic Number:** `777870`
- **Engine Family:** `AUDJPY_H1_MR`
- **Production Script:** [`trading/audjpy_h1_mean_reversion_bot.py`](../../trading/audjpy_h1_mean_reversion_bot.py)
- **Status:** **ACTIVE**

---

## 1. Strategy Thesis
During late New York hours (`17:00–22:00 UTC`), sharp intraday overextensions in `AUDJPY` (`>= ±2.0` standard deviations from its 20-hour mean combined with `RSI(14)` exhaustion) tend to snap back toward the session equilibrium ahead of Asian open liquidity, rather than breaking out sustainably. Because `CROSS_ASSET_80H` only trades `AUDJPY` during `06:00–16:00 UTC` on trend breakouts, this engine provides **orthogonal, counter-cyclical diversification** in the `AUDJPY` cross during a distinct liquidity window.

---

## 2. Exact Entry Signals & Session Rules

Evaluated strictly once per newly completed H1 candle (`completed_only=True`):
1. **Session & Market Window:** Monday–Thursday **`17:00–22:00 UTC`** only (respecting `is_market_open("AUDJPY")` universal daily rollover shield `16:45–19:00 NY`, Global Sunday Reopen Blackout, and Friday cutoff).
2. **Indicators (Causal on Completed H1 Bars):**
   - `atr14 = SMA(TrueRange, 14)`
   - `z20 = (close - SMA(close, 20)) / STD(close, 20)`
   - `rsi14` via 14-period Wilder/SMA gain-loss ratio on `close.diff()`.
3. **Long Entry:** `Z20 <= -2.0` **AND** `RSI(14) < 30.0`.
4. **Short Entry:** `Z20 >= +2.0` **AND** `RSI(14) > 70.0`.

---

## 3. Sizing, Stops, & Exit Rules

- **Risk Sizing:** Fixed **`0.50%` of account equity** per trade (`RISK_PCT_PER_TRADE = 0.005`), sized from `SL = 1.50 × H1 ATR(14)` and MT5 `trade_tick_value` / `trade_tick_size`.
- **Brackets:**
  - Hard Stop-Loss: **`1.50 × H1 ATR(14)`**
  - Hard Take-Profit: **`1.00 × H1 ATR(14)`**
  - *(Intentional negative R:R ratio compensated by high `~74%` mean-reversion hit rate.)*
- **Time Stop:** Unconditional close after **`24` hours** (`MAX_HOLD_HOURS = 24`).
- **Execution Guards:**
  - Routed through `send_guarded_entry_order` (prevents stacking or self-hedging against `CROSS_ASSET_80H` `AUDJPY` positions).
  - Breakeven protection **PERMANENTLY DISABLED BY DESIGN**.
  - **Mandatory Friday `15:45 NY` Auto-Liquidation** & Global Sunday Blackout enforced.

---

## 4. Verification & Performance Record

### 4.1 Sealed Out-of-Sample Audit (`2023-01-01` – `2026`, `n = 78` Trades)
- **Win Rate:** **`74.4%`** | **Total Return:** **`+18.67R`** | **Mean R/Trade:** **`+0.239R`** | **Profit Factor:** **`1.933`**
- *Probability Monitor Counterfactual Audit:* Early probability cuts (`P < 25% / 30%`) **reduced** OOS return (`-0.55R` to `-1.86R`) because mean-reversion entries intentionally sit near extremes before snapping back to `1.0× ATR` TP — validating strict bracket-and-24h-expiry discipline.

### 4.2 Live MT5 Account Status (`2026-11-18` – `2026-12-14`)
- `1` closed trade (`2026-12-10` Long SL `-1.0R`, `-$513.06`); sample too small (`n = 1`) for statistical revision.
