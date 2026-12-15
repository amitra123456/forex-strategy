# Strategy 05: CHFJPY Daily Long-Only Structural Trend Engine

- **Magic Number:** `777875`
- **Engine Family:** `CHFJPY_D1_TREND`
- **Production Script:** [`trading/chfjpy_d1_trend_bot.py`](../../trading/chfjpy_d1_trend_bot.py)
- **Status:** **ACTIVE (Currently Scanning — Long-Only)**

---

## 1. Strategy Thesis
Across a 19-year daily audit of `CHFJPY`, secular Swiss Franc strength paired with Bank of Japan yield-curve suppression created persistent asymmetric carry/trend convexity: **Longs achieved `PF = 1.62–1.65`**, whereas **Shorts lost systematically (`PF = 0.61`)**. Furthermore, breakouts emerging *before* a trend matures (`ADX(14) < 35`) capture the bulk of directional expansion while avoiding late-stage exhausted blow-offs.

Shorts are **permanently disabled by design**.

---

## 2. Exact Entry Signals

Evaluated once per newly completed D1 bar (`fetch_candles("CHFJPY", TIMEFRAME_D1, count=260, completed_only=True)`):
1. **20-Day High Breakout:** `close[t] > max(high[t-20 : t-1])` (`DONCHIAN_N = 20`).
2. **Secular Bull Trend Alignment:** `close[t] > EMA(50)[t]` **AND** `EMA(50)[t] > EMA(200)[t]`.
3. **Non-Exhaustion Gate:** `ADX(14)[t] < 35.0` (Wilder directional movement).
4. **Market & Desk Guards:** Checked against `is_market_open("CHFJPY", now_utc)` (excludes Sunday `< 00:00 UTC`, daily `16:45–19:00 NY` rollover, and Friday after `15:45 NY`) and `send_guarded_entry_order`.

---

## 3. Sizing, Stops, & Trail Management

- **Risk Sizing:** **`0.50%` of account equity** per trade (`RISK_PCT_PER_TRADE = 0.005`), computed from `SL_dist = 3.0 × D1 ATR(14)`.
- **Initial Stop-Loss & Target:**
  - Initial SL: **`3.0 × D1 ATR(14)`**
  - Take-Profit: **`0.0` (Uncapped trend runner)**
- **Continuous Chandelier Trailing Stop:**
  - Tracks running highest `bid` (`best_p`) and `atr_entry` persistently in `trading/chfjpy_d1_state.json`.
  - Ratchets SL upward strictly monotonically (`new_sl > sl + 3*point` and `< bid - 5*point`) at **`best_p - 5.0 × D1_ATR(14)_entry`**.
- **Breakeven Protection:** **PERMANENTLY DISABLED BY DESIGN.**
- **Time / Weekend Exits:**
  - Hard Time Expiry: **`40` D1 bars / `56` calendar days** (`MAX_HOLD_CALENDAR_DAYS = 56`).
  - **Mandatory Friday `15:45 America/New_York` Auto-Liquidation** closes any open position cleanly ahead of weekend gap risk.

---

## 4. Verification & Current Live Status

- **OOS Audit (`2022–2026`, `n = 18` D1 Trades):** `50.0%` WR, Mean **`+0.402R/trade`**, `Mid-Trade AUC = 0.8258`.
- **Live Status (`2026-12-15`):** Correctly `SCANNING` in cash with zero forced trades (`Close < EMA50 < EMA200` and below `Hi20`).
