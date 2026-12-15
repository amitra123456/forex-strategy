# Strategy 07: GLD 50-MA Vol-Targeted Trend + Parabolic Extreme Exit Engine

- **Magic Number:** `777890`
- **Engine Family:** `GLD_50MA_TREND` *(registered in `bot_manager.py` above `m % 100 == 90` to prevent collision with legacy `VACUUM`)*
- **Production Script:** [`trading/gld_50ma_trend_bot.py`](../../trading/gld_50ma_trend_bot.py)
- **Research & Unit Tests:** [`research/gld_50ma_trend/`](../../research/gld_50ma_trend/)
- **Status:** **ACTIVE (Currently `IDLE_BEAR_CASH` — Waiting for `EMA10 > SMA50`)**

---

## 1. Strategy Thesis
Gold (`GLD`) exhibits clean, macro-driven medium-term trends anchored around its **50-day Simple Moving Average**. However, holding gold blindly through every parabolic surge suffers severe givebacks when stretched rallies snap back, while trading spot `XAUUSD` long over multi-week horizons incurs heavy overnight swap (`-$12.60/lot/night` on MT5).

Using **`GLD` (SPDR Gold Shares ETF, `0.0` MT5 swap)** with Variant **`A2`**:
1. Stay **long and vol-targeted** when `EMA(10) > SMA(50)`.
2. **Bank parabolic blow-offs automatically** whenever `Close >= +25%` above `SMA(200)`.
3. Wait out the inevitable cooling-off period until gold **pulls back to the 50-day SMA and rebounds bullishly** before re-entering.
4. Stay 100% cash whenever `EMA(10) <= SMA(50)`.

---

## 2. Exact Signal State Machine (Strictly Causal Completed D1 Bars)

Computed on weekday completed D1 candles (`fetch_candles("GLD", TIMEFRAME_D1, count=260, completed_only=True)`):
- `EMA(10)`, `SMA(50)`, `SMA(200)`
- `D1 ATR(14)` (`SMA(TR, 14)`)
- `Vol20` = 20-day realized annualized volatility `std(pct_change, 20) * sqrt(252)`
- `Dist200%` = `(Close / SMA(200) - 1.0) * 100.0`

**State Transitions:**
1. **Bear / Flat Regime (`EMA(10) <= SMA(50)`):**
   - Target weight = `0.0`, `wait_for_50ma_rebound = False`, `touched_50ma = False` (`IDLE_BEAR_CASH`).
2. **Parabolic Blow-Off Exit (`EMA(10) > SMA(50)` and `Dist200% >= +25.0%`):**
   - Exits to `0.0` weight, sets `wait_for_50ma_rebound = True`, `touched_50ma = False` (`WAITING_50MA_REBOUND`).
3. **50-MA Pullback Rebound Gate (while `wait_for_50ma_rebound == True` and `EMA(10) > SMA(50)`):**
   - Marks `touched_50ma = True` if `Low <= SMA(50) + 0.25 × D1 ATR(14)`.
   - Re-enters (`target_raw = 1.0`, `wait_for_50ma_rebound = False`) only when `touched_50ma` is `True` **AND** `Close > SMA(50)` **AND** `Close > Open`.
4. **Normal Bull Regime (`EMA(10) > SMA(50)` and not waiting for rebound):**
   - `target_raw = 1.0` (`BULL_ACTIVE`).

---

## 3. Sizing, Execution Window, & Permanent Risk Controls

- **Volatility Target & Sleeve Cap:**
  $$\text{target\_weight} = \min\left(1.0,\ \frac{0.12}{\max(\text{Vol20},\ 0.06)}\right)$$
  $$\text{target\_shares} = \left\lfloor \frac{\text{equity} \times 0.15 \times \text{target\_weight}}{\text{ask}} \right\rfloor$$
  The **`15.0%` equity cap** guarantees `GLD (<=15%) + BOXX (<=25%) <= 40%`, never triggering `BOXX`'s `42%` automatic margin release threshold on its own.
- **US RTH Execution Window:** Enters Mon–Fri **`09:45–15:30 America/New_York`** (avoids opening-bell ETF spreads and Friday pre-liquidation cutoff); max spread guard `$0.06/sh`. Same-day re-entry cooldown prevents intraday SL whipsaws.
- **Emergency Hard Stop-Loss:** `entry_ask - 4.0 × D1 ATR(14)`, `TP = 0.0`, **breakeven protection PERMANENTLY DISABLED BY DESIGN**.
- **Mandatory Weekend Flat:** Closes all `GLD` positions every Friday at **`15:45 America/New_York`** (and re-enters Monday `09:45 NY` at freshly vol-targeted share size if signal remains active).

---

## 4. Audited 15-Year M15 & 19-Year D1 Performance

Evaluated with `6/6` gates `PASS -> GO` on 19Y D1 + 15Y exact M15 (`GLD_M15.parquet`, `09:45 NY -> Friday 15:45 NY`, `2 bps` cost):
- **M15 Development:** `+3.44%/yr`, `Sharpe = +0.50`, `MaxDD = -12.3%`
- **M15 Sealed Holdout:** **`+11.62%/yr`**, **`Sharpe = +1.38`**, **`MaxDD = -8.2%`**
- **Combined w/ `BOXX` Holdout:** **`+14.49%/yr`**, **`Sharpe = +1.69`**, **`MaxDD = -6.1%`**
- **Portfolio Diversification:** Daily return correlation with `XAUUSD CROSS_80H` is only **`+0.055`** (`5.7%` simultaneous overlap).
- **Test Suite:** `9/9` passing across [`test_gld_50ma_trend.py`](../../research/gld_50ma_trend/test_gld_50ma_trend.py) and [`test_gld_bot_prod.py`](../../research/gld_50ma_trend/test_gld_bot_prod.py).
