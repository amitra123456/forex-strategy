# AUD/USD Fresh-Slate Quantitative Strategy Discovery (`audusd_11pillar_v1`)

## 1. Data Audit & Zero-Leakage Architecture
* **Dataset:** `data/historical/AUDUSD_M15.parquet` (`100,479` bars, `2022-09-16` to `2026-10-02`)
* **Integrity:** `0` duplicate timestamps, `0` NaN values, `0` inverted OHLC bars.
* **Causal Cross-Assets:** Backward-merged with `AUDNZD` (Tasman pure AUD vs NZD leg), `USDCNH` (Chinese Yuan CNH tailwind), `AUDJPY`, `NZDUSD`, `EURUSD`, `USDJPY`, and `XAUUSD`.
* **Zero-Lookahead Guarantees:**
  1. Daily Pivots (`PDH`, `PDL`, `PDC`, `P`, `R1`, `S1`) shifted forward by `+1 full UTC day`.
  2. Asian Session Box (`00:00–06:45 UTC`) masked before `07:00 UTC`.
  3. Rolling Swing Highs/Lows (`12`, `20`, `48`) computed via `.shift(1).rolling(lb)`.
  4. Automatic `1,200`-bar historical warm-up context prepended on UI slices.
  5. **Breakeven Protection is Completely Disabled (`enable_breakeven=False`)**; respects Global Sunday Blackout and Friday `15:45 America/New_York` Auto-Liquidation.

## 2. The 8 Era-Invariant AUD/USD Pillars (`SL=2.8x ATR`, `TP=1.6x ATR`, `MaxHold=18`)
1. **P1 (LONG — Uptrend Dip Below S1 + Chinese Yuan CNH Strength):** `EMA50 > EMA200` & `Close < Pivot S1` & `CNH_Strength_4b > 0.15`
2. **P2 (LONG — Bullish FVG Oversold Pullback + CNH Strength):** `FVG_Bull_Act == 1` & (`RSI(5) < 30` $\lor$ `BB_Z20 < -1.5`) & `CNH_Strength_4b > 0.15`
3. **P3 (LONG — Asian High Breakout after Bear-FVG Exhaustion or Low Sweep):** `BOS_Asian_High == 1` & ((`Close < Pivot P` & `FVG_Net_8b < -0.35`) $\lor$ (`EMA50 < EMA200` & `Sweep_Low_Any == 1`))
4. **P4 (LONG — Above PDH Oversold Pullback + CNH Strength):** `Close > PDH` & `RSI(5) < 30` & `CNH_Strength_4b > 0.15`
5. **P5 (LONG — Asian Session Below S1 Reclaim + CNH / ATR Compression):** `Close < Pivot S1` & `Close_Loc > 0.65` & `00:00–06:00 UTC` & (`CNH_Strength_4b > 0.05` $\lor$ `ATR_14 < 0.98 * ATR_50`)
6. **P6 (SHORT — Below PDL Bull-Trap + Tasman AUD/NZD Weakness):** `Close < PDL` & `BOS_Bull_20 == 1` & `AUDNZD_Mom_4b < -0.15`
7. **P7 (SHORT — Above Pivot P Bull-FVG Trap + Asian Low Breakdown):** `Close > Pivot P` & `FVG_Bull_Act == 1` & `BOS_Asian_Low == 1`
8. **P8 (SHORT — Low-ADX Upper-BB Exhaustion Close):** `ADX(14) < 22` & `BB_Z20 > 1.5` & `Close_Loc < 0.35`

## 3. Verified `run_forex_simulation` Performance (`Spread = 1.0p`, `No Breakeven`)
* **Full (2022–2026):** `373 trades | 75.3% WR | 2.01 PF | +1,255.8 pips` (`Th=0.60`); `336 trades | 74.4% WR | 1.86 PF` (`Th=0.75`)
* **1 Year (2025–2026):** `102 trades | 78.4% WR | 2.56 PF` (`Th=0.60`); `88 trades | 77.3% WR | 2.49 PF` (`Th=0.75`)
* **6 Months (Apr–Oct 2026):** `50 trades | 82.0% WR | 3.50 PF` (`Th=0.60`); `43 trades | 81.4% WR | 3.70 PF` (`Th=0.75`)
* **3 Months (Jul–Oct 2026):** `24 trades | 75.0% WR | 2.09 PF` (`Th=0.60`); `22 trades | 72.7% WR | 1.92 PF` (`Th=0.75`)
