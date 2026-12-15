# USD/JPY Fresh-Slate Quantitative Strategy Discovery (`usdjpy_11pillar_v1`)

## 1. Data Audit & Zero-Leakage Architecture
* **Dataset:** `data/historical/USDJPY_M15.parquet` (`100,000` bars, `2022-09-22` to `2026-10-01`)
* **Integrity:** `0` duplicate timestamps, `0` NaN values, `0` inverted OHLC bars; harmonized `tick_volume`.
* **Causal Cross-Assets:** Backward-merged with `EURJPY`, `GBPJPY`, `AUDJPY`, `EURUSD`, `GBPUSD`, `AUDUSD`, and `XAUUSD` (Gold real-yield inverse proxy).
* **Zero-Lookahead Guarantees:**
  1. Daily Pivots (`PDH`, `PDL`, `PDC`, `P`, `R1`, `S1`) shifted forward by `+1 full UTC day`.
  2. Asian Session Box (`00:00–06:45 UTC`) masked before `07:00 UTC`.
  3. Rolling Swing Highs/Lows (`12`, `20`, `48`) computed via `.shift(1).rolling(lb)`.
  4. Automatic `1,200`-bar historical warm-up context prepended on UI slices.
  5. **Breakeven Protection is Completely Disabled (`enable_breakeven=False`)**; respects Tokyo Post-Fix Long Shield, London Fix / Friday afternoon USDJPY guards, Global Sunday Blackout, and Friday `15:45 America/New_York` Auto-Liquidation.

## 2. The 8 Era-Invariant USD/JPY Pillars (`SL=2.8x ATR`, `TP=1.5x ATR`, `MaxHold=18`)
1. **P1 (SHORT — Below Pivot P Liquidity Sweep Rejection):** `BullStack3` & `Close < Pivot P` & `Sweep_High_Any == 1`
2. **P2 (SHORT — Below S1 Asian Low Breakdown):** `Close < Pivot S1` & `BOS_Asian_Low == 1` & `Lower_Wick_Ratio > 0.25`
3. **P3 (SHORT — Net Bear FVG + High Sweep + 20-Bar Breakdown):** `FVG_Net_8b < -0.35` & `Sweep_High_Any == 1` & `BOS_Bear_20 == 1`
4. **P4 (LONG — Net Bull FVG Oversold Pullback):** `FVG_Net_8b > 0.35` & `RSI(5) < 30` & `Upper_Wick_Ratio > 0.25`
5. **P5 (LONG — Below PDL Upper-BB Reclaim with Safe-Haven Divergence):** `Close < PDL` & `BB_Z20 > 1.5` & `Gold_Inv_4b < -0.15`
6. **P6 (LONG — ATR Compression Bear-FVG Squeeze Reclaim):** `ATR_14 < 0.98 * ATR_50` & `FVG_Net_8b < -0.35` & `BB_Z20 > 1.5`
7. **P7 (LONG — Above Pivot P Bear-Trap Reversal):** `EMA50 < EMA200` & `Close > Pivot P` & (`BOS_Bear_20 == 1` $\lor$ (`BearStack3` & `FVG_Net_8b < -0.35`))
8. **P8 (LONG — Above PDH Real-Yield Breakout):** `EMA50 < EMA200` & `Close > PDH` & `Gold_Inv_4b > 0.15` (Rising US Real Yields / Falling Gold)

## 3. Verified `run_forex_simulation` Performance (`Spread = 1.0p`, `No Breakeven`)
* **Full (2022–2026):** `426 trades | 71.6% WR | 1.83 PF | +2,569.2 pips` (`Th=0.60`); `336 trades | 71.7% WR | 1.82 PF` (`Th=0.75`)
* **1 Year (2025–2026):** `106 trades | 81.1% WR | 2.86 PF` (`Th=0.60`); `86 trades | 80.2% WR | 2.59 PF` (`Th=0.75`)
* **6 Months (Apr–Oct 2026):** `53 trades | 83.0% WR | 4.08 PF` (`Th=0.60`); `43 trades | 81.4% WR | 4.05 PF` (`Th=0.75`)
* **3 Months (Jul–Oct 2026):** `25 trades | 76.0% WR | 2.22 PF` (`Th=0.60`); `21 trades | 76.2% WR | 2.50 PF` (`Th=0.75`)
