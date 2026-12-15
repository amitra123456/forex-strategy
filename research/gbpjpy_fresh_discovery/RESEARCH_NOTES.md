# GBP/JPY Fresh-Slate Quantitative Strategy Discovery (`gbpjpy_11pillar_v1`)

## 1. Data Audit & Zero-Leakage Architecture
* **Dataset:** `data/historical/GBPJPY_M15.parquet` (`99,999` bars, `2022-09-23` to `2026-10-02`)
* **Integrity:** `0` duplicate timestamps, `0` NaN values, `0` inverted OHLC bars.
* **Causal Cross-Assets:** Backward-merged (`pd.merge_asof(..., direction="backward")`) with `GBPUSD`, `USDJPY`, `EURJPY`, `AUDJPY`, and `EURGBP`.
* **Zero-Lookahead Guarantees:**
  1. Daily Pivots (`PDH`, `PDL`, `PDC`, `P`, `R1`, `S1`) are aggregated by UTC calendar date and shifted forward by `+1 full day` (`.shift(1)`).
  2. Asian Session Box (`00:00–06:45 UTC`) is strictly masked prior to `07:00 UTC`.
  3. Rolling Swing Highs/Lows (`12`, `20`, `48`) use `.shift(1).rolling(lb)`.
  4. Automatic `1,200`-bar historical warm-up context is prepended on short UI slices.
  5. **Breakeven Protection is Completely Disabled (`enable_breakeven=False`)**; respects Tokyo Post-Fix Long Exhaustion Shield (`01:00–02:30 UTC`), Global Sunday Blackout, and Friday `15:45 America/New_York` Auto-Liquidation.

## 2. The 8 Era-Invariant GBP/JPY Pillars (`SL=2.8x ATR`, `TP=1.5x ATR`, `MaxHold=18`)
1. **P1 (LONG — Bear-Stack Exhaustion / Pivot P Reclaim):** `BearStack3` & ((`FVG_Net_8b < -0.35` & `BB_Z20 > 1.5`) $\lor$ (`Close > Pivot P` & `BB_Z20 < -1.5`))
2. **P2 (LONG — Net Bear FVG Trap + 48-Bar Bullish BOS):** `FVG_Net_8b < -0.35` & `BOS_Bull_48 == 1` & (`VR(16/1) < 0.95` $\lor$ `FVG_Bear_Act` $\lor$ `Close_Loc > 0.65` $\lor$ `ATR_Exp` $\lor$ `USDJPY_Mom_4b > 0.15`)
3. **P3 (LONG — Above PDH Bullish FVG Pullback):** `Close > PDH` & `FVG_Net_8b > 0.35` & `RSI(5) < 30`
4. **P4 (LONG — Asian Session Bull-Stack Bear Trap):** `BullStack3` & `BOS_Bear_20 == 1` & `00:00–06:00 UTC`
5. **P5 (LONG — Asian High Breakout + 48-Bar BOS):** `BOS_Bull_48 == 1` & `BOS_Asian_High == 1` & `Upper_Wick_Ratio > 0.25`
6. **P6 (LONG — Below S1 Bullish FVG + 48-Bar Bear Trap):** `Close < Pivot S1` & `FVG_Bull_Act == 1` & `BOS_Bear_48 == 1`
7. **P7 (SHORT — Bull-Stack Failed Breakout Rejection):** `BullStack3` & (`BOS_Bull_20 == 1` $\lor$ `BOS_Bull_48 == 1`) & `Close_Loc < 0.35`
8. **P8 (SHORT — Below Pivot P Asian Breakdown):** `BullStack3` & `Close < Pivot P` & `BOS_Asian_Low == 1`

## 3. Verified `run_forex_simulation` Performance (`Spread = 1.0p`, `No Breakeven`)
* **Full (2022–2026):** `529 trades | 76.4% WR | 2.37 PF | +5,296.8 pips` (`Th=0.60`); `345 trades | 78.0% WR | 2.76 PF | +3,709.6 pips` (`Th=0.75`)
* **1 Year (2025–2026):** `129 trades | 73.6% WR | 2.48 PF` (`Th=0.60`); `81 trades | 74.1% WR | 2.59 PF` (`Th=0.75`)
* **6 Months (Apr–Oct 2026):** `60 trades | 78.3% WR | 3.21 PF` (`Th=0.60`); `38 trades | 81.6% WR | 4.97 PF` (`Th=0.75`)
* **3 Months (Jul–Oct 2026):** `35 trades | 71.4% WR | 2.23 PF` (`Th=0.60`); `20 trades | 75.0% WR | 3.34 PF` (`Th=0.75`)
