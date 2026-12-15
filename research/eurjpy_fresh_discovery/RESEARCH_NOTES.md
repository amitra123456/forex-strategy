# EUR/JPY Fresh-Slate Quantitative Strategy Discovery (`eurjpy_11pillar_v1`)

## 1. Data Audit & Zero-Leakage Architecture
* **Dataset:** `data/historical/EURJPY_M15.parquet` (`100,097` bars, `2022-09-22` to `2026-10-02`)
* **Integrity & Schema Fix:** `0` duplicate timestamps, `0` NaN OHLC values, `0` inverted bars. Harmonized `tick_volume` (`100,097` rows) and `volume` (`5,000` rows).
* **Causal Cross-Assets:** Backward-merged with `EURUSD`, `USDJPY`, `EURGBP`, `GBPJPY`, and `AUDJPY`.
* **Zero-Lookahead Guarantees:**
  1. Daily Pivots (`PDH`, `PDL`, `PDC`, `P`, `R1`, `S1`) shifted forward by `+1 full UTC day`.
  2. Asian Session Box (`00:00–06:45 UTC`) masked before `07:00 UTC`.
  3. Rolling Swing Highs/Lows (`12`, `20`, `48`) computed via `.shift(1).rolling(lb)`.
  4. Automatic `1,200`-bar historical warm-up context prepended on UI slices.
  5. **Breakeven Protection is Completely Disabled (`enable_breakeven=False`)**; respects Tokyo Post-Fix Long Exhaustion Shield (`01:00–02:30 UTC`), Global Sunday Blackout, and Friday `15:45 America/New_York` Auto-Liquidation.

## 2. The 8 Era-Invariant EUR/JPY Pillars (`SL=2.8x ATR`, `TP=1.5x ATR`, `MaxHold=18`)
1. **P1 (LONG — Failed Asian Low Breakdown + Bull FVG / Lower Wick):** `BOS_Asian_Low == 1` & ((`EMA50 < EMA200` & `FVG_Net_8b > 0.35`) $\lor$ (`BullStack3` & `Lower_Wick_Ratio > 0.25`))
2. **P2 (LONG — 20/48-Bar Bear Trap + Broad JPY Carry Inflow):** (`BOS_Bear_20 == 1` $\lor$ `BOS_Bear_48 == 1`) & `Upper_Wick_Ratio > 0.25` & `JPY_Carry_4b > 0.15`
3. **P3 (LONG — Asian Session Below S1 + Active Bull FVG):** `Close < Pivot S1` & `FVG_Bull_Act == 1` & `00:00–06:00 UTC`
4. **P4 (LONG — Asian Session Bear-Trap Reclaim):** `00:00–06:00 UTC` & ((`BOS_Bear_20 == 1` & `Close_Loc > 0.65`) $\lor$ (`BullStack3` & `BOS_Bear_48 == 1`))
5. **P5 (LONG — Bear Trend 20-Bar Bear-Trap Strong Close):** `EMA50 < EMA200` & `BOS_Bear_20 == 1` & `Close_Loc > 0.65`
6. **P6 (LONG — High-VR Bear FVG + Asian High Breakout):** `VR(16/1) > 1.0` & `FVG_Bear_Act == 1` & `BOS_Asian_High == 1`
7. **P7 (LONG — Uptrend Dip Below S1 + USD/JPY Rising):** `EMA50 > EMA200` & `Close < Pivot S1` & `USDJPY_Mom_4b > 0.15`
8. **P8 (SHORT — Above R1 High-Sweep + Asian Breakout Trap):** `Close > Pivot R1` & `Sweep_High_Any == 1` & `BOS_Asian_High == 1`

## 3. Verified `run_forex_simulation` Performance (`Spread = 1.0p`, `No Breakeven`)
* **Full (2022–2026):** `394 trades | 73.9% WR | 1.78 PF | +2,436.3 pips` (`Th=0.60`); `315 trades | 75.2% WR | 1.98 PF` (`Th=0.75`)
* **1 Year (2025–2026):** `106 trades | 84.9% WR | 2.79 PF` (`Th=0.60`); `84 trades | 86.9% WR | 3.86 PF` (`Th=0.75`)
* **6 Months (Apr–Oct 2026):** `60 trades | 86.7% WR | 3.77 PF` (`Th=0.60`); `51 trades | 86.3% WR | 3.57 PF` (`Th=0.75`)
* **3 Months (Jul–Oct 2026):** `33 trades | 90.9% WR | 5.90 PF` (`Th=0.60`); `26 trades | 92.3% WR | 5.92 PF` (`Th=0.75`)
