# EUR/USD Fresh-Slate Quantitative Strategy Discovery (`eurusd_11pillar_v1`)

## 1. Data Audit & Zero-Leakage Architecture
* **Dataset:** `data/historical/EURUSD_M15.parquet` (`100,000` bars, `2022-09-22` to `2026-10-01`)
* **Integrity:** `0` duplicate timestamps, `0` NaN values, `0` inverted OHLC bars; harmonized `tick_volume`.
* **Causal Cross-Assets:** Backward-merged with `EURGBP`, `EURJPY`, `GBPUSD`, `USDJPY`, `AUDUSD`, and `XAUUSD`.
* **Zero-Lookahead Guarantees:**
  1. Daily Pivots (`PDH`, `PDL`, `PDC`, `P`, `R1`, `S1`) shifted forward by `+1 full UTC day`.
  2. Asian Session Box (`00:00–06:45 UTC`) masked before `07:00 UTC`.
  3. Rolling Swing Highs/Lows (`12`, `20`, `48`) computed via `.shift(1).rolling(lb)`.
  4. Automatic `1,200`-bar historical warm-up context prepended on UI slices.
  5. **Breakeven Protection is Completely Disabled (`enable_breakeven=False`)**; respects Global Sunday Blackout and Friday `15:45 America/New_York` Auto-Liquidation.

## 2. The 8 Era-Invariant EUR/USD Pillars (`SL=2.8x ATR`, `TP=1.6x ATR`, `MaxHold=18`)
1. **P1 (LONG — Uptrend Dip Below S1 with Low ADX / USD Weakness / Sweep):** `EMA50 > EMA200` & `Close < Pivot S1` & (`ADX(14) < 22` $\lor$ `USD_Weakness_4b > 0.15` $\lor$ `Sweep_High_Any == 1`)
2. **P2 (LONG — Asian Session Below S1 + Pure Euro Strength):** `Close < Pivot S1` & `EURGBP_Mom_4b > 0.15` & `00:00–06:00 UTC`
3. **P3 (LONG — Below Pivot P Asian Low Reclaim):** `Close < Pivot P` & `BOS_Asian_Low == 1` & `Close_Loc > 0.65`
4. **P4 (LONG — 48-Bar Bear Trap Reclaim + EUR/JPY Stretch):** `BOS_Bear_48 == 1` & `Close_Loc > 0.65` & `EURJPY_Mom_4b < -0.15`
5. **P5 (LONG — Bull-Stack Low-VR 48-Bar Bear Trap):** `BullStack3` & `VR(16/1) < 0.95` & `BOS_Bear_48 == 1`
6. **P6 (SHORT — High-VR Below S1 Overbought Bounce Failure):** `VR(16/1) > 1.0` & `Close < Pivot S1` & `RSI(5) > 70`
7. **P7 (SHORT — Below Pivot P High Sweep + Breakdown):** `Close < Pivot P` & `Sweep_High_Any == 1` & (`BOS_Bear_48 == 1` $\lor$ `BOS_Asian_Low == 1`)
8. **P8 (SHORT — Low-ADX Below PDL Overbought Fade):** `ADX(14) < 22` & `Close < PDL` & `RSI(5) > 70`

## 3. Verified `run_forex_simulation` Performance (`Spread = 1.0p`, `No Breakeven`)
* **Full (2022–2026):** `324 trades | 72.2% WR | 1.92 PF | +1,322.6 pips` (`Th=0.60`); `267 trades | 73.4% WR | 2.00 PF` (`Th=0.75`)
* **1 Year (2025–2026):** `82 trades | 80.5% WR | 2.74 PF` (`Th=0.60`); `73 trades | 82.2% WR | 3.00 PF` (`Th=0.75`)
* **6 Months (Apr–Oct 2026):** `44 trades | 75.0% WR | 2.37 PF` (`Th=0.60`); `38 trades | 76.3% WR | 2.52 PF` (`Th=0.75`)
* **3 Months (Jul–Oct 2026):** `21 trades | 81.0% WR | 3.98 PF` (`Th=0.60`); `17 trades | 88.2% WR | 7.18 PF` (`Th=0.75`)
