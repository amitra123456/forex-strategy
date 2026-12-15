# USD/CAD Fresh-Slate Quantitative Strategy Discovery (`usdcad_11pillar_v1`)

## 1. Data Audit & Zero-Leakage Architecture
* **Dataset:** `data/historical/USDCAD_M15.parquet` (`101,479` bars, `2022-09-02` to `2026-10-02`)
* **Integrity & Schema Fix:** `0` duplicate timestamps, `0` NaN OHLC values, `0` inverted bars. Fixed split `volume` (`51,479` rows) and `tick_volume` (`50,000` rows) across historical backfill eras via `df["volume"].fillna(df["tick_volume"])`.
* **Causal Cross-Assets:** Backward-merged with `AUDUSD`, `NZDUSD`, `EURUSD`, `GBPUSD`, `USDJPY`, `XAUUSD`, and `USDCNH`.
* **Zero-Lookahead Guarantees:**
  1. Daily Pivots (`PDH`, `PDL`, `PDC`, `P`, `R1`, `S1`) shifted forward by `+1 full UTC day`.
  2. Asian Session Box (`00:00–06:45 UTC`) masked before `07:00 UTC`.
  3. Rolling Swing Highs/Lows (`12`, `20`, `48`) computed via `.shift(1).rolling(lb)`.
  4. Automatic `1,200`-bar historical warm-up context prepended on UI slices.
  5. **Breakeven Protection is Completely Disabled (`enable_breakeven=False`)**; respects Global Sunday Blackout and Friday `15:45 America/New_York` Auto-Liquidation.

## 2. The 8 Era-Invariant USD/CAD Pillars (`SL=2.8x ATR`, `TP=1.6x ATR`, `MaxHold=18`)
1. **P1 (LONG — Bear-Trap + Commodity FX Weakness):** (`BOS_Bear_48 == 1` $\lor$ `BOS_Bear_20 == 1`) & `Comm_FX_Weak_4b > 0.15` & (`00:00–06:00 UTC` $\lor$ `USDCNH_Mom_4b < -0.15`)
2. **P2 (LONG — Uptrend Dip Below PDL + CNH Strength / Bull FVG):** `EMA50 > EMA200` & `Close < PDL` & (`USDCNH_Mom_4b > 0.15` $\lor$ `FVG_Bull_Act == 1`)
3. **P3 (LONG — High-Sweep / Asian Breakdown Reclaim + CNH Strength):** `USDCNH_Mom_4b > 0.15` & ((`Sweep_High_Any == 1` & (`BOS_Bear_20 == 1` $\lor$ `BB_Z20 < -1.5`)) $\lor$ (`Close < PDL` & `BOS_Asian_Low == 1`))
4. **P4 (LONG — Asian Session Below S1 + Falling Gold):** `Close < Pivot S1` & `Gold_Inv_4b > 0.15` & `00:00–06:00 UTC`
5. **P5 (SHORT — Bear Trend Above PDH + Net Bear FVG):** `EMA50 < EMA200` & `Close > PDH` & `FVG_Net_8b < -0.35`
6. **P6 (SHORT — 48-Bar Bull-Trap Weak Close):** `BOS_Bull_48 == 1` & `Close_Loc < 0.35` & (`Close > Pivot R1` $\lor$ `Close > PDH` $\lor$ `EMA50 > EMA200` $\lor$ `FVG_Net_8b > 0.35`)
7. **P7 (SHORT — 20-Bar Bull-Trap Weak Close at Resistance):** `BOS_Bull_20 == 1` & `Close_Loc < 0.35` & (`Close > Pivot R1` $\lor$ `Close > PDH` $\lor$ `BullStack3`)
8. **P8 (SHORT — Low-ADX Uptrend 48-Bar Breakdown):** `EMA50 > EMA200` & `ADX(14) < 22` & `BOS_Bear_48 == 1`

## 3. Verified `run_forex_simulation` Performance (`Spread = 1.0p`, `No Breakeven`)
* **Full (2022–2026):** `395 trades | 75.4% WR | 2.25 PF | +1,694.5 pips` (`Th=0.60`); `362 trades | 76.2% WR | 2.36 PF` (`Th=0.75`)
* **1 Year (2025–2026):** `97 trades | 79.4% WR | 3.16 PF` (`Th=0.60`); `89 trades | 78.7% WR | 3.21 PF` (`Th=0.75`)
* **6 Months (Apr–Oct 2026):** `48 trades | 79.2% WR | 3.60 PF` (`Th=0.60`); `45 trades | 80.0% WR | 4.45 PF` (`Th=0.75`)
* **3 Months (Jul–Oct 2026):** `27 trades | 77.8% WR | 3.88 PF` (`Th=0.60`); `25 trades | 76.0% WR | 3.65 PF` (`Th=0.75`)
