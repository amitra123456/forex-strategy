# Strategy Specification: EUR/USD SM Dual-Engine Portfolio Champion

**Strategy Name:** `EURUSD_SM_Dual_Engine_Portfolio_Champion`  
**Status:** `APPROVED_RESEARCH_CHAMPION` (STRICT RESEARCH ONLY)  
**Governance Certification:** Zero Data Leakage (500-Bar Embargo Certified) | Breakeven Protection **Permanently Disabled by Design**  
**Asset / Horizon:** EUR/USD | 15-Minute Candles (M15)  
**Persisted Location:** [`research/features/eurusd_sm_dual_engine_portfolio_champion.json`](file:///c:/Users/amitr/OneDrive/Documents/ANT_FOREX/research/features/eurusd_sm_dual_engine_portfolio_champion.json)

---

## 1. Executive Summary & Production Status

This strategy unifies two complementary, non-correlated trading engines driven by the retrained and feature-pruned **SM1 (Swing Alpha Engine)** and **SM3 (Swing Expansion Gate)** models:
1. **Engine 1 (`T3_Trend_Sweep`)**: Captures institutional liquidity grabs (sweeps) aligned with multi-day macro trends.
2. **Engine 2 (`T4_MTF_Pullback_Turn`)**: Captures high-momentum multi-timeframe inflection turns out of shallow H1 pullbacks (Combo 2).

> [!IMPORTANT]
> **Strict Governance Compliance**: This strategy is persisted **strictly in research**. No live production models, configurations (`trading/dual_config.json`), or database parameters (`data/forex_params.db`) were modified.

---

## 2. Quantitative Rules & Parameters

```mermaid
flowchart TD
    subgraph MacroConcordance ["Macro Timeframe State"]
        D1["D1 Stationary Model (P >= 0.50)"]
        H4["H4 Stationary Model (P >= 0.50)"]
        H1["H1 Stationary Model (P < 0.50 Pullback)"]
    end

    subgraph Triggers ["Dual Structural Triggers"]
        E1["Engine 1: T3 M15 Trend Sweep\n(Sweep of 20-bar High/Low)"]
        E2["Engine 2: T4 MTF Turn (Combo 2)\nM15 flips Bullish out of H1 Dip"]
    end

    subgraph DefenseAndGates ["Validation & Model Gating"]
        CandleCheck{"Candlestick Rejection Check\nClose > Open & loc >= 0.50?"}
        SM1Check{"SM1 Alpha Gate\nP(SM1) >= 0.42?"}
        SM3Check{"SM3 Expansion Gate\nP(SM3) >= 0.41?"}
    end

    subgraph Execution ["Execution Engine"]
        Order["Market Order: Next Bar Open + 1.2 Pip Buffer"]
        Risk["SL: 2.2x ATR | TP: 3.2x ATR\nMax Hold: 40 Bars (10h)\nBreakeven: DISABLED"]
    end

    D1 & H4 --> E1
    D1 & H4 & H1 --> E2
    E1 --> CandleCheck
    CandleCheck --> SM1Check
    SM1Check --> SM3Check
    E2 --> SM3Check
    SM3Check --> Order
    Order --> Risk
```

### Risk & Geometric Parameters
- **Stop-Loss (SL)**: $2.2 \times \text{ATR}_{14}$ (Dynamic 14-bar M15 ATR)
- **Take-Profit (TP)**: $3.2 \times \text{ATR}_{14}$
- **Payout Ratio**: $1.4545$ (1 : 1.4545)
- **Max Hold Horizon**: 40 bars (10.0 hours). If neither boundary is hit, exit at market close of bar 40.
- **Breakeven Protection**: **PERMANENTLY DISABLED BY DESIGN** (`GEMINI.md`).
- **Execution Buffer**: Entry executed at next candle Open $+ 1.2$ pips spread cost.

---

### Engine 1: `T3_Trend_Sweep` Logic
1. **Macro Concordance**:
   - Long: $P(\text{D1 Bull}) \ge 0.50$ AND $P(\text{H4 Bull}) \ge 0.50$
   - Short: $P(\text{D1 Bull}) < 0.50$ AND $P(\text{H4 Bull}) < 0.50$
2. **Candlestick Sweep**:
   - Long: $\text{Low} < \min(\text{Low}_{t-20 \dots t-1})$ AND $\text{Close} > \min(\text{Low}_{t-20 \dots t-1})$
   - Short: $\text{High} > \max(\text{High}_{t-20 \dots t-1})$ AND $\text{Close} < \max(\text{High}_{t-20 \dots t-1})$
3. **Candle Anatomy Defense**:
   - Long: $\text{Close} > \text{Open}$ AND $(\text{Close} - \text{Low})/(\text{High} - \text{Low}) \ge 0.50$
   - Short: $\text{Close} < \text{Open}$ AND $(\text{Close} - \text{Low})/(\text{High} - \text{Low}) \le 0.50$
4. **SM1 Alpha Gate**:
   - Long: $P(\text{SM1 Long}) \ge 0.42$
   - Short: $P(\text{SM1 Short}) \ge 0.42$
5. **SM3 Expansion Gate**:
   - $P(\text{SM3 Expansion}) \ge 0.41$
6. **Active Trading Session**: $06:00 \le \text{Hour}_{\text{UTC}} < 18:00$

---

### Engine 2: `T4_MTF_Pullback_Turn` Logic (Combo 2)
1. **Institutional Discount Setup**:
   - Long: $P(\text{D1 Bull}) \ge 0.50$, $P(\text{H4 Bull}) \ge 0.50$, $P(\text{H1 Bull}) < 0.50$
   - Short: $P(\text{D1 Bull}) < 0.50$, $P(\text{H4 Bull}) < 0.50$, $P(\text{H1 Bull}) \ge 0.50$
2. **M15 Directional Inflection**:
   - Long: $P(\text{M15})_{t-1} < 0.50$ AND $P(\text{M15})_t \ge 0.50$
   - Short: $P(\text{M15})_{t-1} \ge 0.50$ AND $P(\text{M15})_t < 0.50$
3. **Candle Confirmation**:
   - Long: $\text{Close} > \text{Open}$
   - Short: $\text{Close} < \text{Open}$
4. **SM3 Expansion Gate**:
   - $P(\text{SM3 Expansion}) \ge 0.41$
5. **Active Trading Session**: $06:00 \le \text{Hour}_{\text{UTC}} < 18:00$

---

## 3. Audited Backtest Performance (100,000 M15 Bars)

Evaluated across **Sep 2022 to Oct 2026** with an airtight **500-bar physical embargo** separating In-Sample (bars 0 to 70k) and Blind Out-of-Sample Holdout (bars 70.5k to 100k).

```mermaid
xychart-beta
    title "Annual Net Return (R Units) - SM Dual-Engine Champion (2.2x SL / 3.2x TP)"
    x-axis ["2022 (Q4)", "2023", "2024", "2025", "2026 (YTD)"]
    y-axis "Net Return (R)" -5.0 --> 25.0
    bar [-2.55, 20.47, 16.27, 4.83, 10.11]
```

### Full Metric Summary:
| Partition / Metric | Trades | Win Rate | Profit Factor | Net Return (R) | Net Pips | Max DD (R) | Sharpe | Recovery Factor |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **All History (100k bars)** | **113** | **59.3%** | **2.11** | **+50.26 R** | **+557.3** | **3.55 R** | **8.33** | **14.16** |
| **In-Sample (0 to 70k)** | **78** | **60.3%** | **2.16** | **+36.10 R** | +403.8 | 3.55 R | 8.35 | 10.17 |
| **Blind OOS Holdout (70.5k–100k)** | **35** | **57.1%** | **2.00** | **+14.16 R** | +153.5 | **2.55 R** | **8.29** | 5.55 |
| **2026 Year-to-Date** | **26** | **57.7%** | **1.92** | **+10.11 R** | +113.5 | **2.00 R** | **8.12** | 5.06 |

---

## 4. Persisted Research File Registry

1. **Structured JSON Configuration**: [`research/features/eurusd_sm_dual_engine_portfolio_champion.json`](file:///c:/Users/amitr/OneDrive/Documents/ANT_FOREX/research/features/eurusd_sm_dual_engine_portfolio_champion.json)
2. **Strategy Specification Document**: [`research/features/eurusd_sm_dual_engine_portfolio_champion_specification.md`](file:///c:/Users/amitr/OneDrive/Documents/ANT_FOREX/research/features/eurusd_sm_dual_engine_portfolio_champion_specification.md)
3. **Model Weights Bundle**: [`research/models/EURUSD_SM_models_research.joblib`](file:///c:/Users/amitr/OneDrive/Documents/ANT_FOREX/research/models/EURUSD_SM_models_research.joblib)
4. **All Geometries Grid CSV**: [`research/features/eurusd_requested_atr_geometries_results.csv`](file:///c:/Users/amitr/OneDrive/Documents/ANT_FOREX/research/features/eurusd_requested_atr_geometries_results.csv)
5. **Auditing Script**: [`research/audit_2026_trades.py`](file:///c:/Users/amitr/OneDrive/Documents/ANT_FOREX/research/audit_2026_trades.py)
