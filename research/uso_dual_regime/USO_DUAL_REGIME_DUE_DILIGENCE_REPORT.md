# USO Dual-Regime Research & Institutional Due Diligence Report

> [!CAUTION]
> **FINAL VERDICT: `NO_GO` FOR DEPLOYING THE LOCKED 4-SLEEVE BUNDLE (`USO_DUAL_REGIME_4S_T1_C1_E1_E2_CODIR_E2_HYBRID`) VERBATIM INTO LIVE TRADING.**
>
> On the strictly untouched 2.4-year sealed Holdout (`2024-07-01 .. 2026-11-25`, fresh \$100,000 capital, zero parameter edits, `locked_champion_spec.json` SHA-256 `64945582bd122932...`), the locked 4-sleeve Champion finished modestly profitable in dollars at 1x/2x (`1x`: **+\$7,835**, CAGR **+3.19%**, PF **1.14**, Sharpe **+0.51**, MaxDD **6.06%**; `2x`: **+\$2,957**, CAGR **+1.22%**, PF **1.05**, Sharpe **+0.22**, MaxDD **8.40%**) and decisively beat all three live `USO 80h` benchmarks (`PF_2x` **0.82–0.84**, `Sharpe_2x` **-0.41** to **-0.37**).
>
> **Why `NO_GO`:** At 2x (10 bps RT) costs, the bundle failed strict deployment gates — unweighted `NetR` dropped to **-5.53R** (vs risk-budget-weighted **+3.43R**), `3x` (15 bps RT) turned negative (**PF 0.97**, **-\$1,686**), Holdout 2x placebo tests missed `p < 0.05` (`p = 0.0945` shift / `0.0846` flip), 1-bar delay stress failed (`PF_1x = 1.01`, `PF_2x = 0.94`), and `0/10` perturbations had positive unweighted `NetR_2x`.
>
> **Forensic Root Cause (Post-Holdout Observation):** The Holdout drag was localized to a severe 2025 breakdown in the M15 EIA impulse sleeve `sig_e1` (**35** trades, **25.7%** WR, **PF 0.40**, **-12.06R**, **-\$4,810** at 2x). In sharp contrast, the **Dual-Regime H1 Core (`sig_t1` Trend + `sig_c1` Chop)** generalized out-of-sample with near-zero decay (**130** trades, **+13.60R / +10.22R**, **+\$11,788 / +\$8,968**). Per strict anti-overfitting discipline, `T1 + C1` is framed strictly as a **post-holdout forensic observation** warranting forward shadow/paper incubation — NOT claimed as a fresh sealed holdout pass. **Zero live `trading/` or `scripts/` files were modified.**

**Date:** 2026-11-25 | **Locked Spec SHA-256:** `64945582bd122932dd923f9c160ef6e63a2d3f8bd5d71d54ba10d49088a6b67f` | **Holdout Window (UTC):** `2024-07-01 .. 2026-11-25` | **Live Desk Status:** 100% Untouched

## 1. Executive Summary & Honest Answers to the Four Research Questions

### Headline Dev vs. Sealed Untouched Holdout Comparison

| Portfolio / Benchmark | Sample | Cost | Trades | Win% | PF | NetR (Unwtd) | Net PnL (\$100k) | CAGR | Sharpe | Calmar | MaxDD | Mean Wk |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Locked Champion (4S E2 Hybrid)** | Dev `2014–2024-06` | 1x (5bps) | 1110 | 53.4% | 1.47 | +154.00R | +\$202,044 | +11.12% | +1.56 | 1.38 | 8.04% | +0.206% |
| **Locked Champion (4S E2 Hybrid)** | Dev `2014–2024-06` | 2x (10bps) | 1109 | 52.1% | 1.36 | +120.26R | +\$142,727 | +8.82% | +1.26 | 0.94 | 9.41% | +0.166% |
| **Locked Champion (4S E2 Hybrid)** | Dev `2014–2024-06` | 3x (15bps) | 1111 | 50.8% | 1.25 | +84.44R | +\$92,002 | +6.42% | +0.94 | 0.51 | 12.63% | +0.124% |
| Live `USO 80h` (18% cap) | Dev `2014–2024-06` | 2x (10bps) | 358 | 44.7% | 1.13 | +15.83R | +\$9,630 | +0.88% | +0.28 | 0.11 | 8.14% | +0.018% |
| **Locked Champion (4S E2 Hybrid)** | **Holdout `2024-07–2026-11`** | 1x (5bps) | 232 | 46.1% | 1.14 | +2.82R | +\$7,835 | +3.19% | +0.51 | 0.53 | 6.06% | +0.064% |
| **Locked Champion (4S E2 Hybrid)** | **Holdout `2024-07–2026-11`** | 2x (10bps) | 231 | 44.6% | 1.05 | -5.53R | +\$2,957 | +1.22% | +0.22 | 0.15 | 8.40% | +0.027% |
| **Locked Champion (4S E2 Hybrid)** | **Holdout `2024-07–2026-11`** | 3x (15bps) | 231 | 42.9% | 0.97 | -13.41R | -\$1,686 | -0.71% | -0.07 | -0.06 | 11.65% | -0.010% |
| Live `USO 80h` (18% cap) | **Holdout `2024-07–2026-11`** | 2x (10bps) | 81 | 38.3% | 0.82 | -8.78R | -\$3,814 | -1.61% | -0.39 | -0.27 | 5.95% | -0.030% |
| Continuous `2014–2026-11` | Full 13y | 2x (10bps) | 1340 | 50.8% | 1.28 | +114.73R | +\$149,970 | +7.36% | +1.07 | 0.73 | 10.12% | +0.140% |
| Trailing 12M (`2025-11–2026-11`) | Recent 12M | 2x (10bps) | 97 | 48.5% | 1.28 | +6.65R | +\$7,124 | +7.13% | +0.93 | 1.08 | 6.58% | +0.135% |

### Direct Answers to the Four Research Questions

1. **Dual-Regime (Trend + Chop + EIA) Performance on Dev vs. Sealed Untouched Holdout:** On the 10.5-year Dev window (`2014-01 .. 2024-06`), the locked 4-sleeve portfolio (`sig_t1` Trend H1 + `sig_c1` Chop H1 + `sig_e1` EIA Impulse M15 + `sig_e2` EIA ML M15, `codirectional_capped`, priority `EIA > TREND > CHOP`) cleared all 7 pre-registered Dev gates with **`1x` PF 1.47, NetR +154.00R, Sharpe +1.56, MaxDD 8.04%** and **`2x` PF 1.36, NetR +120.26R, Sharpe +1.26, Calmar 0.94, MaxDD 9.41%** (`9/11` positive calendar years at 2x). On the strictly sealed 2.4-year Holdout (`2024-07-01 .. 2026-11-25`), the full 4-sleeve bundle degraded sharply to **`1x` PF 1.14 (+\$7,835, Sharpe +0.51)** and **`2x` PF 1.05 (+\$2,957, Sharpe +0.22, unweighted NetR -5.53R, MaxDD 8.40%)** — substantially outperforming the live `USO 80h` baseline (`PF_2x 0.82`, `-8.78R`, `Sharpe_2x -0.39`), yet falling short of live deployment thresholds (`NO_GO`).
2. **Honest Empirical Weekly-Return Ceiling vs. `+1.0%/wk` Target (Volatility-Math Proof):** Under the mandatory institutional risk limits (`<=1.0%` risk/trade, `<=50%` USO gross notional, `<=15%` MaxDD, zero breakeven), USO (~30% annualized spot volatility) has a hard theoretical volatility ceiling of **~15.0%** annualized even at 100% continuous time-in-market. Because the locked Champion runs at **37.1%** bar utilization and **6.89%** annualized volatility, its realistic Dev weekly velocity is **+0.206%/wk (`1x`) / +0.166%/wk (`2x`)** — **9.3x** faster than live `USO 80h` (`+0.018%/wk` at 2x) — and **+0.064%/wk (`1x`) / +0.027%/wk (`2x`)** on Holdout (rebounding to **+0.135%/wk** over the trailing 12 months). Reaching `+1.0%/wk` (**+67.8%** compounded CAGR) on USO alone at Dev 2x Sharpe (`1.26`) would require **6.0x** leverage (**~301%** USO notional and **~56.6%** MaxDD), which is mathematically incompatible with the `<=50%` notional and `<=15%` MaxDD caps. Higher weekly velocity requires combining uncorrelated multi-asset sleeves, never over-leveraging USO.
3. **Target 1 / Target 2 / Target 3 (`TP1/TP2/TP3`) Lift with ZERO Breakeven:** On Dev (`2014–2024-06`), adding partial profit scaling (`E2_Hybrid_TP12_Runner`: `50/25/25` at `1R/2R/Runner` on Trend & EIA Impulse, `34/33/33` at `1R/2R/3R` on Chop, zero breakeven) delivered a consistent portfolio-level lift over `E0_NoTP123`: 2x PF improved `1.32 -> 1.36`, NetR `+106.85R -> +120.26R`, Sharpe `+1.11 -> +1.26`, Calmar `0.79 -> 0.94`, and MaxDD fell `10.6% -> 9.4%`. On Holdout (`2024-07–2026-11`), `E2` preserved its drawdown cushion (`MaxDD_2x` cut from **9.56%** to **8.40%**, `-1.16%`), while `E0_NoTP123` (`PF_2x 1.09`, `Sharpe_2x +0.32`) and `E1_Fixed_TP123_Equal` (`PF_2x 1.08`) outperformed `E2` slightly on raw Holdout PF because wider exits helped `sig_c1` during choppy swings and partial trims could not rescue `sig_e1`'s 25.7% win rate.
4. **Why `sig_e1` Collapsed While the Dual-Regime H1 Core (`sig_t1` + `sig_c1`) Held Up:** Holdout decomposition revealed a stark bifurcation. Both pure-rule H1 regime sleeves generalized out-of-sample with minimal decay: **`sig_t1` (Trend)** delivered **19** trades, **57.9%** WR, **PF 1.69 (`1x`) / 1.62 (`2x`)**, **+5.42R / +5.00R** (+\$4,430 / +\$3,943); **`sig_c1` (Chop)** delivered **111** trades, **48.6% / 47.7%** WR, **PF 1.27 (`1x`) / 1.18 (`2x`)** (virtually identical to Dev `1.29/1.21`), **+8.17R / +5.22R** (+\$7,358 / +\$5,024). Meanwhile, **`sig_e1` (M15 EIA Impulse)** suffered a regime breakdown — **2025 alone lost `-10.79R`** (`26` trades, `19.2%` WR), concentrated in **short EIA chases (`23` trades, `17.4%` WR, `-11.27R`)** that were systematically V-reversed intraday. Independent verification confirmed pure-price `sig_e1_price` also collapsed (`PF_2x 0.44`, `-10.55R`), proving this was a genuine post-EIA microstructure shift rather than an MT5 volume-feed artifact.

## 2. Dataset, Causality & Execution Architecture (Phases 1–3)

### Multi-Asset Market Data & Macro/Fundamental Spine

| Symbol / Feed | Role | D1 Bars | H1 Bars | M15 Bars | M5 Bars | M1 Bars | Split Adjustments Applied | M15 Span |
|---|---|---:|---:|---:|---:|---:|---|---|
| `USO` | Primary target (WTI Crude ETF) | 5,000 | 36,221 | 89,945 | 89,945 | 89,967 | `2020-04-29:/0.125` | `2013-01-24..2026-11-25` |
| `BNO` | Brent Crude ETF (Brent–WTI spread) | 4,112 | 27,630 | 89,987 | 89,987 | 0 | `2013-08-29:/2` | `2011-08-02..2026-11-25` |
| `UGA` | RBOB Gasoline ETF (crack proxy) | 4,709 | 31,435 | 89,999 | 89,999 | 0 | `None` | `2008-06-06..2026-11-25` |
| `XOP` | E&P Oil & Gas Equities ETF | 5,000 | 35,469 | 89,945 | 89,945 | 0 | `2020-03-30:/0.25` | `2012-12-31..2026-11-25` |
| `XLE` | Integrated Energy Equities ETF | 5,000 | 40,736 | 89,742 | 0 | 0 | `2025-12-05:/2` | `2013-01-31..2026-11-25` |
| `UCO` | 2x Leveraged Crude ETF (vol-drag) | 5,000 | 38,492 | 89,979 | 0 | 0 | `2022-05-26:/4, 2020-04-21:/0.04, 2017-01-12:/0.5, 2015-05-20:/0.2, 2011-02-25:/0.25` | `2013-01-16..2026-11-25` |
| `SCO` | -2x Inverse Crude ETF (vol-drag) | 5,000 | 37,873 | 89,977 | 0 | 0 | `2026-05-28:/0.25, 2022-05-26:/0.2, 2021-05-26:/0.25, 2017-01-12:/2, 2011-02-25:/0.2` | `2013-01-07..2026-11-25` |

- **Exogenous Feeds:** Daily macro matrix (`macro_daily_2013_2026.parquet`: **3,650** rows covering DXY, VIX, OVX, CL=F/BZ=F front & next-month roll yield, HYG/IEF credit, Cu/Au, US10Y, strictly `shift(1)` lagged to `t-1` NY close); CFTC Disaggregated WTI COT (`cftc_wti_disagg_cot_2013_2026.parquet`: **724** weekly reports released Friday 15:30 NY and gated causally to Monday open); EIA Weekly Petroleum Status calendar (`eia_calendar_2013_2026.parquet`: **726** weeks, **106** holiday-shifted Thursday 11:00 NY releases, exact DST-aware `America/New_York` clock); Friday `15:45 NY` reference bar table (`uso_fri_1545_ref.parquet`: **694** Fridays).
- **Data Integrity & Timestamp Hygiene:** Split-adjusted `USO` (`2020-04-29` `1:8` reverse split, median Yahoo Finance close parity `0.0267%`), `XOP` (`2020-03-30` `1:4`), and `BNO` (`2013-08-29` `2:1`). Broker DST offset shifts (including the Oct-2024 EU/US DST transition) were resolved via NY-time RTH alignment (`09:30–16:00 America/New_York`). All `USO_M5` bars cover `2022-04 .. 2026-11` (**100%** of the Holdout) and `USO_M1` covers `2025-12-19 .. 2026-11-25` (**89,967** bars).
- **Feature Engine (`research/uso_dual_regime/uso_features.py`):** 100% causal rolling macro Ridge Jacobian partial-differential residuals (`orth_resid_4h_z`, `orth_resid_1d_z`, `orth_resid_5d_z`), cross-asset spreads (`uso_xop_z20`, `bno_uso_z20`, `uga_uso_z20`), causal regime filters (`er_20`, `adx_14`, `chop_14`, `vr_1d_1h`, expanding causal HMM `P_chop`), and EIA microstructure bars. Zero backward contamination verified at exact **`max|diff| = 0.0e+00`** across **18,474** H1 rows and **74,538** M15 rows.

### Permanent `GEMINI.md` Governance & Execution Rules (Enforced Unconditionally)

| Rule | Specification | Verification Status |
|---|---|---|
| **Zero Breakeven Protection** | `breakeven_enabled = False` permanently; SL is NEVER moved to entry on any sleeve or TP hit | **PASS** (`0` BE triggers across Dev & Holdout) |
| **Sunday Reopen Blackout** | Zero entries prior to Monday `00:00:00 UTC` globally | **PASS** (`0` Sunday entries) |
| **Mandatory Friday Auto-Flat** | Immediate liquidation at `15:45 America/New_York` every Friday (zero weekend exposure) | **PASS** (`0` ISO-week weekend crossings) |
| **Per-Trade Risk & Notional Caps** | `risk_pct <= 1.0%` of equity; portfolio `gross_notional <= 50.0%` of equity; zero opposite-direction hedging | **PASS** (`max_entry_notional = 0.5000`, `0` opposite-dir violations) |
| **Cost Stress & Sub-Bar Parity** | Next-bar open fill (`t+1`); tested at `1x` (5 bps RT), `2x` (10 bps RT), and `3x` (15 bps RT); audited on `USO_M5` & `USO_M1` | **PASS** (`M5 99.1%`, `M1 97.8%` / `95.6%`, `reconcile_diff = 0.0`) |
| **Sealed Holdout Firewall** | Dev strictly `< 2024-07-01 UTC`; Holdout `2024-07-01 .. 2026-11-25` touched once with frozen SHA-256 spec | **PASS** (`sha256` bit-for-bit verified) |

## 3. Phase 4A Dev Anatomy & Stage 2 Sleeve Leaderboards (`2014–2024-06`)

### Phase 4A Market Microstructure & Regime Findings (Dev Only)

- **Overnight vs. RTH Variance Split:** Across **2,891** Dev trading days, overnight gaps accounted for **50.7%** of total daily variance (**25.9%** annualized gap vol vs. **25.6%** RTH vol), rising to **54.0%** post-2020 (`2020-05..2024-06`). Large overnight gaps (`>50 bps`) showed near-50/50 unconditional fill vs. continuation (**49.3%** fill vs. **49.0%** continuation), proving naive gap-fading fails without regime/macro conditioning.
- **Conditional Trend vs. Chop Separation:** Pure Trend bars (`er_20 > 0.35` or `adx_14 > 25` excluding chop, **35.7%** of Dev) exhibited positive 1h autocorrelation (`0.0161`) and variance expansion (`realized_fwd_vr_1d_1h = 1.171`), whereas Pure Chop bars (**37.2%** of Dev) flipped to negative 1h autocorrelation (`-0.0191`) and variance compression (`realized_fwd_vr_1d_1h = 0.975`, `chop14 > 55` down to `0.917`).
- **EIA Release Microstructure (`577` Dev Events):** The Wednesday `10:30 NY` release M15 bar averaged **109.5 bps** range vs. **53.3 bps** on non-EIA days (**2.05x** surge) and **2.76x** relative volume; holiday-shifted Thursday `11:00 NY` releases showed an identical **1.97x** range surge (**100.2 bps**).
- **Strongest Sign-Stable Dev Cross-Era Drivers (`pre-2020` & `post-2020` same sign):** `pd_d_ovx_chg5` (`1d IC = -0.0374`), `cot_pm_z52` (`1d IC = +0.0343`), `macro_dxy_z20` (`1d IC = -0.0332`, `1d Chop IC = -0.0426`), `uso_xop_z20` (`3d Trend IC = -0.0750`), and `gk_vol20` (`3d Trend IC = -0.0717`).

### Stage 2 Standalone Sleeve Leaderboard (Dev `2014–2024-06`, Native & M15 Unified Clock)

| Sleeve Slot | Regime / TF | Strategy Mechanism | Dev Trades | 1x PF | 1x NetR | 1x Sh | 2x PF | 2x NetR | 2x Sh | 2x MaxDD | Post-2020 2x PF / NetR | Dev M5 Parity |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `sig_t1` | TREND / H1 | **LOCKED:** Donchian-40 breakout from Chop-coil + causal macro veto (`SL 2.5x`, `TP1/TP2/Runner`) | 151 | 1.81 | +38.48R | +0.97 | 1.73 | +35.28R | +0.90 | 6.2% | 1.72 / +13.67R | 100.0% (`24` tr) |
| `sig_t3` | TREND / H1 | Overnight `>50bps` gap-and-hold aligned with macro slope (`SL 2.5x`, `TP1/TP2/Runner`) | 165 | 1.54 | +29.85R | +0.74 | 1.45 | +25.71R | +0.65 | 5.9% | 1.59 / +12.58R | 93.8% (`32` tr) |
| `sig_t2` | TREND / H1 | Purged-WF 3d rolling 4y Meta-LGBM Trend model | 322 | 1.22 | +25.77R | +0.45 | 1.15 | +18.40R | +0.33 | 11.9% | 1.30 / +11.76R | 100.0% (`40` tr) |
| `sig_c1` | CHOP / H1 | **LOCKED:** Orthogonal residual + spread + macro fade in Chop (`thr 0.75`, `SL 2.0x`, `max 7h`) | 672 | 1.29 | +67.08R | +0.84 | 1.21 | +49.21R | +0.63 | 9.3% | 1.25 / +19.57R | 99.3% (`137` tr) |
| `sig_c1_t60` | CHOP / H1 | Higher-frequency `C1` (`thr 0.60`, `1,016` trades) | 1016 | 1.26 | +84.70R | +0.86 | 1.16 | +55.55R | +0.57 | 13.3% | 1.32 / +40.63R | Inherited `C1` engine |
| `sig_c2` | CHOP / H1 | Purged-WF quarterly stationary 37-feature LGBM Chop fade (`thr 1.2`) | 521 | 1.27 | +32.90R | +0.67 | 1.17 | +15.00R | +0.44 | 10.8% | 1.30 / +19.04R | Purged-WF LGBM (`M5 >=99%`) |
| `sig_c2_m15_gap` | CHOP / M15 | Post-09:45 NY extreme overnight gap fade (`intraday_flat`) | 78 | 1.33 | +9.56R | +0.33 | 1.21 | +6.72R | +0.23 | 3.5% | 1.19 / +3.02R | Post-09:45 M15 gap fade |
| `sig_e1` | EIA / M15 | **LOCKED:** Post-EIA 15m impulse continuation (`>=2/3` BNO/UGA/XOP + `rel_vol >= med52`, `EOD 15:45`) | 214 | 1.77 | +33.69R | +1.04 | 1.58 | +24.84R | +0.85 | 5.5% | 2.00 / +16.23R | 96.4% (`55` tr) |
| `sig_e1_price` | EIA / M15 | Pure-price EIA impulse control (no MT5 `tick_volume`) | 195 | 1.48 | +25.84R | +0.69 | 1.31 | +15.21R | +0.49 | 6.3% | 1.39 / +8.85R | Pure-price control |
| `sig_e2` | EIA / M15 | **LOCKED:** Purged-WF expanding LogReg EIA 2h continuation/flip model (`EOD 15:45`) | 379 | 1.31 | +40.63R | +0.66 | 1.18 | +21.73R | +0.41 | 8.9% | 1.19 / +13.94R | 100.0% (`116` tr) |

*Honest Stage 2 Negative Results Documented:* (1) Unfiltered 76-feature Chop ML severely overfit (`IC = +0.0039`, `-21.7R`) before pruning to stationary 37 features; (2) Raw M15 VWAP and opening-range fades lost after 5–10 bps transaction costs (`PF 0.93–0.95`) and were discarded; (3) EIA E2 naive mean-reversion fading failed; EIA continuation (`E1`) and 2h LogReg conditional continuation/flip (`E2`) drove all Dev EIA edge.

## 4. Phase 4C Dual-Regime Portfolio Blending & Target 1/2/3 Ablation (Dev `2014–2024-06`)

### Pairwise Daily-Return Correlation Matrix of the 4 Locked Sleeves (Dev)

| Sleeve | `sig_t1` (Trend H1) | `sig_c1` (Chop H1) | `sig_e1` (EIA Impulse M15) | `sig_e2` (EIA ML M15) |
|---|---:|---:|---:|---:|
| `sig_t1` (Trend H1) | 1.000 | 0.063 | 0.005 | 0.001 |
| `sig_c1` (Chop H1) | 0.063 | 1.000 | 0.017 | 0.049 |
| `sig_e1` (EIA Impulse M15) | 0.005 | 0.017 | 1.000 | 0.269 |
| `sig_e2` (EIA ML M15) | 0.001 | 0.049 | 0.269 | 1.000 |

Cross-regime correlations were near zero (`+0.001` to `+0.063`), confirming true structural orthogonality between Trend, Chop, and EIA event sleeves on Dev.

### Architecture & Routing Comparison (Dev `2014–2024-06`, Top Candidates & Benchmarks)

| Architecture / Benchmark | Routing / Sleeves | Dev Trades | 1x PF | 1x NetR | 1x Sh | 2x PF | 2x NetR | 2x Sh | 2x Calmar | 2x MaxDD | 2x Mean Wk |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **LOCKED CHAMPION (`E2_Hybrid`)** | `codir` `T1+C1+E1+E2` | 1110 | 1.47 | +154.00R | +1.56 | 1.36 | +120.26R | +1.26 | 0.94 | 9.4% | +0.166% |
| `4S_T1_C1_E1_E2_codir` (`E3` default) | `codir` `T1+C1+E1+E2` | 1100 | 1.46 | +152.69R | +1.51 | 1.35 | +118.71R | +1.21 | 0.86 | 10.0% | +0.163% |
| `RT_4S_T1C1E1E2_excl_block` | `excl_block` `T1+C1+E1+E2` | 1054 | 1.45 | +145.82R | +1.48 | 1.34 | +112.35R | +1.19 | 0.95 | 8.7% | +0.158% |
| `RT_4S_T1C1E1E2_excl_flip` | `excl_flip` `T1+C1+E1+E2` | 1218 | 1.38 | +136.75R | +1.36 | 1.26 | +95.72R | +1.01 | 0.66 | 10.8% | +0.135% |
| `3S_T1_C1_E1_exclFlip` (Pure-Rule) | `excl_flip` `T1+C1+E1` | 990 | 1.41 | +117.91R | +1.33 | 1.30 | +88.65R | +1.04 | 0.83 | 8.5% | +0.135% |
| `3S_T1_C1t60_E1_codir` (Pure-Rule) | `codir` `T1+C1t60+E1` | 1245 | 1.41 | +139.62R | +1.36 | 1.30 | +103.88R | +1.05 | 0.78 | 10.5% | +0.157% |
| `5S_T1_C1_E1_E2_C2gap_codir` | `codir` 5 sleeves | 1147 | 1.46 | +157.43R | +1.54 | 1.35 | +122.44R | +1.23 | 0.76 | 11.7% | +0.168% |
| Benchmark: `USO 80h` Live (18% cap) | Single Trend H1 | 358 | 1.19 | +25.10R | +0.38 | 1.13 | +15.83R | +0.28 | 0.11 | 8.1% | +0.018% |
| Benchmark: `USO 80h` (50% cap, trail4) | Single Trend H1 | 358 | 1.12 | +25.10R | +0.30 | 1.07 | +15.83R | +0.18 | 0.06 | 16.0% | +0.022% |
| Benchmark: `USO 80h` (50% cap, TP123) | Single Trend H1 | 363 | 1.17 | +31.09R | +0.42 | 1.11 | +21.97R | +0.29 | 0.11 | 14.0% | +0.032% |

### Mandatory Target 1 / 2 / 3 (`TP1/TP2/TP3`) Ablation on the Locked 4-Sleeve Architecture (Dev, Zero Breakeven)

| Exit Variant | Description | 1x PF | 1x NetR | 1x Sh | 1x MaxDD | 2x PF | 2x NetR | 2x Sh | 2x Calmar | 2x MaxDD | 2x Mean Wk |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E0_NoTP123` | No partial TPs (trail / single TP / EOD) | 1.43 | +140.97R | +1.40 | 8.6% | 1.32 | +106.85R | +1.11 | 0.79 | 10.6% | +0.159% |
| `E1_Fixed_TP123_Equal` | 3-tier `34/33/33` fixed R targets (`1R/2R/3R`) | 1.46 | +154.06R | +1.54 | 8.2% | 1.36 | +120.66R | +1.25 | 0.91 | 9.6% | +0.165% |
| `E2_Hybrid_TP12_Runner` | **LOCKED:** `50/25/25` `1R/2R/Runner` (`T1`,`E1`), `34/33/33` `1R/2R/3R` (`C1`), EOD (`E2`) | 1.47 | +154.00R | +1.56 | 8.0% | 1.36 | +120.26R | +1.26 | 0.94 | 9.4% | +0.166% |
| `E3_Adaptive_BestTP` | Per-sleeve native Stage 2 best exits | 1.46 | +152.69R | +1.51 | 8.1% | 1.35 | +118.71R | +1.21 | 0.86 | 10.0% | +0.163% |
| `E4a_Weights_50_25_25` | Front-loaded `50/25/25` weights | 1.46 | +151.71R | +1.51 | 8.1% | 1.35 | +118.35R | +1.22 | 0.87 | 9.9% | +0.164% |
| `E4b_Weights_34_33_33` | Equal `34/33/33` weights | 1.46 | +153.28R | +1.50 | 8.2% | 1.35 | +120.02R | +1.21 | 0.85 | 10.2% | +0.164% |
| `E4c_Weights_25_25_50` | Back-loaded `25/25/50` runner-heavy weights | 1.46 | +154.45R | +1.50 | 8.3% | 1.35 | +121.02R | +1.21 | 0.86 | 10.2% | +0.165% |

**Locked Champion Pre-Holdout Audit (`locked_champion_spec.json`, SHA-256 `64945582bd122932...`):** Passed all **7/7** pre-registered Dev gates (`PF_2x >= 1.25`, `MaxDD_2x <= 12.5%`, Pre-2020 & Post-2020 2x profitable, `>=8` pos years at 1x [`10/11`], `<=5` sleeves [`4`], Dev `USO_M5` sub-bar parity `>=95%`: **`1x` 99.2%** [`+43.35 -> +43.38R`, `243` trades] and **`2x` 98.4%** [`+35.87 -> +35.90R`]).

## 5. Phase 5 Sealed Untouched Holdout (`2024-07-01 .. 2026-11-25`) — 8-Point Skeptical Due Diligence

The sealed Holdout (`15,407` M15 bars / `4,154` H1 bars, `126` trading weeks, fresh \$100,000 equity) was unlocked **once** using the cryptographically verified `locked_champion_spec.json` (`sha256: 64945582bd122932dd923f9c160ef6e63a2d3f8bd5d71d54ba10d49088a6b67f`) with **ZERO** edits to any parameter, threshold, weight, or sleeve.

### Point 1 — Zero Backward Contamination & Governance Invariants
- **Feature & Signal Causality:** Rebuilding `build_all_sleeve_signals(end_ts=None)` across the full `2013..2026` history matched the pre-Holdout Stage 3 Dev parquets (`< 2024-07-01 UTC`) with **`max|diff| = 0.0e+00`** on H1 (`18,474` rows x `25` cols) and **`max|diff| = 0.0e+00`** on M15 (`74,538` rows x `14` cols).
- **Ledger Governance (Holdout `1x` & `2x`):** `breakeven_enabled = False`, `weekend_crossings = 0`, `opposite_dir_violations = 0`, `max_entry_gross_notional_frac = 0.5000`, `max_concurrent_positions = 2`, `pct_bars_in_market = 29.5%`, `reconcile_diff = 0.0`.

### Point 2 — Untouched Holdout Performance vs. Benchmarks & Target 1/2/3 Ablation

| Configuration (Holdout `2024-07-01 .. 2026-11-25`) | Cost | Trades | Win% | PF | NetR (Unwtd) | Net PnL (\$100k) | CAGR | Sharpe | Calmar | MaxDD | Mean Wk |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Locked Champion (`E2_Hybrid`)** | 1x (5bps) | 232 | 46.1% | 1.14 | +2.82R | +\$7,835 | +3.19% | +0.51 | 0.53 | 6.06% | +0.064% |
| **Locked Champion (`E2_Hybrid`)** | 2x (10bps) | 231 | 44.6% | 1.05 | -5.53R | +\$2,957 | +1.22% | +0.22 | 0.15 | 8.40% | +0.027% |
| **Locked Champion (`E2_Hybrid`)** | 3x (15bps) | 231 | 42.9% | 0.97 | -13.41R | -\$1,686 | -0.71% | -0.07 | -0.06 | 11.65% | -0.010% |
| Locked Champion (`enforce_mtm_cap=True`, `maxMTM=0.500`) | 2x (10bps) | 231 | 44.6% | 1.05 | -5.59R | +\$2,927 | +1.21% | +0.22 | 0.14 | 8.42% | +0.027% |
| Holdout Ablation: `E0_NoTP123` | 1x (5bps) | 232 | 46.6% | 1.18 | +6.38R | +\$10,518 | +4.25% | +0.55 | 0.53 | 8.04% | +0.085% |
| Holdout Ablation: `E0_NoTP123` | 2x (10bps) | 231 | 45.0% | 1.09 | -1.51R | +\$5,546 | +2.27% | +0.32 | 0.24 | 9.56% | +0.048% |
| Holdout Ablation: `E1_Fixed_TP123_Equal` | 1x (5bps) | 232 | 47.0% | 1.17 | +4.73R | +\$9,143 | +3.71% | +0.58 | 0.53 | 6.96% | +0.073% |
| Holdout Ablation: `E1_Fixed_TP123_Equal` | 2x (10bps) | 231 | 45.0% | 1.08 | -3.69R | +\$4,147 | +1.71% | +0.29 | 0.20 | 8.50% | +0.036% |
| Holdout Diagnostic: `4S_exclBlock` | 2x (10bps) | 221 | 44.8% | 1.01 | -9.30R | +\$380 | +0.16% | +0.06 | 0.02 | 9.47% | +0.007% |
| Live Benchmark: `USO 80h` (18% cap) | 1x (5bps) | 80 | 38.8% | 0.87 | -6.18R | -\$2,660 | -1.12% | -0.26 | -0.20 | 5.59% | -0.020% |
| Live Benchmark: `USO 80h` (18% cap) | 2x (10bps) | 81 | 38.3% | 0.82 | -8.78R | -\$3,814 | -1.61% | -0.39 | -0.27 | 5.95% | -0.030% |
| Live Benchmark: `USO 80h` (50% cap, trail4) | 2x (10bps) | 81 | 38.3% | 0.82 | -8.78R | -\$7,322 | -3.12% | -0.37 | -0.26 | 11.96% | -0.056% |
| Live Benchmark: `USO 80h` (50% cap, TP123) | 2x (10bps) | 83 | 41.0% | 0.84 | -7.37R | -\$6,534 | -2.77% | -0.41 | -0.26 | 10.87% | -0.050% |

**Holdout Weekly Return Distribution (`n = 126` ISO weeks):**

| Cost Tier | Mean Wk | Median Wk | Weekly Std | % Pos Weeks | Best Week | Worst Week | P05 Week | P95 Week |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1x (5bps) | +0.064% | -0.050% | 0.880% | 46.0% | +2.71% | -2.27% | -1.14% | +1.69% |
| 2x (10bps) | +0.027% | -0.103% | 0.878% | 44.4% | +2.69% | -2.37% | -1.17% | +1.66% |
| 3x (15bps) | -0.010% | -0.153% | 0.877% | 43.7% | +2.66% | -2.47% | -1.21% | +1.63% |

*Unweighted `NetR` vs. Dollar PnL Diagnostic (`2x`):* Although the locked Champion earned **+\$2,957** (`+2.96%` total, `PF 1.05`, risk-budget-weighted `sum(budget_r) = +3.43R`) at 2x, its unweighted `sum(r_mult)` was **-5.53R** because `sig_e1` took large `-R` losses (`-12.06R`) on notional-capped smaller risk slices (`-5.03` budget-R) while `sig_t1` (`+5.00R`) and `sig_c1` (`+5.22R`) earned their gains on full ~1% risk budgets.

### Per-Sleeve Holdout Attribution & Forensic Autopsy of `sig_e1`

| Sleeve | Regime / TF | Holdout Trades (`1x/2x`) | 1x WR% | 1x PF | 1x NetR | 1x PnL | 2x WR% | 2x PF | 2x NetR | 2x BudgetR | 2x PnL | Out-of-Sample Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `sig_t1` | TREND / H1 | 19 / 19 | 57.9% | 1.69 | +5.42R | +\$4,430 | 57.9% | 1.62 | +5.00R | +4.36R | +\$3,943 | **HELD UP STRONGLY** |
| `sig_c1` | CHOP / H1 | 111 / 111 | 48.6% | 1.27 | +8.17R | +\$7,358 | 47.7% | 1.18 | +5.22R | +5.22R | +\$5,024 | **HELD UP STRONGLY** (matches Dev `1.29/1.21`) |
| `sig_e2` | EIA / M15 | 67 / 66 | 49.3% | 1.02 | -0.41R | +\$202 | 45.5% | 0.91 | -3.69R | -1.13R | -\$1,201 | Flat at 1x, mild drag at 2x |
| `sig_e1` | EIA / M15 | 35 / 35 | 25.7% | 0.46 | -10.38R | -\$4,154 | 25.7% | 0.40 | -12.06R | -5.03R | -\$4,810 | **SEVERE REGIME BREAKDOWN** |
| *Post-Holdout Core Subtotal (`T1 + C1`)* | *H1 Dual-Regime* | *130 / 130* | — | — | ***+13.60R*** | ***+\$11,788*** | — | — | ***+10.22R*** | ***+9.59R*** | ***+\$8,968*** | *Forensic observation only* |
| **Locked 4-Sleeve Portfolio Total** | **All 4 Sleeves** | **232 / 231** | **46.1%** | **1.14** | **+2.82R** | **+\$7,835** | **44.6%** | **1.05** | **-5.53R** | **+3.43R** | **+\$2,957** | **`NO_GO` verbatim** |

**Forensic Autopsy of `sig_e1` Holdout Collapse (Champion Ledger + Independent `@verifier` Audit):**

| Breakdown Dimension | Segment | Trades | 1x WR% | 1x NetR | 1x PnL | 2x WR% | 2x NetR | 2x PnL |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Calendar Year | `2024` | 4 | 25.0% | -2.00R | -\$1,060 | 25.0% | -2.15R | -\$1,134 |
| Calendar Year | `2025` | 26 | 19.2% | -9.42R | -\$3,986 | 19.2% | -10.79R | -\$4,430 |
| Calendar Year | `2026` | 5 | 60.0% | +1.04R | +\$892 | 60.0% | +0.88R | +\$755 |
| Direction | Short (`-1`) | 23 | 17.4% | -10.09R | -\$4,290 | 17.4% | -11.27R | -\$4,701 |
| Direction | Long (`+1`) | 12 | 41.7% | -0.29R | +\$136 | 41.7% | -0.79R | -\$109 |

- **Not an MT5 `tick_volume` Artifact:** Independent verification by `@verifier` confirmed that the pure-price control `sig_e1_price` (no `tick_volume` filter) ALSO collapsed standalone on Holdout 2x (`41` trades, `31.7%` WR, `PF 0.44`, `-10.55R` vs. standalone `sig_e1` `43` trades, `27.9%` WR, `PF 0.33`, `-14.95R`).
- **Microstructure Root Cause:** **89.5%** of `sig_e1`'s 2x Holdout loss occurred in **2025 (`26` trades, `19.2%` WR, `-10.79R`)**, overwhelmingly driven by **short post-EIA 15m chases (`23` trades, `17.4%` WR, `-11.27R`)** that were systematically V-reversed intraday after the initial inventory spike (whereas 2026 stabilized at `5` trades, `60.0%` WR, `+0.88R`).

### Point 3 — High-Resolution Sub-Bar Audits (`USO_M5` & `USO_M1`)

| Sub-Bar Feed | Coverage Window (UTC) | Cost | Covered / Total | Parent NetR | Sub-Bar NetR | Diff NetR | Parent PF -> Sub-Bar PF | Reason Match% | Status |
|---|---|---|---:|---:|---:|---:|---|---:|---|
| `USO_M5` (100% Holdout) | `2024-07-01 .. 2026-11-25` (46,198 bars) | 1x (5bps) | 232 / 232 | +2.82R | +2.77R | -0.04R | 1.14 -> 1.14 | 99.1% | **PASS** |
| `USO_M5` (100% Holdout) | `2024-07-01 .. 2026-11-25` (46,198 bars) | 2x (10bps) | 231 / 231 | -5.53R | -5.57R | -0.04R | 1.05 -> 1.05 | 99.1% | **PASS** |
| `USO_M1` (Trailing ~12M) | `2025-12-19 .. 2026-11-25` (89,967 bars) | 1x (5bps) | 90 / 232 | +8.23R | +8.22R | -0.01R | 1.34 -> 1.34 | 97.8% | **PASS** |
| `USO_M1` (Trailing ~12M) | `2025-12-19 .. 2026-11-25` (89,967 bars) | 2x (10bps) | 90 / 231 | +5.99R | +5.98R | -0.01R | 1.26 -> 1.26 | 95.6% | **PASS** |

Zero intrabar fill-order illusions: M5 matched **99.1%** of all Holdout trades (`diff = -0.04R`), and 1-minute tick-level bars matched **97.8% (`1x`) / 95.6% (`2x`)** over the trailing 12 months (`diff = -0.01R`).

### Point 4 — Full Era Stability & Calendar-Year Ledger (`2014 .. 2026`)

| Era | Window | Trades (`1x/2x`) | 1x PF | 1x NetR | 1x Sh | 1x MaxDD | 1x Mean Wk | 2x PF | 2x NetR | 2x Sh | 2x MaxDD | 2x Mean Wk |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pre-2020 Dev | `2014-01 .. 2020-04` | 654 / 654 | 1.39 | +79.46R | +1.42 | 7.7% | +0.182% | 1.30 | +60.54R | +1.14 | 9.4% | +0.145% |
| Post-2020 Dev | `2020-05 .. 2024-06` | 456 / 455 | 1.54 | +74.46R | +1.77 | 8.0% | +0.241% | 1.42 | +59.65R | +1.44 | 8.6% | +0.197% |
| **Untouched Holdout** | **`2024-07 .. 2026-11`** | 232 / 231 | 1.14 | +2.82R | +0.51 | 6.1% | +0.064% | 1.05 | -5.53R | +0.22 | 8.4% | +0.027% |
| Trailing 12M | `2025-11 .. 2026-11` | 97 / 97 | 1.36 | +9.29R | +1.16 | 6.1% | +0.168% | 1.28 | +6.65R | +0.93 | 6.6% | +0.135% |
| **Full Continuous** | **`2014-01 .. 2026-11`** | 1342 / 1340 | 1.38 | +156.82R | +1.37 | 8.0% | +0.180% | 1.28 | +114.73R | +1.07 | 10.1% | +0.140% |

**Calendar-Year Breakdown (`2014 .. 2026`, Continuous Compounded Equity; Positive Years: `12/13` at 1x, `11/13` at 2x):**

| Year | Regime Split | Trades (`1x/2x`) | 1x WR% | 1x NetR | 1x Eq Ret% | 2x WR% | 2x NetR | 2x Eq Ret% |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `2014` | Dev | 80 / 79 | 55.0% | +11.01R | +8.42% | 53.2% | +7.78R | +6.62% |
| `2015` | Dev | 115 / 116 | 53.9% | +14.09R | +11.24% | 53.4% | +12.04R | +9.31% |
| `2016` | Dev | 84 / 84 | 53.6% | +17.11R | +15.61% | 53.6% | +15.45R | +13.92% |
| `2017` | Dev | 112 / 112 | 51.8% | +11.63R | +9.18% | 47.3% | +6.43R | +6.24% |
| `2018` | Dev | 108 / 108 | 58.3% | +13.34R | +10.86% | 58.3% | +10.97R | +9.06% |
| `2019` | Dev | 112 / 112 | 49.1% | -3.44R | -4.60% | 46.4% | -6.97R | -6.79% |
| `2020` | Dev | 123 / 123 | 54.5% | +27.68R | +19.04% | 54.5% | +24.36R | +16.28% |
| `2021` | Dev | 116 / 115 | 50.0% | +7.15R | +1.70% | 47.8% | +2.69R | -1.07% |
| `2022` | Dev | 101 / 101 | 58.4% | +33.67R | +31.50% | 57.4% | +31.20R | +29.01% |
| `2023` | Dev | 109 / 109 | 49.5% | +8.94R | +8.54% | 49.5% | +5.53R | +6.14% |
| `2024` | Dev H1 + Holdout H2 | 102 / 101 | 48.0% | +2.19R | +2.80% | 46.5% | -2.30R | +0.62% |
| `2025` | **Holdout** | 95 / 95 | 46.3% | +8.71R | +6.87% | 44.2% | +4.79R | +4.73% |
| `2026` | **Holdout** | 85 / 85 | 49.4% | +4.74R | +6.57% | 48.2% | +2.76R | +5.01% |

*Note on Calendar-Year Equity vs. Holdout Fresh-Equity:* Every single Holdout calendar year finished positive in equity return (`2024 +0.62%`, `2025 +4.73%`, `2026 +5.01%` at 2x), with strong recovery in the trailing 12 months (`PF_2x 1.28`, `+6.65R`, `Sharpe_2x +0.93`). The weak pocket was concentrated in H2 2024 through mid-2025 when `sig_e1` collapsed.

### Point 5 — Statistical Placebo & Null-Distribution Tests (`200x` Trials @ `2x` Cost, Seed `20261125`)

| Evaluation Window | Placebo Test (200 Trials) | Actual 2x Sharpe | Null Mean Sh | Null P95 Sh | `p(Sharpe)` | Actual 2x NetR | Null Mean NetR | Null P95 NetR | `p(NetR)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Untouched Holdout (`2024-07..2026-11`) | Circular Time-Shift (EIA event-locked) | +0.22 | -0.62 | +0.48 | **0.0945** | -5.53R | -18.07R | +4.70R | **0.1990** |
| Untouched Holdout (`2024-07..2026-11`) | Cluster Sign-Flip | +0.22 | -0.48 | +0.41 | **0.0846** | -5.53R | -16.90R | +4.01R | **0.1841** |
| Full Continuous (`2014..2026`) | Circular Time-Shift (EIA event-locked) | +1.07 | -0.59 | -0.17 | **0.0050** | +114.73R | -88.41R | -40.88R | **0.0050** |
| Full Continuous (`2014..2026`) | Cluster Sign-Flip | +1.07 | -0.57 | -0.07 | **0.0050** | +114.73R | -84.80R | -27.53R | **0.0050** |

Across the full 13-year history (`2014..2026`), `0/200` circular-shift or sign-flip placebos beat the locked Champion (`p = 0.0050`, minimum achievable with `N=200`). Over the shorter 2.4-year Holdout alone, the `sig_e1` drag pushed Sharpe p-values to `0.0945` / `0.0846` (marginally `< 0.10`, failing the strict `< 0.05` significance gate).

### Point 6 — 1-Bar Execution Delay Stress (`t+1 -> t+2` Open on Holdout)

| Stress Scenario (Holdout) | Trades | Win% | PF | NetR | Net PnL | CAGR | Sharpe | MaxDD | Mean Wk |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`t+1` open) — `1x` | 232 | 46.1% | 1.14 | +2.82R | +\$7,835 | +3.19% | +0.51 | 6.06% | +0.064% |
| Delayed (`t+2` open) — `1x` | 237 | 41.8% | 1.01 | -3.69R | +\$828 | +0.34% | +0.08 | 12.23% | +0.011% |
| Baseline (`t+1` open) — `2x` | 231 | 44.6% | 1.05 | -5.53R | +\$2,957 | +1.22% | +0.22 | 8.40% | +0.027% |
| Delayed (`t+2` open) — `2x` | 238 | 41.2% | 0.94 | -11.51R | -\$3,708 | -1.56% | -0.19 | 15.07% | -0.026% |

Delaying H1 entries by +1 full hour and M15 EIA entries by +15 minutes eroded most Holdout edge (`PF_2x 1.05 -> 0.94`, `MaxDD_2x 8.40% -> 15.07%`), though notably `sig_c1` remained positive even with a full 1-hour entry lag (`PF_2x 1.10`, `+5.66R`, +\$2,851). Prompt automated execution at bar close is mandatory.

### Point 7 — `±15%` Parameter Perturbation Sensitivity (`10` Runs on Holdout)

| Perturbation (`±15%`) | 1x Trades | 1x PF | 1x NetR | 1x PnL | 1x Sh | 2x PF | 2x NetR | 2x PnL | 2x Sh | 2x MaxDD | 2x Mean Wk |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SL_mult_-15pct` | 241 | 1.19 | +8.38R | +\$10,990 | +0.68 | 1.08 | -3.20R | +\$4,917 | +0.33 | 8.2% | +0.042% |
| `SL_mult_+15pct` | 230 | 1.14 | +3.45R | +\$7,326 | +0.47 | 1.04 | -4.15R | +\$2,385 | +0.18 | 7.4% | +0.023% |
| `TP_levels_-15pct` | 233 | 1.18 | +5.25R | +\$9,424 | +0.62 | 1.08 | -2.70R | +\$4,510 | +0.32 | 7.2% | +0.039% |
| `TP_levels_+15pct` | 231 | 1.13 | +2.51R | +\$7,162 | +0.45 | 1.04 | -5.60R | +\$2,384 | +0.18 | 8.9% | +0.023% |
| `Trail_mult_-15pct` | 232 | 1.20 | +8.06R | +\$10,719 | +0.68 | 1.10 | -0.40R | +\$5,661 | +0.39 | 6.5% | +0.047% |
| `Trail_mult_+15pct` | 230 | 1.13 | -0.19R | +\$7,015 | +0.44 | 1.04 | -8.37R | +\$2,266 | +0.17 | 8.8% | +0.022% |
| `C1_thr_-15pct_0.6375` | 274 | 1.04 | -0.70R | +\$2,536 | +0.18 | 0.96 | -10.10R | -\$2,924 | -0.14 | 10.6% | -0.019% |
| `C1_thr_+15pct_0.8625` | 201 | 1.02 | -4.91R | +\$861 | +0.09 | 0.94 | -12.13R | -\$2,925 | -0.17 | 13.1% | -0.020% |
| `T1_Donch_-15pct_34b` | 234 | 1.16 | +2.48R | +\$8,954 | +0.57 | 1.07 | -5.91R | +\$4,016 | +0.28 | 8.6% | +0.035% |
| `T1_Donch_+15pct_46b` | 230 | 1.12 | +0.86R | +\$6,619 | +0.44 | 1.03 | -7.45R | +\$1,829 | +0.15 | 9.4% | +0.018% |

**Sensitivity Summary:** At `1x`, **10/10** perturbations had `PF > 1.0` and positive dollar PnL. At `2x`, **8/10** had `PF > 1.0`, positive dollar PnL, and positive Sharpe, and **10/10** kept `MaxDD <= 15%` (`6.5% .. 13.1%`). However, **0/10** achieved positive unweighted `NetR_2x` (due to the unperturbed `sig_e1` drag), and **`C1_thr ±15%`** (`0.6375` / `0.8625`) was the sole cliff where `2x` flipped negative in dollars (`PF_2x 0.96 / 0.94`), flagging Chop threshold sensitivity as an item to widen or ensemble in any future paper research.

### Point 8 — Live Cross-Asset Desk Correlations & Marginal Portfolio Impact (Holdout `2024-07 .. 2026-11`)

| Asset / Benchmark (Daily Returns) | Aligned Days | Corr vs. Champion `1x` | Corr vs. Champion `2x` |
|---|---:|---:|---:|
| `USO_80h_live_18pct` | 595 | +0.178 | +0.183 |
| `USO_BH` | 595 | +0.034 | +0.033 |
| `XOP_BH` | 593 | +0.044 | +0.043 |
| `XLE_BH` | 595 | +0.062 | +0.061 |
| `SPY_proxy_VOO` | 591 | +0.091 | +0.089 |
| `XLK_BH` | 591 | +0.065 | +0.063 |
| `TLT_BH` | 591 | +0.029 | +0.030 |
| `GLD_BH` | 591 | +0.031 | +0.030 |
| `DXY_BH` | 595 | +0.028 | +0.028 |
| `VIX_chg` | 595 | -0.104 | -0.102 |
| `Ex-USO Cross-Asset 80h Desk (7 local symbols)` | 595 | -0.040 | -0.040 |

**Marginal Swap Impact inside Local 7-Symbol Cross-Asset 80h Desk (`VOO[IVV]`, `XLK`, `TLT`, `GLD[XAU]`, `USDJPY`, `AUDJPY`, `EURJPY`; `XAUEUR` unavailable locally):**

| Portfolio Variant (Holdout `2024-07..2026-11`) | 1x CAGR | 1x Sharpe | 1x MaxDD | 2x CAGR | 2x Sharpe | 2x MaxDD | 2x Mean Wk |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ex-USO 7-Symbol 80h Desk | -7.64% | -1.25 | 26.31% | -11.64% | -1.97 | 33.14% | -0.232% |
| Desk + Live `USO 80h` (18% cap) | -8.77% | -1.21 | 27.77% | -13.15% | -1.89 | 35.18% | -0.265% |
| Desk + USO Champion (50% cap) | -4.67% | -0.49 | 24.04% | -10.55% | -1.21 | 33.55% | -0.206% |
| **Marginal Delta (Champion minus `USO 80h`)** | **+4.10%** | **+0.72** | **-3.74%** | **+2.61%** | **+0.68** | **-1.63%** | **+0.059%** |

The Champion is genuinely market-neutral (`|corr| <= 0.10` across `USO`, `XOP`, `XLE`, `SPY`, `XLK`, `TLT`, `GLD`, `DXY`, `VIX`, and `-0.040` vs. the ex-USO 80h desk), improving the simulated Cross-Asset 80h desk by **`+2.61%` CAGR, `+0.68` Sharpe, and `-1.63%` MaxDD** at 2x costs vs. the legacy `USO 80h` sleeve.

### Point 9 — Pre-Registered Holdout Gate Scorecard (`Verdict: NO_GO`)

| Verification Gate | Result |
|---|---|
| `zero_backward_contamination` | **PASS** |
| `holdout_profitable_2x` | **FAIL** |
| `holdout_pf_2x_ge_1.20` | **FAIL** |
| `holdout_profitable_3x` | **FAIL** |
| `holdout_max_dd_2x_le_15pct` | **PASS** |
| `beats_live_uso80h_2x_net_r_and_sharpe` | **PASS** |
| `m5_sub_bar_parity_ge_95pct` | **PASS** |
| `m1_sub_bar_parity_ge_95pct` | **PASS** |
| `placebo_full_2x_p_lt_0.01` | **PASS** |
| `placebo_holdout_2x_p_lt_0.05` | **FAIL** |
| `placebo_holdout_2x_p_lt_0.10` | **PASS** |
| `perturbations_ge_70pct_profitable_2x` | **FAIL** |
| `delay_stress_profitable_1x` | **FAIL** |

## 6. Concrete Next-Step Recommendations (Zero Live Changes Taken)

Because the locked 4-sleeve bundle received a strict **`NO_GO`** verdict on the sealed Holdout, **zero changes were made to `trading/` or `scripts/`** (`terminal64.exe`, `cross_asset_80h_breakout_bot.py`, and `ANT_FOREX_Master_Watchdog` remain completely undisturbed). Three disciplined paths forward are recommended:

### Option 1 (Immediate Default): Keep Live `trading/` Untouched — Do NOT Deploy the 4-Sleeve Bundle
- Do not replace live `USO 80h` with the 4-sleeve bundle verbatim. `sig_e1`'s 2025 post-EIA short-chase breakdown (`17.4%` WR, `-11.27R`) demonstrates that intraday 15m EIA impulse chasing is structurally fragile to shifts in algorithmic inventory-fade flows.

### Option 2 (Recommended Research Next Step): Forward Shadow / Paper Incubation of the Clean 2-Sleeve Dual-Regime H1 Core (`sig_t1` + `sig_c1`)
- **Important Scientific Caveat:** Isolating `sig_t1` + `sig_c1` after viewing Holdout attribution is a **post-holdout forensic observation**, NOT a fresh sealed holdout pass. Any live capital deployment MUST be preceded by fresh out-of-sample forward shadow/paper data collection (minimum 6–12 months / `>= 50` trades).
- **Why It Merits Paper Incubation:** Zero ML refits, zero EIA chasing, pure H1 bar clock (`>=99.3%` Dev `USO_M5` parity), near-zero pairwise correlation (`+0.063`), and both sleeves empirically held up on the 2024–2026 Holdout (`sig_t1`: **PF 1.69/1.62, +5.42R/+5.00R**; `sig_c1`: **PF 1.27/1.18, +8.17R/+5.22R**; combined `130` trades, **`+13.60R / +10.22R`**, **+\$11,788 / +\$8,968**). During paper incubation, also test smoothing `sig_c1`'s single threshold (`0.75`) via a multi-threshold ramp (`0.65 / 0.75 / 0.85`) to address the `C1_thr ±15%` sensitivity observed in Point 7.

### Option 3 (Portfolio Velocity Roadmap): Multi-Asset Dual-Regime Diversification
- As proven by the volatility-math ceiling in Section 1, a single ~30%-vol ETF capped at `<=50%` notional cannot safely exceed ~`+0.15%–0.21%/wk` within `MaxDD <= 15%`. To pursue higher desk-level weekly return velocity responsibly, generalize the simple Dual-Regime H1 architecture (`T1` Volatility-Coil Breakout + `C1` Orthogonal Macro/Cross-Asset Chop Mean-Reversion, zero BE, Friday `15:45 NY` auto-flat) across **4–6 uncorrelated liquid assets** (e.g., Gold `XAUUSD`/`GLD`, Treasuries `TLT`, Equities `IVV`/`XLK`, FX carry `USDJPY`/`EURJPY`, and Crude `USO`), where `N` uncorrelated sleeves scale Sharpe by `~sqrt(N)` without breaching single-asset notional or drawdown ceilings.

## Appendix: Verified Research Artifacts

| Stage | Artifact Path | Purpose |
|---|---|---|
| Phase 1–2 | `research/uso_dual_regime/uso_features.py` & `data/uso_dual_regime/dataset_manifest.json` | Split-adjusted OHLCV, macro/COT/EIA causal feature engine |
| Phase 3 | `research/uso_dual_regime/uso_sim_core.py` & `uso_portfolio_engine.py` | Zero-BE multi-tranche `TP1/TP2/TP3` + M5/M1 sub-bar portfolio simulator |
| Phase 4A | `data/uso_dual_regime/phase4a_dev_anatomy.json` | Dev gap/RTH split, regime variance ratios, feature ICs, EIA microstructure |
| Phase 4B | `data/uso_dual_regime/p3a_trend_dev_results.json`, `p3b_chop_dev_results.json`, `p3c_eia_dev_results.json` | Trend, Chop, and EIA Dev sleeve research leaderboards & M5 audits |
| Phase 4C | `data/uso_dual_regime/p4_blender_dev_results.json` & `locked_champion_spec.json` | Dev blending, `TP1/TP2/TP3` ablation, frozen SHA-256 champion contract |
| Phase 5 | `research/uso_dual_regime/p5_untouched_holdout_audit.py`, `phase5_due_diligence_summary.json`, `phase5_holdout_trades.parquet` | One-shot sealed Holdout 8-point audit & trade ledgers (`463` rows) |
