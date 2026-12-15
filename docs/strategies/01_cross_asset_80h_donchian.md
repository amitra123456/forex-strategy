# Strategy 01: Cross-Asset 80h Donchian Breakout + 20d/60d Trend + MT5 Positive-Carry Engine

- **Magic Number:** `777880`
- **Engine Family:** `CROSS_ASSET_80H`
- **Production Script:** [`trading/cross_asset_80h_breakout_bot.py`](../../trading/cross_asset_80h_breakout_bot.py)
- **Configuration:** [`trading/cross_asset_config.json`](../../trading/cross_asset_config.json)
- **Macro Feed Module:** [`trading/external_macro_feed.py`](../../trading/external_macro_feed.py)
- **Status:** **ACTIVE (Core Portfolio Driver)**

---

## 1. Strategy Thesis
Non-JPY G10 USD crosses (`EURUSD`, `GBPUSD`, `AUDUSD`, `USDCAD`) exhibit structural overnight mean-reversion (`VR < 1.0`) that erodes breakout edges after spreads and swaps. In contrast, macro-sensitive **Precious Metals**, **JPY Monetary-Divergence crosses**, **US Equity Sectors**, **Long US Treasuries**, and **Crude Oil** exhibit persistent multi-day trend continuation (`VR > 1.0`).

This engine captures multi-day trend breakouts strictly on **completed H1 candles** across a 9-asset macro universe, ranking simultaneous signals by **trend strength + live MT5 carry (`swap_r_night`) + external yield/credit macro alignment**, and holding winners on an **uncapped `4.0× ATR` Chandelier trailing stop** until Friday afternoon.

---

## 2. Tradable Universe & Asset Groups

| Symbol | Class | Group | Group Cap | Channel Lookback | 20d / 60d Lookback | ATR Bars | Session Entry Window |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `XAUUSD` | `24H` | `METAL` | `1` | `80` H1 bars | `480` / `1440` | `20` | Mon–Thu `06:00–16:00 UTC` |
| `XAUEUR` | `24H` | `METAL` | `1` | `80` H1 bars | `480` / `1440` | `20` | Mon–Thu `06:00–16:00 UTC` |
| `USDJPY` | `24H` | `JPY` | `2` | `80` H1 bars | `480` / `1440` | `20` | Mon–Thu `06:00–16:00 UTC` |
| `EURJPY` | `24H` | `JPY` | `2` | `80` H1 bars | `480` / `1440` | `20` | Mon–Thu `06:00–16:00 UTC` |
| `AUDJPY` | `24H` | `JPY` | `2` | `80` H1 bars | `480` / `1440` | `20` | Mon–Thu `06:00–16:00 UTC` |
| `IVV` | `ETF` | `EQUITY` | `2` | `24` H1 RTH bars | `140` / `420` | `14` | Mon–Thu `09:35–15:30 NY` |
| `XLK` | `ETF` | `EQUITY` | `2` | `24` H1 RTH bars | `140` / `420` | `14` | Mon–Thu `09:35–15:30 NY` |
| `TLT` | `ETF` | `RATES` | `1` | `24` H1 RTH bars | `140` / `420` | `14` | Mon–Thu `09:35–15:30 NY` |
| `USO` | `COMMOD` (`ETF`) | `ENERGY` | `1` | `24` H1 RTH bars | `140` / `420` | `14` | Mon–Thu `09:35–15:30 NY` |

*Note: `GBPJPY` is disabled in `cross_asset_config.json` and handed off to Strategy 02 (`MAGIC = 777490`).*

---

## 3. Exact Entry Signals & Filters

### 3.1 Core 80h Donchian + 20d/60d Trend Breakout
Evaluated strictly on completed bar $t$ (`completed_only=True`):
1. Compute `atr_v = SMA(TrueRange, atr_bars)`.
2. Compute volatility-normalized log-return trend z-scores (`m20_z`, `m60_z`) using rolling volatility `r_vol` over `atr_bars * 5` bars:
   $$\text{trend\_z} = 0.5 \cdot \text{m20\_z} + 0.5 \cdot \text{m60\_z}$$
3. Compute prior channel highs/lows strictly excluding bar $t$: `hi_ch = max(high[-1 - ch_n : -1])`, `lo_ch = min(low[-1 - ch_n : -1])`.
4. **Long Signal:** `close[t] > hi_ch` **AND** `trend_z > 0.30`.
5. **Short Signal:** `close[t] < lo_ch` **AND** `trend_z < -0.30`.

### 3.2 Scheduled FOMC Bond-Confirmed Drift Overlay (`ENABLE_FOMC_BOND_DRIFT: true`)
On official FOMC decision dates (`FOMC_DECISION_DATES` in `external_macro_feed.py`) at `14:00 -> 15:00 NY` H1 close, checks intraday `IEF` (10Y Treasury) and `UUP` (DXY) H1 shocks for post-announcement macro drift candidates (`3.0× ATR` trail).

### 3.3 Live MT5 Swap / Carry Gate
Queries `mt5.symbol_info(sym).swap_long` / `swap_short` directly from the broker:
- Computes `swap_r_night = (swap_pts * point) / sl_dist` (for `swap_mode == 1`).
- **Carry Veto:** Rejects entries where `swap_r_night < -0.020` **unless** `|trend_z| >= 1.25`.

### 3.4 External Macro & JPY Correlation Guards
- **JPY Yield/Credit Macro Veto:** For `JPY` group pairs, computes `macro_sc = compute_jpy_macro_score(sym, dir, macro_snap)` from `^FVX`, `^TNX`, `TIP/IEF`, `HYG/IEF`, `^VIX`, `DX-Y.NYB`, and `HG=F/GLD` (with MT5 ETF `IEF/TIP/HYG/UUP` fallback). Vetoes if `macro_sc < -0.20`.
- **Same-Direction JPY Mutex:** Blocks opening a `JPY` pair in the opposite direction of any existing live `JPY` position across the desk.

### 3.5 Portfolio Candidate Ranking & Capacity Caps
Simultaneous signals are sorted by priority:
$$\text{prio} = |\text{trend\_z}| + 15.0 \cdot \text{swap\_r\_night} + (0.75 \cdot \text{macro\_sc if JPY else } 0)$$
- Max concurrent `777880` positions: **`5`**
- Total alpha margin cap (`MAX_TOTAL_MARGIN_FRAC`): **`60%`** of equity (excludes `BOXX` `777899` margin)
- Group concurrency caps enforced across **all active engines** (`METAL <= 1`, `JPY <= 2`, `EQUITY <= 2`, `RATES <= 1`, `ENERGY <= 1`).

---

## 4. Sizing, Stops, & Exit Architecture

- **Position Sizing:** Governed by [`trading/portfolio_risk_governor.py`](../../trading/portfolio_risk_governor.py): `0.80%` base equity risk, scaled by `clip(10.0% / realized_20d_vol, 0.35%, 1.05%)` and drawdown multipliers (`0.65×` at `>= 7%` DD, `0.45×` at `>= 12%` DD). Cash ETFs are additionally capped at **`18%`** of sizing capital (and `<= 25%` of MT5 cash equity).
- **Initial Hard Stop-Loss:** `2.5 × ATR` from entry (`tp = 0.0`, uncapped runner).
- **Trailing Stop:** Continuous ratcheting `4.0 × ATR_entry` Chandelier trail (`best_p - 4.0 * ATR_entry` for Longs; `best_p + 4.0 * ATR_entry` for Shorts). State (`atr_entry`, `best_p`) persists in `trading/cross_asset_80h_state.json`.
- **Breakeven Protection:** **PERMANENTLY DISABLED BY DESIGN.**
- **Time / Calendar Flattening:** Max `108` H1 bar horizon and unconditional **Mandatory Friday `15:45 America/New_York` Auto-Liquidation**. Global Sunday Reopen Blackout (`< Monday 00:00 UTC`) enforced.

---

## 5. Verification & Performance Record

### 5.1 Audited Out-of-Sample (`2023-01-01` – `2026`, `n = 577` Trades across `AUDJPY`, `USDJPY`, `EURJPY`, `XAUUSD`, `USO`)
- **Win Rate:** `41.2%`
- **Total Return:** **`+81.57R`** | **Profit Factor:** **`1.302`** | **Calibrated Monitor ECE:** `0.0202` | **Mid-Trade AUC:** `0.8723`
- *Probability Monitor Audit Note:* Fixed-clock counterfactual early-exit cutting at `4h–6h` degraded OOS return (`-3.58R` to `-26.44R` after `+0.02R` slip), confirming that letting the `4.0× ATR` Chandelier trail absorb early noise is essential.

### 5.2 Live MT5 Account Performance (`2026-11-18` – `2026-12-11`, Closed Trades)
- **Closed Trades:** `11` | **Win Rate:** `45.5%` | **Net Realized P/L:** **`+$6,527.15`** | **Profit Factor:** **`4.16`** | **Total Swap Paid:** `-$15.33`
- Major winners: `XAUEUR` (`+$3,461.98`), `XAUUSD` (`+$3,177.06`), `USDJPY` (`+$1,326.85`), `USO` (`+$138.24`).
