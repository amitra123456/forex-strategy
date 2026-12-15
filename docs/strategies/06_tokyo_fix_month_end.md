# Strategy 06: Month-End Tokyo Post-Fix JPY Reversal Engine

- **Magic Number:** `777885`
- **Engine Family:** `TOKYO_FIX_ME`
- **Production Script:** [`trading/tokyo_fix_month_end_bot.py`](../../trading/tokyo_fix_month_end_bot.py)
- **Calendar Engine:** [`trading/jp_calendar.py`](../../trading/jp_calendar.py)
- **BOJ Calendar Data:** [`research/tokyo_fix_month_end/boj_mpm_dates_2014_2027.json`](../../research/tokyo_fix_month_end/boj_mpm_dates_2014_2027.json)
- **Full Quantitative Spec Artifact:** [Due Diligence Results JSON](../../research/tokyo_fix_month_end/due_diligence_results.json)
- **Status:** **ACTIVE (Waiting for Next Month-End Event)**

---

## 1. Strategy Thesis
On the **last Tokyo Bank Business Day of each calendar month**, Japanese corporations, exporters, and domestic institutions settle month-end commercial USD/EUR payables and receivables ahead of the **`09:55 JST` (`00:55 UTC`) Tokyo Interbank Fix** (Nakane / Gotobi institutional settlement). Once the `09:55 JST` fix order flow clears, the temporary FX buying pressure in `EURJPY` and `USDJPY` exhausts and mean-reverts sharply toward the `11:30 JST` (`02:30 UTC`) Tokyo Stock Exchange morning session close.

Because Japanese bank holidays (including Substitute Holidays, Citizens' Holidays, Golden Week, and Dec 31–Jan 3 statutory bank closures under **Japanese Bank Act Art. 15**) often shift the true final banking day earlier than the naive weekday calendar end, exact bank-calendar computation is critical.

---

## 2. Exact Event Rules, Allocation, & Brackets

1. **Trigger Date (`trading/jp_calendar.py`):**
   - Exact **last Tokyo Bank Business Day** of the current month per Japanese Bank Act Art. 15 (Mon–Fri excluding all Japanese national holidays + Dec 31–Jan 3).
   - Never enters on Sunday (`< Monday 00:00 UTC` per Global Sunday Reopen Blackout).
   - **BOJ Monetary Policy Meeting (MPM) Awareness:** Tags BOJ decision days from `boj_mpm_dates_2014_2027.json` in telemetry while executing cleanly per the audited `KeepBOJ` champion spec.
2. **Basket & Risk Allocation:**
   - Total event risk: **`0.75%` of account equity**, split **50/50** (`0.375%` per leg):
     - **Short `EURJPY`** (`weight = 0.50`, max entry spread = **`3.0` pips**)
     - **Short `USDJPY`** (`weight = 0.50`, max entry spread = **`2.0` pips**)
3. **Exact Execution & Exit Window:**
   - **Entry Window:** **`[00:55:00, 00:57:00) UTC`** (`09:55 JST` exact Tokyo Fix), one entry per symbol per calendar month (persisted atomically to `trading/tokyo_fix_me_state.json`).
   - **Causal Stop-Loss:** Computed from strictly completed weekday D1 bars:
     $$\text{SL\_pips} = \text{clamp}(0.40 \times \text{D1\_ATR(14)\_pips},\ 12.0\text{p},\ 60.0\text{p})$$
   - **Take-Profit:** `0.0` (uncapped until time exit).
   - **Unconditional Exit:** Closed at market at **`02:30:00 UTC`** (`11:30 JST` TSE morning close, `<= 95` min hold) — always flat `>= 17h` before Friday `15:45 NY`.
   - **Breakeven Protection:** **PERMANENTLY DISABLED BY DESIGN.**

---

## 3. Audited Performance Record (13 Years + Sealed Holdout)

From [`research/tokyo_fix_month_end/due_diligence_results.json`](../../research/tokyo_fix_month_end/due_diligence_results.json) (`6/6` validation gates `PASS -> GO`, `1x` realistic spread: `EURJPY 1.2p`, `USDJPY 0.8p`):

| Sample Window | Trades (`n`) | Win Rate | Mean `R` | Total `R` | Profit Factor | Sharpe | MaxDD | Positive Years |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Development (`2014–2024.06`)** | `126` | `71.4%` | `+0.166R` | `+20.87R` | `3.73` | `1.53` | `-0.61%` | `11 / 11` |
| **Sealed Holdout (`2024.07–2026.10`)** | `27` | **`77.8%`** | **`+0.313R`** | **`+8.45R`** | **`6.41`** | **`2.32`** | **`-0.52%`** | **`3 / 3`** |
| **Full 13-Year (`2014–2026`)** | **`153`** | **`72.5%`** | **`+0.192R`** | **`+29.32R`** | **`4.19`** | **`1.67`** | **`-0.61%`** | **`13 / 13`** |

- Exact `M5` intrabar path verification (`00:55 -> 02:30 UTC`) confirmed zero H1 bar-ordering optimism (`6/6` gates passed up to `3x` spread stress).
- **Test Suite:** [`research/tokyo_fix_month_end/test_tokyo_fix_prod.py`](../../research/tokyo_fix_month_end/test_tokyo_fix_prod.py) (`8/8` passing).
