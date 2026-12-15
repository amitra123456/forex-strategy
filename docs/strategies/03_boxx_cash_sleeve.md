# Strategy 03: BOXX 25% Unencumbered Cash Treasury Sleeve

- **Magic Number:** `777899`
- **Engine Family:** `BOXX_CASH_SLEEVE`
- **Production Module:** [`trading/boxx_cash_sleeve.py`](../../trading/boxx_cash_sleeve.py) (hosted inside [`trading/pair_specific_gbpjpy_eurusd_engine.py`](../../trading/pair_specific_gbpjpy_eurusd_engine.py))
- **Configuration:** `BOXX_CASH_SLEEVE` inside [`trading/pair_specific_gj_eu_config.json`](../../trading/pair_specific_gj_eu_config.json)
- **Status:** **ACTIVE (215 Shares / ~$25.7k Holding Idle Cash)**

---

## 1. Strategy Thesis
Because the desk maintains strict weekend flatness (**Mandatory Friday `15:45 NY` Auto-Liquidation**) and selective multi-asset alpha entries, `55%–95%` of account equity often sits idle in cash during the week. **`BOXX`** (Alpha Architect 1–3 Month Box ETF) replicates short-term US Treasury Bill yields through box spreads inside share price appreciation rather than monthly dividends.

On live MT5, `BOXX` trades with **`0.0` long/short swap**, a **`$0.01/sh` (~`0.8 bps`) spread**, and `1 share` contract granularity. By entering only early in the week (`Mon–Wed`) and releasing capital automatically whenever active alpha engines need margin, the desk captures T-Bill accrual with near-zero drawdown and zero conflict with alpha trades.

---

## 2. Exact Operational & Margin Rules

1. **Alpha Always Has Priority:**
   - Computes active alpha margin excluding `BOXX`:
     $$\text{alpha\_mrg\_frac} = \frac{\text{account.margin} - \text{boxx\_notional}}{\text{equity}}$$
   - **Entry Gate:** Deploys only when `alpha_mrg_frac <= 0.35` (`35%` of equity).
   - **Auto-Release Gate:** Immediately liquidates `BOXX` at market during US RTH (`Mon–Fri 09:35–15:55 NY`) if `alpha_mrg_frac >= 0.42` (`42%`).
2. **Entry Window (`Mon–Wed 09:40–15:30 America/New_York`):**
   - Never enters on **Thursday or Friday** so the mandatory weekly Friday `15:45 NY` liquidation never pays bid/ask spread for `< 2` days of T-bill accrual.
3. **Allocation Cap & Spread Guard:**
   - Target notional: `min(equity * 0.25, max(0, equity * 0.65 - alpha_mrg))`, floored to whole shares (`int`).
   - Live spread check: `ask - bid <= $0.03`.
4. **Stops, Targets, & Permanent Directives:**
   - `SL = 0.0`, `TP = 0.0`, **breakeven permanently disabled**.
   - **Global Sunday Reopen Blackout (`< Mon 00:00 UTC`)** & **Mandatory Friday `15:45 America/New_York` Auto-Liquidation**.

---

## 3. Verified Yield & 40-Week Audit

### 3.1 Live MT5 Gross T-Bill Accrual (`2026-12-14` Snapshot)
- Live quote: `$119.42` bid / `$119.43` ask, `swap_long = 0.0`, `swap_short = 0.0`.
- Trailing gross annualized share accrual observed on MT5 `BOXX` D1 bars:
  - **30-day (`$118.99 -> $119.42`):** **`4.40%/yr`**
  - **90-day (`$118.17 -> $119.42`):** **`4.39%/yr`**
  - **180-day (`$117.01 -> $119.42`):** **`4.13%/yr`**

### 3.2 Net Realized Yield Under Weekly Friday `15:45 NY` Flattening (40-Week MT5 H1 Audit)
Accounting for weekend accrual loss and weekly bid/ask spread round-trips:
- **`1x` spread (`$0.02/sh`):** **`+2.58%/yr`**, **`0.00%` MaxDD**, **`87.5%` winning weeks**
- **`2x` spread (`$0.04/sh`):** **`+1.64%/yr`**, `0.02%` MaxDD
- **`3x` spread (`$0.06/sh`):** **`+0.70%/yr`**, `0.04%` MaxDD

### 3.3 Live Realized Performance (`2026-11-18` – `2026-12-14`)
- **2 Completed Weekly Cycles:** `100.0%` WR, **`+$64.80`** (`+$49.68` and `+$15.12`), `$0.00` swap.
- **Currently Open:** `215` shares (`$25,679.60`, `~25%` equity).
