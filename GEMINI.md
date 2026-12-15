# Antigravity Project Rules & Shortcuts (ANT_FOREX)

## Quick Trade Status Shortcut
Whenever the user types any of the following shorthand prompts:
* `ts`
* `status`
* `/status`
* `Trade Status`

Immediately execute `python trading/status.py` and provide the comprehensive Real-Time Trade Status report formatted strictly into 3 tables:

### Table 1: Current Active Trades
- Symbol, Direction, Ticket #, Volume (Lots)
- Model Probabilities (M1 Edge, M3 Confluence, Composite Probability of Success)
- Floating P/L (Net Pips, Dollar Amount, % of Balance)
- Target Distances (Distance to TP and SL in pips)
- Time Horizon (Bars Held / Max Bars, Elapsed Time)
- Exit Conditions & Alpha Health Status (5m Rolling conviction, grace period, trailing tier)
- Next Planned Action (HOLD, LOCK PROFIT, DE-RISK EXIT, EXPIRY)
*(If no active trades, display an account summary table with Balance, Equity, Margin, and last closed trade result)*

### Table 2: Trades Shaping Up (Radar & Pipeline)
- Pair / Asset & Engine
- Directional Bias (Bullish / Bearish / Expansion)
- Live Model Values vs Required Hurdles (Current M1 vs M1 Threshold, Current M3 vs M3 Threshold)
- Structural Parameters (ATR expansion ratio, distance to trigger, spread)
- Status / Expected Trigger Window

### Table 3: Inactive Engines & Veto Reasons
- Pair / Asset & Engine
- Current State (Off-Session, Blackout Shield, Model Veto, Disabled)
- Specific Blocker / Reason & Resumption Time (e.g., Tokyo Post-Fix Long Shield, London Core window, low conviction chop, etc.)

## Permanent Architectural Directives
* **Breakeven Protection is Completely Disabled by Design**:
  Do NOT revive, re-enable, or configure breakeven protection on any pair or strategy under any circumstances. All positions trade strictly with their calibrated Dynamic ATR Stop-Loss, Take-Profit targets, and 5-minute Rolling Alpha Conviction exits.

* **Global Sunday Reopen Blackout (Until Monday 00:00:00 UTC)**:
  No trading bot, execution engine, or auxiliary scalper is permitted to scan, trigger, or enter new positions on Sunday before Monday 00:00:00 UTC (Tokyo Interbank Open). All weekend market open spread blowouts and thin liquidity books must be bypassed globally across all pairs.

* **Mandatory Friday Auto-Liquidation (3:45 PM NY Time / 15:45 America/New_York)**:
  Every Friday at exactly 3:45 PM New York time (`15:45 America/New_York`), all active market positions across all pairs must be immediately liquidated at market price, and all resting pending/limit orders cancelled. The desk must be 100% flat in cash for the weekend to eliminate uninsurable weekend gap risk. Trading is permitted throughout Friday without artificial midday cutoffs until the 3:45 PM NY liquidation.

## Automatic Post-Reboot Service Recovery & Health Check
Whenever the user starts a session, says they just rebooted, or runs `/start` or `start`:
Immediately verify that `terminal64.exe` (MT5), `trading/master_watchdog.py`, all 8 trading bots, and the Streamlit UI dashboard are actively running.
If any service is offline, execute `python scripts/start_all_services.py` and run `python trading/status.py`.
