"""
FORENSIC INVESTIGATION OF XAUUSD LOSING TRADES (SEPTEMBER 28 - OCTOBER 02, 2026)
================================================================================
Comprehensive autopsy of the 11 losing trades taken by SM1_SWING_ALPHA on Gold.
Diagnoses:
1. Microstructure & Timing: Session, Hour, MAE, MFE, Stop-Hunt vs Directional Failure.
2. Signal Quality: SM1 conviction, M3 Gate, VWAP distance, RSI, Moving Average alignments.
3. Volatility Dynamics: ATR vs SL distance, candle ranges, wick-outs.
4. Counterfactual Simulations: Session filters, conviction filters, SL multipliers, trend alignment.
"""

import sys
import os
import json
from pathlib import Path
import pandas as pd
import numpy as np
import MetaTrader5 as mt5
import joblib

PROJECT_ROOT = Path(".").resolve()
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "15m_system"))

from features.common.price_volatility import calculate_atr
from features.common.time_session import add_time_and_session_features
from features.common.structural import add_structural_features, add_asian_range_features
from features.gbpusd.swing_features import add_swing_capture_features
from features.pairs.xauusd_features import add_xauusd_alpha_features, add_xauusd_gate_regimes

if not mt5.initialize():
    print("FATAL: MetaTrader 5 initialization failed.")
    sys.exit(1)

START_WEEK = pd.Timestamp("2026-09-28 00:00:00", tz="UTC")
END_WEEK = pd.Timestamp("2026-10-02 23:59:59", tz="UTC")
WARMUP_START = pd.Timestamp("2026-09-15 00:00:00", tz="UTC")

rates = mt5.copy_rates_range("XAUUSD", mt5.TIMEFRAME_M15, WARMUP_START, END_WEEK)
df = pd.DataFrame(rates)
df['time'] = pd.to_datetime(df['time'], unit='s', utc=True) - pd.Timedelta(hours=3)
if 'volume' not in df.columns and 'tick_volume' in df.columns:
    df['volume'] = df['tick_volume']
df.sort_values('time', inplace=True)
df.reset_index(drop=True, inplace=True)

rename_map = {'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close', 'tick_volume': 'Volume', 'time': 'Time'}
df.rename(columns=rename_map, inplace=True)
df.set_index('Time', inplace=True)

df['atr_15'] = calculate_atr(df)
df = add_time_and_session_features(df)
df = add_structural_features(df)
df = add_asian_range_features(df, session_col='session')

df['ema_20'] = df['Close'].ewm(span=20, adjust=False).mean()
df['ema_50'] = df['Close'].ewm(span=50, adjust=False).mean()
df['ema_200'] = df['Close'].ewm(span=200, adjust=False).mean()
df['dist_ema_20'] = (df['Close'] - df['ema_20']) / df['atr_15']
df['dist_ema_50'] = (df['Close'] - df['ema_50']) / df['atr_15']
df['dist_ema_200'] = (df['Close'] - df['ema_200']) / df['atr_15']
delta = df['Close'].diff()
gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
df['rsi_14'] = 100 - (100 / (1 + gain / loss))
df['atr_4h'] = df['High'].rolling(16).max() - df['Low'].rolling(16).min()
df['volatility_ratio'] = df['atr_15'] / df['atr_4h']

if 'asian_high' in df.columns and 'asian_low' in df.columns:
    state = pd.Series(0, index=df.index)
    closed_above = df['Close'] > df['asian_high']
    closed_below = df['Close'] < df['asian_low']
    broke_above = df['High'] > df['asian_high']
    broke_below = df['Low'] < df['asian_low']
    state[closed_above] = 1
    state[closed_below] = -1
    state[broke_above & ~closed_above] = 2
    state[broke_below & ~closed_below] = -2
    if 'session' in df.columns: state[df['session'] == 'Asia'] = 0
    df['london_break_state'] = state

if 'session' in df.columns:
    df['session_idx'] = df['session'].astype('category').cat.codes

df = add_swing_capture_features(df)
df = add_xauusd_alpha_features(df)

try:
    macro_path = PROJECT_ROOT / "15m_system" / "data" / "raw" / "xauusd_macro_daily.csv"
    df_daily = pd.read_csv(macro_path, index_col='Date', parse_dates=True)
    df_daily = add_xauusd_gate_regimes(df_daily)
    last_macro = df_daily.iloc[-1]
    for col in ['real_yield_chg20', 'real_yield_z252', 'dxy_ret20', 'gvz_z60', 'gld_ret5']:
        df[col] = last_macro[col] if col in last_macro else 0.0
except Exception:
    for col in ['real_yield_chg20', 'real_yield_z252', 'dxy_ret20', 'gvz_z60', 'gld_ret5']:
        df[col] = 0.0

sm1_model = joblib.load('trading/models/live/XAUUSD_SM1.pkl')
m3_model = joblib.load('trading/models/live/XAUUSD_M3.pkl')
cfg = joblib.load('trading/models/live/XAUUSD_config.pkl')

sm1_preds = sm1_model.predict(df[cfg['sm1_feats']])
m3_preds = m3_model.predict(df[cfg['m3_feats']])
df['sm1_up'] = sm1_preds[:, 2]
df['sm1_dn'] = sm1_preds[:, 0]
df['m3_gate'] = m3_preds

df.reset_index(inplace=True)
week_mask = (df['Time'] >= START_WEEK) & (df['Time'] <= END_WEEK)
test_df = df[week_mask].copy().reset_index(drop=True)
N = len(test_df)

times = test_df['Time'].values
opens = test_df['Open'].values
highs = test_df['High'].values
lows = test_df['Low'].values
closes = test_df['Close'].values
atrs = test_df['atr_15'].values
vwaps = test_df['dist_daily_vwap'].values
sm1_up = test_df['sm1_up'].values
sm1_dn = test_df['sm1_dn'].values
m3_gate = test_df['m3_gate'].values
ema20 = test_df['ema_20'].values
ema50 = test_df['ema_50'].values
ema200 = test_df['ema_200'].values
rsi14 = test_df['rsi_14'].values

# Run standard SM1 baseline
last_exit_sm = -1
sl_mult_sm = 1.0; tp_mult_sm = 3.0; max_hold_sm = 48
CAPITAL_BASE = 10000.0
RISK_PCT = 0.01

trades = []
for i in range(N - 1):
    if i <= last_exit_sm: continue

    sig = None
    if sm1_up[i] >= 0.33 and m3_gate[i] >= 0.15 and vwaps[i] <= 0.30:
        sig = "BUY"
    elif sm1_dn[i] >= 0.33 and m3_gate[i] >= 0.15 and vwaps[i] >= -0.30:
        sig = "SELL"

    if sig is None: continue

    entry_idx = i + 1
    entry_p = opens[entry_idx]
    entry_t = pd.to_datetime(times[entry_idx])
    sig_t = pd.to_datetime(times[i])
    atr_val = atrs[i] if atrs[i] > 0 else 5.0
    sl_dist = (sl_mult_sm * atr_val) + 5.0
    tp_dist = tp_mult_sm * atr_val

    sl_p = entry_p - sl_dist if sig == "BUY" else entry_p + sl_dist
    tp_p = entry_p + tp_dist if sig == "BUY" else entry_p - tp_dist

    exit_p = None; exit_reason = None; exit_idx = None
    mae = 0.0 # max adverse excursion
    mfe = 0.0 # max favorable excursion
    mae_bar = 0; mfe_bar = 0

    for step, k in enumerate(range(entry_idx, min(entry_idx + max_hold_sm, N))):
        h = highs[k]; l = lows[k]
        
        # update excursions
        if sig == "BUY":
            fav = h - entry_p
            adv = entry_p - l
        else:
            fav = entry_p - l
            adv = h - entry_p
        
        if fav > mfe:
            mfe = fav; mfe_bar = step + 1
        if adv > mae:
            mae = adv; mae_bar = step + 1

        if sig == "BUY":
            if l <= sl_p: exit_p = sl_p; exit_reason = "SL"; exit_idx = k; break
            elif h >= tp_p: exit_p = tp_p; exit_reason = "TP"; exit_idx = k; break
        else:
            if h >= sl_p: exit_p = sl_p; exit_reason = "SL"; exit_idx = k; break
            elif l <= tp_p: exit_p = tp_p; exit_reason = "TP"; exit_idx = k; break

    if exit_p is None:
        exit_idx = min(entry_idx + max_hold_sm - 1, N - 1)
        exit_p = closes[exit_idx]; exit_reason = "EXPIRY"

    pnl_pips = (exit_p - entry_p) if sig == "BUY" else (entry_p - exit_p)
    pnl_r = pnl_pips / sl_dist
    pnl_dollar = pnl_r * (CAPITAL_BASE * RISK_PCT)

    # Post-exit tracking for up to 32 bars after exit
    post_tp_hit = False
    post_tp_bars = 0
    post_max_run = 0.0
    for post_step, pk in enumerate(range(exit_idx + 1, min(exit_idx + 33, N))):
        ph = highs[pk]; pl = lows[pk]
        if sig == "BUY":
            if ph >= tp_p and not post_tp_hit:
                post_tp_hit = True
                post_tp_bars = post_step + 1
            run = ph - entry_p
        else:
            if pl <= tp_p and not post_tp_hit:
                post_tp_hit = True
                post_tp_bars = post_step + 1
            run = entry_p - pl
        if run > post_max_run: post_max_run = run

    # Session classification
    hour = entry_t.hour
    if 0 <= hour < 7:
        session_label = "Asia"
    elif 7 <= hour < 12:
        session_label = "London Open"
    elif 12 <= hour < 16:
        session_label = "US Morning / News (12-16 UTC)"
    elif 16 <= hour < 20:
        session_label = "US Afternoon / Fix"
    else:
        session_label = "Asian Handover / Late US"

    # Candle range at entry
    candle_range = highs[entry_idx] - lows[entry_idx]

    trades.append({
        "trade_no": len(trades) + 1,
        "entry_time": entry_t,
        "exit_time": pd.to_datetime(times[exit_idx]),
        "direction": sig,
        "entry_p": round(entry_p, 2),
        "exit_p": round(exit_p, 2),
        "sl_p": round(sl_p, 2),
        "tp_p": round(tp_p, 2),
        "sl_dist": round(sl_dist, 2),
        "tp_dist": round(tp_dist, 2),
        "atr_val": round(atr_val, 2),
        "pnl_pips": round(pnl_pips, 2),
        "pnl_dollar": round(pnl_dollar, 2),
        "pnl_r": round(pnl_r, 2),
        "exit_reason": exit_reason,
        "bars_held": exit_idx - entry_idx + 1,
        "session": session_label,
        "hour_utc": hour,
        "sm1_up": round(sm1_up[i], 3),
        "sm1_dn": round(sm1_dn[i], 3),
        "m3_gate": round(m3_gate[i], 3),
        "dist_vwap": round(vwaps[i], 3),
        "dist_ema20": round((opens[entry_idx] - ema20[entry_idx]) / atr_val, 2),
        "dist_ema50": round((opens[entry_idx] - ema50[entry_idx]) / atr_val, 2),
        "dist_ema200": round((opens[entry_idx] - ema200[entry_idx]) / atr_val, 2),
        "rsi14": round(rsi14[i], 1),
        "mae_pips": round(mae, 2),
        "mae_pct_sl": round((mae / sl_dist) * 100, 1),
        "mae_bar": mae_bar,
        "mfe_pips": round(mfe, 2),
        "mfe_pct_tp": round((mfe / tp_dist) * 100, 1),
        "mfe_bar": mfe_bar,
        "post_tp_hit": post_tp_hit,
        "post_tp_bars": post_tp_bars,
        "post_max_run": round(post_max_run, 2),
        "entry_candle_range": round(candle_range, 2)
    })
    last_exit_sm = exit_idx + 1

df_res = pd.DataFrame(trades)
print("=== TOTAL XAU TRADES SUMMARY ===")
print(f"Total Trades: {len(df_res)}")
wins = df_res[df_res['pnl_dollar'] > 0]
losses = df_res[df_res['pnl_dollar'] < 0]
print(f"Wins: {len(wins)} | Losses: {len(losses)} | Expiry/Flat: {len(df_res) - len(wins) - len(losses)}")
print(f"Win Rate: {len(wins)/len(df_res)*100:.1f}%")
print(f"Total PnL: ${df_res['pnl_dollar'].sum():.2f}")
print(f"Profit Factor: {wins['pnl_dollar'].sum() / abs(losses['pnl_dollar'].sum()):.2f}")

print("\n=== LOSING TRADES DETAILED BREAKDOWN (11 TRADES) ===")
cols_show = ['trade_no', 'entry_time', 'direction', 'session', 'hour_utc', 'entry_p', 'sl_dist', 'mae_pips', 'mfe_pips', 'bars_held', 'post_tp_hit', 'post_tp_bars', 'sm1_up', 'm3_gate', 'dist_vwap', 'dist_ema50']
print(losses[cols_show].to_string(index=False))

print("\n=== LOSS CATEGORIZATION ===")
# 1. Stop-Hunt / Wick-Out: Hit SL but reached TP within 32 bars
wick_outs = losses[losses['post_tp_hit'] == True]
# 2. Genuine Trend Reversal / False Breakout: Hit SL and never reached TP
real_reversals = losses[losses['post_tp_hit'] == False]

print(f"1. Stop-Hunt / Wick-Outs (Price reached TP after stopping out): {len(wick_outs)} / {len(losses)} ({len(wick_outs)/len(losses)*100:.1f}%)")
for _, r in wick_outs.iterrows():
    print(f"   Trade #{r['trade_no']} @ {r['entry_time']} ({r['session']}) - Stopped out in {r['bars_held']} bars, hit TP {r['post_tp_bars']} bars later! Entry: {r['entry_p']}, SL dist: {r['sl_dist']}, Max Run: {r['post_max_run']}")

print(f"\n2. Trend Breakdown / Counter-trend Traps (Price continued falling): {len(real_reversals)} / {len(losses)} ({len(real_reversals)/len(losses)*100:.1f}%)")
for _, r in real_reversals.iterrows():
    print(f"   Trade #{r['trade_no']} @ {r['entry_time']} ({r['session']}) - Stopped out in {r['bars_held']} bars, Dist EMA50: {r['dist_ema50']}, Dist VWAP: {r['dist_vwap']}")

print("\n=== PERFORMANCE BY SESSION ===")
session_summary = df_res.groupby('session').agg(
    trades=('trade_no', 'count'),
    wins=('pnl_dollar', lambda x: (x > 0).sum()),
    losses=('pnl_dollar', lambda x: (x < 0).sum()),
    win_rate=('pnl_dollar', lambda x: (x > 0).mean() * 100),
    net_pnl=('pnl_dollar', 'sum'),
    gross_win=('pnl_dollar', lambda x: x[x > 0].sum()),
    gross_loss=('pnl_dollar', lambda x: abs(x[x < 0].sum())),
).reset_index()
session_summary['pf'] = session_summary['gross_win'] / session_summary['gross_loss'].replace(0, np.nan)
print(session_summary.to_string(index=False))

# Save full results to CSV for reporting
df_res.to_csv("research/xauusd_trade_forensics.csv", index=False)
print("\nSaved full forensic records to research/xauusd_trade_forensics.csv")
