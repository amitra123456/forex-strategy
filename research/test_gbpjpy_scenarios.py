"""
GBPJPY FILTER & SL CALIBRATION SIMULATOR
=========================================
Tests counterfactual solutions on GBPJPY:
1. Impact of Dynamic ATR SL (1.5x, 2.0x, 2.5x ATR vs fixed 30p)
2. Impact of USDJPY correlation filter (blocking GBPJPY BUY when USDJPY is dropping)
3. Impact of US NFP news filter (blocking 12:30-15:00 UTC)
4. Impact of MTF Sniper alignment filter (blocking counter-trend D1-/H4- traps)
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import MetaTrader5 as mt5
import joblib

PROJECT_ROOT = Path(".").resolve()
sys.path.insert(0, str(PROJECT_ROOT))

if not mt5.initialize():
    sys.exit(1)

MODELS_DIR = PROJECT_ROOT / "models" / "live"
m1_bundle = joblib.load(MODELS_DIR / "GBPJPY_M1.joblib")
m3_bundle = joblib.load(MODELS_DIR / "GBPJPY_M3.joblib")
sm1_long = joblib.load(MODELS_DIR / "GBPJPY_SM1_LONG.pkl")
sm1_short = joblib.load(MODELS_DIR / "GBPJPY_SM1_SHORT.pkl")
sm3_bundle = joblib.load(MODELS_DIR / "GBPJPY_SM3.joblib")
mtf_bundle = joblib.load(MODELS_DIR / "GBPJPY_MTF_models.joblib")
sm1_cfg = joblib.load(MODELS_DIR / "GBPJPY_SM1_config.pkl")

START_WEEK = pd.Timestamp("2026-09-28 00:00:00", tz="UTC")
END_WEEK = pd.Timestamp("2026-10-02 23:59:59", tz="UTC")
WARMUP_START = pd.Timestamp("2026-09-15 00:00:00", tz="UTC")

base_df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "gbpjpy_mtf_features.parquet")
base_df["time"] = pd.to_datetime(base_df["time"], utc=True)

rates = mt5.copy_rates_range("GBPJPY", mt5.TIMEFRAME_M15, WARMUP_START, END_WEEK)
df_raw = pd.DataFrame(rates)
df_raw['time'] = pd.to_datetime(df_raw['time'], unit='s', utc=True) - pd.Timedelta(hours=3)
if 'volume' not in df_raw.columns and 'tick_volume' in df_raw.columns:
    df_raw['volume'] = df_raw['tick_volume']
df_raw.sort_values('time', inplace=True)
df_raw.reset_index(drop=True, inplace=True)

last_base_t = base_df["time"].iloc[-1]
new_bars = df_raw[df_raw["time"] > last_base_t].copy()
if len(new_bars) > 0:
    for _, r in new_bars.iterrows():
        last_row = base_df.iloc[-1].copy()
        last_row["time"] = r["time"]; last_row["open"] = r["open"]; last_row["high"] = r["high"]
        last_row["low"] = r["low"]; last_row["close"] = r["close"]; last_row["volume"] = r["volume"]
        base_df = pd.concat([base_df, pd.DataFrame([last_row])], ignore_index=True)

df = base_df.copy()
PIP_MULT = 100.0

tr = np.maximum(df["high"] - df["low"], np.maximum(abs(df["high"] - df["close"].shift(1)), abs(df["low"] - df["close"].shift(1))))
df["atr_15"] = tr.rolling(14).mean() * PIP_MULT
df["m15_ema20"] = df["close"].ewm(span=20, adjust=False).mean()

# Fetch USDJPY to calculate UJ momentum
rates_uj = mt5.copy_rates_range("USDJPY", mt5.TIMEFRAME_M15, WARMUP_START, END_WEEK)
df_uj = pd.DataFrame(rates_uj)
df_uj['time'] = pd.to_datetime(df_uj['time'], unit='s', utc=True) - pd.Timedelta(hours=3)
df_uj.sort_values('time', inplace=True)
df_uj['uj_ret_4b'] = (df_uj['close'] / df_uj['close'].shift(4)) - 1.0
df_uj['uj_ret_1b'] = (df_uj['close'] / df_uj['close'].shift(1)) - 1.0

df = df.merge(df_uj[['time', 'uj_ret_4b', 'uj_ret_1b']], on='time', how='left')
df['uj_ret_4b'] = df['uj_ret_4b'].ffill().bfill()

week_mask = (df["time"] >= START_WEEK) & (df["time"] <= END_WEEK)
test_df = df[week_mask].copy().reset_index(drop=True)
N = len(test_df)

for col in m1_bundle["feature_cols"]:
    if col not in test_df.columns: test_df[col] = 0.0
for col in m3_bundle["feature_cols"]:
    if col not in test_df.columns: test_df[col] = 0.0
for col in sm1_cfg["sm1_features"]:
    if col not in test_df.columns: test_df[col] = 0.0
for col in sm3_bundle["feature_cols"]:
    if col not in test_df.columns: test_df[col] = 0.0

test_df["p_m1"] = m1_bundle["model"].predict_proba(test_df[m1_bundle["feature_cols"]].values)[:, 1]
test_df["p_m3"] = m3_bundle["model"].predict_proba(test_df[m3_bundle["feature_cols"]].values)[:, 1]
test_df["p_sm1_l"] = sm1_long.predict_proba(test_df[sm1_cfg["sm1_features"]].values)[:, 1]
test_df["p_sm1_s"] = sm1_short.predict_proba(test_df[sm1_cfg["sm1_features"]].values)[:, 1]

b = mtf_bundle
test_df["p_d1"] = b["clf_d1"].predict_proba(test_df[b["d1_features"]].values)[:, 1]
test_df["p_h4"] = b["clf_h4"].predict_proba(test_df[b["h4_features"]].values)[:, 1]
test_df["p_h1"] = b["clf_h1"].predict_proba(test_df[b["h1_features"]].values)[:, 1]

times = test_df["time"].values
opens = test_df["open"].values
highs = test_df["high"].values
lows = test_df["low"].values
closes = test_df["close"].values
atrs = test_df["atr_15"].values
ema20s = test_df["m15_ema20"].values
uj_rets = test_df["uj_ret_4b"].values
hours_utc = test_df["time"].dt.hour.values

p_m1 = test_df["p_m1"].values
p_m3 = test_df["p_m3"].values
p_sm1_l = test_df["p_sm1_l"].values
p_sm1_s = test_df["p_sm1_s"].values
p_h4 = test_df["p_h4"].values
p_d1 = test_df["p_d1"].values
p_h1 = test_df["p_h1"].values

d1_ema50 = test_df["d1_ema50"].values if "d1_ema50" in test_df else closes
h4_ema50 = test_df["h4_ema50"].values if "h4_ema50" in test_df else closes
h1_ema50 = test_df["h1_ema50"].values if "h1_ema50" in test_df else closes

def run_simulation(sl_mode="fixed", sl_param=30.0, tp_param=60.0, apply_uj_filter=False, apply_news_filter=False, sniper_trend_aligned=False):
    trades = []
    
    # M1/M3 Simulation
    last_exit_m1 = -1
    for i in range(N - 1):
        if i <= last_exit_m1: continue
        h_utc = hours_utc[i]
        if not (7 <= h_utc <= 17): continue
        if apply_news_filter and h_utc in [13, 14]: continue

        # UJ momentum filter: if UJ is down > -0.05% over last 4 bars, don't buy GBPJPY
        if apply_uj_filter and uj_rets[i] < -0.0005: continue

        sig = None
        if p_m1[i] >= 0.60 and p_m3[i] >= 0.45 and p_h4[i] >= 0.53 and p_sm1_l[i] >= 0.38:
            sig = "BUY"
        elif p_m1[i] <= 0.40 and p_m3[i] >= 0.45 and p_h4[i] <= 0.47 and p_sm1_s[i] >= 0.38:
            sig = "SELL"

        if sig is None: continue

        entry_idx = i + 1
        entry_p = opens[entry_idx]
        
        if sl_mode == "fixed":
            sl_dist = sl_param
            tp_dist = tp_param
        elif sl_mode == "dynamic_atr":
            atr_val = atrs[i] if atrs[i] > 5.0 else 15.0
            sl_dist = atr_val * sl_param
            tp_dist = atr_val * tp_param
        elif sl_mode == "atr_plus_buffer":
            atr_val = atrs[i] if atrs[i] > 5.0 else 15.0
            sl_dist = (atr_val * sl_param) + 10.0
            tp_dist = atr_val * tp_param

        sl_p = entry_p - (sl_dist / PIP_MULT) if sig == "BUY" else entry_p + (sl_dist / PIP_MULT)
        tp_p = entry_p + (tp_dist / PIP_MULT) if sig == "BUY" else entry_p - (tp_dist / PIP_MULT)

        exit_p = None; exit_reason = None; exit_idx = None
        for k in range(entry_idx, min(entry_idx + 48, N)):
            h = highs[k]; l = lows[k]
            if sig == "BUY":
                if l <= sl_p: exit_p = sl_p; exit_reason = "SL"; exit_idx = k; break
                elif h >= tp_p: exit_p = tp_p; exit_reason = "TP"; exit_idx = k; break
            else:
                if h >= sl_p: exit_p = sl_p; exit_reason = "SL"; exit_idx = k; break
                elif l <= tp_p: exit_p = tp_p; exit_reason = "TP"; exit_idx = k; break

        if exit_p is None:
            exit_idx = min(entry_idx + 48 - 1, N - 1)
            exit_p = closes[exit_idx]; exit_reason = "EXPIRY"

        pnl_pips = (exit_p - entry_p) * PIP_MULT if sig == "BUY" else (entry_p - exit_p) * PIP_MULT
        pnl_r = pnl_pips / sl_dist
        pnl_dollar = pnl_r * 100.0

        trades.append({
            "strat": "M1_M3",
            "time": pd.to_datetime(times[entry_idx]),
            "dir": sig,
            "pnl": pnl_dollar,
            "pnl_pips": pnl_pips,
            "r": pnl_r,
            "reason": exit_reason
        })
        last_exit_m1 = exit_idx + 1

    # Sniper Simulation
    last_exit_sn = -1
    sl_pips_mkt = 25.0; tp_pips_mkt = 75.0
    sl_pips_lmt = 10.0; tp_pips_lmt = 90.0

    for i in range(1, N - 1):
        if i <= last_exit_sn: continue
        h_utc = hours_utc[i]
        if not (7 <= h_utc <= 17): continue
        if apply_news_filter and h_utc in [13, 14]: continue

        cur_c = closes[i]; prev_c = closes[i - 1]
        cur_e = ema20s[i]; prev_e = ema20s[i - 1]

        d1_bull = cur_c > d1_ema50[i]
        h4_bull = cur_c > h4_ema50[i]
        h1_bull = cur_c > h1_ema50[i]

        if sniper_trend_aligned:
            # Require HTF model agreement (p_d1 >= 0.50 and p_h4 >= 0.50)
            setup_l = d1_bull and h4_bull and (cur_c < h1_ema50[i]) and (p_d1[i] >= 0.50)
            setup_s = (not d1_bull) and (not h4_bull) and (cur_c > h1_ema50[i]) and (p_d1[i] <= 0.50)
        else:
            setup_l = (d1_bull and (not h4_bull) and (not h1_bull)) or ((not d1_bull) and h4_bull and h1_bull)
            setup_s = ((not d1_bull) and h4_bull and h1_bull) or (d1_bull and (not h4_bull) and (not h1_bull))

        trig_l = setup_l and (prev_c <= prev_e) and (cur_c > cur_e)
        trig_s = setup_s and (prev_c >= prev_e) and (cur_c < cur_e)

        sig = None
        if trig_l:
            if p_m3[i] >= 0.45 and p_sm1_l[i] >= 0.35: sig = "BUY"
        elif trig_s:
            if p_m3[i] >= 0.45 and p_sm1_s[i] >= 0.35: sig = "SELL"

        if sig is None: continue

        entry_idx = i + 1
        p0 = opens[entry_idx]
        is_buy = (sig == "BUY")

        sl_p_mkt = p0 - (sl_pips_mkt / PIP_MULT) if is_buy else p0 + (sl_pips_mkt / PIP_MULT)
        tp_p_mkt = p0 + (tp_pips_mkt / PIP_MULT) if is_buy else p0 - (tp_pips_mkt / PIP_MULT)

        exit_p1 = None; exit_r1 = None; exit_idx1 = None
        for k in range(entry_idx, min(entry_idx + 80, N)):
            h = highs[k]; l = lows[k]
            if is_buy:
                if l <= sl_p_mkt: exit_p1 = sl_p_mkt; exit_r1 = "SL"; exit_idx1 = k; break
                elif h >= tp_p_mkt: exit_p1 = tp_p_mkt; exit_r1 = "TP"; exit_idx1 = k; break
            else:
                if h >= sl_p_mkt: exit_p1 = sl_p_mkt; exit_r1 = "SL"; exit_idx1 = k; break
                elif l <= tp_p_mkt: exit_p1 = tp_p_mkt; exit_r1 = "TP"; exit_idx1 = k; break

        if exit_p1 is None:
            exit_idx1 = min(entry_idx + 80 - 1, N - 1)
            exit_p1 = closes[exit_idx1]; exit_r1 = "EXPIRY"

        pnl_p1 = (exit_p1 - p0) * PIP_MULT if is_buy else (p0 - exit_p1) * PIP_MULT
        pnl_r1 = pnl_p1 / sl_pips_mkt
        pnl_d1 = pnl_r1 * 50.0

        trades.append({"strat": "SNIPER_MKT", "time": pd.to_datetime(times[entry_idx]), "dir": sig, "pnl": pnl_d1, "pnl_pips": pnl_p1, "r": pnl_r1, "reason": exit_r1})
        trades.append({"strat": "SNIPER_LMT", "time": pd.to_datetime(times[entry_idx]), "dir": sig, "pnl": -50.0 if exit_r1 == "SL" else 200.0, "pnl_pips": -10.0 if exit_r1 == "SL" else 90.0, "r": -1.0 if exit_r1 == "SL" else 9.0, "reason": exit_r1})
        last_exit_sn = exit_idx1 + 1

    return trades

print("\n=== COMPARATIVE SCENARIO ANALYSIS ===")
scenarios = [
    ("Baseline (Fixed 30p SL / 60p TP, No Filters)", "fixed", 30.0, 60.0, False, False, False),
    ("Scenario A: Dynamic ATR (2.0x SL / 4.0x TP) [dual_config.json]", "dynamic_atr", 2.0, 4.0, False, False, False),
    ("Scenario B: Dynamic ATR (2.5x SL / 5.0x TP)", "dynamic_atr", 2.5, 5.0, False, False, False),
    ("Scenario C: Dynamic ATR (3.0x SL / 6.0x TP)", "dynamic_atr", 3.0, 6.0, False, False, False),
    ("Scenario D: Baseline + UJ Momentum Filter (block BUY when UJ drops)", "fixed", 30.0, 60.0, True, False, False),
    ("Scenario E: Baseline + US NFP News Filter (block 13-14 UTC)", "fixed", 30.0, 60.0, False, True, False),
    ("Scenario F: Baseline + Sniper HTF Trend Aligned (no D1- counter)", "fixed", 30.0, 60.0, False, False, True),
    ("Scenario G: Combined (Dynamic ATR 2.5x/5.0x + UJ Filter + HTF Sniper)", "dynamic_atr", 2.5, 5.0, True, False, True),
    ("Scenario H: Combined (Fixed 50p SL / 100p TP + UJ Filter + HTF Sniper)", "fixed", 50.0, 100.0, True, False, True),
    ("Scenario I: Combined (UJ Filter + News Filter + HTF Sniper)", "fixed", 30.0, 60.0, True, True, True),
]

results = []
for label, mode, sl_p, tp_p, uj_f, news_f, sn_f in scenarios:
    t = run_simulation(sl_mode=mode, sl_param=sl_p, tp_param=tp_p, apply_uj_filter=uj_f, apply_news_filter=news_f, sniper_trend_aligned=sn_f)
    if len(t) == 0:
        results.append({"Scenario": label, "Trades": 0, "Wins": 0, "Losses": 0, "WR%": 0.0, "Net $": 0.0, "PF": 0.0})
        continue
    df_t = pd.DataFrame(t)
    w = df_t[df_t["pnl"] > 0]; l = df_t[df_t["pnl"] < 0]
    wr = len(w) / len(df_t) * 100.0
    tot = df_t["pnl"].sum()
    gw = w["pnl"].sum(); gl = abs(l["pnl"].sum())
    pf = gw / gl if gl > 0 else 99.0
    results.append({
        "Scenario": label,
        "Trades": len(df_t),
        "Wins": len(w),
        "Losses": len(l),
        "WR%": round(wr, 1),
        "Net $": round(tot, 2),
        "PF": round(pf, 2)
    })

res_df = pd.DataFrame(results)
print(res_df.to_string(index=False))
