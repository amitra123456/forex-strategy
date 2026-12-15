"""
EUR/USD M15 Sniper Entry Optimization: Geometry, Modalities & Split Entry
========================================================================
Analyzes the 1st Reversal Candle Pullback Transitions for EUR/USD:
  - Combo 1 (Standard Pullback):
      BULL_BULL_BULL_BEAR -> BULL_BULL_BULL_BULL (BUY)
      BEAR_BEAR_BEAR_BULL -> BEAR_BEAR_BEAR_BEAR (SELL)
  - Combo 2 (Deep H1 Pullback):
      BULL_BULL_BEAR_BEAR -> BULL_BULL_BEAR_BULL (BUY)
      BEAR_BEAR_BULL_BULL -> BEAR_BEAR_BULL_BEAR (SELL)

Tests:
  1. SL / TP Geometry:
     Fixed Pips: 15p/45p, 20p/50p, 20p/60p, 25p/60p, 25p/75p, 30p/90p
     Dynamic ATR: 1.0x/2.0x, 1.0x/2.5x, 1.0x/3.0x, 1.2x/2.5x, 1.2x/3.0x
  2. Order Modalities:
     - 100% Market Order
     - Pure Limit Order (-2p, -3p, -4p, -5p)
     - Option 3 Split (50% Market / 50% Limit, separate targets)
     - Option 4 Split (50% Market / 50% Limit, unified price-level targets)
========================================================================
"""

import sys
import os
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import joblib
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

FEAT_PATH = PROJECT_ROOT / "data" / "processed" / "eurusd_mtf_features.parquet"
BUNDLE_PATH = PROJECT_ROOT / "models" / "live" / "EURUSD_MTF_models.joblib"

def run_entry_optimization():
    print("=" * 95)
    print("🎯 EUR/USD M15 SNIPER ENTRY OPTIMIZATION (GEOMETRY & SPLIT ENTRY)")
    print("=" * 95)

    print("Loading feature matrix and production MTF models...")
    df = pd.read_parquet(FEAT_PATH)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    bundle = joblib.load(BUNDLE_PATH)
    d1_feats = bundle["d1_features"]
    h4_feats = bundle["h4_features"]
    h1_feats = bundle["h1_features"]
    m15_feats = bundle["m15_features"]

    valid_mask = df["d1_ema200"].notna() & df["us_de_10y_spread"].notna()
    clean_df = df[valid_mask].copy().reset_index(drop=True)
    N = len(clean_df)
    print(f"Total dataset: {N:,} bars ({clean_df['time'].iloc[0]} to {clean_df['time'].iloc[-1]})")

    # Generate model probabilities
    print("Generating MTF regime probabilities...")
    clean_df["p_d1"] = bundle["clf_d1"].predict_proba(clean_df[d1_feats].values)[:, 1]
    clean_df["p_h4"] = bundle["clf_h4"].predict_proba(clean_df[h4_feats].values)[:, 1]
    clean_df["p_h1"] = bundle["clf_h1"].predict_proba(clean_df[h1_feats].values)[:, 1]
    clean_df["p_m15"] = bundle["clf_m15"].predict_proba(clean_df[m15_feats].values)[:, 1]

    d1_s = np.where(clean_df["p_d1"] >= 0.50, "BULL", "BEAR")
    h4_s = np.where(clean_df["p_h4"] >= 0.50, "BULL", "BEAR")
    h1_s = np.where(clean_df["p_h1"] >= 0.50, "BULL", "BEAR")
    m15_s = np.where(clean_df["p_m15"] >= 0.50, "BULL", "BEAR")

    clean_df["state_4way"] = [f"{d}_{h4}_{h1}_{m}" for d, h4, h1, m in zip(d1_s, h4_s, h1_s, m15_s)]
    clean_df["prev_state"] = clean_df["state_4way"].shift(1)

    opens = clean_df["open"].values
    highs = clean_df["high"].values
    lows = clean_df["low"].values
    closes = clean_df["close"].values
    atrs = (clean_df["atr_15"].values + 1e-6)
    hours = clean_df["time"].dt.hour.values
    states = clean_df["state_4way"].values
    prev_states = clean_df["prev_state"].values

    triggers = [
        ("BULL_BULL_BULL_BEAR", "BULL_BULL_BULL_BULL", "BUY", "Combo 1 (Standard)"),
        ("BEAR_BEAR_BEAR_BULL", "BEAR_BEAR_BEAR_BEAR", "SELL", "Combo 1 (Standard)"),
        ("BULL_BULL_BEAR_BEAR", "BULL_BULL_BEAR_BULL", "BUY", "Combo 2 (Deep H1)"),
        ("BEAR_BEAR_BULL_BULL", "BEAR_BEAR_BULL_BEAR", "SELL", "Combo 2 (Deep H1)")
    ]

    all_setups = []
    for f_st, t_st, side, c_type in triggers:
        for i in range(1, N - 1):
            if prev_states[i] == f_st and states[i] == t_st:
                # London & NY session: 06:00 to 18:00 UTC
                if 6 <= hours[i] <= 18:
                    all_setups.append({
                        "bar_idx": i + 1,
                        "time": clean_df["time"].iloc[i + 1],
                        "side": side,
                        "combo": c_type,
                        "trigger_bar": i
                    })

    all_setups.sort(key=lambda x: x["bar_idx"])
    print(f"Total raw transition triggers identified: {len(all_setups):,}")

    one_yr_ago = clean_df["time"].iloc[-1] - pd.Timedelta(days=365)

    # =========================================================================
    # PART 1: SL / TP GEOMETRY OPTIMIZATION (100% MARKET ENTRY)
    # =========================================================================
    print("\n" + "=" * 90)
    print("PART 1: SL / TP GEOMETRY OPTIMIZATION (MARKET ORDERS, SPREAD = 0.8 PIPS)")
    print("=" * 90)

    geometries = [
        # (name, is_atr, sl_val, tp_val, max_hold)
        ("Fixed 15p SL / 45p TP (1:3.0)", False, 15.0, 45.0, 64),
        ("Fixed 20p SL / 50p TP (1:2.5)", False, 20.0, 50.0, 64),
        ("Fixed 20p SL / 60p TP (1:3.0)", False, 20.0, 60.0, 64),
        ("Fixed 25p SL / 60p TP (1:2.4)", False, 25.0, 60.0, 64),
        ("Fixed 25p SL / 75p TP (1:3.0)", False, 25.0, 75.0, 80),
        ("Fixed 30p SL / 90p TP (1:3.0)", False, 30.0, 90.0, 80),
        ("Dynamic ATR 1.0x SL / 2.0x TP", True, 1.0, 2.0, 64),
        ("Dynamic ATR 1.0x SL / 2.5x TP", True, 1.0, 2.5, 64),
        ("Dynamic ATR 1.0x SL / 3.0x TP", True, 1.0, 3.0, 80),
        ("Dynamic ATR 1.2x SL / 2.5x TP", True, 1.2, 2.5, 64),
        ("Dynamic ATR 1.2x SL / 3.0x TP", True, 1.2, 3.0, 80),
        ("Dynamic ATR 1.5x SL / 3.0x TP", True, 1.5, 3.0, 80),
    ]

    geom_results = []
    for name, is_atr, sl_param, tp_param, max_hold in geometries:
        trades = []
        last_exit = -1

        for s in all_setups:
            idx = s["bar_idx"]
            if idx <= last_exit or idx >= N - 1:
                continue

            side = s["side"]
            p0 = opens[idx]
            cur_atr = atrs[idx]

            if is_atr:
                sl_dist = sl_param * cur_atr
                tp_dist = tp_param * cur_atr
                sl_pips = sl_dist * 10000.0
                tp_pips = tp_dist * 10000.0
            else:
                sl_pips = sl_param
                tp_pips = tp_param
                sl_dist = sl_pips / 10000.0
                tp_dist = tp_pips / 10000.0

            sl_price = p0 - sl_dist if side == "BUY" else p0 + sl_dist
            tp_price = p0 + tp_dist if side == "BUY" else p0 - tp_dist

            exit_price = None
            exit_idx = None
            for j in range(idx, min(idx + max_hold, N)):
                if side == "BUY":
                    if lows[j] <= sl_price:
                        exit_price = sl_price; exit_idx = j; break
                    elif highs[j] >= tp_price:
                        exit_price = tp_price; exit_idx = j; break
                else:
                    if highs[j] >= sl_price:
                        exit_price = sl_price; exit_idx = j; break
                    elif lows[j] <= tp_price:
                        exit_price = tp_price; exit_idx = j; break

            if exit_price is None:
                exit_idx = min(idx + max_hold - 1, N - 1)
                exit_price = closes[exit_idx]

            last_exit = exit_idx
            pip_pnl = (exit_price - p0) * 10000.0 - 0.8 if side == "BUY" else (p0 - exit_price) * 10000.0 - 0.8
            r_pnl = pip_pnl / sl_pips

            trades.append({
                "time": clean_df["time"].iloc[idx],
                "side": side,
                "r": r_pnl,
                "pips": pip_pnl,
                "is_win": r_pnl > 0
            })

        df_t = pd.DataFrame(trades)
        n_tr = len(df_t)
        if n_tr == 0:
            continue

        wr = df_t["is_win"].mean() * 100.0
        gp = df_t[df_t["r"] > 0]["r"].sum()
        gl = abs(df_t[df_t["r"] < 0]["r"].sum())
        pf = (gp / gl) if gl > 0 else 99.0
        net_r = df_t["r"].sum()
        net_pips = df_t["pips"].sum()

        cum_r = df_t["r"].cumsum()
        max_dd = (cum_r.cummax() - cum_r).max()

        # 1-Year Holdout
        df_1y = df_t[df_t["time"] >= one_yr_ago]
        w_1y = df_1y["is_win"].mean() * 100.0 if len(df_1y) > 0 else 0.0
        gp_1y = df_1y[df_1y["r"] > 0]["r"].sum() if len(df_1y) > 0 else 0.0
        gl_1y = abs(df_1y[df_1y["r"] < 0]["r"].sum()) if len(df_1y) > 0 else 1.0
        pf_1y = (gp_1y / gl_1y) if gl_1y > 0 else 99.0
        net_r_1y = df_1y["r"].sum() if len(df_1y) > 0 else 0.0

        geom_results.append({
            "Geometry": name,
            "Trades (4Y)": n_tr,
            "Win Rate": f"{wr:.1f}%",
            "PF": round(pf, 2),
            "Net R (4Y)": round(net_r, 1),
            "Net Pips": round(net_pips, 1),
            "Max DD (R)": round(max_dd, 1),
            "1Y Trades": len(df_1y),
            "1Y WR": f"{w_1y:.1f}%",
            "1Y PF": round(pf_1y, 2),
            "1Y Net R": round(net_r_1y, 1),
            "raw_net_r": net_r
        })

    df_geom = pd.DataFrame(geom_results).sort_values("raw_net_r", ascending=False)
    disp_cols = ["Geometry", "Trades (4Y)", "Win Rate", "PF", "Net R (4Y)", "Net Pips", "Max DD (R)", "1Y Trades", "1Y WR", "1Y PF", "1Y Net R"]
    print(df_geom[disp_cols].to_string(index=False))

    # =========================================================================
    # PART 2: ORDER EXECUTION MODALITY OPTIMIZATION
    # =========================================================================
    print("\n" + "=" * 90)
    print("PART 2: ORDER EXECUTION MODALITY OPTIMIZATION (MARKET, LIMIT, SPLIT ENTRIES)")
    print("=" * 90)

    # Test top geometries with split entry variants
    test_specs = [
        # (base_sl, base_tp, limit_offset, max_wait, max_hold)
        ("Fixed 20p SL / 60p TP", 20.0, 60.0, 3.0, 16, 64),
        ("Fixed 20p SL / 60p TP", 20.0, 60.0, 4.0, 16, 64),
        ("Fixed 20p SL / 60p TP", 20.0, 60.0, 5.0, 16, 64),
        ("Fixed 25p SL / 75p TP", 25.0, 75.0, 3.0, 16, 80),
        ("Fixed 25p SL / 75p TP", 25.0, 75.0, 4.0, 16, 80),
        ("Fixed 25p SL / 75p TP", 25.0, 75.0, 5.0, 16, 80),
    ]

    modality_results = []

    for geom_lbl, base_sl, base_tp, lmt_offset, max_wait, max_hold in test_specs:
        # Modalities:
        # 1. 100% Market
        # 2. Pure Limit (100% Limit @ offset)
        # 3. Option 3 Split (50% Market / 50% Limit, separate targets)
        # 4. Option 4 Split (50% Market / 50% Limit, unified price targets)
        modalities = ["100% Market", "Pure Limit", "Option 3 Split", "Option 4 Split"]

        for mod in modalities:
            mkt_trades = []
            lmt_trades = []
            last_exit = -1

            for s in all_setups:
                idx = s["bar_idx"]
                if idx <= last_exit or idx >= N - 1:
                    continue

                side = s["side"]
                p0 = opens[idx]

                sl_dist = base_sl / 10000.0
                tp_dist = base_tp / 10000.0
                off_dist = lmt_offset / 10000.0

                sl_price_mkt = p0 - sl_dist if side == "BUY" else p0 + sl_dist
                tp_price_mkt = p0 + tp_dist if side == "BUY" else p0 - tp_dist
                lmt_entry_price = p0 - off_dist if side == "BUY" else p0 + off_dist

                if mod == "Option 4 Split":
                    # Unified price-level targets: limit uses the same SL and TP prices as market!
                    sl_price_lmt = sl_price_mkt
                    tp_price_lmt = tp_price_mkt
                    sl_pips_lmt = base_sl - lmt_offset
                else:
                    # Separate targets (Option 3 or Pure Limit)
                    sl_price_lmt = lmt_entry_price - sl_dist if side == "BUY" else lmt_entry_price + sl_dist
                    tp_price_lmt = lmt_entry_price + tp_dist if side == "BUY" else lmt_entry_price - tp_dist
                    sl_pips_lmt = base_sl

                # Simulate Market tranche
                exit_mkt = None; exit_mkt_idx = None
                if mod in ("100% Market", "Option 3 Split", "Option 4 Split"):
                    for j in range(idx, min(idx + max_hold, N)):
                        if side == "BUY":
                            if lows[j] <= sl_price_mkt: exit_mkt = sl_price_mkt; exit_mkt_idx = j; break
                            elif highs[j] >= tp_price_mkt: exit_mkt = tp_price_mkt; exit_mkt_idx = j; break
                        else:
                            if highs[j] >= sl_price_mkt: exit_mkt = sl_price_mkt; exit_mkt_idx = j; break
                            elif lows[j] <= tp_price_mkt: exit_mkt = tp_price_mkt; exit_mkt_idx = j; break
                    if exit_mkt is None:
                        exit_mkt_idx = min(idx + max_hold - 1, N - 1); exit_mkt = closes[exit_mkt_idx]

                # Simulate Limit tranche
                lmt_filled = False; lmt_fill_idx = None; exit_lmt = None; exit_lmt_idx = None
                if mod in ("Pure Limit", "Option 3 Split", "Option 4 Split"):
                    for j in range(idx, min(idx + max_wait, N)):
                        if side == "BUY" and lows[j] <= lmt_entry_price:
                            lmt_filled = True; lmt_fill_idx = j; break
                        elif side == "SELL" and highs[j] >= lmt_entry_price:
                            lmt_filled = True; lmt_fill_idx = j; break

                    if lmt_filled:
                        for j in range(lmt_fill_idx, min(idx + max_hold, N)):
                            if side == "BUY":
                                if lows[j] <= sl_price_lmt: exit_lmt = sl_price_lmt; exit_lmt_idx = j; break
                                elif highs[j] >= tp_price_lmt: exit_lmt = tp_price_lmt; exit_lmt_idx = j; break
                            else:
                                if highs[j] >= sl_price_lmt: exit_lmt = sl_price_lmt; exit_lmt_idx = j; break
                                elif lows[j] <= tp_price_lmt: exit_lmt = tp_price_lmt; exit_lmt_idx = j; break
                        if exit_lmt is None:
                            exit_lmt_idx = min(idx + max_hold - 1, N - 1); exit_lmt = closes[exit_lmt_idx]

                # Determine trade resolution and next available bar
                if mod == "100% Market":
                    last_exit = exit_mkt_idx
                    pip_mkt = (exit_mkt - p0) * 10000.0 - 0.8 if side == "BUY" else (p0 - exit_mkt) * 10000.0 - 0.8
                    r_mkt = pip_mkt / base_sl
                    mkt_trades.append({"time": clean_df["time"].iloc[idx], "r": r_mkt, "pips": pip_mkt, "is_win": r_mkt > 0})

                elif mod == "Pure Limit":
                    last_exit = exit_lmt_idx if lmt_filled else idx + max_wait
                    if lmt_filled:
                        pip_lmt = (exit_lmt - lmt_entry_price) * 10000.0 - 0.8 if side == "BUY" else (lmt_entry_price - exit_lmt) * 10000.0 - 0.8
                        r_lmt = pip_lmt / sl_pips_lmt
                        lmt_trades.append({"time": clean_df["time"].iloc[lmt_fill_idx], "r": r_lmt, "pips": pip_lmt, "is_win": r_lmt > 0})

                else: # Split Entry
                    last_exit = max(exit_mkt_idx or idx, exit_lmt_idx or idx)
                    pip_mkt = (exit_mkt - p0) * 10000.0 - 0.8 if side == "BUY" else (p0 - exit_mkt) * 10000.0 - 0.8
                    r_mkt = pip_mkt / base_sl
                    mkt_trades.append({"time": clean_df["time"].iloc[idx], "r": r_mkt, "pips": pip_mkt, "is_win": r_mkt > 0})

                    if lmt_filled:
                        pip_lmt = (exit_lmt - lmt_entry_price) * 10000.0 - 0.8 if side == "BUY" else (lmt_entry_price - exit_lmt) * 10000.0 - 0.8
                        r_lmt = pip_lmt / sl_pips_lmt
                        lmt_trades.append({"time": clean_df["time"].iloc[lmt_fill_idx], "r": r_lmt, "pips": pip_lmt, "is_win": r_lmt > 0})

            df_m = pd.DataFrame(mkt_trades)
            df_l = pd.DataFrame(lmt_trades)

            if mod == "100% Market":
                all_r = df_m["r"]
                all_pips = df_m["pips"]
                fill_rate = 100.0
                setups_cnt = len(df_m)
            elif mod == "Pure Limit":
                if len(df_l) == 0: continue
                all_r = df_l["r"]
                all_pips = df_l["pips"]
                setups_cnt = len(all_setups)
                fill_rate = (len(df_l) / setups_cnt) * 100.0
            else:
                all_r = pd.concat([df_m["r"], df_l["r"]])
                all_pips = pd.concat([df_m["pips"], df_l["pips"]])
                setups_cnt = len(df_m)
                fill_rate = (len(df_l) / setups_cnt) * 100.0

            all_wins = all_r > 0
            wr = all_wins.mean() * 100.0
            gp = all_r[all_wins].sum()
            gl = abs(all_r[~all_wins].sum())
            pf = (gp / gl) if gl > 0 else 99.0
            net_r = all_r.sum()
            net_pips = all_pips.sum()

            cum_r = all_r.cumsum()
            max_dd = (cum_r.cummax() - cum_r).max()

            # 1-Year Holdout
            m_1y = df_m[df_m["time"] >= one_yr_ago] if len(df_m) > 0 else pd.DataFrame()
            l_1y = df_l[df_l["time"] >= one_yr_ago] if len(df_l) > 0 else pd.DataFrame()
            r_1y = pd.concat([m_1y["r"] if len(m_1y)>0 else pd.Series([]), l_1y["r"] if len(l_1y)>0 else pd.Series([])])
            w_1y = (r_1y > 0).mean() * 100.0 if len(r_1y) > 0 else 0.0
            gp_1y = r_1y[r_1y > 0].sum() if len(r_1y) > 0 else 0.0
            gl_1y = abs(r_1y[r_1y < 0].sum()) if len(r_1y) > 0 else 1.0
            pf_1y = (gp_1y / gl_1y) if gl_1y > 0 else 99.0
            net_r_1y = r_1y.sum() if len(r_1y) > 0 else 0.0

            modality_results.append({
                "Configuration": f"{geom_lbl} | {mod} (-{int(lmt_offset)}p)",
                "Modality": mod,
                "Setups": setups_cnt,
                "Fills": len(all_r),
                "Fill %": f"{fill_rate:.1f}%",
                "Win Rate": f"{wr:.1f}%",
                "PF": round(pf, 2),
                "Net R (4Y)": round(net_r, 1),
                "Net Pips": round(net_pips, 1),
                "Max DD (R)": round(max_dd, 1),
                "1Y Fills": len(r_1y),
                "1Y WR": f"{w_1y:.1f}%",
                "1Y PF": round(pf_1y, 2),
                "1Y Net R": round(net_r_1y, 1),
                "raw_net_r": net_r
            })

    df_mod = pd.DataFrame(modality_results).sort_values("raw_net_r", ascending=False)
    print("\n" + "=" * 125)
    print("🏆 EUR/USD M15 ORDER MODALITY & SPLIT ENTRY LEADERBOARD")
    print("=" * 125)
    disp_cols = ["Configuration", "Setups", "Fills", "Fill %", "Win Rate", "PF", "Net R (4Y)", "Net Pips", "Max DD (R)", "1Y Fills", "1Y WR", "1Y PF", "1Y Net R"]
    print(df_mod[disp_cols].to_string(index=False))

    return df_geom, df_mod

if __name__ == "__main__":
    run_entry_optimization()
