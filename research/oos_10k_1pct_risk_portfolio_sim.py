"""
Out-of-Sample ($10,000 Capital, 1.0% Risk/Trade) Portfolio & Trade Statistics Audit
===================================================================================
Evaluates the exact 40,000-bar Blind Walk-Forward OOS period ([60,000 .. 100,000])
under a $10,000 starting investment with 1.0% risk per trade ($100 per 1R fixed
risk AND 1.0% dynamic compounded risk) across EUR/USD, GBP/USD, and USD/JPY.
"""
import os
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import lightgbm as lgb

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.simulation_engine import run_forex_simulation
from config.sessions import MASTER_SESSION_WINDOWS
from research.alpha_lab_feature_matrix import (
    load_synchronized_multi_asset_universe,
    build_full_alpha_feature_blocks,
    build_orthogonal_m3_features,
    PIP_MULT,
)
from research.alpha_lab_causal_m1_m3_walkforward import (
    add_intraday_synthetic_macro_and_derivatives,
    get_causal_prod_baseline_features,
    build_triple_barrier_labels,
)
from research.alpha_lab_phase6_strategy_and_usdjpy_deep_dive import (
    build_usdjpy_live_bot_features,
)
from research.optimize_dynamic_atr_tp_sl import precompute_m1_walkforward_probs


def get_m1_m3_oos_trades(
    df: pd.DataFrame,
    symbol: str,
    p_m1_oos_wf: np.ndarray,
    m3_long_df: pd.DataFrame,
    m3_short_df: pd.DataFrame,
    m3_cols: List[str],
    half_life_days: int,
    sl_m: float,
    tp_m: float,
    hold_b: int,
    l_thr: float,
    s_thr: float,
    m3_thr: float,
    sess_win,
    spread_pips: float,
    use_alpha_exit: bool,
    use_orthogonal_m3: bool = True,
) -> pd.DataFrame:
    n_bars = len(df)
    purge_gap = 32
    times = pd.to_datetime(df["time"], utc=True)

    if use_orthogonal_m3:
        use_m3_cols = m3_cols
        l_df = m3_long_df
        s_df = m3_short_df
    else:
        l_df = m3_long_df.copy()
        s_df = m3_short_df.copy()
        l_df["primary_prob"] = p_m1_oos_wf
        s_df["primary_prob"] = p_m1_oos_wf
        l_df["conviction_strength"] = np.abs(p_m1_oos_wf - 0.50)
        s_df["conviction_strength"] = np.abs(p_m1_oos_wf - 0.50)
        use_m3_cols = ["primary_prob", "conviction_strength"] + m3_cols

    l_vals = l_df[use_m3_cols].values
    s_vals = s_df[use_m3_cols].values

    params_m3 = {
        "objective": "binary", "boosting_type": "gbdt", "learning_rate": 0.03,
        "n_estimators": 160, "max_depth": 4, "num_leaves": 15, "min_child_samples": 60,
        "subsample": 0.80, "colsample_bytree": 0.80, "reg_alpha": 1.2, "reg_lambda": 3.0,
        "random_state": 42, "verbose": -1, "n_jobs": -1
    }

    t_idx, t_lbl, t_dir = build_triple_barrier_labels(
        df, symbol, p_m1_oos_wf, long_thr=0.52, short_thr=0.48,
        sl_atr_mult=sl_m, tp_atr_mult=tp_m, max_hold=hold_b
    )

    p_m3_long = np.full(n_bars, 0.50, dtype=np.float64)
    p_m3_short = np.full(n_bars, 0.50, dtype=np.float64)
    folds = [(60000, 70000), (70000, 80000), (80000, 90000), (90000, n_bars)]

    for test_s, test_e in folds:
        tr_end = test_s - purge_gap
        mask_m3 = (t_idx >= 300) & (t_idx < (tr_end - hold_b))
        if np.sum(mask_m3) > 80:
            idx_m3 = t_idx[mask_m3]
            y_m3_tr = t_lbl[mask_m3]
            dir_m3_tr = t_dir[mask_m3]
            X_m3_tr = np.where((dir_m3_tr == 1)[:, None], l_vals[idx_m3], s_vals[idx_m3])
            d_m3 = (times.iloc[idx_m3[-1]] - times.iloc[idx_m3]).dt.total_seconds() / 86400.0
            w_m3 = np.exp(-np.log(2.0) * d_m3 / float(half_life_days)).to_numpy(copy=True)
            w_m3 = w_m3 / np.mean(w_m3)
            clf_m3 = lgb.LGBMClassifier(**params_m3)
            clf_m3.fit(X_m3_tr, y_m3_tr, sample_weight=w_m3)
            p_m3_long[test_s:test_e] = clf_m3.predict_proba(l_vals[test_s:test_e])[:, 1]
            p_m3_short[test_s:test_e] = clf_m3.predict_proba(s_vals[test_s:test_e])[:, 1]

    df_oos = df.iloc[60000:].copy().reset_index(drop=True)
    trades_df, _, _ = run_forex_simulation(
        df=df_oos, symbol=symbol, target_mode="Dynamic ATR Multipliers",
        sl_atr_mult=sl_m, tp_atr_mult=tp_m, max_hold_bars=hold_b,
        session_allowed=sess_win, spread_pips=spread_pips, lot_size=0.20,
        capital=10000.0, engine_mode="LightGBM ML Conviction",
        long_thresh=l_thr, short_thresh=s_thr,
        enable_breakeven=False, use_model3_gate=True, model3_threshold=m3_thr,
        enable_rolling_alpha_exit=use_alpha_exit,
        ml_probs_custom=p_m1_oos_wf[60000:],
        m3_probs_long=p_m3_long[60000:],
        m3_probs_short=p_m3_short[60000:]
    )
    if trades_df is None or len(trades_df) == 0:
        return pd.DataFrame()
    trades_df = trades_df.copy()
    trades_df["entry_time"] = pd.to_datetime(trades_df["entry_time"], utc=True)
    trades_df["exit_time"] = pd.to_datetime(trades_df["exit_time"], utc=True)
    trades_df["pnl_r"] = trades_df["pips"] / np.maximum(trades_df["sl_pips"], 1.0)
    trades_df["engine"] = "M1+M3 Momentum"
    return trades_df


def compute_detailed_stats(trades_df: pd.DataFrame, oos_years: float, initial_capital: float = 10000.0, risk_pct: float = 0.01) -> Dict[str, float]:
    if trades_df is None or len(trades_df) == 0:
        return {}
    df = trades_df.sort_values("exit_time").reset_index(drop=True)
    n_trades = len(df)
    r_arr = df["pnl_r"].values
    pips_arr = df["pips"].values

    wins = r_arr > 0
    losses = r_arr <= 0
    n_wins = int(np.sum(wins))
    n_losses = int(np.sum(losses))
    wr_pct = 100.0 * n_wins / n_trades

    gross_win_r = float(np.sum(r_arr[wins])) if n_wins > 0 else 0.0
    gross_loss_r = float(np.abs(np.sum(r_arr[losses]))) if n_losses > 0 else 1e-9
    pf = gross_win_r / max(gross_loss_r, 1e-9)

    net_r = float(np.sum(r_arr))
    net_pips = float(np.sum(pips_arr))
    exp_r = float(np.mean(r_arr))
    exp_pips = float(np.mean(pips_arr))

    avg_win_r = float(np.mean(r_arr[wins])) if n_wins > 0 else 0.0
    avg_loss_r = float(np.mean(r_arr[losses])) if n_losses > 0 else 0.0
    avg_win_pips = float(np.mean(pips_arr[wins])) if n_wins > 0 else 0.0
    avg_loss_pips = float(np.mean(pips_arr[losses])) if n_losses > 0 else 0.0
    payoff_ratio = abs(avg_win_r / avg_loss_r) if avg_loss_r != 0 else 0.0

    # 1. Fixed 1% ($100) risk per trade on $10,000 initial capital
    risk_dollars = initial_capital * risk_pct  # $100.00
    fixed_pnl_dollars = r_arr * risk_dollars
    fixed_cum_eq = initial_capital + np.cumsum(fixed_pnl_dollars)
    fixed_final_eq = float(fixed_cum_eq[-1])
    fixed_net_profit = fixed_final_eq - initial_capital
    fixed_total_ret_pct = 100.0 * (fixed_net_profit / initial_capital)
    fixed_ann_ret_pct = fixed_total_ret_pct / oos_years

    peaks_fixed = np.maximum.accumulate(np.insert(fixed_cum_eq, 0, initial_capital))
    dd_dollars_fixed = peaks_fixed - np.insert(fixed_cum_eq, 0, initial_capital)
    dd_pct_fixed = 100.0 * dd_dollars_fixed / peaks_fixed
    max_dd_dollars_fixed = float(np.max(dd_dollars_fixed))
    max_dd_pct_fixed = float(np.max(dd_pct_fixed))
    max_dd_r = max_dd_dollars_fixed / risk_dollars

    # 2. Compounded 1% dynamic equity risk per trade
    comp_eq = np.empty(n_trades + 1, dtype=np.float64)
    comp_eq[0] = initial_capital
    for idx, r_val in enumerate(r_arr):
        step_ret = max(-0.95, risk_pct * r_val)
        comp_eq[idx + 1] = comp_eq[idx] * (1.0 + step_ret)
    comp_final_eq = float(comp_eq[-1])
    comp_net_profit = comp_final_eq - initial_capital
    comp_total_ret_pct = 100.0 * (comp_net_profit / initial_capital)
    cagr_pct = 100.0 * ((comp_final_eq / initial_capital) ** (1.0 / oos_years) - 1.0) if comp_final_eq > 0 else -100.0
    peaks_comp = np.maximum.accumulate(comp_eq)
    max_dd_pct_comp = float(np.max(100.0 * (peaks_comp - comp_eq) / peaks_comp))

    # Daily equity curve for annualized Sharpe & Sortino
    df["exit_day"] = df["exit_time"].dt.floor("D")
    daily_r = df.groupby("exit_day")["pnl_r"].sum()
    all_days = pd.date_range(df["entry_time"].min().floor("D"), df["exit_time"].max().floor("D"), freq="B")
    daily_r_full = daily_r.reindex(all_days, fill_value=0.0).values
    std_d = float(np.std(daily_r_full))
    sharpe = (float(np.mean(daily_r_full)) / std_d) * np.sqrt(252.0) if std_d > 1e-9 else 0.0
    downside_d = daily_r_full[daily_r_full < 0]
    down_std = float(np.sqrt(np.mean(downside_d ** 2))) if len(downside_d) > 0 else 1e-9
    sortino = (float(np.mean(daily_r_full)) / down_std) * np.sqrt(252.0) if down_std > 1e-9 else 0.0
    calmar = fixed_ann_ret_pct / max(max_dd_pct_fixed, 0.01)

    max_win_streak = 0
    max_loss_streak = 0
    cur_w = 0
    cur_l = 0
    for w in wins:
        if w:
            cur_w += 1
            cur_l = 0
            if cur_w > max_win_streak:
                max_win_streak = cur_w
        else:
            cur_l += 1
            cur_w = 0
            if cur_l > max_loss_streak:
                max_loss_streak = cur_l

    reasons = df["reason"].value_counts(normalize=True) * 100.0 if "reason" in df.columns else pd.Series()
    tp_exit_pct = float(reasons.get("Take-Profit", 0.0))
    alpha_exit_pct = float(reasons.get("Rolling Conviction Exit", 0.0))
    sl_exit_pct = float(reasons.get("Stop-Loss", 0.0))
    time_exit_pct = float(reasons.get("Max-Hold Time", 0.0))

    long_df = df[df["direction"] == "BUY"]
    short_df = df[df["direction"] == "SELL"]
    long_trades = len(long_df)
    short_trades = len(short_df)
    long_wr = 100.0 * float(np.mean(long_df["pnl_r"] > 0)) if long_trades > 0 else 0.0
    short_wr = 100.0 * float(np.mean(short_df["pnl_r"] > 0)) if short_trades > 0 else 0.0
    long_net_r = float(long_df["pnl_r"].sum()) if long_trades > 0 else 0.0
    short_net_r = float(short_df["pnl_r"].sum()) if short_trades > 0 else 0.0

    avg_hold_bars = float(df["bars_held"].mean()) if "bars_held" in df.columns else 0.0
    avg_sl_pips = float(df["sl_pips"].mean()) if "sl_pips" in df.columns else 0.0
    avg_tp_pips = float(df["tp_pips"].mean()) if "tp_pips" in df.columns else 0.0

    return {
        "Trades": n_trades,
        "Trades_Per_Yr": round(n_trades / oos_years, 1),
        "Wins": n_wins,
        "Losses": n_losses,
        "Win_Rate%": round(wr_pct, 2),
        "Profit_Factor": round(pf, 2),
        "Payoff_Ratio": round(payoff_ratio, 2),
        "Total_Pips": round(net_pips, 1),
        "Total_R": round(net_r, 2),
        "Exp_R": round(exp_r, 4),
        "Exp_Dollars_10k": round(exp_r * risk_dollars, 2),
        "Avg_Win_R": round(avg_win_r, 2),
        "Avg_Loss_R": round(avg_loss_r, 2),
        "Avg_Win_Pips": round(avg_win_pips, 1),
        "Avg_Loss_Pips": round(avg_loss_pips, 1),
        "Avg_SL_Pips": round(avg_sl_pips, 1),
        "Avg_TP_Pips": round(avg_tp_pips, 1),
        "Avg_Hold_Hours": round(avg_hold_bars * 0.25, 2),
        "Fixed1%_Net_Profit$": round(fixed_net_profit, 2),
        "Fixed1%_Final_Eq$": round(fixed_final_eq, 2),
        "Fixed1%_Total_Ret%": round(fixed_total_ret_pct, 2),
        "Fixed1%_Annualized_Ret%": round(fixed_ann_ret_pct, 2),
        "Fixed1%_MaxDD$": round(max_dd_dollars_fixed, 2),
        "Fixed1%_MaxDD%": round(max_dd_pct_fixed, 2),
        "MaxDD_R": round(max_dd_r, 2),
        "Comp1%_Net_Profit$": round(comp_net_profit, 2),
        "Comp1%_Final_Eq$": round(comp_final_eq, 2),
        "Comp1%_Total_Ret%": round(comp_total_ret_pct, 2),
        "Comp1%_CAGR%": round(cagr_pct, 2),
        "Comp1%_MaxDD%": round(max_dd_pct_comp, 2),
        "Sharpe": round(sharpe, 2),
        "Sortino": round(sortino, 2),
        "Calmar": round(calmar, 2),
        "Max_Win_Streak": max_win_streak,
        "Max_Loss_Streak": max_loss_streak,
        "TP_Exit%": round(tp_exit_pct, 1),
        "Alpha_Exit%": round(alpha_exit_pct, 1),
        "SL_Exit%": round(sl_exit_pct, 1),
        "Time_Exit%": round(time_exit_pct, 1),
        "Long_Trades": long_trades,
        "Long_WR%": round(long_wr, 1),
        "Long_Net_R": round(long_net_r, 2),
        "Short_Trades": short_trades,
        "Short_WR%": round(short_wr, 1),
        "Short_Net_R": round(short_net_r, 2),
    }


def main():
    universe = load_synchronized_multi_asset_universe()
    sess_win = MASTER_SESSION_WINDOWS.get("All Sessions (24/5 Global)")
    df_sample = universe["EURUSD"]
    t_start = pd.to_datetime(df_sample["time"].iloc[60000], utc=True)
    t_end = pd.to_datetime(df_sample["time"].iloc[-1], utc=True)
    oos_days = (t_end - t_start).total_seconds() / 86400.0
    oos_years = oos_days / 365.25
    print(f"OOS Window: {t_start} -> {t_end} ({oos_days:.1f} calendar days = {oos_years:.3f} years)")

    pair_settings = {
        "EURUSD": {
            "horizon": 10, "hl": 180, "spread": 0.8,
            "curr_sl": 1.50, "curr_tp": 2.50, "curr_hold": 16,
            "prop_sl": 1.25, "prop_tp": 2.00, "prop_hold": 16,
            "l_thr": 0.55, "s_thr": 0.45, "m3_thr": 0.52,
        },
        "GBPUSD": {
            "horizon": 8, "hl": 180, "spread": 1.0,
            "curr_sl": 1.85, "curr_tp": 2.85, "curr_hold": 16,
            "prop_sl": 1.25, "prop_tp": 2.25, "prop_hold": 16,
            "l_thr": 0.55, "s_thr": 0.45, "m3_thr": 0.52,
        },
        "USDJPY": {
            "horizon": 8, "hl": 180, "spread": 0.9,
            "curr_sl": 2.00, "curr_tp": 2.80, "curr_hold": 16,
            "prop_sl": 1.50, "prop_tp": 2.00, "prop_hold": 16,
            "l_thr": 0.56, "s_thr": 0.44, "m3_thr": 0.52,
        },
    }

    curr_trades_list = []
    prop_trades_list = []
    summary_rows = []

    for sym, cfg in pair_settings.items():
        print(f"\nEvaluating {sym} OOS Trade Ledger...")
        df, feat_df, blocks = build_full_alpha_feature_blocks(sym, universe)
        synth_df, synth_cols = add_intraday_synthetic_macro_and_derivatives(df, feat_df, sym, universe)
        m3_l_df, m3_cols = build_orthogonal_m3_features(feat_df, direction=1)
        m3_s_df, _ = build_orthogonal_m3_features(feat_df, direction=-1)

        prod_df, prod_cols = get_causal_prod_baseline_features(df, sym)
        prod_prefixed = [f"prod_{c}" for c in prod_cols]
        prod_df.columns = prod_prefixed
        comb_df = pd.concat([feat_df, synth_df, prod_df], axis=1)

        b0, b1, b2, b3 = blocks["B0_BASE"], blocks["B1_DIFF1"], blocks["B2_DIFF2"], blocks["B3_ADV_QUANT"]
        full_engineered_pool = list(dict.fromkeys(b0 + synth_cols + b1 + b2 + b3))

        horizon = cfg["horizon"]
        fwd_ret = df["close"].shift(-horizon) - df["close"]
        y_m1 = (fwd_ret > 0).astype(float).to_numpy(copy=True)
        y_m1[np.isnan(fwd_ret)] = np.nan

        is_mask = (np.arange(len(df)) >= 300) & (np.arange(len(df)) < 59950) & ~np.isnan(y_m1)
        times = pd.to_datetime(df["time"], utc=True)
        d_days = (times.iloc[is_mask].max() - times.iloc[is_mask]).dt.total_seconds() / 86400.0
        w_is = np.exp(-np.log(2.0) * d_days / float(cfg["hl"])).to_numpy(copy=True)
        clf_rank = lgb.LGBMClassifier(
            n_estimators=220, learning_rate=0.03, max_depth=5, num_leaves=22,
            min_child_samples=80, subsample=0.8, colsample_bytree=0.8,
            reg_alpha=1.0, reg_lambda=2.5, random_state=42, verbose=-1, n_jobs=-1
        ).fit(comb_df.loc[is_mask, full_engineered_pool].values, y_m1[is_mask], sample_weight=w_is)
        imp_df = pd.DataFrame({
            "feature": full_engineered_pool,
            "gain": clf_rank.booster_.feature_importance(importance_type="gain"),
        }).sort_values("gain", ascending=False)
        new_candidates = synth_cols + b1 + b2 + b3 + ["sweep_high_decay", "sweep_low_decay", "csi_diff_1", "csi_diff_4", "csi_diff_16"]
        top_20_new = imp_df[imp_df["feature"].isin(new_candidates)].head(20)["feature"].tolist()

        if sym == "EURUSD":
            prop_cols = prod_prefixed
        elif sym == "GBPUSD":
            prop_cols = list(dict.fromkeys(prod_prefixed + top_20_new))
        else:
            prop_cols = prod_prefixed

        if sym == "USDJPY":
            uj_df, uj_specs = build_usdjpy_live_bot_features(df, feat_df, synth_df, universe)
            _, p_m1_curr = precompute_m1_walkforward_probs(
                df=df, X_df=uj_df, feature_cols=uj_specs["1. USDJPY_LIVE_PROD_38 (Raw Macro Levels)"],
                y_m1=y_m1, half_life_days=cfg["hl"]
            )
        else:
            _, p_m1_curr = precompute_m1_walkforward_probs(
                df=df, X_df=comb_df, feature_cols=prod_prefixed,
                y_m1=y_m1, half_life_days=cfg["hl"]
            )

        _, p_m1_prop = precompute_m1_walkforward_probs(
            df=df, X_df=comb_df, feature_cols=prop_cols,
            y_m1=y_m1, half_life_days=cfg["hl"]
        )

        t_curr = get_m1_m3_oos_trades(
            df=df, symbol=sym, p_m1_oos_wf=p_m1_curr,
            m3_long_df=m3_l_df, m3_short_df=m3_s_df, m3_cols=m3_cols,
            half_life_days=cfg["hl"], sl_m=cfg["curr_sl"], tp_m=cfg["curr_tp"], hold_b=cfg["curr_hold"],
            l_thr=cfg["l_thr"], s_thr=cfg["s_thr"], m3_thr=cfg["m3_thr"],
            sess_win=sess_win, spread_pips=cfg["spread"], use_alpha_exit=False,
            use_orthogonal_m3=False,
        )
        t_prop = get_m1_m3_oos_trades(
            df=df, symbol=sym, p_m1_oos_wf=p_m1_prop,
            m3_long_df=m3_l_df, m3_short_df=m3_s_df, m3_cols=m3_cols,
            half_life_days=cfg["hl"], sl_m=cfg["prop_sl"], tp_m=cfg["prop_tp"], hold_b=cfg["prop_hold"],
            l_thr=cfg["l_thr"], s_thr=cfg["s_thr"], m3_thr=cfg["m3_thr"],
            sess_win=sess_win, spread_pips=cfg["spread"], use_alpha_exit=False,
            use_orthogonal_m3=True,
        )

        curr_trades_list.append(t_curr)
        prop_trades_list.append(t_prop)

        st_curr = compute_detailed_stats(t_curr, oos_years)
        st_curr["Portfolio"] = f"{sym} (Current Baseline)"
        summary_rows.append(st_curr)

        st_prop = compute_detailed_stats(t_prop, oos_years)
        st_prop["Portfolio"] = f"{sym} (Promoted Alpha Lab)"
        summary_rows.append(st_prop)

    all_curr = pd.concat(curr_trades_list, ignore_index=True).sort_values("exit_time").reset_index(drop=True)
    all_prop = pd.concat(prop_trades_list, ignore_index=True).sort_values("exit_time").reset_index(drop=True)

    st_all_curr = compute_detailed_stats(all_curr, oos_years)
    st_all_curr["Portfolio"] = "ALL 3 PAIRS COMBINED (Current Baseline)"
    summary_rows.append(st_all_curr)

    st_all_prop = compute_detailed_stats(all_prop, oos_years)
    st_all_prop["Portfolio"] = "ALL 3 PAIRS COMBINED (Promoted Alpha Lab)"
    summary_rows.append(st_all_prop)

    res_df = pd.DataFrame(summary_rows)
    cols_first = ["Portfolio"] + [c for c in res_df.columns if c != "Portfolio"]
    res_df = res_df[cols_first]
    res_df.to_csv(ROOT / "research" / "oos_10k_1pct_risk_detailed_stats.csv", index=False)
    all_prop.to_csv(ROOT / "research" / "oos_10k_promoted_trades_ledger.csv", index=False)

    # Year-by-year breakdown for Promoted 3-Pair Portfolio
    all_prop["Year"] = all_prop["exit_time"].dt.year
    print("\n================ YEAR-BY-YEAR OOS BREAKDOWN (PROMOTED 3-PAIR PORTFOLIO, $10K @ 1% RISK) ================")
    yr_rows = []
    running_eq = 10000.0
    for yr, grp in all_prop.groupby("Year"):
        n_t = len(grp)
        w_r = 100.0 * float((grp["pnl_r"] > 0).mean())
        gw = float(grp.loc[grp["pnl_r"] > 0, "pnl_r"].sum())
        gl = float(abs(grp.loc[grp["pnl_r"] <= 0, "pnl_r"].sum()))
        pf = gw / max(gl, 1e-9)
        net_r = float(grp["pnl_r"].sum())
        net_p = float(grp["pips"].sum())
        fixed_d = net_r * 100.0
        start_eq = running_eq
        for r_v in grp["pnl_r"].values:
            running_eq *= (1.0 + 0.01 * r_v)
        comp_ret_yr = 100.0 * (running_eq - start_eq) / start_eq
        yr_rows.append({
            "Year": yr, "Trades": n_t, "Win_Rate%": round(w_r, 1), "PF": round(pf, 2),
            "Net_Pips": round(net_p, 1), "Net_R": round(net_r, 2),
            "Fixed_1%_Profit$": round(fixed_d, 2), "Comp_End_Eq$": round(running_eq, 2),
            "Comp_Yr_Ret%": round(comp_ret_yr, 2)
        })
    yr_df = pd.DataFrame(yr_rows)
    print(yr_df.to_string(index=False))

    print("\n================ DETAILED OOS STATS ($10,000 INITIAL CAPITAL, 1.0% RISK/TRADE) ================")
    for _, r in res_df.iterrows():
        print(f"\n--- {r['Portfolio']} ---")
        print(f"  Trades: {r['Trades']} ({r['Trades_Per_Yr']}/yr) | Win Rate: {r['Win_Rate%']}% | PF: {r['Profit_Factor']} | Payoff Ratio: {r['Payoff_Ratio']}")
        print(f"  Total Pips: {r['Total_Pips']:+.1f}p | Total R: {r['Total_R']:+.2f}R | Expectancy: {r['Exp_R']:+.4f}R (${r['Exp_Dollars_10k']:+.2f}/trade)")
        print(f"  Fixed 1% Risk ($100/R): Net Profit = ${r['Fixed1%_Net_Profit$']:+,.2f} | Final Equity = ${r['Fixed1%_Final_Eq$']:,.2f} | Total Return = {r['Fixed1%_Total_Ret%']:+.2f}% | Annualized Return = {r['Fixed1%_Annualized_Ret%']:+.2f}%/yr | MaxDD = {r['Fixed1%_MaxDD%']:.2f}% (${r['Fixed1%_MaxDD$']:,.2f} / {r['MaxDD_R']:.2f}R)")
        print(f"  Compounded 1% Risk:     Net Profit = ${r['Comp1%_Net_Profit$']:+,.2f} | Final Equity = ${r['Comp1%_Final_Eq$']:,.2f} | Total Return = {r['Comp1%_Total_Ret%']:+.2f}% | CAGR = {r['Comp1%_CAGR%']:+.2f}%/yr | MaxDD = {r['Comp1%_MaxDD%']:.2f}%")
        print(f"  Risk-Adjusted Metrics:  Sharpe = {r['Sharpe']:+.2f} | Sortino = {r['Sortino']:+.2f} | Calmar = {r['Calmar']:+.2f} | Max Streak: {r['Max_Win_Streak']}W / {r['Max_Loss_Streak']}L")
        print(f"  Trade Geometry:         Avg Win = {r['Avg_Win_R']:+.2f}R (+{r['Avg_Win_Pips']}p) | Avg Loss = {r['Avg_Loss_R']:+.2f}R ({r['Avg_Loss_Pips']}p) | Avg SL = {r['Avg_SL_Pips']}p | Avg TP = {r['Avg_TP_Pips']}p | Avg Hold = {r['Avg_Hold_Hours']}h")
        print(f"  Exit Breakdown:         TP = {r['TP_Exit%']}% | Alpha Conviction Exit = {r['Alpha_Exit%']}% | SL = {r['SL_Exit%']}% | Time Expiry = {r['Time_Exit%']}%")
        print(f"  Directional Split:      Longs = {r['Long_Trades']} ({r['Long_WR%']}% WR, {r['Long_Net_R']:+.2f}R) | Shorts = {r['Short_Trades']} ({r['Short_WR%']}% WR, {r['Short_Net_R']:+.2f}R)")


if __name__ == "__main__":
    main()
