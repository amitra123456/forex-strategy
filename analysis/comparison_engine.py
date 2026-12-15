"""
Unified Backtest vs. Actual Live Trades Comparison Engine
Extracts historical closed deals from MT5 broker history and executes synchronous
backtest simulations across selected currency pairs and date ranges.
Provides comparative KPIs: Win%, Return%, Pips, Trade Counts, and Profit Factor.
"""

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from datetime import datetime, timezone, timedelta
from typing import List, Dict, Any, Optional, Tuple

from config.pairs import FOREX_PAIRS
from data.db_manager import get_pair_parameters
from data.data_loader import load_candles, get_pip_multiplier
from analysis.simulation_engine import run_forex_simulation


def get_actual_trades(
    start_dt: datetime,
    end_dt: datetime,
    symbols: Optional[List[str]] = None,
    initial_capital: float = 10000.0
) -> Dict[str, Any]:
    """
    Extract closed round-trip trades from MT5 broker history deals within [start_dt, end_dt].
    Groups entry and exit deals via position_id to reconstruct exact execution performance.
    """
    empty_res = {
        "trades_df": pd.DataFrame(columns=[
            "position_id", "symbol", "type", "volume", "open_time", "close_time",
            "open_price", "close_price", "pips", "profit", "swap", "commission", "comment", "win"
        ]),
        "metrics": {
            "total_trades": 0, "win_count": 0, "loss_count": 0, "be_count": 0,
            "win_rate_pct": 0.0, "net_pnl": 0.0, "total_pips": 0.0,
            "profit_factor": 0.0, "return_pct": 0.0, "avg_pip": 0.0
        },
        "by_symbol": {}
    }

    if not mt5.initialize():
        return empty_res

    # Query with a safety margin around timestamps
    query_start = start_dt - timedelta(days=2)
    query_end = end_dt + timedelta(days=2)
    
    try:
        deals = mt5.history_deals_get(query_start, query_end)
    except Exception:
        deals = None

    if deals is None or len(deals) == 0:
        return empty_res

    deals_by_pos: Dict[int, list] = {}
    for d in deals:
        if d.symbol and d.position_id > 0:
            if symbols is None or d.symbol in symbols:
                deals_by_pos.setdefault(d.position_id, []).append(d)

    trades = []
    for pos_id, d_list in deals_by_pos.items():
        d_list.sort(key=lambda x: x.time_msc)
        entry_deals = [d for d in d_list if d.entry == 0]  # mt5.DEAL_ENTRY_IN
        exit_deals = [d for d in d_list if d.entry in (1, 2, 3)]  # mt5.DEAL_ENTRY_OUT / INOUT

        # If position opened prior to query window, fetch full deal history for this position
        if not entry_deals and exit_deals:
            try:
                full_pos_deals = mt5.history_deals_get(position=pos_id)
                if full_pos_deals:
                    entry_deals = [d for d in full_pos_deals if d.entry == 0]
            except Exception:
                pass

        if exit_deals:
            exit_d = exit_deals[-1]
            entry_d = entry_deals[0] if entry_deals else None

            close_time = datetime.fromtimestamp(exit_d.time, tz=timezone.utc)
            # Filter strictly by trade close time falling inside user selected window
            if close_time < start_dt or close_time > end_dt:
                continue

            open_time = datetime.fromtimestamp(entry_d.time, tz=timezone.utc) if entry_d else close_time
            sym = exit_d.symbol
            is_jpy = "JPY" in sym
            pip_mult = 10.0 if "XAU" in sym else (100.0 if is_jpy else 10000.0)

            if entry_d:
                p_type = "BUY" if entry_d.type == 0 else "SELL"
                open_price = float(entry_d.price)
            else:
                p_type = "SELL" if exit_d.type == 0 else "BUY"
                open_price = float(exit_d.price)

            close_price = float(exit_d.price)
            profit_raw = sum(float(d.profit) for d in d_list)
            swap_total = sum(float(d.swap) for d in d_list)
            comm_total = sum(float(d.commission) for d in d_list)
            net_profit = profit_raw + swap_total + comm_total

            pips = 0.0
            if open_price > 0:
                pips = (close_price - open_price) * pip_mult if p_type == "BUY" else (open_price - close_price) * pip_mult

            trades.append({
                "position_id": pos_id,
                "symbol": sym,
                "type": p_type,
                "volume": float(exit_d.volume),
                "open_time": open_time,
                "close_time": close_time,
                "open_price": round(open_price, 5 if not is_jpy and "XAU" not in sym else (3 if is_jpy else 2)),
                "close_price": round(close_price, 5 if not is_jpy and "XAU" not in sym else (3 if is_jpy else 2)),
                "pips": round(pips, 1),
                "profit": round(net_profit, 2),
                "swap": round(swap_total, 2),
                "commission": round(comm_total, 2),
                "comment": exit_d.comment or "",
                "win": 1 if net_profit > 0 else (0 if net_profit < 0 else 0)
            })

    df_trades = pd.DataFrame(trades)
    if df_trades.empty:
        return empty_res

    df_trades.sort_values("close_time", ascending=False, inplace=True)

    n_trades = len(df_trades)
    wins = int((df_trades["profit"] > 0).sum())
    losses = int((df_trades["profit"] < 0).sum())
    bes = int((df_trades["profit"] == 0).sum())
    wr = (wins / n_trades * 100.0) if n_trades > 0 else 0.0
    tot_pnl = float(df_trades["profit"].sum())
    tot_pips = float(df_trades["pips"].sum())
    gross_win = float(df_trades[df_trades["profit"] > 0]["profit"].sum())
    gross_loss = abs(float(df_trades[df_trades["profit"] < 0]["profit"].sum()))
    pf = (gross_win / gross_loss) if gross_loss > 0 else (99.9 if gross_win > 0 else 0.0)
    ret_pct = (tot_pnl / initial_capital) * 100.0
    avg_pip = (tot_pips / n_trades) if n_trades > 0 else 0.0

    metrics = {
        "total_trades": n_trades,
        "win_count": wins,
        "loss_count": losses,
        "be_count": bes,
        "win_rate_pct": round(wr, 1),
        "net_pnl": round(tot_pnl, 2),
        "total_pips": round(tot_pips, 1),
        "profit_factor": round(pf, 2),
        "return_pct": round(ret_pct, 2),
        "avg_pip": round(avg_pip, 1)
    }

    by_symbol = {}
    for s in (symbols or df_trades["symbol"].unique()):
        grp = df_trades[df_trades["symbol"] == s]
        s_n = len(grp)
        if s_n == 0:
            by_symbol[s] = {
                "trades": 0, "wins": 0, "losses": 0, "win_rate_pct": 0.0,
                "net_pnl": 0.0, "total_pips": 0.0, "return_pct": 0.0, "profit_factor": 0.0
            }
            continue
        s_wins = int((grp["profit"] > 0).sum())
        s_losses = int((grp["profit"] < 0).sum())
        s_wr = (s_wins / s_n * 100.0) if s_n > 0 else 0.0
        s_pnl = float(grp["profit"].sum())
        s_pips = float(grp["pips"].sum())
        s_gw = float(grp[grp["profit"] > 0]["profit"].sum())
        s_gl = abs(float(grp[grp["profit"] < 0]["profit"].sum()))
        s_pf = (s_gw / s_gl) if s_gl > 0 else (99.9 if s_gw > 0 else 0.0)
        by_symbol[s] = {
            "trades": s_n,
            "wins": s_wins,
            "losses": s_losses,
            "win_rate_pct": round(s_wr, 1),
            "net_pnl": round(s_pnl, 2),
            "total_pips": round(s_pips, 1),
            "return_pct": round((s_pnl / initial_capital) * 100.0, 2),
            "profit_factor": round(s_pf, 2)
        }

    return {"trades_df": df_trades, "metrics": metrics, "by_symbol": by_symbol}


def get_backtest_trades(
    start_dt: datetime,
    end_dt: datetime,
    symbols: List[str],
    timeframe: str = "M15",
    initial_capital: float = 10000.0,
    lot_size: float = 0.10
) -> Dict[str, Any]:
    """
    Executes backtest simulations for each symbol in `symbols` over [start_dt, end_dt]
    using exact production parameters stored in SQLite DB.
    Includes a 7-day warmup buffer prior to start_dt to ensure indicator stability.
    """
    empty_res = {
        "trades_df": pd.DataFrame(columns=[
            "entry_time", "exit_time", "symbol", "direction", "entry_price", "exit_price",
            "pips", "pnl", "return", "reason", "bars_held", "win"
        ]),
        "metrics": {
            "total_trades": 0, "win_count": 0, "loss_count": 0, "win_rate_pct": 0.0,
            "net_pnl": 0.0, "total_pips": 0.0, "profit_factor": 0.0, "return_pct": 0.0, "avg_pip": 0.0
        },
        "by_symbol": {}
    }

    warmup_start = start_dt - timedelta(days=7)
    all_trades = []
    by_symbol: Dict[str, Dict[str, Any]] = {}

    for sym in symbols:
        params = get_pair_parameters(sym)
        df_candles = load_candles(
            symbol=sym,
            timeframe_str=timeframe,
            start_date=warmup_start,
            end_date=end_dt,
            prefer_live=True
        )

        if df_candles is None or len(df_candles) < 15:
            by_symbol[sym] = {
                "trades": 0, "wins": 0, "losses": 0, "win_rate_pct": 0.0,
                "net_pnl": 0.0, "total_pips": 0.0, "return_pct": 0.0, "profit_factor": 0.0
            }
            continue

        try:
            tdf, _, _ = run_forex_simulation(
                df=df_candles,
                symbol=sym,
                target_mode=params.get("target_mode", "ATR Multipliers"),
                sl_atr_mult=float(params.get("sl_atr_mult", 1.8)),
                sl_buffer_pips=float(params.get("sl_buffer_pips", 0.0)),
                tp_atr_mult=float(params.get("tp_atr_mult", 3.0)),
                sl_pips=float(params.get("sl_pips", 15.0)),
                tp_pips=float(params.get("tp_pips", 30.0)),
                max_hold_bars=int(params.get("max_hold_bars", 12)),
                filter_chop=bool(params.get("filter_chop", True)),
                filter_smc=bool(params.get("filter_smc", False)),
                spread_pips=float(params.get("spread_pips", 0.8)),
                lot_size=lot_size,
                capital=initial_capital,
                engine_mode=params.get("engine_mode", "LightGBM ML Conviction"),
                long_thresh=float(params.get("long_thresh", 0.53)),
                short_thresh=float(params.get("short_thresh", 0.47)),
                enable_breakeven=bool(params.get("enable_breakeven", True)),
                breakeven_trigger_pips=float(params.get("breakeven_trigger_pips", 10.0)),
                enable_trailing=bool(params.get("enable_trailing", False)),
                trail_dist_pips=float(params.get("trail_dist_pips", 10.0)),
                use_meta_model=bool(params.get("use_meta_model", True)),
                meta_threshold=float(params.get("meta_threshold", 0.08)),
                use_model3_gate=bool(params.get("use_model3_gate", False)),
                model3_threshold=float(params.get("model3_threshold", 0.50)),
                timeframe=timeframe,
                enable_midpoint_check=bool(params.get("enable_midpoint_check", False)),
                midpoint_tp_pct=float(params.get("midpoint_tp_pct", 0.50)),
                block_rollover=bool(params.get("block_rollover", False)),
                enable_china_macro_pause=bool(params.get("enable_china_macro_pause", False)),
                max_spread_pips=float(params.get("max_spread_pips", 0.0)) if float(params.get("max_spread_pips", 0.0)) > 0 else None
            )
        except Exception:
            tdf = pd.DataFrame()

        if tdf is not None and not tdf.empty:
            tdf["entry_time_utc"] = pd.to_datetime(tdf["entry_time"], utc=True)
            tdf["exit_time_utc"] = pd.to_datetime(tdf["exit_time"], utc=True)
            tdf["symbol"] = sym

            # Filter trades whose entry falls inside the designated window
            win_tdf = tdf[(tdf["entry_time_utc"] >= start_dt) & (tdf["entry_time_utc"] <= end_dt)].copy()
            if not win_tdf.empty:
                win_tdf["win"] = (win_tdf["pnl"] > 0).astype(int)
                all_trades.append(win_tdf)

                s_n = len(win_tdf)
                s_wins = int((win_tdf["pnl"] > 0).sum())
                s_losses = int((win_tdf["pnl"] < 0).sum())
                s_wr = (s_wins / s_n * 100.0) if s_n > 0 else 0.0
                s_pnl = float(win_tdf["pnl"].sum())
                s_pips = float(win_tdf["pips"].sum())
                s_gw = float(win_tdf[win_tdf["pnl"] > 0]["pnl"].sum())
                s_gl = abs(float(win_tdf[win_tdf["pnl"] < 0]["pnl"].sum()))
                s_pf = (s_gw / s_gl) if s_gl > 0 else (99.9 if s_gw > 0 else 0.0)

                by_symbol[sym] = {
                    "trades": s_n,
                    "wins": s_wins,
                    "losses": s_losses,
                    "win_rate_pct": round(s_wr, 1),
                    "net_pnl": round(s_pnl, 2),
                    "total_pips": round(s_pips, 1),
                    "return_pct": round((s_pnl / initial_capital) * 100.0, 2),
                    "profit_factor": round(s_pf, 2)
                }
            else:
                by_symbol[sym] = {
                    "trades": 0, "wins": 0, "losses": 0, "win_rate_pct": 0.0,
                    "net_pnl": 0.0, "total_pips": 0.0, "return_pct": 0.0, "profit_factor": 0.0
                }
        else:
            by_symbol[sym] = {
                "trades": 0, "wins": 0, "losses": 0, "win_rate_pct": 0.0,
                "net_pnl": 0.0, "total_pips": 0.0, "return_pct": 0.0, "profit_factor": 0.0
            }

    df_all = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()
    if df_all.empty:
        return {"trades_df": df_all, "metrics": empty_res["metrics"], "by_symbol": by_symbol}

    df_all.sort_values("entry_time_utc", ascending=False, inplace=True)
    n_trades = len(df_all)
    wins = int((df_all["pnl"] > 0).sum())
    losses = int((df_all["pnl"] < 0).sum())
    wr = (wins / n_trades * 100.0) if n_trades > 0 else 0.0
    tot_pnl = float(df_all["pnl"].sum())
    tot_pips = float(df_all["pips"].sum())
    gross_win = float(df_all[df_all["pnl"] > 0]["pnl"].sum())
    gross_loss = abs(float(df_all[df_all["pnl"] < 0]["pnl"].sum()))
    pf = (gross_win / gross_loss) if gross_loss > 0 else (99.9 if gross_win > 0 else 0.0)
    ret_pct = (tot_pnl / initial_capital) * 100.0
    avg_pip = (tot_pips / n_trades) if n_trades > 0 else 0.0

    metrics = {
        "total_trades": n_trades,
        "win_count": wins,
        "loss_count": losses,
        "win_rate_pct": round(wr, 1),
        "net_pnl": round(tot_pnl, 2),
        "total_pips": round(tot_pips, 1),
        "profit_factor": round(pf, 2),
        "return_pct": round(ret_pct, 2),
        "avg_pip": round(avg_pip, 1)
    }

    return {"trades_df": df_all, "metrics": metrics, "by_symbol": by_symbol}


def build_comparison_summary(
    actual_data: Dict[str, Any],
    backtest_data: Dict[str, Any],
    symbols: List[str]
) -> pd.DataFrame:
    """
    Constructs a side-by-side comparison table between Backtest and Actual Live execution
    for each selected currency pair as well as the portfolio overall total.
    """
    rows = []
    act_by = actual_data.get("by_symbol", {})
    bt_by = backtest_data.get("by_symbol", {})

    for sym in symbols:
        a_m = act_by.get(sym, {"trades": 0, "wins": 0, "win_rate_pct": 0.0, "net_pnl": 0.0, "total_pips": 0.0, "return_pct": 0.0})
        b_m = bt_by.get(sym, {"trades": 0, "wins": 0, "win_rate_pct": 0.0, "net_pnl": 0.0, "total_pips": 0.0, "return_pct": 0.0})

        wr_delta = round(a_m["win_rate_pct"] - b_m["win_rate_pct"], 1) if (a_m["trades"] > 0 and b_m["trades"] > 0) else None
        ret_delta = round(a_m["return_pct"] - b_m["return_pct"], 2)

        rows.append({
            "Pair": FOREX_PAIRS.get(sym, {}).get("display_name", sym),
            "Symbol": sym,
            "BT Trades": b_m["trades"],
            "Act Trades": a_m["trades"],
            "BT Win%": f"{b_m['win_rate_pct']:.1f}%",
            "Act Win%": f"{a_m['win_rate_pct']:.1f}%" if a_m["trades"] > 0 else "N/A",
            "Win% Delta": f"{wr_delta:+.1f}%" if wr_delta is not None else "--",
            "BT Return%": f"{b_m['return_pct']:+.2f}%",
            "Act Return%": f"{a_m['return_pct']:+.2f}%",
            "Return% Delta": f"{ret_delta:+.2f}%",
            "BT Pips": f"{b_m['total_pips']:+,.1f}",
            "Act Pips": f"{a_m['total_pips']:+,.1f}",
            "BT Net PnL ($)": f"${b_m['net_pnl']:+,.2f}",
            "Act Net PnL ($)": f"${a_m['net_pnl']:+,.2f}"
        })

    # Portfolio Total Row
    a_tot = actual_data.get("metrics", {})
    b_tot = backtest_data.get("metrics", {})
    tot_wr_delta = round(a_tot.get("win_rate_pct", 0.0) - b_tot.get("win_rate_pct", 0.0), 1) if (a_tot.get("total_trades", 0) > 0 and b_tot.get("total_trades", 0) > 0) else None
    tot_ret_delta = round(a_tot.get("return_pct", 0.0) - b_tot.get("return_pct", 0.0), 2)

    rows.append({
        "Pair": "🌐 PORTFOLIO TOTAL",
        "Symbol": "ALL",
        "BT Trades": b_tot.get("total_trades", 0),
        "Act Trades": a_tot.get("total_trades", 0),
        "BT Win%": f"{b_tot.get('win_rate_pct', 0.0):.1f}%",
        "Act Win%": f"{a_tot.get('win_rate_pct', 0.0):.1f}%" if a_tot.get("total_trades", 0) > 0 else "N/A",
        "Win% Delta": f"{tot_wr_delta:+.1f}%" if tot_wr_delta is not None else "--",
        "BT Return%": f"{b_tot.get('return_pct', 0.0):+.2f}%",
        "Act Return%": f"{a_tot.get('return_pct', 0.0):+.2f}%",
        "Return% Delta": f"{tot_ret_delta:+.2f}%",
        "BT Pips": f"{b_tot.get('total_pips', 0.0):+,.1f}",
        "Act Pips": f"{a_tot.get('total_pips', 0.0):+,.1f}",
        "BT Net PnL ($)": f"${b_tot.get('net_pnl', 0.0):+,.2f}",
        "Act Net PnL ($)": f"${a_tot.get('net_pnl', 0.0):+,.2f}"
    })

    return pd.DataFrame(rows)
