"""
Portfolio Risk, Net Currency Exposure & Correlation Heatmap Analytics Engine (ANT_FOREX)
Calculates cross-asset return correlations, sovereign currency notional decomposition,
and parametric Value-at-Risk (VaR 95% & 99%) across MetaTrader 5 multi-pair positions.
"""

from typing import Dict, List, Any, Optional, Tuple
import numpy as np
import pandas as pd
from pathlib import Path

from config.pairs import FOREX_PAIRS
from data.data_loader import load_candles
from data.db_manager import get_pair_parameters
from analysis.simulation_engine import (
    compute_ml_probabilities, compute_model3_probabilities
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Standard sovereign currencies monitored across the portfolio
SOVEREIGN_CURRENCIES = ["USD", "EUR", "GBP", "JPY", "AUD", "CAD", "XAU"]

# Bars per 24-hour trading day by timeframe
BARS_PER_DAY = {
    "M1": 1440,
    "M5": 288,
    "M15": 96,
    "H1": 24,
    "H4": 6,
    "D1": 1
}


def get_latest_prices(timeframe: str = "M15") -> Dict[str, float]:
    """Retrieves the latest available close prices for all 8 traded currency pairs."""
    prices = {}
    for sym in FOREX_PAIRS.keys():
        try:
            df = load_candles(sym, timeframe_str=timeframe, count=5, date_range=None)
            if not df.empty and "close" in df.columns:
                prices[sym] = float(df["close"].iloc[-1])
            else:
                prices[sym] = 1.0
        except Exception:
            prices[sym] = 1.0
    return prices


def compute_correlation_matrix(
    timeframe: str = "M15",
    count: int = 500
) -> Tuple[pd.DataFrame, pd.DataFrame, List[Dict[str, Any]]]:
    """
    Computes pairwise Pearson return correlation matrix across all 8 traded pairs.
    Returns:
        corr_matrix (pd.DataFrame): 8x8 correlation matrix.
        ret_df (pd.DataFrame): Aligned returns dataframe.
        high_corrs (List[dict]): Pairs with absolute correlation >= 0.70.
    """
    syms = list(FOREX_PAIRS.keys())
    dfs = {}

    for sym in syms:
        try:
            df = load_candles(sym, timeframe_str=timeframe, count=count, date_range=None)
            if not df.empty and "time" in df.columns and "close" in df.columns:
                df["time"] = pd.to_datetime(df["time"], utc=True)
                dfs[sym] = df.set_index("time")["close"]
        except Exception:
            continue

    if not dfs:
        return pd.DataFrame(), pd.DataFrame(), []

    comb = pd.DataFrame(dfs).dropna()
    if len(comb) < 10:
        return pd.DataFrame(), pd.DataFrame(), []

    # Fractional returns
    ret_df = comb.pct_change().dropna()
    corr_matrix = ret_df.corr()

    # Identify high correlation pairs (|rho| >= 0.70)
    high_corrs = []
    cols = list(corr_matrix.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            sym_i = cols[i]
            sym_j = cols[j]
            rho = float(corr_matrix.loc[sym_i, sym_j])
            if abs(rho) >= 0.70:
                high_corrs.append({
                    "pair1": sym_i,
                    "pair2": sym_j,
                    "corr": round(rho, 3),
                    "type": "POSITIVE" if rho > 0 else "INVERSE",
                    "severity": "CRITICAL" if abs(rho) >= 0.85 else "HIGH"
                })

    # Sort by absolute correlation descending
    high_corrs.sort(key=lambda x: abs(x["corr"]), reverse=True)
    return corr_matrix, ret_df, high_corrs


def compute_currency_exposures(
    positions: List[Dict[str, Any]],
    live_quotes: Optional[Dict[str, float]] = None
) -> Dict[str, Any]:
    """
    Decomposes a basket of open positions into sovereign net currency exposures (USD notional).
    Tracks USD, EUR, GBP, JPY, AUD, CAD, and XAU (Gold).
    """
    if live_quotes is None or len(live_quotes) < len(FOREX_PAIRS):
        live_quotes = get_latest_prices()

    net_usd_exposure = {c: 0.0 for c in SOVEREIGN_CURRENCIES}
    net_lots = {c: 0.0 for c in SOVEREIGN_CURRENCIES}
    gross_exposure_usd = 0.0

    for pos in positions:
        raw_sym = str(pos.get("symbol", "")).replace(".", "").replace("_", "").upper()
        if raw_sym not in FOREX_PAIRS:
            continue

        volume = float(pos.get("volume", 0.0))
        if volume <= 0:
            continue

        order_type = str(pos.get("type", "BUY")).upper()
        direction = 1.0 if "BUY" in order_type else -1.0

        p_cfg = FOREX_PAIRS[raw_sym]
        base_curr = p_cfg["base_currency"]
        quote_curr = p_cfg["quote_currency"]
        spot_price = float(pos.get("price_current") or live_quotes.get(raw_sym, 1.0))

        multiplier = 100.0 if base_curr == "XAU" else 100000.0

        # Base currency leg: positive for BUY, negative for SELL
        base_units = direction * volume * multiplier
        if base_curr == "USD":
            base_usd = base_units
        elif base_curr == "EUR":
            base_usd = base_units * live_quotes.get("EURUSD", spot_price)
        elif base_curr == "GBP":
            base_usd = base_units * live_quotes.get("GBPUSD", spot_price)
        elif base_curr == "AUD":
            base_usd = base_units * live_quotes.get("AUDUSD", spot_price)
        elif base_curr == "XAU":
            base_usd = base_units * live_quotes.get("XAUUSD", spot_price)
        else:
            base_usd = base_units

        # Quote currency leg: opposite sign of base
        quote_units = -direction * volume * multiplier * spot_price
        if quote_curr == "USD":
            quote_usd = quote_units
        elif quote_curr == "JPY":
            usd_jpy = live_quotes.get("USDJPY", 150.0)
            quote_usd = quote_units / usd_jpy if usd_jpy > 0 else 0.0
        elif quote_curr == "CAD":
            usd_cad = live_quotes.get("USDCAD", 1.35)
            quote_usd = quote_units / usd_cad if usd_cad > 0 else 0.0
        else:
            quote_usd = quote_units

        if base_curr in net_usd_exposure:
            net_usd_exposure[base_curr] += base_usd
            net_lots[base_curr] += (direction * volume)
        if quote_curr in net_usd_exposure:
            net_usd_exposure[quote_curr] += quote_usd
            net_lots[quote_curr] += (-direction * volume)

        gross_exposure_usd += abs(base_usd)

    # Compile exposure rows
    breakdown = []
    for c in SOVEREIGN_CURRENCIES:
        usd_val = net_usd_exposure[c]
        lots = net_lots[c]
        if abs(usd_val) < 0.01:
            status = "FLAT"
            bias_color = "#94a3b8"
        elif usd_val > 0:
            status = "LONG"
            bias_color = "#10b981"
        else:
            status = "SHORT"
            bias_color = "#ef4444"

        weight_pct = (abs(usd_val) / gross_exposure_usd * 100.0) if gross_exposure_usd > 0 else 0.0

        breakdown.append({
            "currency": c,
            "net_usd": round(usd_val, 2),
            "net_lots": round(lots, 2),
            "status": status,
            "bias_color": bias_color,
            "weight_pct": round(weight_pct, 1)
        })

    # Sort breakdown: USD first, then largest absolute exposure
    breakdown.sort(key=lambda x: (0 if x["currency"] == "USD" else 1, -abs(x["net_usd"])))

    return {
        "net_exposures": breakdown,
        "gross_exposure_usd": round(gross_exposure_usd, 2),
        "net_usd_bias": round(net_usd_exposure["USD"], 2),
        "is_dollar_heavy": abs(net_usd_exposure["USD"]) > 30000.0
    }


def compute_portfolio_var(
    positions: List[Dict[str, Any]],
    live_quotes: Optional[Dict[str, float]] = None,
    capital: float = 100000.0,
    timeframe: str = "M15",
    count: int = 500
) -> Dict[str, Any]:
    """
    Computes 1-Day Parametric Value-at-Risk (VaR 95% & 99%) and Diversification Benefit
    using the historical covariance matrix scaled to 1 trading day.
    """
    if live_quotes is None or len(live_quotes) < len(FOREX_PAIRS):
        live_quotes = get_latest_prices(timeframe)

    corr_matrix, ret_df, _ = compute_correlation_matrix(timeframe=timeframe, count=count)

    syms = list(FOREX_PAIRS.keys())
    if ret_df.empty or len(ret_df) < 20:
        return {
            "var_95_usd": 0.0,
            "var_95_pct": 0.0,
            "var_99_usd": 0.0,
            "var_99_pct": 0.0,
            "daily_portfolio_vol": 0.0,
            "undiversified_var_95": 0.0,
            "diversification_benefit_pct": 0.0,
            "diversification_savings_usd": 0.0,
            "gross_notional_usd": 0.0,
            "position_risks": []
        }

    # Covariance matrix scaled to 1 daily period
    bars_day = BARS_PER_DAY.get(timeframe, 96)
    cov_daily = ret_df[syms].cov() * bars_day

    # Vector of notional weights w = notional_usd / capital
    weights = pd.Series(0.0, index=syms)
    pos_details = []

    for pos in positions:
        raw_sym = str(pos.get("symbol", "")).replace(".", "").replace("_", "").upper()
        if raw_sym not in FOREX_PAIRS:
            continue

        volume = float(pos.get("volume", 0.0))
        if volume <= 0:
            continue

        order_type = str(pos.get("type", "BUY")).upper()
        direction = 1.0 if "BUY" in order_type else -1.0
        spot = float(pos.get("price_current") or live_quotes.get(raw_sym, 1.0))

        p_cfg = FOREX_PAIRS[raw_sym]
        base_curr = p_cfg["base_currency"]
        multiplier = 100.0 if base_curr == "XAU" else 100000.0

        # Calculate exact dollar notional of the position
        if base_curr == "USD":
            notional = volume * multiplier
        elif base_curr == "EUR":
            notional = volume * multiplier * live_quotes.get("EURUSD", spot)
        elif base_curr == "GBP":
            notional = volume * multiplier * live_quotes.get("GBPUSD", spot)
        elif base_curr == "AUD":
            notional = volume * multiplier * live_quotes.get("AUDUSD", spot)
        elif base_curr == "XAU":
            notional = volume * multiplier * live_quotes.get("XAUUSD", spot)
        else:
            notional = volume * multiplier

        weights[raw_sym] += direction * (notional / capital)

        pos_details.append({
            "ticket": pos.get("ticket", "SIM"),
            "symbol": raw_sym,
            "display_name": p_cfg["display_name"],
            "type": order_type,
            "volume": volume,
            "spot": spot,
            "notional_usd": round(notional, 2),
            "weight_pct": round((notional / capital) * 100.0, 2),
            "direction": direction
        })

    w_vec = weights.values
    gross_notional = float(np.sum(np.abs(w_vec)) * capital)

    if gross_notional <= 0:
        return {
            "var_95_usd": 0.0,
            "var_95_pct": 0.0,
            "var_99_usd": 0.0,
            "var_99_pct": 0.0,
            "daily_portfolio_vol": 0.0,
            "undiversified_var_95": 0.0,
            "diversification_benefit_pct": 0.0,
            "diversification_savings_usd": 0.0,
            "gross_notional_usd": 0.0,
            "position_risks": []
        }

    # Portfolio 1-day variance & volatility
    p_var_daily = float(np.dot(w_vec.T, np.dot(cov_daily.values, w_vec)))
    p_vol_daily = float(np.sqrt(max(0.0, p_var_daily)))

    # Individual asset standard deviations
    asset_vols = np.sqrt(np.diag(cov_daily.values))
    undiv_vol = float(np.sum(np.abs(w_vec) * asset_vols))

    # VaR calculations
    z_95 = 1.64485
    z_99 = 2.32635

    var_95_usd = float(z_95 * p_vol_daily * capital)
    var_95_pct = float(z_95 * p_vol_daily * 100.0)

    var_99_usd = float(z_99 * p_vol_daily * capital)
    var_99_pct = float(z_99 * p_vol_daily * 100.0)

    undiv_var_95 = float(z_95 * undiv_vol * capital)
    div_benefit_pct = float((1.0 - p_vol_daily / undiv_vol) * 100.0) if undiv_vol > 0 else 0.0
    div_savings_usd = max(0.0, undiv_var_95 - var_95_usd)

    # Calculate Component VaR / Marginal Risk for each position
    position_risks = []
    cov_times_w = np.dot(cov_daily.values, w_vec)

    for p in pos_details:
        sym_idx = syms.index(p["symbol"])
        sym_vol = float(asset_vols[sym_idx])
        standalone_var = float(z_95 * abs(weights[p["symbol"]]) * sym_vol * capital)

        if p_vol_daily > 0:
            marginal_contrib = float((cov_times_w[sym_idx] / p_vol_daily) * weights[p["symbol"]] * z_95 * capital)
            pct_of_var = float((marginal_contrib / var_95_usd) * 100.0) if var_95_usd > 0 else 0.0
        else:
            marginal_contrib = 0.0
            pct_of_var = 0.0

        p["standalone_var_95"] = round(standalone_var, 2)
        p["marginal_var_95"] = round(marginal_contrib, 2)
        p["pct_of_var"] = round(pct_of_var, 1)
        p["daily_asset_vol_pct"] = round(sym_vol * 100.0, 2)
        position_risks.append(p)

    return {
        "var_95_usd": round(var_95_usd, 2),
        "var_95_pct": round(var_95_pct, 2),
        "var_99_usd": round(var_99_usd, 2),
        "var_99_pct": round(var_99_pct, 2),
        "daily_portfolio_vol": round(p_vol_daily * 100.0, 3),
        "undiversified_var_95": round(undiv_var_95, 2),
        "diversification_benefit_pct": round(div_benefit_pct, 1),
        "diversification_savings_usd": round(div_savings_usd, 2),
        "gross_notional_usd": round(gross_notional, 2),
        "position_risks": position_risks
    }


def get_simulated_positions(strict_gating: bool = True) -> List[Dict[str, Any]]:
    """
    Generates simulated positions based on active Telemetry Matrix signals across all 8 pairs.
    If strict_gating is True: requires both Model 1 signal and Model 3 Pass.
    If no pairs qualify (e.g. quiet weekend), falls back to top directional convictions so
    the user can always evaluate multi-pair risk scenarios interactively.
    """
    simulated = []
    fallback_candidates = []

    for sym in FOREX_PAIRS.keys():
        db_p = get_pair_parameters(sym)
        lot = float(db_p.get("lot_size", 0.20))
        buy_th = float(db_p.get("long_thresh", 0.53))
        sell_th = float(db_p.get("short_thresh", 0.47))
        m3_cut = float(db_p.get("model3_threshold", 0.50))

        try:
            df = load_candles(sym, timeframe_str="M15", count=60, date_range=None)
            if df.empty:
                continue

            last_close = float(df["close"].iloc[-1])
            p_m1_arr = compute_ml_probabilities(df, sym, timeframe="M15")
            p_m1 = float(p_m1_arr[-1]) if p_m1_arr is not None and len(p_m1_arr) > 0 else 0.50

            if p_m1 >= buy_th:
                sig_dir = 1
                sig_type = "BUY"
            elif p_m1 <= sell_th:
                sig_dir = -1
                sig_type = "SELL"
            else:
                sig_dir = 0
                sig_type = "NEUTRAL"

            m3_p_arr = compute_model3_probabilities(df, sym, direction=sig_dir if sig_dir != 0 else 1, timeframe="M15")
            m3_p = float(m3_p_arr[-1]) if m3_p_arr is not None and len(m3_p_arr) > 0 else 0.50
            m3_pass = (m3_p >= m3_cut)

            if sig_dir != 0:
                conviction = abs(p_m1 - 0.50)
                pos_obj = {
                    "ticket": f"SIM-{sym}",
                    "symbol": sym,
                    "type": sig_type,
                    "volume": lot,
                    "price_open": last_close,
                    "price_current": last_close,
                    "p_m1": p_m1,
                    "m3_p": m3_p,
                    "m3_pass": m3_pass,
                    "conviction": conviction,
                    "comment": f"Simulated from Matrix ({sig_type} | M1 {p_m1:.1%})"
                }
                fallback_candidates.append(pos_obj)

                if (not strict_gating) or (sig_dir != 0 and m3_pass):
                    simulated.append(pos_obj)
        except Exception:
            continue

    # If fewer than 2 pairs passed strict gating, supplement with highest conviction directional pairs
    if len(simulated) < 2 and fallback_candidates:
        fallback_candidates.sort(key=lambda x: x["conviction"], reverse=True)
        for cand in fallback_candidates:
            if cand not in simulated:
                simulated.append(cand)
            if len(simulated) >= 4:
                break

    return simulated
