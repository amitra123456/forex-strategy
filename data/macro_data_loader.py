"""
Macro & Cross-Asset Leading Indicators Loader (ANT_FOREX)
Fetches, caches, and aligns global macro drivers:
- SPY (S&P 500 Equity Beta & Risk Sentiment)
- UUP / DXY (US Dollar Momentum)
- ^TNX (US 10-Year Treasury Yield for Macro Carry Differentials)
- ^VIX (Market Volatility & Shock Index)
- GLD / XAUUSD (Gold & Real Rate Expectations)
"""

import sys
from pathlib import Path
from typing import Optional
from datetime import datetime, timezone, timedelta
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "data" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
MACRO_PARQUET = CACHE_DIR / "macro_daily.parquet"

_LOADED_MACRO = None


def fetch_macro_history(force_refresh: bool = False) -> pd.DataFrame:
    """Fetches and caches daily macro indicators via yfinance."""
    global _LOADED_MACRO
    if not force_refresh and _LOADED_MACRO is not None:
        return _LOADED_MACRO

    if not force_refresh and MACRO_PARQUET.exists():
        try:
            mtime = datetime.fromtimestamp(MACRO_PARQUET.stat().st_mtime, tz=timezone.utc)
            if datetime.now(timezone.utc) - mtime < timedelta(hours=12):
                df = pd.read_parquet(MACRO_PARQUET)
                _LOADED_MACRO = df
                return df
        except Exception:
            pass

    tickers = ["SPY", "QQQ", "UUP", "^TNX", "^VIX", "GLD", "HG=F", "BHP", "CL=F"]
    try:
        import yfinance as yf
        data = yf.download(tickers, period="5y", interval="1d", progress=False)["Close"]
        if data is not None and not data.empty:
            df = data.copy()
            df.columns = [c.lower().replace("^", "").replace("=f", "") for c in df.columns]
            df.index = pd.to_datetime(df.index, utc=True)
            df.dropna(how="all", inplace=True)
            df.ffill(inplace=True)
            df.bfill(inplace=True)

            # Compute daily changes & momentum
            df["spy_ret_1d"] = df["spy"].pct_change()
            df["spy_ret_5d"] = df["spy"].pct_change(5)
            if "qqq" in df.columns:
                df["qqq_ret_1d"] = df["qqq"].pct_change()
                df["qqq_ret_5d"] = df["qqq"].pct_change(5)
                df["qqq_spy_ratio"] = df["qqq"] / (df["spy"] + 1e-6)
                df["qqq_spy_ratio_5d"] = df["qqq_spy_ratio"].pct_change(5)

            df["dxy_ret_1d"] = df["uup"].pct_change()
            df["us10y_diff_1d"] = df["tnx"].diff()
            df["us10y_diff_5d"] = df["tnx"].diff(5)
            df["vix_diff_1d"] = df["vix"].diff()
            df["gold_ret_1d"] = df["gld"].pct_change()

            # Crude Oil (CL=F) Momentum for CAD Petrocurrency Modeling
            if "cl" in df.columns:
                df["crude_ret_1d"] = df["cl"].pct_change()
                df["crude_ret_5d"] = df["cl"].pct_change(5)
            else:
                df["crude_ret_1d"] = 0.0
                df["crude_ret_5d"] = 0.0

            # Copper (HG=F) & Iron Ore / Mining Proxy (BHP) Commodity Basket Momentum
            if "hg" in df.columns:
                df["copper_ret_1d"] = df["hg"].pct_change()
                df["copper_ret_5d"] = df["hg"].pct_change(5)
            else:
                df["copper_ret_1d"] = 0.0
                df["copper_ret_5d"] = 0.0

            if "bhp" in df.columns:
                df["iron_ore_ret_1d"] = df["bhp"].pct_change()
                df["iron_ore_ret_5d"] = df["bhp"].pct_change(5)
            else:
                df["iron_ore_ret_1d"] = 0.0
                df["iron_ore_ret_5d"] = 0.0

            df["commodity_basket_momentum"] = 0.5 * df["copper_ret_5d"] + 0.5 * df["iron_ore_ret_5d"]

            # Risk sentiment index (SPY z-score - VIX z-score)
            spy_z = (df["spy_ret_1d"] - df["spy_ret_1d"].rolling(30).mean()) / (df["spy_ret_1d"].rolling(30).std() + 1e-6)
            vix_z = (df["vix_diff_1d"] - df["vix_diff_1d"].rolling(30).mean()) / (df["vix_diff_1d"].rolling(30).std() + 1e-6)
            df["risk_sentiment"] = spy_z - vix_z

            df.fillna(0, inplace=True)
            df.to_parquet(MACRO_PARQUET)
            _LOADED_MACRO = df
            return df
    except Exception as e:
        print(f"[Macro Loader] Warning: Could not download macro data ({e}). Using synthetic fallback.")

    # Synthetic fallback if offline
    dates = pd.date_range(end=datetime.now(timezone.utc), periods=1500, freq="D", tz=timezone.utc)
    df = pd.DataFrame(index=dates)
    df["spy"] = 500.0
    df["qqq"] = 450.0
    df["vix"] = 15.0
    df["spy_ret_1d"] = 0.0
    df["spy_ret_5d"] = 0.0
    df["qqq_ret_1d"] = 0.0
    df["qqq_ret_5d"] = 0.0
    df["qqq_spy_ratio"] = 0.90
    df["qqq_spy_ratio_5d"] = 0.0
    df["dxy_ret_1d"] = 0.0
    df["us10y_diff_1d"] = 0.0
    df["us10y_diff_5d"] = 0.0
    df["vix_diff_1d"] = 0.0
    df["gold_ret_1d"] = 0.0
    df["crude_ret_1d"] = 0.0
    df["crude_ret_5d"] = 0.0
    df["copper_ret_1d"] = 0.0
    df["copper_ret_5d"] = 0.0
    df["iron_ore_ret_1d"] = 0.0
    df["iron_ore_ret_5d"] = 0.0
    df["commodity_basket_momentum"] = 0.0
    df["risk_sentiment"] = 0.0
    _LOADED_MACRO = df
    return df


EUROPE_MACRO_PARQUET = CACHE_DIR / "macro_europe_daily.parquet"
_LOADED_EUROPE_MACRO = None


def fetch_europe_macro_history(force_refresh: bool = False) -> pd.DataFrame:
    """Fetches and caches daily European sovereign and equity macro indicators via yfinance."""
    global _LOADED_EUROPE_MACRO
    if not force_refresh and _LOADED_EUROPE_MACRO is not None:
        return _LOADED_EUROPE_MACRO

    if not force_refresh and EUROPE_MACRO_PARQUET.exists():
        try:
            mtime = datetime.fromtimestamp(EUROPE_MACRO_PARQUET.stat().st_mtime, tz=timezone.utc)
            if datetime.now(timezone.utc) - mtime < timedelta(hours=12):
                df = pd.read_parquet(EUROPE_MACRO_PARQUET)
                _LOADED_EUROPE_MACRO = df
                return df
        except Exception:
            pass

    tickers = ["EXVM.DE", "IGLT.L", "^STOXX50E", "^FTSE"]
    try:
        import yfinance as yf
        data = yf.download(tickers, period="5y", interval="1d", progress=False)["Close"]
        if data is not None and not data.empty:
            df = data.copy()
            df.columns = ["bund", "gilt", "ftse", "stoxx"]
            df.index = pd.to_datetime(df.index, utc=True)
            df.dropna(how="all", inplace=True)
            df.ffill(inplace=True)
            df.bfill(inplace=True)

            # German Bund vs UK Gilt sovereign momentum & spreads
            df["bund_ret_1d"] = df["bund"].pct_change()
            df["bund_ret_5d"] = df["bund"].pct_change(5)
            df["gilt_ret_1d"] = df["gilt"].pct_change()
            df["gilt_ret_5d"] = df["gilt"].pct_change(5)
            df["bund_vs_gilt_spread_5d"] = df["bund_ret_5d"] - df["gilt_ret_5d"]

            # European vs UK Equity Sentiment
            df["stoxx_ret_1d"] = df["stoxx"].pct_change()
            df["stoxx_ret_5d"] = df["stoxx"].pct_change(5)
            df["ftse_ret_1d"] = df["ftse"].pct_change()
            df["ftse_ret_5d"] = df["ftse"].pct_change(5)
            df["euro_vs_uk_equity_spread"] = df["stoxx_ret_1d"] - df["ftse_ret_1d"]

            df.fillna(0, inplace=True)
            df.to_parquet(EUROPE_MACRO_PARQUET)
            _LOADED_EUROPE_MACRO = df
            return df
    except Exception as e:
        print(f"[Europe Macro Loader] Warning: Could not download European macro data ({e}). Using synthetic fallback.")

    dates = pd.date_range(end=datetime.now(timezone.utc), periods=1500, freq="D", tz=timezone.utc)
    df = pd.DataFrame(index=dates)
    for c in ["bund_ret_1d", "bund_ret_5d", "gilt_ret_1d", "gilt_ret_5d", "bund_vs_gilt_spread_5d", "stoxx_ret_1d", "stoxx_ret_5d", "ftse_ret_1d", "ftse_ret_5d", "euro_vs_uk_equity_spread"]:
        df[c] = 0.0
    return df


def align_macro_features(forex_df: pd.DataFrame, symbol: str, lag_days: int = 1) -> pd.DataFrame:
    """Aligns daily macro leading indicators to intraday Forex candles via asof merge.
    Enforces lag_days >= 1 to guarantee zero lookahead bias from same-day US EOD closes.
    """
    if forex_df.empty:
        return forex_df

    lag_days = max(1, int(lag_days))
    norm_sym = symbol.replace("_", "").upper()
    df = forex_df.copy()
    
    # Ensure UTC datetime index for matching with consistent ms resolution
    df["_date"] = pd.to_datetime(df["time"], utc=True).dt.normalize().astype("datetime64[ms, UTC]")

    if norm_sym == "EURGBP":
        macro_df = fetch_europe_macro_history()
        cols_to_use = [
            "_date", "bund_ret_1d", "bund_ret_5d", "gilt_ret_1d", "gilt_ret_5d",
            "bund_vs_gilt_spread_5d", "stoxx_ret_1d", "stoxx_ret_5d", "ftse_ret_1d", "ftse_ret_5d",
            "euro_vs_uk_equity_spread"
        ]
    elif norm_sym == "AUDUSD":
        macro_df = fetch_macro_history()
        cols_to_use = [
            "_date", "spy_ret_1d", "spy_ret_5d", "dxy_ret_1d", "us10y_diff_1d", "us10y_diff_5d",
            "vix_diff_1d", "gold_ret_1d", "risk_sentiment",
            "copper_ret_1d", "copper_ret_5d", "iron_ore_ret_1d", "iron_ore_ret_5d",
            "commodity_basket_momentum"
        ]
    elif norm_sym == "GBPUSD":
        macro_df = fetch_macro_history()
        eur_macro = fetch_europe_macro_history()
        eur_cols = [c for c in ["gilt_ret_1d", "gilt_ret_5d", "ftse_ret_1d", "ftse_ret_5d"] if c in eur_macro.columns]
        macro_df = macro_df.join(eur_macro[eur_cols], how="left").ffill().bfill()
        cols_to_use = [
            "_date", "spy_ret_1d", "spy_ret_5d", "dxy_ret_1d", "us10y_diff_1d", "us10y_diff_5d",
            "vix_diff_1d", "gold_ret_1d", "risk_sentiment",
            "gilt_ret_1d", "gilt_ret_5d", "ftse_ret_1d", "ftse_ret_5d"
        ]
    elif norm_sym == "USDCAD":
        macro_df = fetch_macro_history()
        cols_to_use = [
            "_date", "spy_ret_1d", "spy_ret_5d", "dxy_ret_1d", "us10y_diff_1d", "us10y_diff_5d",
            "vix_diff_1d", "gold_ret_1d", "risk_sentiment",
            "crude_ret_1d", "crude_ret_5d"
        ]
    else:
        macro_df = fetch_macro_history()
        cols_to_use = ["_date", "spy_ret_1d", "spy_ret_5d", "dxy_ret_1d", "us10y_diff_1d", "us10y_diff_5d", "vix_diff_1d", "gold_ret_1d", "risk_sentiment"]

    if lag_days > 0:
        macro_df = macro_df.copy()
        feat_cols = [c for c in macro_df.columns if c not in ("Date", "_date")]
        macro_df[feat_cols] = macro_df[feat_cols].shift(lag_days)

    # Merge asof on date
    macro_reset = macro_df.reset_index().rename(columns={"Date": "_date", "index": "_date"})
    if "_date" in macro_reset.columns:
        macro_reset["_date"] = pd.to_datetime(macro_reset["_date"], utc=True).dt.normalize().astype("datetime64[ms, UTC]")
        cols_avail = [c for c in cols_to_use if c in macro_reset.columns]
        merged = pd.merge_asof(
            df.sort_values("time"),
            macro_reset[cols_avail].sort_values("_date"),
            left_on="_date",
            right_on="_date",
            direction="backward"
        )
    else:
        merged = df

    # Divergence features for USD pairs
    if norm_sym != "EURGBP":
        fx_ret = merged["close"].pct_change()
        dxy_ret = merged.get("dxy_ret_1d", pd.Series(0, index=merged.index))
        if "JPY" in norm_sym or norm_sym == "USDCAD":
            merged["fx_vs_dxy_divergence"] = fx_ret - dxy_ret
            merged["usdjpy_carry_divergence"] = fx_ret - (merged.get("us10y_diff_1d", 0) / 100.0) if "JPY" in norm_sym else 0.0
        else:
            merged["fx_vs_dxy_divergence"] = fx_ret - (-dxy_ret)
            merged["usdjpy_carry_divergence"] = 0.0

        if norm_sym == "USDCAD":
            crude_1d = merged.get("crude_ret_1d", pd.Series(0, index=merged.index))
            merged["usdcad_vs_crude_divergence"] = fx_ret + crude_1d
        elif norm_sym == "AUDUSD":
            comm_mom = merged.get("commodity_basket_momentum", pd.Series(0, index=merged.index))
            merged["aud_commodity_divergence"] = fx_ret - comm_mom
        elif norm_sym == "GBPUSD":
            gilt_1d = merged.get("gilt_ret_1d", pd.Series(0, index=merged.index))
            gilt_5d = merged.get("gilt_ret_5d", pd.Series(0, index=merged.index))
            us10y_1d = merged.get("us10y_diff_1d", pd.Series(0, index=merged.index)) / 100.0
            us10y_5d = merged.get("us10y_diff_5d", pd.Series(0, index=merged.index)) / 100.0
            merged["uk_vs_us_yield_spread_1d"] = (-gilt_1d) - us10y_1d
            merged["uk_vs_us_yield_spread_5d"] = (-gilt_5d) - us10y_5d
            merged["gbp_vs_gilt_divergence"] = fx_ret - (-gilt_1d)

    merged.drop(columns=["_date"], errors="ignore", inplace=True)
    num_cols = merged.select_dtypes(include=[np.number]).columns
    merged[num_cols] = merged[num_cols].fillna(0)
    return merged


def get_equity_macro_regime(symbol: str = "EURUSD", force_refresh: bool = False) -> dict:
    """
    Computes real-time equity market regime (SPY & QQQ), tech beta leadership ratio (QQQ/SPY),
    macro risk sentiment, and tailored cross-asset implications for the given Forex pair.
    """
    macro_df = fetch_macro_history(force_refresh=force_refresh)
    norm_sym = symbol.replace("_", "").upper()

    if macro_df.empty or "spy" not in macro_df.columns:
        return {
            "spy_price": 500.0,
            "spy_1d": 0.0,
            "spy_5d": 0.0,
            "spy_trend": "NEUTRAL",
            "qqq_price": 450.0,
            "qqq_1d": 0.0,
            "qqq_5d": 0.0,
            "qqq_trend": "NEUTRAL",
            "qqq_spy_ratio": 0.90,
            "qqq_spy_5d": 0.0,
            "tech_leadership": "In Line with Market",
            "vix_price": 15.0,
            "risk_sentiment_z": 0.0,
            "macro_regime": "Neutral / Consolidation",
            "macro_regime_desc": "Equities range-bound with mixed sector rotation.",
            "regime_badge_cls": "badge-info",
            "regime_color": "#38bdf8",
            "pair_impact": "Macro environment neutral."
        }

    spy_val = float(macro_df["spy"].iloc[-1])
    spy_1d = float(macro_df.get("spy_ret_1d", pd.Series([0.0])).iloc[-1])
    spy_5d = float(macro_df.get("spy_ret_5d", pd.Series([0.0])).iloc[-1])
    spy_sma20 = float(macro_df["spy"].rolling(20).mean().iloc[-1]) if len(macro_df) >= 20 else spy_val
    spy_trend = "BULLISH" if spy_val >= spy_sma20 else "BEARISH"

    qqq_val = float(macro_df["qqq"].iloc[-1]) if "qqq" in macro_df.columns else (spy_val * 0.95)
    qqq_1d = float(macro_df.get("qqq_ret_1d", pd.Series([0.0])).iloc[-1])
    qqq_5d = float(macro_df.get("qqq_ret_5d", pd.Series([0.0])).iloc[-1])
    qqq_sma20 = float(macro_df["qqq"].rolling(20).mean().iloc[-1]) if ("qqq" in macro_df.columns and len(macro_df) >= 20) else qqq_val
    qqq_trend = "BULLISH" if qqq_val >= qqq_sma20 else "BEARISH"

    ratio = qqq_val / (spy_val + 1e-6)
    ratio_5d = float(macro_df.get("qqq_spy_ratio_5d", pd.Series([0.0])).iloc[-1])
    tech_lead = "Tech Outperforming (+Risk-On)" if ratio_5d > 0.005 else ("Tech Lagging (-Risk-Off)" if ratio_5d < -0.005 else "Tech In-Line with Broad Market")

    vix_val = float(macro_df["vix"].iloc[-1]) if "vix" in macro_df.columns else 15.0
    risk_z = float(macro_df["risk_sentiment"].iloc[-1]) if "risk_sentiment" in macro_df.columns else 0.0

    # Macro Regime Classification
    if (qqq_5d > 0.01 or spy_5d > 0.008) and vix_val < 18.0:
        regime_label = "🟢 Risk-On Expansion (Tech Beta Leading)"
        regime_desc = "Equities in sustained expansion mode with low volatility. Global risk appetite expanding."
        regime_color = "#10b981"
        badge_cls = "badge-bull"
    elif vix_val > 22.0 or (spy_5d < -0.015 and qqq_5d < -0.015):
        regime_label = "🔴 Risk-Off Contraction (Defensive / High Vol)"
        regime_desc = "Heightened volatility and equity drawdown. Flight to cash, USD, and short-term Treasuries."
        regime_color = "#ef4444"
        badge_cls = "badge-bear"
    else:
        regime_label = "🟡 Neutral / Selective Range-Bound"
        regime_desc = "Equities range-bound with mixed sector rotation. FX trends driven primarily by localized rate differentials."
        regime_color = "#f59e0b"
        badge_cls = "badge-warn"

    # Dynamic Cross-Asset Commentary per Symbol
    pair_impacts = {
        "EURUSD": "EUR/USD tends to benefit from sustained Risk-On conditions as US Dollar safe-haven premiums compress; Risk-Off flows trigger Dollar demand.",
        "GBPUSD": "Cable possesses strong global growth beta. Rising QQQ/SPY ratio and low VIX favor GBP long continuation over US Dollar.",
        "USDJPY": "Equity bull trends and low VIX suppress Yen carry risk, fueling USD/JPY upside momentum. Severe equity pullbacks trigger rapid Yen repatriation unwinds.",
        "AUDUSD": "AUD is the premier high-beta commodity proxy in G10. Tech outperformance and broad risk appetite provide powerful upside torque for AUD/USD.",
        "GBPJPY": "GBPJPY is the ultimate high-beta carry barometer. Combined GBP risk sensitivity and JPY funding outflows maximize trend persistence.",
        "EURJPY": "Carry-trade beneficiary: Low market volatility encourages steady Yen shorting into higher European sovereign yields.",
        "USDCAD": "Strong North American equity momentum and crude stability provide supportive backing for the Canadian Dollar against the Greenback.",
        "XAUUSD": "Gold acts as dual safe-haven and inflation hedge. In pure Risk-On equity surges, momentum can temporarily stall; in Risk-Off shocks, flight-to-safety accelerates."
    }
    impact_text = pair_impacts.get(norm_sym, "Global equity risk sentiment influences directional US Dollar beta across all currency pairs.")

    return {
        "spy_price": round(spy_val, 2),
        "spy_1d": round(spy_1d * 100.0, 2),
        "spy_5d": round(spy_5d * 100.0, 2),
        "spy_trend": spy_trend,
        "qqq_price": round(qqq_val, 2),
        "qqq_1d": round(qqq_1d * 100.0, 2),
        "qqq_5d": round(qqq_5d * 100.0, 2),
        "qqq_trend": qqq_trend,
        "qqq_spy_ratio": round(ratio, 4),
        "qqq_spy_5d": round(ratio_5d * 100.0, 2),
        "tech_leadership": tech_lead,
        "vix_price": round(vix_val, 2),
        "risk_sentiment_z": round(risk_z, 2),
        "macro_regime": regime_label,
        "macro_regime_desc": regime_desc,
        "regime_badge_cls": badge_cls,
        "regime_color": regime_color,
        "pair_impact": impact_text
    }


if __name__ == "__main__":
    m = fetch_macro_history(force_refresh=True)
    print("Macro features loaded. Shape:", m.shape)
    print(m.tail(3)[["spy_ret_1d", "dxy_ret_1d", "us10y_diff_1d", "vix_diff_1d", "risk_sentiment"]])
