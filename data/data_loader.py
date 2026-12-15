"""
Data Loader & Microstructure Preprocessor for ANT_FOREX UI
Fetches from MT5 live, loads cached Parquet files, or generates synthetic historical series if offline.
Uses pair-specific calibrated Gaussian HMM models for regime tagging.
"""

from pathlib import Path
from typing import Optional
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import MetaTrader5 as mt5

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HISTORICAL_DIR = PROJECT_ROOT / "data" / "historical"
CACHE_DIR = PROJECT_ROOT / "data" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
HISTORICAL_DIR.mkdir(parents=True, exist_ok=True)

TIMEFRAME_MAP = {
    "M1": mt5.TIMEFRAME_M1,
    "M5": mt5.TIMEFRAME_M5,
    "M15": mt5.TIMEFRAME_M15,
    "H1": mt5.TIMEFRAME_H1
}


def get_pip_multiplier(symbol: str) -> float:
    s = symbol.upper()
    if "XAU" in s or "GOLD" in s:
        return 10.0
    return 100.0 if "JPY" in s else 10000.0


def compute_atr(df: pd.DataFrame, pip_mult: float, period: int = 14) -> pd.Series:
    """Computes Average True Range (ATR) in pips."""
    if len(df) < 2:
        return pd.Series(10.0, index=df.index)
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr1 = (high - low) * pip_mult
    tr2 = (high - prev_close).abs() * pip_mult
    tr3 = (low - prev_close).abs() * pip_mult
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.ewm(span=period, adjust=False).mean()
    mean_val = tr.mean()
    return atr.fillna(mean_val if not np.isnan(mean_val) else 10.0)


def apply_pair_regimes(df: pd.DataFrame, symbol: str, timeframe_str: str = "M15") -> pd.DataFrame:
    """Applies pair-specific HMM model to tag regimes on the DataFrame with square-root of time scaling."""
    try:
        from models.hmm_detector import get_pair_model
        hmm = get_pair_model(symbol)
        if hmm is not None:
            clean_df = df.dropna().copy()
            if not clean_df.empty:
                # Timeframe scaling relative to HMM baseline (M15)
                tf_m = 1.0 if "M1" in timeframe_str else (5.0 if "M5" in timeframe_str else (60.0 if "H1" in timeframe_str else 15.0))
                scale = np.sqrt(15.0 / tf_m)
                
                infer_df = clean_df.copy()
                if scale != 1.0:
                    infer_df["pip_return"] = clean_df["pip_return"] * scale
                    infer_df["pip_volatility"] = clean_df["pip_volatility"] * scale

                states = hmm.predict(infer_df)
                df["regime"] = "Unknown"
                df.loc[clean_df.index, "regime"] = [hmm.state_labels.get(s, f"State {s}") for s in states]
                if "atr_14" not in df.columns:
                    df["atr_14"] = compute_atr(df, get_pip_multiplier(symbol), 14)
                return df
    except Exception:
        pass

    # Fallback quantile heuristic if model missing
    if "pip_volatility" in df.columns:
        q66 = df["pip_volatility"].quantile(0.66)
        q33 = df["pip_volatility"].quantile(0.33)
        df["regime"] = np.where(df["pip_volatility"] > q66, "NY Momentum (High Vol)",
                       np.where(df["pip_volatility"] > q33, "London Trend (Med Vol)", "Asian Chop (Low Vol)"))
    else:
        df["regime"] = "London Trend (Med Vol)"
    if "atr_14" not in df.columns:
        df["atr_14"] = compute_atr(df, get_pip_multiplier(symbol), 14)
    return df


def generate_synthetic_forex_data(symbol: str, count: int = 1500) -> pd.DataFrame:
    """Generates realistic forex candle series for initial dashboard preview when MT5 is offline."""
    base_price = 2650.0 if ("XAU" in symbol or "GOLD" in symbol) else (1.3650 if "CAD" in symbol else (1.0850 if "EUR" in symbol else (1.2950 if "GBP" in symbol else (152.50 if "JPY" in symbol else 0.6550))))
    pip_mult = get_pip_multiplier(symbol)
    step_pip = 1.0 / pip_mult

    rng = np.random.default_rng(seed=abs(hash(symbol)) % 10000)
    
    end_time = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    times = [end_time - timedelta(minutes=15 * i) for i in range(count)][::-1]

    closes = [base_price]
    highs = []
    lows = []
    opens = []
    vols = []

    regime_choices = ["Asian Chop (Low Vol)", "London Trend (Med Vol)", "NY Momentum (High Vol)"]
    curr_regime = "Asian Chop (Low Vol)"
    regimes = []

    for i in range(count):
        if rng.random() < 0.05:
            curr_regime = rng.choice(regime_choices)
        regimes.append(curr_regime)

        vol_scale = 3.0 if "Chop" in curr_regime else (7.0 if "Trend" in curr_regime else 12.0)
        pips_move = rng.normal(0, vol_scale)
        pips_spread = abs(rng.normal(vol_scale * 1.5, vol_scale * 0.5)) + 1.0

        op = closes[-1] if i > 0 else base_price
        cl = op + (pips_move * step_pip)
        hi = max(op, cl) + (abs(rng.normal(0, vol_scale * 0.5)) * step_pip)
        lo = min(op, cl) - (abs(rng.normal(0, vol_scale * 0.5)) * step_pip)
        vol = int(rng.uniform(300, 3000) * (vol_scale / 4.0))

        opens.append(op)
        closes.append(cl)
        highs.append(hi)
        lows.append(lo)
        vols.append(vol)

    df = pd.DataFrame({
        "time": times,
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes[1:],
        "volume": vols,
        "regime": regimes
    })
    df["pip_return"] = df["close"].diff() * pip_mult
    df["pip_volatility"] = (df["high"] - df["low"]) * pip_mult
    df.fillna(0, inplace=True)
    return df


def filter_candles_by_date(
    df: pd.DataFrame,
    date_range: Optional[str] = "3 Months",
    start_date: Optional[Any] = None,
    end_date: Optional[Any] = None
) -> pd.DataFrame:
    """Filters candles DataFrame by predefined horizon, specific year, specific month, or custom start/end dates."""
    if df.empty or "time" not in df.columns:
        return df

    # Custom Start Date and End Date take highest priority
    if start_date is not None or end_date is not None:
        if start_date is not None:
            s_dt = pd.to_datetime(start_date, utc=True)
            df = df[df["time"] >= s_dt].copy()
        if end_date is not None:
            e_dt = pd.to_datetime(end_date, utc=True)
            # If day precision, extend to end of day (23:59:59)
            if hasattr(e_dt, "hour") and e_dt.hour == 0 and e_dt.minute == 0:
                e_dt = e_dt + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
            df = df[df["time"] <= e_dt].copy()
        return df

    if not date_range or date_range == "All History":
        return df

    dr = str(date_range).strip()
    dr_lower = dr.lower()
    max_time = df["time"].max()

    # 1. Predefined relative rolling horizons
    if "1 day" in dr_lower or "24 hour" in dr_lower:
        cutoff = max_time - pd.Timedelta(days=1)
        return df[df["time"] >= cutoff].copy()
    elif "1 week" in dr_lower or "7 day" in dr_lower:
        cutoff = max_time - pd.Timedelta(days=7)
        return df[df["time"] >= cutoff].copy()
    elif "1 month" in dr_lower:
        cutoff = max_time - pd.Timedelta(days=30)
        return df[df["time"] >= cutoff].copy()
    elif "3 month" in dr_lower:
        cutoff = max_time - pd.Timedelta(days=90)
        return df[df["time"] >= cutoff].copy()
    elif "6 month" in dr_lower:
        cutoff = max_time - pd.Timedelta(days=180)
        return df[df["time"] >= cutoff].copy()
    elif "1 year" in dr_lower:
        cutoff = max_time - pd.Timedelta(days=365)
        return df[df["time"] >= cutoff].copy()

    # 2. Specific Full Year (e.g. 'Year 2026', 'Year 2025', '2024')
    if "year " in dr_lower or (dr.isdigit() and len(dr) == 4):
        yr_clean = dr_lower.replace("year", "").strip()
        if yr_clean.isdigit():
            yr = int(yr_clean)
            return df[df["time"].dt.year == yr].copy()

    # 3. Specific Month & Year (e.g. 'September 2026', 'April 2026', '2026-09', '2025-12')
    try:
        clean_month = dr.split("(")[0].strip()
        dt_parsed = pd.to_datetime(clean_month, format="mixed")
        return df[(df["time"].dt.year == dt_parsed.year) & (df["time"].dt.month == dt_parsed.month)].copy()
    except Exception:
        pass

    return df


def get_date_range_cutoff(date_range_str: str, max_time: datetime) -> Optional[datetime]:
    """Computes UTC cutoff datetime based on date range string (legacy helper)."""
    dr = date_range_str.lower()
    if "1 day" in dr or "24 hour" in dr:
        return max_time - timedelta(days=1)
    elif "1 week" in dr or "7 day" in dr:
        return max_time - timedelta(days=7)
    elif "1 month" in dr:
        return max_time - timedelta(days=30)
    elif "3 month" in dr:
        return max_time - timedelta(days=90)
    elif "6 month" in dr:
        return max_time - timedelta(days=180)
    elif "1 year" in dr:
        return max_time - timedelta(days=365)
    return None  # All History


def get_broker_utc_offset_seconds(symbol: str = "EURUSD") -> int:
    """Calculates broker server offset from true UTC in seconds (standard MetaQuotes EET/EEST is +3h summer / +2h winter)."""
    try:
        tick = mt5.symbol_info_tick(symbol)
        if tick and tick.time:
            utc_now = datetime.now(timezone.utc).timestamp()
            diff_hours = round((tick.time - utc_now) / 3600.0)
            return int(diff_hours * 3600)
    except Exception:
        pass
    return 3 * 3600


def load_candles(
    symbol: str = "EURUSD",
    timeframe_str: str = "M15",
    count: Optional[int] = None,
    date_range: Optional[str] = "3 Months",
    start_date: Optional[Any] = None,
    end_date: Optional[Any] = None,
    prefer_live: bool = False
) -> pd.DataFrame:
    """Fetches candles from MT5 or local 5-year Parquet files filtered by date range, custom dates, or count."""
    norm_symbol = symbol.replace("_", "").upper()
    pip_mult = get_pip_multiplier(norm_symbol)

    # 1. Try MT5 Live Feed first if live data is preferred or if requesting latest recent candles (count given without custom dates)
    should_try_mt5_first = prefer_live or (count is not None and start_date is None and end_date is None)
    if should_try_mt5_first:
        if mt5.initialize():
            try:
                mt5.symbol_select(norm_symbol, True)
                tf_val = TIMEFRAME_MAP.get(timeframe_str, mt5.TIMEFRAME_M15)
                dr_str = str(date_range).lower() if date_range else ""
                if "1 day" in dr_str or "24 hour" in dr_str:
                    default_fetch = 600
                elif "1 week" in dr_str or "7 day" in dr_str:
                    default_fetch = 2000
                elif "1 month" in dr_str:
                    default_fetch = 3500
                else:
                    default_fetch = 10000
                fetch_count = count if count else default_fetch
                rates = mt5.copy_rates_from_pos(norm_symbol, tf_val, 0, fetch_count)
                if rates is not None and len(rates) > 0:
                    df = pd.DataFrame(rates)
                    broker_offset = get_broker_utc_offset_seconds(norm_symbol)
                    df["time"] = pd.to_datetime(df["time"] - broker_offset, unit="s", utc=True)
                    df.rename(columns={"tick_volume": "volume"}, inplace=True)
                    df = df[["time", "open", "high", "low", "close", "volume"]].copy()
                    df["pip_return"] = df["close"].diff() * pip_mult
                    df["pip_volatility"] = (df["high"] - df["low"]) * pip_mult

                    if start_date is not None or end_date is not None or (date_range and date_range != "All History"):
                        df = filter_candles_by_date(df, date_range=date_range, start_date=start_date, end_date=end_date)
                    elif count:
                        df = df.tail(count).copy()
                    
                    df.reset_index(drop=True, inplace=True)
                    return apply_pair_regimes(df, norm_symbol, timeframe_str=timeframe_str)
            except Exception:
                pass

    # 2. Local 5-Year Parquet File when Date Range / Historical backtesting is specified (or MT5 offline)
    parquet_path = HISTORICAL_DIR / f"{norm_symbol}_{timeframe_str}.parquet"
    if parquet_path.exists():
        try:
            df = pd.read_parquet(parquet_path)
            df["time"] = pd.to_datetime(df["time"], utc=True)
            df.sort_values("time", inplace=True)

            # If MT5 is available and parquet ends in the past, append newer MT5 bars
            if mt5.initialize():
                try:
                    last_p_time = df["time"].max()
                    tf_val = TIMEFRAME_MAP.get(timeframe_str, mt5.TIMEFRAME_M15)
                    rates = mt5.copy_rates_from_pos(norm_symbol, tf_val, 0, 800)
                    if rates is not None and len(rates) > 0:
                        df_m = pd.DataFrame(rates)
                        broker_offset = get_broker_utc_offset_seconds(norm_symbol)
                        df_m["time"] = pd.to_datetime(df_m["time"] - broker_offset, unit="s", utc=True)
                        newer = df_m[df_m["time"] > last_p_time].copy()
                        if not newer.empty:
                            newer.rename(columns={"tick_volume": "volume"}, inplace=True)
                            newer = newer[["time", "open", "high", "low", "close", "volume"]].copy()
                            newer["pip_return"] = newer["close"].diff() * pip_mult
                            newer["pip_volatility"] = (newer["high"] - newer["low"]) * pip_mult
                            df = pd.concat([df, newer], ignore_index=True)
                except Exception:
                    pass

            if start_date is not None or end_date is not None or (date_range and date_range != "All History"):
                df = filter_candles_by_date(df, date_range=date_range, start_date=start_date, end_date=end_date)
            elif count:
                df = df.tail(count).copy()

            df.reset_index(drop=True, inplace=True)
            return apply_pair_regimes(df, norm_symbol, timeframe_str=timeframe_str)
        except Exception:
            pass

    # 3. Fallback to MT5 if not tried yet
    if not should_try_mt5_first and mt5.initialize():
        try:
            mt5.symbol_select(norm_symbol, True)
            tf_val = TIMEFRAME_MAP.get(timeframe_str, mt5.TIMEFRAME_M15)
            fetch_count = count if count else (3000 if date_range == "1 Month" else 10000)
            rates = mt5.copy_rates_from_pos(norm_symbol, tf_val, 0, fetch_count)
            if rates is not None and len(rates) > 0:
                df = pd.DataFrame(rates)
                broker_offset = get_broker_utc_offset_seconds(norm_symbol)
                df["time"] = pd.to_datetime(df["time"] - broker_offset, unit="s", utc=True)
                df.rename(columns={"tick_volume": "volume"}, inplace=True)
                df = df[["time", "open", "high", "low", "close", "volume"]].copy()
                df["pip_return"] = df["close"].diff() * pip_mult
                df["pip_volatility"] = (df["high"] - df["low"]) * pip_mult

                if start_date is not None or end_date is not None or (date_range and date_range != "All History"):
                    df = filter_candles_by_date(df, date_range=date_range, start_date=start_date, end_date=end_date)
                elif count:
                    df = df.tail(count).copy()
                
                df.reset_index(drop=True, inplace=True)
                return apply_pair_regimes(df, norm_symbol, timeframe_str=timeframe_str)
        except Exception:
            pass

    # 4. Fallback: Synthetic Microstructure Generator
    sample_c = count if count else 2500
    synth_df = generate_synthetic_forex_data(norm_symbol, count=sample_c)
    return apply_pair_regimes(synth_df, norm_symbol, timeframe_str=timeframe_str)
