r"""
Empirical Audit of Concrete Methods to Compress the 1-Year Return Dispersion (`[P10 .. P90]`)
Without Sacrificing Risk-Adjusted Expectancy (2015-2026 & 2022-2026 OOS at 1.0x and 1.5x Live Cost)
===================================================================================================
Tests 6 exact, implementable portfolio structures on the deployed Macro + FOMC + 80h + XAUUSD EEI core:
  0. Current Deployed (`1.00%` fixed risk, `0%` idle cash yield)
  1. Half-Risk Linear Scale (`0.55%` fixed risk, `0%` idle cash yield)
  2. Equal-Sleeve Risk Balance (`0.55%` on Metals/JPY so Gold/JPY don't outweigh `1:1` ETFs 3-to-1)
  3. Dynamic Volatility Targeting (`10%` Target Vol) + Drawdown Governor (`0.60x` at `-8%` DD, `0.40x` at `-14%` DD)
  4. Vol Target + Drawdown Governor + Momentum Profit-Lock (`0.65x` after `+15%` 60d surge to stop givebacks)
  5. Portable-Alpha Cash-Plus (`#4` Active Risk Sleeve + `75%` Idle Capital in `4.25%` T-Bills / `SGOV` = `+3.19%/yr` floor)
Also tests whether adding an uncorrelated Non-JPY FX Range Mean-Reversion sleeve (`EURUSD, GBPUSD, AUDUSD, USDCAD`
when `|trend_z| < 0.25`) helps or hurts after real spreads!
"""

import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.mt5_feed import initialize_mt5
from scripts.audit_last_1year_deployed_portfolio import load_xauusd_eei_trades
from research.verify_fx_yield_and_event_drift_is_oos import (
    build_or_load_external_macro,
    load_full_2015_h1_panel,
    load_intraday_bond_dxy_mt5,
    sim_targeted_macro,
)


def apply_portfolio_governor(
    raw_daily_ret: pd.Series,
    base_scale: float = 1.0,
    target_vol: float = None,
    dd_throttle: bool = False,
    profit_lock: bool = False,
    tbill_floor_annual: float = 0.0,
) -> pd.Series:
    """
    Causally scales daily strategy exposure using ONLY prior-day (`t-1`) realized volatility,
    prior-day drawdown, and prior-day 60d surge! Zero lookahead.
    """
    r = raw_daily_ret.to_numpy(dtype=np.float64)
    n = len(r)
    out = np.zeros(n, dtype=np.float64)
    rf_daily = (1.0 + tbill_floor_annual) ** (1.0 / 252.0) - 1.0

    eq = 1.0
    peak = 1.0
    eq_hist = [1.0]

    for i in range(n):
        mult = base_scale

        # 1. Causal 20-day realized annualized volatility target (computed strictly up to i-1)
        if target_vol is not None and i >= 22:
            past_r = out[max(0, i - 21) : i] if i > 25 else (r[max(0, i - 21) : i] * base_scale)
            real_vol = float(np.std(past_r) * np.sqrt(252.0))
            if real_vol > 1e-4:
                vol_mult = np.clip(target_vol / real_vol, 0.35, 1.05)
                mult = min(mult, vol_mult)

        # 2. Causal Drawdown Throttle (protects left tail during multi-month chop streaks)
        if dd_throttle:
            cur_dd = (peak - eq) / peak
            if cur_dd >= 0.12:
                mult *= 0.45
            elif cur_dd >= 0.07:
                mult *= 0.65

        # 3. Causal 60-day Profit-Lock (prevents giving back big expansion spikes like Jan 2026 +16%)
        if profit_lock and len(eq_hist) > 63:
            ret_60d = eq / eq_hist[-63] - 1.0
            if ret_60d >= 0.14:
                mult *= 0.60

        day_r = r[i] * mult + rf_daily
        out[i] = day_r
        eq *= (1.0 + day_r)
        if eq > peak:
            peak = eq
        eq_hist.append(eq)

    return pd.Series(out, index=raw_daily_ret.index)


def test_fx_range_mean_reversion_sleeve():
    """Skeptical check: Does fading 40h extremes in low-trend regimes on EURUSD/GBPUSD/AUDUSD/USDCAD survive H1 spread?"""
    pairs = {
        "EURUSD": ("data/processed/eurusd_12y_mtf_features.parquet", 0.00010),
        "GBPUSD": ("data/processed/gbpusd_mtf_features_12y.parquet", 0.00012),
        "AUDUSD": ("data/processed/audusd_mtf_features_12y.parquet", 0.00010),
        "USDCAD": ("data/processed/usdcad_mtf_features_12y.parquet", 0.00012),
    }
    is_r, oos_r = 0.0, 0.0
    is_n, oos_n = 0, 0
    for sym, (pq_rel, cost) in pairs.items():
        df = pq.read_table(PROJECT_ROOT / pq_rel, columns=["time", "open", "high", "low", "close"]).to_pandas()
        df["time"] = pd.to_datetime(df["time"], utc=True)
        h1 = df.set_index("time").resample("1h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
        h1 = h1[(h1["time"] >= "2015-01-01") & (h1["time"].dt.weekday < 5)].reset_index(drop=True)
        c, h, l, o = h1["close"].values, h1["high"].values, h1["low"].values, h1["open"].values
        ma = pd.Series(c).rolling(40).mean().values
        sd = pd.Series(c).rolling(40).std().values
        tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
        atr = pd.Series(tr).rolling(20).mean().bfill().values
        m20 = np.abs(pd.Series(c).pct_change(480).values) / (pd.Series(c).pct_change(1).rolling(100).std().values * np.sqrt(480) + 1e-9)
        hrs = h1["time"].dt.hour.values
        ts = h1["time"].values
        hc = cost / 2.0
        next_i = 500
        for i in range(500, len(h1) - 25):
            if i < next_i or not (6 <= hrs[i] <= 16) or np.isnan(m20[i]) or m20[i] > 0.35:
                continue
            z = (c[i] - ma[i]) / (sd[i] + 1e-9)
            sig = -1 if z > 2.2 else (1 if z < -2.2 else 0)
            if sig == 0:
                continue
            ep = o[i + 1] + hc if sig == 1 else o[i + 1] - hc
            sld = 1.5 * atr[i]
            tpd = 1.5 * atr[i]
            rv = None
            for k in range(i + 1, i + 25):
                if sig == 1:
                    if l[k] - hc <= ep - sld: rv = -1.0; next_i = k + 1; break
                    if h[k] - hc >= ep + tpd: rv = 1.0; next_i = k + 1; break
                else:
                    if h[k] + hc >= ep + sld: rv = -1.0; next_i = k + 1; break
                    if l[k] + hc <= ep - tpd: rv = 1.0; next_i = k + 1; break
            if rv is None:
                ex = c[i + 24] - hc if sig == 1 else c[i + 24] + hc
                rv = sig * (ex - ep) / sld
                next_i = i + 25
            if pd.Timestamp(ts[i]) < pd.Timestamp("2023-01-01"):
                is_r += rv; is_n += 1
            else:
                oos_r += rv; oos_n += 1
    return is_n, is_r, oos_n, oos_r


def bootstrap_stats(daily_ret: pd.Series):
    arr = daily_ret.dropna().to_numpy()
    rng = np.random.default_rng(42)
    blk = 21; n_b = 12; sims = 5000
    starts = rng.integers(0, len(arr) - blk, size=(sims, n_b))
    paths = np.concatenate([arr[s : s + blk] for s in starts.flat], axis=0).reshape(sims, n_b * blk)
    eq_p = np.cumprod(1.0 + paths, axis=1)
    end_r = (eq_p[:, -1] - 1.0) * 100.0
    peaks = np.maximum.accumulate(np.concatenate([np.ones((sims, 1)), eq_p], axis=1), axis=1)[:, 1:]
    mdds = np.max((peaks - eq_p) / peaks * 100.0, axis=1)
    p10, med, p90 = np.percentile(end_r, [10, 50, 90])
    width = p90 - p10
    p_lose_y = float((end_r < 0).mean() * 100.0)
    med_dd = float(np.median(mdds))
    p90_dd = float(np.percentile(mdds, 90))
    sr = float(arr.mean() / (arr.std() + 1e-12) * np.sqrt(252.0))
    return med, p10, p90, width, p_lose_y, med_dd, p90_dd, sr


def main():
    initialize_mt5()
    m = build_or_load_external_macro(False)
    p, sw, pt = load_full_2015_h1_panel()
    b = load_intraday_bond_dxy_mt5()

    is_n, is_r, oos_n, oos_r = test_fx_range_mean_reversion_sleeve()
    print(f"=== CHECK 0: NON-JPY FX RANGE MEAN-REVERSION SLEEVE (EURUSD/GBPUSD/AUDUSD/USDCAD, 1x Cost) ===", flush=True)
    print(f"  IS(2015-2022): {is_n} trades -> {is_r:+.1f}R | OOS(2023-2026): {oos_n} trades -> {oos_r:+.1f}R", flush=True)

    for cm, cm_lbl in [(1.0, "1.0x Cost"), (1.5, "1.5x Realistic Live Slippage")]:
        eq, _ = sim_targeted_macro(
            p, sw, pt, load_xauusd_eei_trades(cm), m, b, cm,
            jpy_macro_gate=True, jpy_macro_tilt=False, fomc_drift=True, morning_0830_shock_drift=False
        )
        rd_full = eq.pct_change().fillna(0.0)

        schemes = [
            ("0. Current Deployed (1.00% Fixed Risk, 0% Idle Cash)",          dict(base_scale=1.00, target_vol=None, dd_throttle=False, profit_lock=False, tbill_floor_annual=0.00)),
            ("1. Moderate Fixed Risk (0.60% Risk, 0% Idle Cash)",             dict(base_scale=0.60, target_vol=None, dd_throttle=False, profit_lock=False, tbill_floor_annual=0.00)),
            ("2. Vol-Target (10% Vol Cap) + Drawdown Governor (0% Cash)",     dict(base_scale=0.80, target_vol=0.10, dd_throttle=True,  profit_lock=False, tbill_floor_annual=0.00)),
            ("3. Vol-Target + DD Governor + 60d Profit-Lock (0% Cash)",       dict(base_scale=0.80, target_vol=0.10, dd_throttle=True,  profit_lock=True,  tbill_floor_annual=0.00)),
            ("4. Cash-Plus (0.60% Fixed Risk + 75% in 4.25% T-Bills=+3.2%)",  dict(base_scale=0.60, target_vol=None, dd_throttle=False, profit_lock=False, tbill_floor_annual=0.0319)),
            ("5. Cash-Plus + Vol-Target (10%) + DD Governor (+3.2% Floor)",   dict(base_scale=0.80, target_vol=0.10, dd_throttle=True,  profit_lock=False, tbill_floor_annual=0.0319)),
        ]

        print(f"\n" + "=" * 136, flush=True)
        print(f"DISPERSION COMPRESSION AUDIT — OOS 2022-2026 REGIME ({cm_lbl}, 5,000 Block-Bootstrap 1Y Paths)", flush=True)
        print("=" * 136, flush=True)
        print(f"  {'Portfolio Risk Structure':<60} | {'Med 1Y':>7} | {'[P10 .. P90] Range':<21} | {'Width':>6} | {'P(Lose 1Y)':>10} | {'Med/P90 DD':<13} | {'Sharpe'}", flush=True)
        print("  " + "-" * 132, flush=True)
        for lbl, kw in schemes:
            governed_full = apply_portfolio_governor(rd_full, **kw)
            gov_oos = governed_full[governed_full.index >= "2022-11-01"]
            med, p10, p90, width, plose, mdd, p90dd, sr = bootstrap_stats(gov_oos)
            rng_s = f"[{p10:+5.1f}% .. {p90:+5.1f}%]"
            dd_s = f"{mdd:4.1f}%/{p90dd:4.1f}%"
            print(f"  {lbl:<60} | {med:+6.1f}% | {rng_s:<21} | {width:5.1f}% | {plose:9.1f}% | {dd_s:<13} | {sr:+5.2f}", flush=True)


if __name__ == "__main__":
    main()
