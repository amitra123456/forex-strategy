r"""
Round 2 — Stage 0 & Stage 1 (STRICTLY IN-SAMPLE: 2015-01-01 to 2022-12-31, ORIGINAL 8 PAIRS ONLY)
==================================================================================================
2023-2026 data and the 8 unseen MT5 out-of-universe pairs are NOT loaded or touched in this script.

Stage 0:
  - Reproduces Round 1 T12 ('80h Donchian + 20d/60d Trend') on 2015-2022 to verify exact reproducibility.
  - Fixes two simulation bookkeeping defects before testing any strategy rule changes:
    (B1) Forward-fills last traded close in daily mark-to-market so daily equity never drops an open
         position's unrealized P&L to 0 when a symbol (e.g. XAUUSD at 22:00 UTC break) has no bar at day-end.
    (B2) Models actual historical central-bank policy rate differentials + 0.50%/yr broker swap markup on
         exact open notional leverage, alongside reporting comparison vs the flat -0.015R/night assumption.

Stage 1:
  - Tests pre-declared, mechanism-driven structural improvements on 2015-2022 (and checks internal stability
    across 2015-2018 vs 2019-2022 sub-halves at 1x, 2x, and 3x transaction costs):
    * C0 : Original T12 baseline (with clean B1+B2 bookkeeping)
    * C1 : Signed Net Currency Exposure Cap (|exp[ccy]| <= 2 instead of unsigned string match, max_open=5)
    * C2 : Diurnal-Unbiased 5-Day ATR (atr120) Stop/Trail + 24h Post-SL Cooldown (attacks turnover & 3x cost)
    * C3 : Weekend Trend Continuity (No new breakouts after Thu 12:00 UTC + Monday 07:00 UTC re-attachment
           of profitable positions forcibly closed by Friday 15:45 NY auto-liquidation if trend & trail intact)
    * C4 : Secular 200d SMA + Cross-Sectional Currency Relative Strength Alignment (TSMOM + XSMOM)
    * C5a: Slower 160h (~7 trading days) Breakout + 3.0x atr120 SL / 4.5x Trail (lower turnover horizon)
    * C5b: Slower 240h (~10 trading days / 2-week) Breakout + 3.0x atr120 SL / 5.0x Trail
    * C5c: Dual-Horizon Sleeve (0.50% risk on 80h + 0.50% risk on 200h per pair; max 1.0% risk/pair)
    * C6 : Carry-Aware Gate (block entries paying > 2.0%/yr negative carry unless trend z-score > 0.80)
    * C7 : Dynamic Ratcheting Chandelier Trail (4.0 * max(atr_entry, atr120_now))
"""

import gc
import sys
import warnings
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

NY_TZ = ZoneInfo("America/New_York")

UNIVERSE_8 = {
    "EURUSD": {"proc": "data/processed/eurusd_12y_mtf_features.parquet", "pip": 10000.0, "cost_1x": 0.8,  "base": "EUR", "quote": "USD"},
    "GBPUSD": {"proc": "data/processed/gbpusd_mtf_features_12y.parquet", "pip": 10000.0, "cost_1x": 1.2,  "base": "GBP", "quote": "USD"},
    "USDJPY": {"proc": "data/processed/usdjpy_12y_mtf_features.parquet", "pip": 100.0,   "cost_1x": 1.0,  "base": "USD", "quote": "JPY"},
    "EURJPY": {"proc": "data/processed/eurjpy_mtf_features_12y.parquet", "pip": 100.0,   "cost_1x": 1.5,  "base": "EUR", "quote": "JPY"},
    "GBPJPY": {"proc": "data/processed/gbpjpy_mtf_features_12y.parquet", "pip": 100.0,   "cost_1x": 2.0,  "base": "GBP", "quote": "JPY"},
    "AUDUSD": {"proc": "data/processed/audusd_mtf_features_12y.parquet", "pip": 10000.0, "cost_1x": 1.0,  "base": "AUD", "quote": "USD"},
    "USDCAD": {"proc": "data/processed/usdcad_mtf_features_12y.parquet", "pip": 10000.0, "cost_1x": 1.2,  "base": "USD", "quote": "CAD"},
    "XAUUSD": {"proc": "data/processed/xauusd_mtf_features_12y.parquet", "pip": 1.0,     "cost_1x": 0.45, "base": "XAU", "quote": "USD"},
}

# Historical annual average central-bank policy / overnight rates (known point-in-time from public central bank schedules).
# XAU has ~0% lease yield so Long XAU/USD pays USD rate (classic gold forward contango cost).
POLICY_RATES = {
    "USD": {2014: 0.0009, 2015: 0.0013, 2016: 0.0039, 2017: 0.0100, 2018: 0.0183, 2019: 0.0216, 2020: 0.0037, 2021: 0.0008, 2022: 0.0168, 2023: 0.0502, 2024: 0.0513, 2025: 0.0425, 2026: 0.0375},
    "EUR": {2014: 0.0005, 2015: -0.0020, 2016: -0.0035, 2017: -0.0040, 2018: -0.0040, 2019: -0.0043, 2020: -0.0050, 2021: -0.0050, 2022: 0.0035, 2023: 0.0330, 2024: 0.0365, 2025: 0.0250, 2026: 0.0225},
    "GBP": {2014: 0.0050, 2015: 0.0050, 2016: 0.0038, 2017: 0.0029, 2018: 0.0060, 2019: 0.0075, 2020: 0.0019, 2021: 0.0011, 2022: 0.0147, 2023: 0.0470, 2024: 0.0505, 2025: 0.0425, 2026: 0.0375},
    "JPY": {2014: 0.0007, 2015: 0.0007, 2016: -0.0010, 2017: -0.0010, 2018: -0.0010, 2019: -0.0010, 2020: -0.0010, 2021: -0.0010, 2022: -0.0010, 2023: -0.0010, 2024: 0.0010, 2025: 0.0045, 2026: 0.0050},
    "AUD": {2014: 0.0250, 2015: 0.0208, 2016: 0.0175, 2017: 0.0150, 2018: 0.0150, 2019: 0.0110, 2020: 0.0029, 2021: 0.0010, 2022: 0.0135, 2023: 0.0388, 2024: 0.0435, 2025: 0.0385, 2026: 0.0360},
    "CAD": {2014: 0.0100, 2015: 0.0063, 2016: 0.0050, 2017: 0.0071, 2018: 0.0144, 2019: 0.0175, 2020: 0.0050, 2021: 0.0025, 2022: 0.0195, 2023: 0.0475, 2024: 0.0450, 2025: 0.0300, 2026: 0.0275},
    "CHF": {2014: 0.0000, 2015: -0.0075, 2016: -0.0075, 2017: -0.0075, 2018: -0.0075, 2019: -0.0075, 2020: -0.0075, 2021: -0.0075, 2022: -0.0015, 2023: 0.0155, 2024: 0.0125, 2025: 0.0025, 2026: 0.0025},
    "NZD": {2014: 0.0315, 2015: 0.0310, 2016: 0.0210, 2017: 0.0175, 2018: 0.0175, 2019: 0.0130, 2020: 0.0035, 2021: 0.0035, 2022: 0.0225, 2023: 0.0525, 2024: 0.0515, 2025: 0.0350, 2026: 0.0325},
    "XAU": {yr: 0.0000 for yr in range(2014, 2027)},
    "XAG": {yr: 0.0000 for yr in range(2014, 2027)},
}


def annual_carry_rate(base: str, quote: str, year: int, direction: int, broker_markup: float = 0.0050) -> float:
    """
    Annualized net carry rate earned (positive) or paid (negative) per 1x notional exposure.
    Long BASE/QUOTE earns (r_base - r_quote - broker_markup).
    Short BASE/QUOTE earns (r_quote - r_base - broker_markup).
    """
    rb = POLICY_RATES.get(base, {}).get(year, 0.0)
    rq = POLICY_RATES.get(quote, {}).get(year, 0.0)
    raw_diff = (rb - rq) if direction == 1 else (rq - rb)
    return raw_diff - broker_markup


def load_strict_is_h1_panel():
    """Loads ONLY < 2023-01-01 bars for the 8 design pairs. 2023-2026 is never read from disk."""
    cutoff = pd.Timestamp("2023-01-01", tz="UTC")
    panel = {}
    for sym, meta in UNIVERSE_8.items():
        tbl = pq.read_table(
            PROJECT_ROOT / meta["proc"],
            columns=["time", "open", "high", "low", "close", "volume"],
            filters=[("time", "<", cutoff)],
        )
        m15 = tbl.to_pandas()
        del tbl
        m15["time"] = pd.to_datetime(m15["time"], utc=True)
        m15 = m15.sort_values("time").drop_duplicates("time").reset_index(drop=True)

        ny_times = m15["time"].dt.tz_convert(NY_TZ)
        ny_wd = ny_times.dt.weekday
        ny_hr = ny_times.dt.hour
        ny_mn = ny_times.dt.minute
        utc_wd = m15["time"].dt.weekday

        is_sun_utc = (utc_wd == 6)
        is_sat_utc = (utc_wd == 5)
        is_after_fri_liq = (ny_wd == 4) & ((ny_hr > 15) | ((ny_hr == 15) & (ny_mn >= 45)))
        is_fri_liq_bar = (ny_wd == 4) & (ny_hr == 15) & (ny_mn == 30)

        m15["fri_liq_price"] = np.where(is_fri_liq_bar, m15["close"], np.nan)
        valid_m15 = m15[~(is_sun_utc | is_sat_utc | is_after_fri_liq)].copy()
        valid_m15["h1_open_time"] = valid_m15["time"].dt.floor("1h")

        h1 = valid_m15.groupby("h1_open_time", as_index=False).agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            fri_close=("fri_liq_price", "last"),
        ).rename(columns={"h1_open_time": "time"})

        ny_h1 = h1["time"].dt.tz_convert(NY_TZ)
        h1["is_friday_exit_bar"] = (ny_h1.dt.weekday == 4) & (ny_h1.dt.hour == 15)
        h1["utc_hour"] = h1["time"].dt.hour
        h1["utc_weekday"] = h1["time"].dt.weekday

        c, h, l = h1["close"], h1["high"], h1["low"]
        prev_c = c.shift(1)
        tr = np.maximum(h - l, np.maximum((h - prev_c).abs(), (l - prev_c).abs()))
        h1["atr20"] = tr.rolling(20, min_periods=20).mean()
        h1["atr120"] = tr.rolling(120, min_periods=120).mean()

        hourly_vol = np.log(c / prev_c).rolling(120, min_periods=60).std()
        h1["mom_5d_z"] = np.log(c / c.shift(120)) / (hourly_vol * np.sqrt(120.0) + 1e-9)
        h1["mom_20d_z"] = np.log(c / c.shift(480)) / (hourly_vol * np.sqrt(480.0) + 1e-9)
        h1["mom_60d_z"] = np.log(c / c.shift(1440)) / (hourly_vol * np.sqrt(1440.0) + 1e-9)
        h1["mom_120d_z"] = np.log(c / c.shift(2880)) / (hourly_vol * np.sqrt(2880.0) + 1e-9)
        h1["sma_200d"] = c.rolling(4800, min_periods=2400).mean()

        for n_ch in (80, 160, 200, 240):
            h1[f"donch_hi_{n_ch}"] = h.shift(1).rolling(n_ch, min_periods=n_ch).max()
            h1[f"donch_lo_{n_ch}"] = l.shift(1).rolling(n_ch, min_periods=n_ch).min()

        panel[sym] = h1
        del m15, valid_m15
        gc.collect()

    all_times = sorted(set().union(*[set(df["time"]) for df in panel.values()]))
    time_idx = pd.Index(all_times, name="time")
    currencies = ["USD", "EUR", "GBP", "JPY", "AUD", "CAD", "XAU"]
    cs_sum = {cur: np.zeros(len(time_idx)) for cur in currencies}
    cs_cnt = {cur: np.zeros(len(time_idx)) for cur in currencies}
    for sym, meta in UNIVERSE_8.items():
        s_df = panel[sym].set_index("time").reindex(time_idx)
        sc = (0.5 * s_df["mom_20d_z"] + 0.5 * s_df["mom_60d_z"]).values
        v = ~np.isnan(sc)
        sc_c = np.where(v, sc, 0.0)
        cs_sum[meta["base"]] += sc_c
        cs_cnt[meta["base"]] += v.astype(float)
        cs_sum[meta["quote"]] -= sc_c
        cs_cnt[meta["quote"]] += v.astype(float)
    cs_df = pd.DataFrame({cur: cs_sum[cur] / np.maximum(cs_cnt[cur], 1.0) for cur in currencies}, index=time_idx)
    for sym, meta in UNIVERSE_8.items():
        rel = (cs_df[meta["base"]] - cs_df[meta["quote"]]).rename("cs_diff")
        panel[sym] = panel[sym].merge(rel, left_on="time", right_index=True, how="left")

    timeline = [ts for ts in time_idx if pd.Timestamp("2014-06-01", tz="UTC") <= ts < cutoff]
    t_idx = pd.Index(timeline, name="time")
    arr = {}
    for sym in UNIVERSE_8:
        sub = panel[sym].set_index("time").reindex(t_idx)
        arr[sym] = {
            "present": (~sub["close"].isna()).values,
            "open": sub["open"].values.astype(np.float64),
            "high": sub["high"].values.astype(np.float64),
            "low": sub["low"].values.astype(np.float64),
            "close": sub["close"].values.astype(np.float64),
            "close_ffill": sub["close"].ffill().bfill().values.astype(np.float64),
            "fri_close": sub["fri_close"].values.astype(np.float64),
            "is_fri": sub["is_friday_exit_bar"].fillna(False).values.astype(bool),
            "wd": sub["utc_weekday"].fillna(-1).values.astype(np.int32),
            "hr": sub["utc_hour"].fillna(-1).values.astype(np.int32),
            "atr20": sub["atr20"].values.astype(np.float64),
            "atr120": sub["atr120"].values.astype(np.float64),
            "mom_20d_z": sub["mom_20d_z"].values.astype(np.float64),
            "mom_60d_z": sub["mom_60d_z"].values.astype(np.float64),
            "mom_120d_z": sub["mom_120d_z"].values.astype(np.float64),
            "sma_200d": sub["sma_200d"].values.astype(np.float64),
            "cs_diff": sub["cs_diff"].values.astype(np.float64),
            "donch_hi_80": sub["donch_hi_80"].values.astype(np.float64),
            "donch_lo_80": sub["donch_lo_80"].values.astype(np.float64),
            "donch_hi_160": sub["donch_hi_160"].values.astype(np.float64),
            "donch_lo_160": sub["donch_lo_160"].values.astype(np.float64),
            "donch_hi_200": sub["donch_hi_200"].values.astype(np.float64),
            "donch_lo_200": sub["donch_lo_200"].values.astype(np.float64),
            "donch_hi_240": sub["donch_hi_240"].values.astype(np.float64),
            "donch_lo_240": sub["donch_lo_240"].values.astype(np.float64),
        }
    return arr, timeline


def simulate_variant(arr, timeline, universe, cfg: dict, cost_mult: float = 1.0):
    """
    Clean bar-open portfolio simulator supporting multi-sleeve positions keyed by (sym, sleeve_id).
    Guarantees:
      - Signal at bar i close fills strictly at bar i+1 OPEN +/- half_cost.
      - Daily mark-to-market uses close_ffill when a symbol is on daily break so no position vanishes.
      - Friday 15:45 NY mandatory cash liquidation enforced on all sleeves.
    """
    n_steps = len(timeline)
    syms = list(universe.keys())

    signed_ccy = cfg.get("signed_ccy", False)
    max_open = cfg.get("max_open", 4)
    max_per_ccy = cfg.get("max_per_ccy", 2)
    use_atr120 = cfg.get("use_atr120", False)
    sl_cooldown_h = cfg.get("sl_cooldown_h", 0)
    thu_cutoff_hr = cfg.get("thu_cutoff_hr", 16)
    mon_reattach = cfg.get("mon_reattach", False)
    use_sma200_cs = cfg.get("use_sma200_cs", False)
    carry_gate = cfg.get("carry_gate", False)
    dyn_chandelier = cfg.get("dyn_chandelier", False)
    real_carry_swap = cfg.get("real_carry_swap", True)
    ffill_mtm = cfg.get("ffill_mtm", True)

    # Sleeves: list of (sleeve_id, chan_n, sl_mult, trail_mult, risk_frac)
    sleeves = cfg.get("sleeves", [("S1", 80, 2.5, 4.0, 0.01)])

    open_positions = {}      # key: (sym, sleeve_id) -> dict
    pending_signals = []     # list of (prio, sym, sleeve_id, direction, sl_dist, trail_mult, risk_frac)
    friday_saved = {}        # key: (sym, sleeve_id) -> (direction, trail_sl_p) from profitable FRI_LIQ
    cooldown_until = {}      # key: (sym, sleeve_id, direction) -> bar index i
    closed_trades = []

    equity = 1.0
    daily_eq = {}

    def can_add_currency(sym, direction, risk_frac):
        b_c, q_c = universe[sym]["base"], universe[sym]["quote"]
        # Weight slot in units of 1% risk (so two 0.5% sleeves on same pair count as 1.0 unit total!)
        w_unit = risk_frac / 0.01
        if not signed_ccy:
            ccy_load = sum(
                (p["risk_frac"] / 0.01) for p in open_positions.values()
                if b_c in (universe[p["sym"]]["base"], universe[p["sym"]]["quote"])
                or q_c in (universe[p["sym"]]["base"], universe[p["sym"]]["quote"])
            )
            return (ccy_load + w_unit) <= max_per_ccy + 1e-9
        else:
            exp = {}
            for p in open_positions.values():
                pb, pq = universe[p["sym"]]["base"], universe[p["sym"]]["quote"]
                pw = (p["risk_frac"] / 0.01) * p["dir"]
                exp[pb] = exp.get(pb, 0.0) + pw
                exp[pq] = exp.get(pq, 0.0) - pw
            nb = exp.get(b_c, 0.0) + w_unit * direction
            nq = exp.get(q_c, 0.0) - w_unit * direction
            return (abs(nb) <= max_per_ccy + 1e-9) and (abs(nq) <= max_per_ccy + 1e-9)

    for i in range(n_steps):
        ts = timeline[i]
        yr = ts.year

        # 1. Execute pending signals at bar i OPEN
        if pending_signals:
            pending_signals.sort(key=lambda x: x[0], reverse=True)
            for prio, sym, slv_id, direction, sl_dist, trail_m, risk_frac in pending_signals:
                key = (sym, slv_id)
                # Total risk units open across portfolio capped at max_open * 1.0%
                open_risk_units = sum(p["risk_frac"] / 0.01 for p in open_positions.values())
                if key in open_positions or (open_risk_units + risk_frac / 0.01) > max_open + 1e-9:
                    continue
                sa = arr[sym]
                if not sa["present"][i] or sa["is_fri"][i] or (sa["wd"][i] >= 4 and sa["hr"][i] >= 16):
                    continue
                # Never allow opposite directions on different sleeves of same symbol
                if any(p["sym"] == sym and p["dir"] != direction for p in open_positions.values()):
                    continue
                if not can_add_currency(sym, direction, risk_frac):
                    continue

                half_cost = (universe[sym]["cost_1x"] * cost_mult / universe[sym]["pip"]) / 2.0
                raw_open = sa["open"][i]
                entry_p = raw_open + half_cost if direction == 1 else raw_open - half_cost
                if sl_dist <= 0 or np.isnan(sl_dist):
                    continue

                notional_mult = risk_frac * entry_p / sl_dist
                atr_ref = sa["atr120"][i] if use_atr120 else sa["atr20"][i]
                if np.isnan(atr_ref) or atr_ref <= 0:
                    atr_ref = sl_dist / 2.5

                open_positions[key] = {
                    "sym": sym, "slv": slv_id, "dir": direction, "entry_time": ts, "entry_idx": i,
                    "entry_p": entry_p, "sl_dist": sl_dist,
                    "sl_p": entry_p - direction * sl_dist,
                    "best_p": entry_p, "atr_entry": atr_ref, "trail_m": trail_m,
                    "risk_frac": risk_frac, "notional_mult": notional_mult,
                    "swap_r_acc": 0.0, "nights_held": 0, "equity_at_entry": equity,
                }
            pending_signals.clear()

        # 2. Manage open positions during bar i
        to_close = []
        for key, pos in open_positions.items():
            sym = pos["sym"]
            sa = arr[sym]
            if not sa["present"][i]:
                continue
            half_cost = (universe[sym]["cost_1x"] * cost_mult / universe[sym]["pip"]) / 2.0
            d = pos["dir"]
            h_px, l_px, c_px = sa["high"][i], sa["low"][i], sa["close"][i]

            if sa["hr"][i] == 21:
                pos["nights_held"] += 1
                if real_carry_swap:
                    ann_c = annual_carry_rate(universe[sym]["base"], universe[sym]["quote"], yr, d)
                    # Daily carry in R units: (notional_mult * ann_c / 252) / risk_frac
                    pos["swap_r_acc"] += (pos["notional_mult"] * (ann_c / 252.0)) / pos["risk_frac"]
                else:
                    pos["swap_r_acc"] -= 0.015

            atr_trail_unit = pos["atr_entry"]
            if dyn_chandelier and not np.isnan(sa["atr120"][i]):
                atr_trail_unit = max(pos["atr_entry"], sa["atr120"][i])

            exit_reason, exit_p = None, None
            if d == 1:
                if (l_px - half_cost) <= pos["sl_p"]:
                    exit_reason, exit_p = "SL", pos["sl_p"]
                else:
                    if h_px > pos["best_p"]:
                        pos["best_p"] = h_px
                    ns = pos["best_p"] - pos["trail_m"] * atr_trail_unit
                    if ns > pos["sl_p"]:
                        pos["sl_p"] = ns
            else:
                if (h_px + half_cost) >= pos["sl_p"]:
                    exit_reason, exit_p = "SL", pos["sl_p"]
                else:
                    if l_px < pos["best_p"]:
                        pos["best_p"] = l_px
                    ns = pos["best_p"] + pos["trail_m"] * atr_trail_unit
                    if ns < pos["sl_p"]:
                        pos["sl_p"] = ns

            if exit_reason is None and sa["is_fri"][i]:
                fc = sa["fri_close"][i]
                liq_mid = fc if not np.isnan(fc) else c_px
                exit_p = liq_mid - half_cost if d == 1 else liq_mid + half_cost
                exit_reason = "FRI_LIQ"

            if exit_reason is not None:
                raw_r = d * (exit_p - pos["entry_p"]) / pos["sl_dist"]
                net_r = raw_r + pos["swap_r_acc"]
                equity *= (1.0 + pos["risk_frac"] * net_r)
                closed_trades.append({
                    "sym": sym, "slv": pos["slv"], "entry_time": pos["entry_time"], "exit_time": ts,
                    "dir": d, "r": net_r * (pos["risk_frac"] / 0.01),  # normalized to 1%-risk R units
                    "reason": exit_reason, "notional_mult": pos["notional_mult"],
                })
                if exit_reason == "SL" and sl_cooldown_h > 0:
                    cooldown_until[(sym, pos["slv"], d)] = i + sl_cooldown_h
                if exit_reason == "FRI_LIQ" and mon_reattach and raw_r > 0.25:
                    friday_saved[key] = (d, pos["sl_p"])
                to_close.append(key)

        for key in to_close:
            del open_positions[key]

        # 3. Mark-to-market daily equity (with ffill fix so daily_eq never drops a temporarily paused symbol)
        day_key = ts.floor("D")
        mtm_eq = equity
        gross_lev = 0.0
        for key, pos in open_positions.items():
            sym = pos["sym"]
            sa = arr[sym]
            gross_lev += pos["notional_mult"]
            if ffill_mtm or sa["present"][i]:
                c_px = sa["close"][i] if sa["present"][i] else sa["close_ffill"][i]
                half_cost = (universe[sym]["cost_1x"] * cost_mult / universe[sym]["pip"]) / 2.0
                ex_px = (c_px - half_cost) if pos["dir"] == 1 else (c_px + half_cost)
                ur_r = pos["dir"] * (ex_px - pos["entry_p"]) / pos["sl_dist"] + pos["swap_r_acc"]
                mtm_eq += pos["equity_at_entry"] * pos["risk_frac"] * ur_r
        daily_eq[day_key] = (mtm_eq, gross_lev)

        if i < 255:
            continue

        # 4. Monday 06:00 UTC re-attachment check for profitable positions closed at Friday 15:45 NY
        if mon_reattach and friday_saved:
            # Evaluate once on Monday 06:00 UTC (executes at Monday 07:00 UTC open)
            if ts.weekday() == 0 and ts.hour == 6:
                for (sym, slv_id), (saved_dir, saved_sl_p) in list(friday_saved.items()):
                    sa = arr[sym]
                    if not sa["present"][i]:
                        continue
                    c_s = sa["close"][i]
                    m20, m60 = sa["mom_20d_z"][i], sa["mom_60d_z"][i]
                    if np.isnan(m20) or np.isnan(m60):
                        continue
                    m_tr = 0.5 * m20 + 0.5 * m60
                    trend_ok = (m_tr > 0.30 and c_s > saved_sl_p) if saved_dir == 1 else (m_tr < -0.30 and c_s < saved_sl_p)
                    if trend_ok and (sym, slv_id) not in open_positions:
                        slv_spec = [s for s in sleeves if s[0] == slv_id][0]
                        _, _, sl_m, tr_m, r_f = slv_spec
                        atr_now = sa["atr120"][i] if use_atr120 else sa["atr20"][i]
                        if not np.isnan(atr_now) and atr_now > 0:
                            pending_signals.append((abs(m_tr) + 0.5, sym, slv_id, saved_dir, sl_m * atr_now, tr_m, r_f))
                friday_saved.clear()
            elif ts.weekday() == 0 and ts.hour > 8:
                friday_saved.clear()

        # 5. Fresh signal generation at bar i close
        for sym in syms:
            sa = arr[sym]
            if not sa["present"][i]:
                continue
            wd, hr = sa["wd"][i], sa["hr"][i]
            if wd > 3 or not (6 <= hr <= 16):
                continue
            if wd == 3 and hr > thu_cutoff_hr:
                continue

            m20, m60 = sa["mom_20d_z"][i], sa["mom_60d_z"][i]
            if np.isnan(m20) or np.isnan(m60):
                continue
            m_tr = 0.5 * m20 + 0.5 * m60
            c_s = sa["close"][i]
            atr_now = sa["atr120"][i] if use_atr120 else sa["atr20"][i]
            if np.isnan(atr_now) or atr_now <= 0:
                continue

            for slv_id, chan_n, sl_m, tr_m, r_f in sleeves:
                if (sym, slv_id) in open_positions:
                    continue
                hi_s = sa[f"donch_hi_{chan_n}"][i]
                lo_s = sa[f"donch_lo_{chan_n}"][i]
                if np.isnan(hi_s) or np.isnan(lo_s):
                    continue

                sig = 0
                if c_s > hi_s and m_tr > 0.30:
                    sig = 1
                elif c_s < lo_s and m_tr < -0.30:
                    sig = -1
                if sig == 0:
                    continue

                if i < cooldown_until.get((sym, slv_id, sig), -1):
                    continue

                if use_sma200_cs:
                    s200 = sa["sma_200d"][i]
                    csd = sa["cs_diff"][i]
                    if np.isnan(s200) or np.isnan(csd):
                        continue
                    if sig == 1 and not (c_s > s200 and csd > 0.0):
                        continue
                    if sig == -1 and not (c_s < s200 and csd < 0.0):
                        continue

                if carry_gate:
                    ann_c = annual_carry_rate(universe[sym]["base"], universe[sym]["quote"], yr, sig)
                    # Block fighting >2%/yr negative carry unless momentum z-score is strong (> 0.80)
                    if ann_c < -0.020 and abs(m_tr) < 0.80:
                        continue

                prio = abs(m_tr) + (abs(sa["cs_diff"][i]) * 0.25 if not np.isnan(sa["cs_diff"][i]) else 0.0)
                pending_signals.append((prio, sym, slv_id, sig, sl_m * atr_now, tr_m, r_f))

    eq_df = pd.DataFrame.from_dict(daily_eq, orient="index", columns=["eq_excess", "gross_lev"]).sort_index()
    df_tr = pd.DataFrame(closed_trades)
    return eq_df, df_tr


def summarize_is(eq_df, df_tr, start_s="2015-01-01", end_s="2023-01-01"):
    t0, t1 = pd.Timestamp(start_s, tz="UTC"), pd.Timestamp(end_s, tz="UTC")
    sub_eq = eq_df[(eq_df.index >= t0) & (eq_df.index < t1)]
    sub_tr = df_tr[(df_tr["exit_time"] >= t0) & (df_tr["exit_time"] < t1)] if not df_tr.empty else pd.DataFrame()
    ex_ret = sub_eq["eq_excess"].pct_change().fillna(0.0)
    eq_c = (1.0 + ex_ret).cumprod()
    yrs = (sub_eq.index[-1] - sub_eq.index[0]).days / 365.25
    cagr = (float(eq_c.iloc[-1]) ** (1.0 / yrs) - 1.0) * 100.0
    mdd = float(((eq_c.cummax() - eq_c) / eq_c.cummax() * 100.0).max())
    sr = float(ex_ret.mean() / (ex_ret.std() + 1e-12) * np.sqrt(252.0))
    n_tr = len(sub_tr)
    net_r = float(sub_tr["r"].sum()) if n_tr > 0 else 0.0
    turn = (float(sub_tr["notional_mult"].sum()) * 2.0 / yrs) if n_tr > 0 else 0.0
    return {
        "tr": n_tr, "net_r": net_r, "r_mo": net_r / (yrs * 12.0),
        "cagr": cagr, "mdd": mdd, "sr": sr, "turn": turn,
    }


def main():
    print("Loading STRICT 2015-2022 In-Sample H1 Panel (8 pairs; 2023-2026 NOT loaded)...")
    arr, timeline = load_strict_is_h1_panel()

    print("\n=== STAGE 0: REPRODUCIBILITY & BOOKKEEPING AUDIT ON 2015-2022 ===")
    # Exact replica of Round 1 T12 (no ffill MTM, flat -0.015R/night)
    eq_raw, tr_raw = simulate_variant(arr, timeline, UNIVERSE_8, dict(real_carry_swap=False, ffill_mtm=False))
    m_raw = summarize_is(eq_raw, tr_raw)
    print(f"  [Repro Check] Round 1 T12 Exact Replica : Tr={m_raw['tr']:4d} | NetR={m_raw['net_r']:+6.1f} | CAGR_Ex={m_raw['cagr']:+6.2f}% | MaxDD={m_raw['mdd']:5.2f}% | Sharpe={m_raw['sr']:5.2f} | Turn={m_raw['turn']:6.1f}x/yr")

    eq_b1, tr_b1 = simulate_variant(arr, timeline, UNIVERSE_8, dict(real_carry_swap=False, ffill_mtm=True))
    m_b1 = summarize_is(eq_b1, tr_b1)
    print(f"  [Bookkeep B1] + Fix Missing-Bar MTM Ffill: Tr={m_b1['tr']:4d} | NetR={m_b1['net_r']:+6.1f} | CAGR_Ex={m_b1['cagr']:+6.2f}% | MaxDD={m_b1['mdd']:5.2f}% | Sharpe={m_b1['sr']:5.2f} | Turn={m_b1['turn']:6.1f}x/yr")

    eq_c0, tr_c0 = simulate_variant(arr, timeline, UNIVERSE_8, dict(real_carry_swap=True, ffill_mtm=True))
    m_c0 = summarize_is(eq_c0, tr_c0)
    print(f"  [Bookkeep B2] + Real Policy-Rate Carry  : Tr={m_c0['tr']:4d} | NetR={m_c0['net_r']:+6.1f} | CAGR_Ex={m_c0['cagr']:+6.2f}% | MaxDD={m_c0['mdd']:5.2f}% | Sharpe={m_c0['sr']:5.2f} | Turn={m_c0['turn']:6.1f}x/yr")

    candidates = [
        ("C0: T12 Baseline (Clean Bookkeeping)",            dict()),
        ("C1: + Signed Currency Cap (max_open=5, |ccy|<=2)",dict(signed_ccy=True, max_open=5, max_per_ccy=2)),
        ("C2: + 5d ATR(120) Stop/Trail + 24h SL Cooldown",  dict(use_atr120=True, sl_cooldown_h=24)),
        ("C3: + Thu 12h Cutoff & Mon Trend Re-Attach",      dict(thu_cutoff_hr=12, mon_reattach=True)),
        ("C4: + 200d SMA + Cross-Sec Currency Strength",    dict(use_sma200_cs=True)),
        ("C5a: Slower 160h Breakout (3.0x SL / 4.5x Trail)",dict(use_atr120=True, sleeves=[("S1", 160, 3.0, 4.5, 0.01)])),
        ("C5b: Slower 240h Breakout (3.0x SL / 5.0x Trail)",dict(use_atr120=True, sleeves=[("S1", 240, 3.0, 5.0, 0.01)])),
        ("C5c: Dual-Sleeve 80h(0.5%) + 200h(0.5%)",         dict(use_atr120=True, sleeves=[("S80", 80, 2.5, 4.0, 0.005), ("S200", 200, 3.0, 4.5, 0.005)])),
        ("C6: + Negative-Carry Gate (<-2%/yr needs z>0.8)", dict(carry_gate=True)),
        ("C7: + Ratcheting Chandelier Trail max(entry,now)",dict(dyn_chandelier=True)),
    ]

    print("\n" + "=" * 128)
    print("STAGE 1 IN-SAMPLE SINGLE-MECHANISM TOURNAMENT (2015-2022 ONLY | 1x, 2x, 3x COST + SUB-HALVES)")
    print("=" * 128)
    print(f"{'Variant':<50} | {'Tr':>4} | {'Turn/y':>6} | {'CAGR 1x':>7} | {'MDD 1x':>6} | {'SR 1x':>5} | {'SR 2x':>5} | {'SR 3x':>5} | {'15-18 SR':>8} | {'19-22 SR':>8}")
    print("-" * 128)

    for lbl, cfg in candidates:
        eq1, tr1 = simulate_variant(arr, timeline, UNIVERSE_8, cfg, cost_mult=1.0)
        eq2, tr2 = simulate_variant(arr, timeline, UNIVERSE_8, cfg, cost_mult=2.0)
        eq3, tr3 = simulate_variant(arr, timeline, UNIVERSE_8, cfg, cost_mult=3.0)
        m1 = summarize_is(eq1, tr1, "2015-01-01", "2023-01-01")
        m2 = summarize_is(eq2, tr2, "2015-01-01", "2023-01-01")
        m3 = summarize_is(eq3, tr3, "2015-01-01", "2023-01-01")
        mh1 = summarize_is(eq1, tr1, "2015-01-01", "2019-01-01")
        mh2 = summarize_is(eq1, tr1, "2019-01-01", "2023-01-01")
        print(
            f"{lbl:<50} | {m1['tr']:4d} | {m1['turn']:6.0f} | {m1['cagr']:+6.2f}% | {m1['mdd']:5.1f}% | "
            f"{m1['sr']:+5.2f} | {m2['sr']:+5.2f} | {m3['sr']:+5.2f} | {mh1['sr']:+8.2f} | {mh2['sr']:+8.2f}"
        )


if __name__ == "__main__":
    main()
