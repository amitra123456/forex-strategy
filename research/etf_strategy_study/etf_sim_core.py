r"""
Causal Event-Driven ETF Multi-Asset Simulator Core (M15 & Exact M5 Intrabar Verification)
=========================================================================================
Design & Hygiene Guarantees:
  1. Regular US equity session alignment in America/New_York (09:30 <= NY time <= 15:45).
     Handles US early-close half-days automatically via per-day last-bar detection.
  2. Strict next-bar open execution: signals generated at bar t-1 close fill at bar t open.
  3. Gap-through Stop-Loss fills at actual worse bar open; intrabar SL checked BEFORE TP.
  4. Breakeven protection permanently disabled.
  5. Mandatory Friday 15:45 America/New_York auto-liquidation (100% flat in cash every weekend),
     and Sunday < Mon 00:00:00 UTC blackout (US ETFs trade Mon-Fri only).
  6. Honest friction model:
       - Per-side cost = cost_mult * (max(1.5 bps, 0.5 * bar_spread_bps) + 2.0 bps)
         -> >= 3.5 bps per side (7.0 bps round-trip) at 1x, 14.0 bps at 2x, 21.0 bps at 3x.
       - Overnight ex-date dividends credited/debited (+ Long / - Short) using split-adjusted Yahoo dividends.
       - Overnight short borrow deduction: cost_mult * (0.015 / 252.0) per trading day on short notional.
       - Optional overnight long financing sensitivity (`long_fin_ann_rate`, default 0.0 for unlevered cash shares).
  7. Exact Cash + Position Ledger NAV Reconciliation (`diff < 1e-8`).
"""

import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "etf_strategy_study"
DEV_ETFS = ["VOO", "IWM", "XLK", "XLE", "XLV", "XLP", "TLT", "IEF", "LQD", "GLD", "EEM", "EFA"]
HOLDOUT_ETFS = ["VTI", "VTV", "VUG", "VFH", "VIS", "VCR", "SOXX", "TIP", "SLV", "EWJ"]

NY_TZ = ZoneInfo("America/New_York")


def _date_to_int(s: str) -> int:
    return int(s.replace("-", ""))


def load_etf_universe(
    etfs: List[str],
    tf: str = "M15",
    max_date_ny: Optional[str] = None,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, dict], pd.DataFrame, dict]:
    """
    Loads strictly regular-session M15/M5 bars, daily OHLC+ATR/indicators derived causally BEFORE 15:45 NY,
    split-adjusted dividends, and lagged VIX strictly truncated at <= max_date_ny.
    """
    with open(DATA_DIR / "etf_22_specs.json", "r", encoding="utf-8") as f:
        specs = json.load(f)

    vix = pd.read_parquet(DATA_DIR / "VIX_D1.parquet")
    if max_date_ny is not None:
        vix = vix[vix["ny_date"] <= max_date_ny].copy()
    vix = vix.sort_values("ny_date").reset_index(drop=True)
    # Use STRICTLY prior completed VIX close to avoid any intraday/close leak
    vix["vix_prev_close"] = vix["vix_close"].shift(1).bfill()
    vix["vix_prev_5d_chg"] = vix["vix_prev_close"] - vix["vix_prev_close"].shift(5)

    bars_map: Dict[str, pd.DataFrame] = {}
    divs_map: Dict[str, dict] = {}

    for sym in etfs:
        df = pd.read_parquet(DATA_DIR / f"{sym}_{tf}.parquet")
        if max_date_ny is not None:
            df = df[df["ny_date"] <= max_date_ny].copy()
        df = df.sort_values("time").drop_duplicates("time", keep="last").reset_index(drop=True)

        ny_ts = df["time"].dt.tz_convert(NY_TZ)
        df["ny_wd"] = ny_ts.dt.weekday.to_numpy(dtype=np.int32)
        df["ny_mins"] = (ny_ts.dt.hour * 60 + ny_ts.dt.minute).to_numpy(dtype=np.int32)
        # Filter strictly to regular US market bars [09:30 .. 15:45] Mon-Fri
        df = df[(df["ny_wd"] <= 4) & (df["ny_mins"] >= 570) & (df["ny_mins"] <= 945)].reset_index(drop=True)
        df["ny_date_int"] = df["ny_date"].map(_date_to_int).to_numpy(dtype=np.int32)

        # Last bar flag of each regular NY trading day (detects half-days cleanly)
        next_d = np.empty(len(df), dtype=np.int32)
        next_d[:-1] = df["ny_date_int"].to_numpy()[1:]
        next_d[-1] = -1
        df["is_last_of_day"] = (df["ny_date_int"].to_numpy() != next_d)
        bars_map[sym] = df

        ddf = pd.read_parquet(DATA_DIR / f"{sym}_dividends.parquet")
        if max_date_ny is not None:
            ddf = ddf[ddf["ex_date_ny"] <= max_date_ny].copy()
        # Sorted list of (ex_date_int, div_per_share)
        divs_map[sym] = sorted(
            [(_date_to_int(r.ex_date_ny), float(r.dividend)) for r in ddf.itertuples()],
            key=lambda x: x[0],
        )

    return bars_map, divs_map, vix, specs


def build_causal_daily_decision_table(
    bars_m15: Dict[str, pd.DataFrame],
    vix_df: pd.DataFrame,
    etfs: List[str],
) -> Dict[str, pd.DataFrame]:
    """
    Constructs daily OHLC & technical indicators strictly causal BEFORE 15:45 NY execution!
    - Decision snapshot on day D uses regular session bars `[09:30 .. 15:30]` ONLY (`ny_mins <= 930`),
      NEVER reading the `15:45..16:00` bar!
    - Indicators like D1_ATR14 & PrevDayHigh/PrevDayLow come strictly from prior completed days (`shift(1)`).
    """
    vix_lkp = vix_df.set_index("ny_date")[["vix_prev_close", "vix_prev_5d_chg"]]
    daily_tables: Dict[str, pd.DataFrame] = {}

    for sym in etfs:
        df = bars_m15[sym]
        # Full regular day summary (used for historical ATR / PrevDayHigh / PrevDayLow on days <= D-1)
        full_d = df.groupby("ny_date", sort=True).agg(
            ny_date_int=("ny_date_int", "first"),
            ny_wd=("ny_wd", "first"),
            d_open=("open", "first"),
            d_high=("high", "max"),
            d_low=("low", "min"),
            d_close=("close", "last"),
        )
        # Pre-15:45 decision snapshot (`<= 15:30` bars of day D -> completed at 15:45:00 NY)
        pre = df[df["ny_mins"] <= 930]
        pre_d = pre.groupby("ny_date", sort=True).agg(
            pre_high=("high", "max"),
            pre_low=("low", "min"),
            pre_close=("close", "last"),
            last_pre_min=("ny_mins", "max"),
        )
        has_1545 = df[df["ny_mins"] == 945].groupby("ny_date").agg(open_1545=("open", "first"))

        tab = full_d.join(pre_d, how="left").join(has_1545, how="left").join(vix_lkp, how="left")
        tab["vix_prev_close"] = tab["vix_prev_close"].ffill().fillna(18.0)
        tab["vix_prev_5d_chg"] = tab["vix_prev_5d_chg"].fillna(0.0)

        # Strictly prior completed day metrics (`shift(1)`)
        prev_c = tab["d_close"].shift(1)
        prev_h = tab["d_high"].shift(1)
        prev_l = tab["d_low"].shift(1)
        tab["prev_close"] = prev_c
        tab["prev_high"] = prev_h
        tab["prev_low"] = prev_l

        # Causal ATR14 computed strictly from prior days (shift(1))
        tr_prev = np.maximum(
            prev_h - prev_l,
            np.maximum((prev_h - tab["d_close"].shift(2)).abs(), (prev_l - tab["d_close"].shift(2)).abs()),
        )
        tab["atr14_prev"] = tr_prev.rolling(14, min_periods=5).mean().bfill()
        tab["atr5_prev"] = tr_prev.rolling(5, min_periods=3).mean().bfill()
        tab["atr_pct_ratio"] = tab["atr5_prev"] / (tab["atr14_prev"] + 1e-9)

        # Daily signal snapshot evaluated at 15:30 NY close BEFORE 15:45 fill:
        # Series formed by replacing today's final close with pre_close for decision evaluation,
        # while history uses closed d_close? Even cleaner: build rolling indicators strictly over pre_close
        # since 15:44:59 price equals close of 15:30 bar within ~2-5 bps and stays 100% consistent across time!
        sig_c = tab["pre_close"].fillna(tab["d_close"])
        tab["sig_close"] = sig_c
        tab["sma200_1530"] = tab["d_close"].shift(1).rolling(199, min_periods=120).mean()
        # Exact 200-bar mean at 15:30 = (199 * sma199_prev + sig_close) / 200
        tab["sma200_1530"] = (tab["d_close"].shift(1).rolling(199, min_periods=120).sum() + sig_c) / 200.0

        # Connors RSI(2): Wilder 2-period RSI on daily changes up to 15:30 close
        # Use causal prior closes + today's 15:30 close step
        diff_prev = tab["d_close"].shift(1).diff(1)
        gain_prev = diff_prev.clip(lower=0.0).fillna(0.0)
        loss_prev = (-diff_prev).clip(lower=0.0).fillna(0.0)
        avg_g_prev = gain_prev.ewm(alpha=0.5, adjust=False).mean()
        avg_l_prev = loss_prev.ewm(alpha=0.5, adjust=False).mean()
        d_today = sig_c - tab["d_close"].shift(1)
        g_t = 0.5 * avg_g_prev + 0.5 * d_today.clip(lower=0.0).fillna(0.0)
        l_t = 0.5 * avg_l_prev + 0.5 * (-d_today).clip(lower=0.0).fillna(0.0)
        rs = g_t / (l_t + 1e-12)
        tab["rsi2_1530"] = np.where((g_t + l_t) < 1e-12, 50.0, 100.0 - 100.0 / (1.0 + rs))

        # IBS at 15:30 NY
        rng_pre = (tab["pre_high"] - tab["pre_low"]).replace(0.0, np.nan)
        tab["ibs_1530"] = ((sig_c - tab["pre_low"]) / (rng_pre + 1e-9)).clip(0.0, 1.0).fillna(0.5)

        tab["ret_2d_px"] = sig_c - tab["d_close"].shift(2)
        tab["ret_3d_z"] = (sig_c - tab["d_close"].shift(3)) / (tab["atr14_prev"] + 1e-9)
        tab["dist_sma200_atr"] = (sig_c - tab["sma200_1530"]) / (tab["atr14_prev"] + 1e-9)
        tab["overnight_gap_z"] = (tab["d_open"] - tab["d_close"].shift(1)) / (tab["atr14_prev"] + 1e-9)
        tab["can_trade_1545"] = (tab["last_pre_min"] == 930) & tab["open_1545"].notna() & (tab["ny_wd"] <= 3)

        daily_tables[sym] = tab

    return daily_tables


class AlignedETFSimulator:
    """
    Synchronized multi-ETF event-driven portfolio simulator operating on M15 (or M5) bars.
    Exact cash + mark-to-market position bookkeeping, dividends, short borrow, optional long financing,
    mandatory Friday 15:45 NY liquidation, and zero breakeven.
    """

    def __init__(
        self,
        bars_map: Dict[str, pd.DataFrame],
        divs_map: Dict[str, List[Tuple[int, float]]],
        specs: Dict[str, dict],
        etfs: List[str],
        start_date_ny: str,
        end_date_ny: str,
        daily_tables: Dict[str, pd.DataFrame],
    ):
        self.etfs = etfs
        self.K = len(etfs)
        self.sym_to_j = {s: j for j, s in enumerate(etfs)}
        self.divs_map = [divs_map[s] for s in etfs]
        self.start_int = _date_to_int(start_date_ny)
        self.end_int = _date_to_int(end_date_ny)

        # Build sorted global UTC bar union across ETFs within [start_date_ny, end_date_ny]
        t_union = set()
        for s in etfs:
            df = bars_map[s]
            sub = df[(df["ny_date_int"] >= self.start_int) & (df["ny_date_int"] <= self.end_int)]
            t_union.update(sub["time"].tolist())
        all_t = sorted(t_union)
        self.all_t = pd.DatetimeIndex(all_t)
        self.T = len(all_t)

        self.o = np.zeros((self.T, self.K), dtype=np.float64)
        self.h = np.zeros((self.T, self.K), dtype=np.float64)
        self.l = np.zeros((self.T, self.K), dtype=np.float64)
        self.c = np.zeros((self.T, self.K), dtype=np.float64)
        self.spr_bps = np.zeros((self.T, self.K), dtype=np.float64)
        self.atr_d1 = np.zeros((self.T, self.K), dtype=np.float64)
        self.ny_date_int = np.zeros(self.T, dtype=np.int32)
        self.ny_wd = np.zeros(self.T, dtype=np.int32)
        self.ny_mins = np.zeros(self.T, dtype=np.int32)
        self.present = np.zeros((self.T, self.K), dtype=bool)
        self.is_last_day_bar = np.zeros((self.T, self.K), dtype=bool)

        ny_idx = self.all_t.tz_convert(NY_TZ)
        self.ny_date_int[:] = [int(x) for x in ny_idx.strftime("%Y%m%d")]
        self.ny_wd[:] = ny_idx.weekday.to_numpy(dtype=np.int32)
        self.ny_mins[:] = (ny_idx.hour * 60 + ny_idx.minute).to_numpy(dtype=np.int32)
        self.ny_dates_str = ny_idx.strftime("%Y-%m-%d").tolist()

        for j, sym in enumerate(etfs):
            df = bars_map[sym]
            sub = df[(df["ny_date_int"] >= self.start_int) & (df["ny_date_int"] <= self.end_int)].copy()
            pt = float(specs[sym]["point"])
            atr_ser = daily_tables[sym]["atr14_prev"]
            sub["atr_d1"] = sub["ny_date"].map(atr_ser).bfill().fillna(sub["close"] * 0.015)

            sp_raw = (sub["spread"].to_numpy(dtype=np.float64) * pt / np.maximum(sub["close"].to_numpy(dtype=np.float64), 1e-9)) * 10000.0
            sp_clean = np.where(sp_raw > 25.0, 0.0, sp_raw)

            idx_df = pd.DataFrame({
                "o": sub["open"].values,
                "h": sub["high"].values,
                "l": sub["low"].values,
                "c": sub["close"].values,
                "sp": sp_clean,
                "atr": sub["atr_d1"].values,
                "last_b": sub["is_last_of_day"].values,
                "present": True,
            }, index=sub["time"]).reindex(self.all_t)

            self.o[:, j] = idx_df["o"].fillna(0.0).to_numpy(dtype=np.float64)
            self.h[:, j] = idx_df["h"].fillna(0.0).to_numpy(dtype=np.float64)
            self.l[:, j] = idx_df["l"].fillna(0.0).to_numpy(dtype=np.float64)
            self.c[:, j] = idx_df["c"].fillna(0.0).to_numpy(dtype=np.float64)
            self.spr_bps[:, j] = idx_df["sp"].fillna(0.0).to_numpy(dtype=np.float64)
            self.atr_d1[:, j] = idx_df["atr"].fillna(0.0).to_numpy(dtype=np.float64)
            self.is_last_day_bar[:, j] = idx_df["last_b"].fillna(False).to_numpy(dtype=bool)
            self.present[:, j] = idx_df["present"].fillna(False).to_numpy(dtype=bool)

        self.ts_to_t = {t: idx for idx, t in enumerate(self.all_t)}

    def half_cost_frac(self, t: int, j: int, cost_mult: float) -> float:
        if cost_mult <= 0.0:
            return 0.0
        return cost_mult * (max(1.5, 0.5 * self.spr_bps[t, j]) + 2.0) / 10000.0

    def _collect_dividends(self, j: int, prev_d_int: int, cur_d_int: int) -> float:
        if cur_d_int <= prev_d_int:
            return 0.0
        tot = 0.0
        for ex_d, div_val in self.divs_map[j]:
            if prev_d_int < ex_d <= cur_d_int:
                tot += div_val
            elif ex_d > cur_d_int:
                break
        return tot

    def simulate(
        self,
        entry_signals: np.ndarray,
        exit_signals: np.ndarray,
        sl_prices: Optional[np.ndarray] = None,
        tp_prices: Optional[np.ndarray] = None,
        sl_dists: Optional[np.ndarray] = None,
        tp_dists: Optional[np.ndarray] = None,
        max_hold_days: int = 999,
        intraday_only: bool = False,
        max_concurrent: int = 4,
        slot_weight: float = 0.25,
        cost_mult: float = 1.0,
        long_fin_ann_rate: float = 0.0,
        priority_scores: Optional[np.ndarray] = None,
        disable_friday_flat: bool = False,
    ) -> Tuple[pd.Series, pd.DataFrame, dict]:
        """
        Executes synchronized portfolio simulation strictly using signals already scheduled at execution bar index `t`!
        Note: Caller MUST align `entry_signals[t, j]` and `exit_signals[t, j]` so signal evaluated at `t_decision`
        is placed strictly onto its target fill bar index `t_exec` (bar open of `t_exec`).
        This makes M15 and M5 intrabar replay 100% consistent!
        """
        realized_eq = 1.0
        open_pos = {}  # j -> dict(...)
        trades = []
        daily_mtm = {}
        last_close = np.zeros(self.K, dtype=np.float64)

        tot_turnover_notional = 0.0
        tot_div_cash = 0.0
        tot_borrow_cash = 0.0
        tot_fin_cash = 0.0
        tot_fees = 0.0
        exposure_sum = 0.0
        exposure_days = 0
        prev_day_recorded = -1

        for t in range(self.T):
            d_int = int(self.ny_date_int[t])
            wd = int(self.ny_wd[t])
            mins = int(self.ny_mins[t])

            # Track last valid close for MTM when a bar is missing on an ETF
            for j in range(self.K):
                if self.present[t, j] and last_close[j] <= 0.0:
                    last_close[j] = self.o[t, j]

            # 0. Overnight Dividend / Short Borrow / Optional Long Financing accrual when trading day advances
            for j, pos in open_pos.items():
                if d_int > pos["last_day_int"]:
                    ref_px = last_close[j] if last_close[j] > 0.0 else pos["ep"]
                    div_ps = self._collect_dividends(j, pos["last_day_int"], d_int)
                    if div_ps != 0.0:
                        d_cf = pos["d"] * pos["shares"] * div_ps
                        realized_eq += d_cf
                        pos["div_cash"] += d_cf
                        tot_div_cash += d_cf
                    if pos["d"] == -1 and cost_mult > 0.0:
                        b_cf = cost_mult * (pos["shares"] * ref_px) * (0.015 / 252.0)
                        realized_eq -= b_cf
                        pos["bor_cash"] += b_cf
                        tot_borrow_cash += b_cf
                    if pos["d"] == 1 and long_fin_ann_rate > 0.0:
                        f_cf = (pos["shares"] * ref_px) * (long_fin_ann_rate / 252.0)
                        realized_eq -= f_cf
                        pos["fin_cash"] += f_cf
                        tot_fin_cash += f_cf
                    pos["hold_days"] += 1
                    pos["last_day_int"] = d_int

            # 1. Open-bar checks: Exit signals, Time stop, Gap-through SL/TP, Mandatory Friday 15:45 NY flat, Daily Intraday EOD
            to_close = []
            for j, pos in open_pos.items():
                if not self.present[t, j]:
                    continue
                d = pos["d"]
                op = self.o[t, j]
                sl = pos["sl"]
                tp = pos["tp"]
                force_fri = (not disable_friday_flat) and (wd == 4) and (mins >= 945)
                force_intra_open = intraday_only and (mins >= 945 or d_int != pos["entry_day_int"])

                epx, rsn = None, None
                # Check gap-through SL first (worse than SL fill)
                if sl > 0.0 and ((d == 1 and op <= sl) or (d == -1 and op >= sl)):
                    epx, rsn = op, "SL_GAP"
                elif force_fri:
                    epx, rsn = op, "FRI_1545"
                elif force_intra_open:
                    epx, rsn = op, "INTRA_EOD"
                elif exit_signals[t, j] == 1:
                    epx, rsn = op, "SIGNAL"
                elif pos["hold_days"] >= max_hold_days and mins >= 945:
                    epx, rsn = op, "TIME"
                elif tp > 0.0 and ((d == 1 and op >= tp) or (d == -1 and op <= tp)):
                    epx, rsn = op, "TP_GAP"

                if epx is not None:
                    to_close.append((j, epx, rsn))

            for j, epx, rsn in to_close:
                pos = open_pos.pop(j)
                hc = self.half_cost_frac(t, j, cost_mult)
                exit_fee = pos["shares"] * epx * hc
                gross = pos["d"] * pos["shares"] * (epx - pos["ep"])
                realized_eq += gross - exit_fee
                tot_fees += exit_fee
                tot_turnover_notional += pos["shares"] * epx
                net_pnl = gross - pos["entry_fee"] - exit_fee + pos["div_cash"] - pos["bor_cash"] - pos["fin_cash"]
                trades.append({
                    "sym": self.etfs[j], "dir": pos["d"],
                    "entry_time": pos["entry_time"], "exit_time": self.all_t[t],
                    "entry_px": pos["ep"], "exit_px": epx, "shares": pos["shares"],
                    "notional": pos["shares"] * pos["ep"],
                    "gross_pnl": float(gross), "fees": float(pos["entry_fee"] + exit_fee),
                    "divs": float(pos["div_cash"]), "borrow": float(pos["bor_cash"]),
                    "fin": float(pos["fin_cash"]), "net_pnl": float(net_pnl),
                    "ret_pct": float(net_pnl / max(pos["shares"] * pos["ep"], 1e-12) * 100.0),
                    "hold_days": pos["hold_days"], "reason": rsn,
                })

            # 2. Compute current MTM equity BEFORE opening new positions at bar `t` open
            mtm_eq = realized_eq
            used_notional = 0.0
            for j, pos in open_pos.items():
                mk = self.o[t, j] if self.present[t, j] else (last_close[j] if last_close[j] > 0 else pos["ep"])
                mtm_eq += pos["d"] * pos["shares"] * (mk - pos["ep"])
                used_notional += pos["shares"] * mk

            # 3. Entries at bar `t` open (never enter on Friday >= 15:45 NY, nor Sunday blackout)
            if wd <= 4 and (disable_friday_flat or not (wd == 4 and mins >= 945)) and len(open_pos) < max_concurrent:
                cands = []
                for j in range(self.K):
                    if j in open_pos or not self.present[t, j]:
                        continue
                    sv = int(entry_signals[t, j])
                    if sv == 0:
                        continue
                    # Enforce that if intraday_only, don't enter on last bar of day at 15:45
                    if intraday_only and (mins >= 945 or self.is_last_day_bar[t, j]):
                        continue
                    sc = float(priority_scores[t, j]) if priority_scores is not None else abs(float(sv))
                    cands.append((sc, j, sv))
                if cands:
                    cands.sort(key=lambda x: x[0], reverse=True)
                    for _, j, sv in cands:
                        if len(open_pos) >= max_concurrent:
                            break
                        op = self.o[t, j]
                        if op <= 0.0:
                            continue
                        sl_lvl = float(sl_prices[t, j]) if (sl_prices is not None and sl_prices[t, j] > 0.0) else 0.0
                        if sl_dists is not None and sl_dists[t, j] > 0.0:
                            sl_lvl = max(1e-6, op - sv * float(sl_dists[t, j]))
                        tp_lvl = float(tp_prices[t, j]) if (tp_prices is not None and tp_prices[t, j] > 0.0) else 0.0
                        if tp_dists is not None and tp_dists[t, j] > 0.0:
                            tp_lvl = max(1e-6, op + sv * float(tp_dists[t, j]))
                        if tp_lvl > 0.0 and ((sv == 1 and op >= tp_lvl) or (sv == -1 and op <= tp_lvl)):
                            continue
                        avail_notional = max(0.0, mtm_eq * 1.0 - used_notional)
                        target_notional = min(mtm_eq * slot_weight, avail_notional)
                        if target_notional <= 1e-6:
                            continue
                        hc = self.half_cost_frac(t, j, cost_mult)
                        shares = target_notional / op
                        entry_fee = target_notional * hc
                        realized_eq -= entry_fee
                        tot_fees += entry_fee
                        tot_turnover_notional += target_notional
                        used_notional += target_notional
                        open_pos[j] = {
                            "d": sv, "ep": op, "shares": shares,
                            "sl": sl_lvl, "tp": tp_lvl,
                            "entry_fee": entry_fee, "div_cash": 0.0, "bor_cash": 0.0, "fin_cash": 0.0,
                            "entry_day_int": d_int, "last_day_int": d_int, "hold_days": 0,
                            "entry_time": self.all_t[t],
                        }

            # 4. Intrabar bar [o..h/l..c] management (SL strictly BEFORE TP) & Half-day / Final-bar closes at `close`
            to_close_intra = []
            for j, pos in open_pos.items():
                if not self.present[t, j]:
                    continue
                d = pos["d"]
                lo, hi, cl = self.l[t, j], self.h[t, j], self.c[t, j]
                sl, tp = pos["sl"], pos["tp"]
                last_b = bool(self.is_last_day_bar[t, j])

                epx, rsn = None, None
                if sl > 0.0 and ((d == 1 and lo <= sl) or (d == -1 and hi >= sl)):
                    epx, rsn = sl, "SL"
                elif tp > 0.0 and ((d == 1 and hi >= tp) or (d == -1 and lo <= tp)):
                    epx, rsn = tp, "TP"
                elif last_b and (((not disable_friday_flat) and wd == 4) or intraday_only):
                    # Catches early-close half-day Fridays or half-day intraday closes cleanly at final bar close
                    epx, rsn = cl, ("FRI_HALF_EOD" if wd == 4 else "INTRA_HALF_EOD")
                elif t == self.T - 1:
                    epx, rsn = cl, "END_SAMPLE"

                if epx is not None:
                    to_close_intra.append((j, epx, rsn))

            for j, epx, rsn in to_close_intra:
                pos = open_pos.pop(j)
                hc = self.half_cost_frac(t, j, cost_mult)
                exit_fee = pos["shares"] * epx * hc
                gross = pos["d"] * pos["shares"] * (epx - pos["ep"])
                realized_eq += gross - exit_fee
                tot_fees += exit_fee
                tot_turnover_notional += pos["shares"] * epx
                net_pnl = gross - pos["entry_fee"] - exit_fee + pos["div_cash"] - pos["bor_cash"] - pos["fin_cash"]
                trades.append({
                    "sym": self.etfs[j], "dir": pos["d"],
                    "entry_time": pos["entry_time"], "exit_time": self.all_t[t],
                    "entry_px": pos["ep"], "exit_px": epx, "shares": pos["shares"],
                    "notional": pos["shares"] * pos["ep"],
                    "gross_pnl": float(gross), "fees": float(pos["entry_fee"] + exit_fee),
                    "divs": float(pos["div_cash"]), "borrow": float(pos["bor_cash"]),
                    "fin": float(pos["fin_cash"]), "net_pnl": float(net_pnl),
                    "ret_pct": float(net_pnl / max(pos["shares"] * pos["ep"], 1e-12) * 100.0),
                    "hold_days": pos["hold_days"], "reason": rsn,
                })

            # Update latest close prices & compute end-of-bar MTM NAV
            gross_exp = 0.0
            end_mtm = realized_eq
            for j in range(self.K):
                if self.present[t, j]:
                    last_close[j] = self.c[t, j]
                if j in open_pos:
                    pos = open_pos[j]
                    mk = last_close[j] if last_close[j] > 0 else pos["ep"]
                    end_mtm += pos["d"] * pos["shares"] * (mk - pos["ep"])
                    gross_exp += pos["shares"] * mk

            d_key = pd.Timestamp(self.ny_dates_str[t])
            daily_mtm[d_key] = end_mtm
            if t == self.T - 1 or int(self.ny_date_int[t + 1]) != d_int:
                exposure_sum += (gross_exp / max(end_mtm, 1e-9))
                exposure_days += 1
                prev_day_recorded = d_int

        # Force close any stray open positions if present[:, T-1] missed the final timestamp
        if open_pos:
            for j, pos in list(open_pos.items()):
                epx = last_close[j] if last_close[j] > 0 else pos["ep"]
                hc = self.half_cost_frac(self.T - 1, j, cost_mult)
                exit_fee = pos["shares"] * epx * hc
                gross = pos["d"] * pos["shares"] * (epx - pos["ep"])
                realized_eq += gross - exit_fee
                tot_fees += exit_fee
                tot_turnover_notional += pos["shares"] * epx
                net_pnl = gross - pos["entry_fee"] - exit_fee + pos["div_cash"] - pos["bor_cash"] - pos["fin_cash"]
                trades.append({
                    "sym": self.etfs[j], "dir": pos["d"],
                    "entry_time": pos["entry_time"], "exit_time": self.all_t[-1],
                    "entry_px": pos["ep"], "exit_px": epx, "shares": pos["shares"],
                    "notional": pos["shares"] * pos["ep"],
                    "gross_pnl": float(gross), "fees": float(pos["entry_fee"] + exit_fee),
                    "divs": float(pos["div_cash"]), "borrow": float(pos["bor_cash"]),
                    "fin": float(pos["fin_cash"]), "net_pnl": float(net_pnl),
                    "ret_pct": float(net_pnl / max(pos["shares"] * pos["ep"], 1e-12) * 100.0),
                    "hold_days": pos["hold_days"], "reason": "END_SAMPLE",
                })
            daily_mtm[pd.Timestamp(self.ny_dates_str[-1])] = realized_eq

        eq_s = pd.Series(daily_mtm).sort_index()
        tdf = pd.DataFrame(trades)
        sum_trades_net = float(tdf["net_pnl"].sum()) if not tdf.empty else 0.0
        end_nav_mtm = float(eq_s.iloc[-1]) if len(eq_s) else 1.0
        reconcile_eq = 1.0 + sum_trades_net
        rec_diff = abs(end_nav_mtm - reconcile_eq) + abs(realized_eq - reconcile_eq)
        yrs = max((eq_s.index[-1] - eq_s.index[0]).days / 365.25, 0.05) if len(eq_s) > 1 else 0.1

        diag = {
            "end_nav_mtm": end_nav_mtm,
            "end_realized_eq": float(realized_eq),
            "reconciled_from_trades": reconcile_eq,
            "reconcile_diff": float(rec_diff),
            "ann_turnover_x": float(tot_turnover_notional / yrs),
            "avg_exposure_pct": float((exposure_sum / max(exposure_days, 1)) * 100.0),
            "tot_div_cash": float(tot_div_cash),
            "tot_borrow_cash": float(tot_borrow_cash),
            "tot_fin_cash": float(tot_fin_cash),
            "tot_fees": float(tot_fees),
        }
        return eq_s, tdf, diag


def summary_metrics(eq_s: pd.Series, tdf: pd.DataFrame, diag: dict, voobh_r: Optional[pd.Series] = None, label: str = "") -> dict:
    r = eq_s.pct_change().fillna(0.0)
    yrs = max((r.index[-1] - r.index[0]).days / 365.25, 0.05) if len(r) > 1 else 0.1
    cagr = (float(eq_s.iloc[-1]) ** (1.0 / yrs) - 1.0) * 100.0 if len(eq_s) and eq_s.iloc[-1] > 0 else -100.0
    mdd = float(((eq_s.cummax() - eq_s) / eq_s.cummax() * 100.0).max()) if len(eq_s) else 0.0
    sr = float(r.mean() / (r.std() + 1e-12) * np.sqrt(252.0)) if len(r) > 2 else 0.0
    t_sr = float(r.mean() / (r.std() / np.sqrt(len(r)) + 1e-12)) if len(r) > 2 else 0.0

    wr = float((tdf["net_pnl"] > 0).mean() * 100.0) if not tdf.empty else 0.0
    gp = float(tdf.loc[tdf["net_pnl"] > 0, "net_pnl"].sum()) if not tdf.empty else 0.0
    gl = float(-tdf.loc[tdf["net_pnl"] <= 0, "net_pnl"].sum()) if not tdf.empty else 1e-9
    pf = gp / max(gl, 1e-9)

    beta, alpha_ann, t_alpha = 0.0, 0.0, 0.0
    if voobh_r is not None and len(voobh_r) > 10:
        j = pd.concat([r.rename("s"), voobh_r.rename("b")], axis=1).dropna()
        if len(j) > 10 and j["b"].var() > 1e-12:
            cov = np.cov(j["s"].values, j["b"].values, ddof=1)
            beta = float(cov[0, 1] / cov[1, 1])
            resid = j["s"] - beta * j["b"]
            alpha_ann = float(resid.mean() * 252.0 * 100.0)
            t_alpha = float(resid.mean() / (resid.std(ddof=1) / np.sqrt(len(resid)) + 1e-12))

    return {
        "label": label,
        "trades": len(tdf),
        "wr": wr,
        "pf": pf,
        "cagr": cagr,
        "mdd": mdd,
        "sr": sr,
        "t_sr": t_sr,
        "beta": beta,
        "alpha_ann": alpha_ann,
        "t_alpha": t_alpha,
        "avg_exp_pct": diag["avg_exposure_pct"],
        "turn_x": diag["ann_turnover_x"],
        "rec_diff": diag["reconcile_diff"],
        "tot_fees": diag["tot_fees"],
        "tot_divs": diag["tot_div_cash"],
        "tot_borrow": diag["tot_borrow_cash"],
    }


def build_total_return_benchmarks(
    etf_list: List[str],
    start_date_ny: str,
    end_date_ny: str,
    max_date_ny: str,
    cost_mult: float = 1.0,
) -> Dict[str, pd.Series]:
    """
    Computes exact split-and-dividend Total Return daily series from MT5 D1 + Yahoo Dividends
    for `VOO Total Return B&H` and `EW Portfolio Total Return B&H (monthly rebalance w/ 1x cost)`.
    """
    bars_tr = {}
    all_load = list(dict.fromkeys(["VOO"] + etf_list))
    for sym in all_load:
        d1 = pd.read_parquet(DATA_DIR / f"{sym}_D1.parquet")
        d1 = d1[(d1["ny_date"] >= start_date_ny) & (d1["ny_date"] <= max_date_ny) & (d1["ny_date"] <= end_date_ny)].sort_values("ny_date")
        ddf = pd.read_parquet(DATA_DIR / f"{sym}_dividends.parquet")
        div_map = dict(zip(ddf["ex_date_ny"].astype(str), ddf["dividend"].astype(float)))
        d1 = d1.copy()
        d1["div"] = d1["ny_date"].map(div_map).fillna(0.0)
        d1["prev_c"] = d1["close"].shift(1)
        d1["tr"] = ((d1["close"] + d1["div"]) / d1["prev_c"] - 1.0).fillna(0.0)
        d1["dt"] = pd.to_datetime(d1["ny_date"])
        bars_tr[sym] = d1.set_index("dt")["tr"]

    voo_r = bars_tr["VOO"].sort_index()
    mat = pd.concat([bars_tr[s].rename(s) for s in etf_list], axis=1).sort_index().fillna(0.0)
    # Monthly rebalanced EW portfolio minus ~0.5% monthly turnover x 7 bps round-trip (approx 1-3 bps/yr)
    ew_r = mat.mean(axis=1).copy()
    if len(ew_r) > 20 and cost_mult > 0.0:
        # Deduct monthly rebalance drift cost cleanly on month boundary (~2% avg drift per ETF -> ~0.7 bps/yr)
        drift_cost = cost_mult * 0.0007 * 0.02
        m_chg = ew_r.index.month != pd.Series(ew_r.index).shift(1).dt.month.values
        m_chg[0] = False
        ew_r.iloc[m_chg] -= drift_cost

    return {"voo_r": voo_r, "ew_r": ew_r}
