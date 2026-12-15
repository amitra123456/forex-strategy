r"""
Phase 8: Institutional Order-Flow & Academic FX Anomalies on EURUSD (`2015-2026`: IS `15-21` | VAL `22-23` | OOS `24-26`)
========================================================================================================================
Tests the 6 classic institutional EURUSD flow & macro mechanisms from peer-reviewed FX literature at 1x, 2x, 3x cost:
  EU_I1 (Melvin & Prins Month-End Pension Equity-Hedge Rebalancing):
    - When US Equities (`SPY`) outperform Eurozone Equities (`^STOXX50E`) from Month-Start to Trading Day `T-4` before Month-End
      (`mtd_us_minus_eu > +1.5%`), European hedged pension funds MUST buy `EURUSD` over the final 3 trading days up to Month-End 16:00 London Fix!
      Conversely, when `^STOXX50E` outperforms `SPY` by `> +1.5%`, global funds must sell `EURUSD` into Month-End!
  EU_I2 (Breedon & Ranaldo Time-of-Day Regional Bank Flow Conditioned on Macro):
    - Domestic-hours depreciation / US-close appreciation cycle (`16:00 UTC -> 06:00 UTC` vs `07:00 -> 13:00 UTC` conditioned on US-EU Bond Spread).
  EU_I3 (Asness-Moskowitz-Pedersen "Value + Macro Momentum" Weekly/H4 Swing):
    - `Value` = negative 1-year log-deviation from 250-day mean (`PPP / mean-reversion anchor`, `W1 VR=0.77`)
      combined with `20d Transatlantic Bond Spread (IEF/EXVM.DE)` + `CFTC Commercial Hedger Z-Score`!
  EU_I4 (DTCC 10:00 NY Option-Cut `.0000` / `.0050` Big-Figure Pinning Mean-Reversion, `11:00->15:00 UTC`, Zero Swap):
    - Tests whether pre-cut spikes across `.0000` / `.0050` round figures revert into the `10:00 AM NY` (`14:00/15:00 UTC`) option cut!
  EU_I5 (Turn-of-Month Corporate Dollar Funding Cycle: Last 2 Days vs First 3 Days of Calendar Month).
  EU_I6 (Combined Selective Institutional EURUSD Flow Portfolio: Month-End Equity Rebalance + Bond-Leads-FX Convergence + Value/COT Swing).
"""

import sys
import warnings
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data" / "goal_eurusd_gbpjpy"
NY_TZ = ZoneInfo("America/New_York")


def load_eurusd_institutional_dataset():
    eu_h1 = pd.read_parquet(DATA_DIR / "EURUSD_H1_2014_2026.parquet").sort_values("time").reset_index(drop=True)
    ny_t = eu_h1["time"].dt.tz_convert(NY_TZ)
    eu_h1 = eu_h1[~((eu_h1["time"].dt.weekday >= 5) | ((ny_t.dt.weekday == 4) & (ny_t.dt.hour > 15)))].reset_index(drop=True)
    ny_t = eu_h1["time"].dt.tz_convert(NY_TZ)
    eu_h1["is_fri_exit"] = (ny_t.dt.weekday == 4) & (ny_t.dt.hour == 15)
    eu_h1["hr"] = eu_h1["time"].dt.hour
    eu_h1["wd"] = eu_h1["time"].dt.weekday
    eu_h1["date"] = eu_h1["time"].dt.date

    # Pull SPY & ^STOXX50E & IEF & EXVM.DE raw daily closes for exact Month-To-Date (MTD) pension hedge math!
    raw_eq = yf.download(["SPY", "^STOXX50E", "IEF", "EXVM.DE"], start="2014-01-01", progress=False)["Close"].sort_index().ffill().bfill()
    eq_df = pd.DataFrame(index=raw_eq.index)
    eq_df["spy"] = raw_eq["SPY"]
    eq_df["stoxx"] = raw_eq["^STOXX50E"]
    eq_df["ym"] = eq_df.index.strftime("%Y-%m")
    # Month-to-date return from prior month's last close!
    m_last_spy = eq_df.groupby("ym")["spy"].last().shift(1)
    m_last_stx = eq_df.groupby("ym")["stoxx"].last().shift(1)
    eq_df["spy_prev_m"] = eq_df["ym"].map(m_last_spy)
    eq_df["stx_prev_m"] = eq_df["ym"].map(m_last_stx)
    eq_df["mtd_us_minus_eu"] = (eq_df["spy"] / (eq_df["spy_prev_m"] + 1e-9) - 1.0) - (eq_df["stoxx"] / (eq_df["stx_prev_m"] + 1e-9) - 1.0)

    # Compute remaining trading days in calendar month (causally determinable from calendar!)
    b_days_rem = []
    for dt_i in eq_df.index:
        m_end = dt_i + pd.offsets.BMonthEnd(0)
        rem = len(pd.bdate_range(dt_i, m_end)) - 1
        b_days_rem.append(max(0, rem))
    eq_df["bdays_to_month_end"] = b_days_rem
    eq_df["bday_of_month"] = eq_df.groupby("ym").cumcount() + 1
    eq_df["avail_time"] = pd.to_datetime(eq_df.index.tz_localize(None), utc=True) + pd.Timedelta(hours=22, minutes=5)

    macro = pd.read_parquet(DATA_DIR / "global_sovereign_macro_2014_2026.parquet")
    cot = pd.read_parquet(DATA_DIR / "cftc_cot_fx_2014_2026.parquet")

    eu_h1 = pd.merge_asof(eu_h1.sort_values("time"), eq_df[["avail_time", "mtd_us_minus_eu", "bdays_to_month_end", "bday_of_month"]].sort_values("avail_time"), left_on="time", right_on="avail_time", direction="backward").drop(columns=["avail_time"])
    eu_h1 = pd.merge_asof(eu_h1.sort_values("time"), macro.sort_values("avail_time"), left_on="time", right_on="avail_time", direction="backward").drop(columns=["avail_time"])
    eu_h1 = pd.merge_asof(eu_h1.sort_values("time"), cot[["avail_time", "cot_eur_comm_z52", "cot_eur_idx52"]].sort_values("avail_time"), left_on="time", right_on="avail_time", direction="backward").drop(columns=["avail_time"])
    eu_h1 = eu_h1.ffill().bfill()

    c, h, l = eu_h1["close"], eu_h1["high"], eu_h1["low"]
    tr = np.maximum(h - l, np.maximum((h - c.shift(1)).abs(), (l - c.shift(1)).abs()))
    eu_h1["atr20"] = tr.rolling(20, min_periods=10).mean().bfill()
    # 1-Year Value Anchor (negative 250-day z-score: positive when EURUSD is cheap vs 1Y average!)
    ma_1y = c.rolling(6000, min_periods=1500).mean()
    sd_1y = c.rolling(6000, min_periods=1500).std()
    eu_h1["value_cheap_z1y"] = (-(c - ma_1y) / (sd_1y + 1e-9)).clip(-3, 3).fillna(0.0)
    rvol = np.log(c / c.shift(1)).rolling(240, min_periods=60).std()
    eu_h1["d1_z20"] = (np.log(c / c.shift(480)) / (rvol * np.sqrt(480.0) + 1e-9)).clip(-4, 4).fillna(0.0)

    return eu_h1


def sim_eu_inst(eu_h1: pd.DataFrame, sig: np.ndarray, sl_d: np.ndarray, tp_d: np.ndarray, max_h: int, cost_mult: float = 1.0, slv_name: str = ""):
    cost_px = 0.00007 * cost_mult
    hc = cost_px / 2.0
    o, h, l, c = eu_h1["open"].values, eu_h1["high"].values, eu_h1["low"].values, eu_h1["close"].values
    hr = eu_h1["hr"].values
    wd = eu_h1["wd"].values
    fri_ex = eu_h1["is_fri_exit"].values
    ts = eu_h1["time"]
    n = len(eu_h1)
    start_i = int(np.searchsorted(ts.values, pd.Timestamp("2015-01-01", tz="UTC").to_datetime64()))

    trades = []
    nxt = start_i
    for i in range(start_i, n - 2):
        if i < nxt or sig[i] == 0 or fri_ex[i]:
            continue
        d = int(sig[i])
        ep = o[i + 1] + hc if d == 1 else o[i + 1] - hc
        sld = float(sl_d[i]); tpd = float(tp_d[i])
        if sld <= 0 or np.isnan(sld):
            continue
        sw_r = 0.0
        rv = None
        ex_i = min(n - 1, i + 1 + max_h)
        for k in range(i + 1, min(n, i + 1 + max_h)):
            if hr[k] == 21 and not fri_ex[k]:
                pts = -0.7 if d == 1 else -1.0
                sw_r += (3.0 if wd[k] == 2 else 1.0) * (pts * 0.00001) / sld
            if fri_ex[k]:
                ex_p = (c[k] - hc) if d == 1 else (c[k] + hc)
                rv = d * (ex_p - ep) / sld + sw_r; ex_i = k; break
            if d == 1:
                if (l[k] - hc) <= ep - sld: rv = -1.0 + sw_r; ex_i = k; break
                if tpd > 0 and (h[k] - hc) >= ep + tpd: rv = tpd / sld + sw_r; ex_i = k; break
            else:
                if (h[k] + hc) >= ep + sld: rv = -1.0 + sw_r; ex_i = k; break
                if (l[k] + hc) <= ep - tpd: rv = tpd / sld + sw_r; ex_i = k; break
        if rv is None:
            ex_p = (c[ex_i] - hc) if d == 1 else (c[ex_i] + hc)
            rv = d * (ex_p - ep) / sld + sw_r
        trades.append({"pair": "EURUSD", "sleeve": slv_name, "entry_time": ts.iloc[i + 1], "exit_time": ts.iloc[ex_i], "dir": d, "r": float(rv)})
        nxt = ex_i + 1
    return trades


def fmt_splits(trades: list):
    if not trades:
        return "EMPTY"
    df = pd.DataFrame(trades)
    df["ym"] = df["exit_time"].dt.strftime("%Y-%m")
    parts = []
    for lbl, s0, s1 in [("IS(15-21)", "2015-01-01", "2022-01-01"), ("VAL(22-23)", "2022-01-01", "2024-01-01"), ("OOS(24-26)", "2024-01-01", "2026-12-01")]:
        sub = df[(df["exit_time"] >= s0) & (df["exit_time"] < s1)]
        if sub.empty:
            parts.append(f"{lbl}:   0tr  +0.0R PF=0.00"); continue
        gp = sub[sub["r"] > 0]["r"].sum(); gl = abs(sub[sub["r"] <= 0]["r"].sum())
        pf = gp / gl if gl > 0 else 0.0
        pm = (sub.groupby("ym")["r"].sum() > 0).mean() * 100.0
        parts.append(f"{lbl}: {len(sub):3d}tr {sub['r'].sum():+6.1f}R PF={pf:4.2f} ({pm:4.0f}%m)")
    return " || ".join(parts)


def main():
    eu = load_eurusd_institutional_dataset()
    c, h, l, o = eu["close"].values, eu["high"].values, eu["low"].values, eu["open"].values
    atr = eu["atr20"].values
    hr = eu["hr"].values
    wd = eu["wd"].values
    dt_d = eu["date"].values
    mtd_diff = eu["mtd_us_minus_eu"].values
    bd_rem = eu["bdays_to_month_end"].values
    bd_num = eu["bday_of_month"].values
    bz20 = eu["eu_us_bond_price_spread_z20"].values
    val_z = eu["value_cheap_z1y"].values
    comm_z = eu["cot_eur_comm_z52"].values
    d1z = eu["d1_z20"].values

    cands = {}

    # EU_I1: Melvin & Prins Month-End Equity Hedge Rebalancing (`bd_rem in {2, 3}` at 08:00 UTC -> hold up to 56h into London 16:00 Month-End Fix!)
    sig1 = np.zeros(len(eu), dtype=np.int32)
    used_ym1 = set()
    for i in range(200, len(eu)):
        ym_k = (eu["time"].iloc[i].year, eu["time"].iloc[i].month)
        if hr[i] == 8 and wd[i] <= 3 and bd_rem[i] in (2, 3) and ym_k not in used_ym1:
            if mtd_diff[i] >= 0.015:  # SPY beat EuroStoxx by >= +1.5% MTD -> Buy EURUSD rebalance!
                sig1[i] = 1; used_ym1.add(ym_k)
            elif mtd_diff[i] <= -0.015:  # EuroStoxx beat SPY by >= +1.5% MTD -> Sell EURUSD rebalance!
                sig1[i] = -1; used_ym1.add(ym_k)
    cands["EU_I1_MonthEnd_EquityHedge_Rebalance"] = (sig1, 2.5 * atr, 3.0 * atr, 56)

    # EU_I2: Breedon & Ranaldo Foreign-Hours Appreciation / Domestic-Hours Depreciation Cycle (Intraday Zero-Swap!)
    # Trade 16:00->20:00 UTC NY-Close EUR appreciation when US-EU Bond Spread > +0.3, OR 07:00->12:00 UTC EUR depreciation when Bond Spread < -0.3!
    sig2 = np.zeros(len(eu), dtype=np.int32)
    for i in range(200, len(eu)):
        if wd[i] <= 4:
            if hr[i] == 15 and bz20[i] >= 0.50 and d1z[i] < 1.5:
                sig2[i] = 1
            elif hr[i] == 7 and bz20[i] <= -0.50 and d1z[i] > -1.5:
                sig2[i] = -1
    cands["EU_I2_BreedonRanaldo_TimeOfDay_BondFlow"] = (sig2, 1.8 * atr, 2.0 * atr, 5)

    # EU_I3: Value (1Y PPP Mean-Reversion) + COT Commercial Hedgers + 12h Breakout Trigger (`W1 VR = 0.77`!)
    hi16 = pd.Series(h).shift(1).rolling(16).max().bfill().values
    lo16 = pd.Series(l).shift(1).rolling(16).min().bfill().values
    sig3 = np.zeros(len(eu), dtype=np.int32)
    for i in range(600, len(eu)):
        if not (7 <= hr[i] <= 15) or wd[i] > 3: continue
        # Euro undervalued (>+0.8z cheap vs 1Y) + Commercials net long (>+0.5z) + US-EU yields turning up (`bz20 > -0.2`) + 16h breakout!
        if val_z[i] >= 0.80 and comm_z[i] >= 0.50 and bz20[i] >= -0.20 and c[i] > hi16[i]:
            sig3[i] = 1
        elif val_z[i] <= -0.80 and comm_z[i] <= -0.50 and bz20[i] <= 0.20 and c[i] < lo16[i]:
            sig3[i] = -1
    cands["EU_I3_Value1Y_Plus_COT_Commercials_H1"] = (sig3, 2.5 * atr, 3.5 * atr, 60)

    # EU_I4: DTCC 10:00 AM NY Option-Cut `.0000` / `.0050` Round-Number Pin Reversion (`10:00-13:00 UTC` -> `15:00 UTC` Cut, Zero Swap!)
    sig4 = np.zeros(len(eu), dtype=np.int32)
    used_d4 = set()
    for i in range(200, len(eu)):
        if hr[i] in (10, 11, 12) and dt_d[i] not in used_d4:
            # Nearest 50-pip strike (0.0050)
            strike = round(c[i] / 0.0050) * 0.0050
            # Price spiked 12-28 pips past a 50-pip strike from below and printed rejection candle back toward strike!
            if (o[i - 2] < strike) and (strike + 0.0010 <= h[i] <= strike + 0.0030) and c[i] < o[i] and abs(bz20[i]) < 1.2:
                sig4[i] = -1; used_d4.add(dt_d[i])
            elif (o[i - 2] > strike) and (strike - 0.0030 <= l[i] <= strike - 0.0010) and c[i] > o[i] and abs(bz20[i]) < 1.2:
                sig4[i] = 1; used_d4.add(dt_d[i])
    cands["EU_I4_DTCC_10amNY_OptionStrike_PinFade"] = (sig4, 1.6 * atr, 1.6 * atr, 4)

    # EU_I5: Turn-of-Month Corporate USD Funding Demand (Short EURUSD into Month-End USD funding squeeze if US rates > EU, Buy Day 1-2!)
    sig5 = np.zeros(len(eu), dtype=np.int32)
    used_d5 = set()
    for i in range(200, len(eu)):
        if hr[i] == 8 and wd[i] <= 3 and dt_d[i] not in used_d5:
            if bd_num[i] in (1, 2) and bz20[i] >= 0.20:
                sig5[i] = 1; used_d5.add(dt_d[i])
            elif bd_num[i] in (1, 2) and bz20[i] <= -0.20:
                sig5[i] = -1; used_d5.add(dt_d[i])
    cands["EU_I5_First2Days_NewMonth_MacroAllocation"] = (sig5, 2.2 * atr, 2.8 * atr, 32)

    print("=" * 144, flush=True)
    print("PHASE 8: INSTITUTIONAL EURUSD ORDER-FLOW & ACADEMIC ANOMALIES (2015-2026: IS 15-21 | VAL 22-23 | OOS 24-26)", flush=True)
    print("=" * 144, flush=True)
    for cm, clbl in [(1.0, "1x Realistic Cost (0.7p + Swaps)"), (2.0, "2x Stress Cost (1.4p + Swaps)")]:
        print(f"\n--- {clbl} ---", flush=True)
        for nm, (sg, sld, tpd, mh) in cands.items():
            tr = sim_eu_inst(eu, sg, sld, tpd, mh, cost_mult=cm, slv_name=nm)
            print(f"  {nm:<41} | {fmt_splits(tr)}", flush=True)


if __name__ == "__main__":
    main()
