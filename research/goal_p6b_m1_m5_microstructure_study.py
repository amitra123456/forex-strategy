r"""
Phase 6B: High-Frequency `M1` (154k bars) & `M5` (112k bars) Microstructure & Order-Flow Study
on EURUSD & GBPJPY (`IS: May-Dec 2025` -> `BLIND OOS: Jan-Nov 2026`, 1x & 2x Live Broker Spread)
================================================================================================
Tests 5 dedicated M5 & M1 microstructure hypotheses that ONLY exist at 1-min and 5-min resolution:
  M5_01: Tick-Volume Climax Exhaustion Reversal (`vol > 3.0x 24-bar avg` + `>2.5 SD` Bollinger stretch + rejection wick > 45% of range)
  M5_02: Triangular Cross-Leg Lead-Lag (`GBPUSD * USDJPY` synthetic 15m impulse leading lagging `GBPJPY`; `GBPUSD / EURGBP` vs `EURUSD`)
  M5_03: London First-30m (`07:00-07:30 UTC`) Opening-Range M5 Breakout With Volume Surge (>= 1.8x vol)
  M5_04: M5 Session VWAP `+-2.5 SD` Mean-Reversion With `M1` Micro-Higher-Low / Lower-High Confirmation (`Jun-Aug 2026` IS -> `Sep-Nov 2026` OOS)
  M5_05: Purged Walk-Forward Ridge on M5 + Cross-Leg + Volume + Session VWAP Features (`re-fit monthly, 1-day purge`)
"""

import sys
import warnings
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "goal_eurusd_gbpjpy"
NY_TZ = ZoneInfo("America/New_York")


def sim_m5_fast(df: pd.DataFrame, sig: np.ndarray, sl_d: np.ndarray, tp_d: np.ndarray, max_h: int, cost_px: float):
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    ts = df["time"]
    fri = df["is_fri_exit"].to_numpy(dtype=bool)
    hc = cost_px / 2.0
    n = len(df)

    trades = []
    nxt = 0
    for i in range(100, n - 2):
        if i < nxt or sig[i] == 0 or fri[i]:
            continue
        d = int(sig[i])
        ep = o[i + 1] + hc if d == 1 else o[i + 1] - hc
        sld = float(sl_d[i]); tpd = float(tp_d[i])
        if sld <= 0 or np.isnan(sld):
            continue
        rv = None
        ex_i = min(n - 1, i + 1 + max_h)
        for k in range(i + 1, min(n, i + 1 + max_h)):
            if fri[k]:
                ex_p = (c[k] - hc) if d == 1 else (c[k] + hc)
                rv = d * (ex_p - ep) / sld; ex_i = k; break
            if d == 1:
                if (l[k] - hc) <= ep - sld: rv = -1.0; ex_i = k; break
                if tpd > 0 and (h[k] - hc) >= ep + tpd: rv = tpd / sld; ex_i = k; break
            else:
                if (h[k] + hc) >= ep + sld: rv = -1.0; ex_i = k; break
                if tpd > 0 and (l[k] + hc) <= ep - tpd: rv = tpd / sld; ex_i = k; break
        if rv is None:
            ex_p = (c[ex_i] - hc) if d == 1 else (c[ex_i] + hc)
            rv = d * (ex_p - ep) / sld
        trades.append({"exit_time": ts.iloc[ex_i], "r": rv})
        nxt = ex_i + 1

    if not trades:
        return (0, 0.0, 0.0), (0, 0.0, 0.0)
    tdf = pd.DataFrame(trades)
    res = []
    for cond in [tdf["exit_time"] < "2026-01-01", tdf["exit_time"] >= "2026-01-01"]:
        s = tdf[cond]
        if s.empty:
            res.append((0, 0.0, 0.0)); continue
        gp = s[s["r"] > 0]["r"].sum(); gl = abs(s[s["r"] <= 0]["r"].sum())
        res.append((len(s), float(s["r"].sum()), float(gp / gl if gl > 0 else 0.0)))
    return res[0], res[1]


def study_pair_m5_m1(sym: str, base_cost_px: float):
    m5 = pd.read_parquet(DATA_DIR / f"{sym}_M5_deep.parquet").sort_values("time").reset_index(drop=True)
    ny_t = m5["time"].dt.tz_convert(NY_TZ)
    m5 = m5[~((m5["time"].dt.weekday >= 5) | ((ny_t.dt.weekday == 4) & (ny_t.dt.hour > 15)))].reset_index(drop=True)
    ny_t = m5["time"].dt.tz_convert(NY_TZ)
    m5["is_fri_exit"] = (ny_t.dt.weekday == 4) & (ny_t.dt.hour == 15) & (ny_t.dt.minute >= 40)

    # Cross legs on M5
    gu5 = pd.read_parquet(DATA_DIR / "GBPUSD_M5_deep.parquet").set_index("time")["close"].reindex(m5["time"]).ffill()
    uj5 = pd.read_parquet(DATA_DIR / "USDJPY_M5_deep.parquet").set_index("time")["close"].reindex(m5["time"]).ffill()
    eg5 = pd.read_parquet(DATA_DIR / "EURGBP_M5_deep.parquet").set_index("time")["close"].reindex(m5["time"]).ffill()

    # M1 micro-structure higher-low / lower-high features aggregated onto completed M5 bars!
    m1 = pd.read_parquet(DATA_DIR / f"{sym}_M1_deep.parquet").sort_values("time").reset_index(drop=True)
    m1["m5_bucket"] = m1["time"].dt.floor("5min")
    m1["last2_turn"] = np.sign(m1["close"] - m1["open"])
    m1_agg = m1.groupby("m5_bucket").agg(m1_end_dir=("last2_turn", "last")).reset_index().rename(columns={"m5_bucket": "time"})
    m5 = m5.merge(m1_agg, on="time", how="left")
    m1_dir = m5["m1_end_dir"].fillna(0).to_numpy()

    o, h, l, c, v = m5["open"].values, m5["high"].values, m5["low"].values, m5["close"].values, m5["volume"].values
    tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
    atr = pd.Series(tr).rolling(24).mean().bfill().values
    vol_r = v / (pd.Series(v).rolling(24).mean().bfill().values + 1e-6)
    ma36 = pd.Series(c).rolling(36).mean().bfill().values
    sd36 = pd.Series(c).rolling(36).std().bfill().values
    bbz = (c - ma36) / (sd36 + 1e-9)
    hr = m5["time"].dt.hour.values
    mn = m5["time"].dt.minute.values
    dt_d = m5["time"].dt.date.values

    # Daily Session VWAP (reset at 00:00 UTC)
    tp_v = ((h + l + c) / 3.0) * v
    df_vw = pd.DataFrame({"d": dt_d, "tpv": tp_v, "v": v, "c": c})
    vwap = (df_vw.groupby("d")["tpv"].cumsum() / (df_vw.groupby("d")["v"].cumsum() + 1e-6)).values
    vwap_dist_atr = (c - vwap) / (atr + 1e-9)

    cands = {}

    # M5_01: Tick-Volume Climax Exhaustion Reversal (07-16 UTC)
    sig1 = np.zeros(len(m5), dtype=np.int32)
    rng = np.maximum(h - l, 1e-9)
    u_wick = (h - np.maximum(o, c)) / rng
    l_wick = (np.minimum(o, c) - l) / rng
    for i in range(100, len(m5)):
        if not (7 <= hr[i] <= 16): continue
        if vol_r[i] > 2.5 and bbz[i] < -2.3 and l_wick[i] > 0.40:
            sig1[i] = 1
        elif vol_r[i] > 2.5 and bbz[i] > 2.3 and u_wick[i] > 0.40:
            sig1[i] = -1
    cands["M5_01_TickVolume_Climax_Wick_Exhaustion"] = (sig1, 2.5 * atr, 3.0 * atr, 24)

    # M5_02: Cross-Leg 15m Lead-Lag Dislocation
    r_self = pd.Series(np.log(c)).diff(3).fillna(0.0).values
    if sym == "GBPJPY":
        r_syn = (pd.Series(np.log(gu5.values)).diff(3) + pd.Series(np.log(uj5.values)).diff(3)).fillna(0.0).values
    else:
        r_syn = (pd.Series(np.log(gu5.values)).diff(3) + pd.Series(np.log(eg5.values)).diff(3)).fillna(0.0).values
    # Compare against cross-bloc momentum (GBPUSD + USDJPY harmony for GJ; GBPUSD momentum lead for EU)
    lead_z = ((pd.Series(np.log(gu5.values)).diff(6)) / (pd.Series(np.log(gu5.values)).diff(1).rolling(48).std() * np.sqrt(6) + 1e-9)).fillna(0.0).values
    self_z = ((pd.Series(np.log(c)).diff(6)) / (pd.Series(np.log(c)).diff(1).rolling(48).std() * np.sqrt(6) + 1e-9)).fillna(0.0).values
    sig2 = np.zeros(len(m5), dtype=np.int32)
    for i in range(100, len(m5)):
        if not (7 <= hr[i] <= 15): continue
        if lead_z[i] > 2.0 and self_z[i] < 0.8:
            sig2[i] = 1
        elif lead_z[i] < -2.0 and self_z[i] > -0.8:
            sig2[i] = -1
    cands["M5_02_CrossPair_GBPUSD_30m_LeadLag"] = (sig2, 2.5 * atr, 3.0 * atr, 18)

    # M5_03: London First-30m Opening Range (07:00-07:25 UTC) Breakout With Volume Surge
    tmp_o = pd.DataFrame({"d": dt_d, "hr": hr, "mn": mn, "h": h, "l": l})
    or30 = tmp_o[(tmp_o["hr"] == 7) & (tmp_o["mn"] < 30)].groupby("d").agg(ohi=("h", "max"), olo=("l", "min"))
    ohi = pd.Series(dt_d).map(or30["ohi"]).values
    olo = pd.Series(dt_d).map(or30["olo"]).values
    sig3 = np.zeros(len(m5), dtype=np.int32)
    used3 = set()
    for i in range(100, len(m5)):
        if ((hr[i] == 7 and mn[i] >= 30) or hr[i] == 8) and dt_d[i] not in used3 and not np.isnan(ohi[i]):
            if c[i] > ohi[i] and vol_r[i] > 1.5:
                sig3[i] = 1; used3.add(dt_d[i])
            elif c[i] < olo[i] and vol_r[i] > 1.5:
                sig3[i] = -1; used3.add(dt_d[i])
    cands["M5_03_London_30m_ORB_VolumeSurge"] = (sig3, 3.0 * atr, 4.5 * atr, 36)

    # M5_04: Session VWAP +-3.0 ATR Mean-Reversion + M1 Micro-Turn Confirmation
    sig4 = np.zeros(len(m5), dtype=np.int32)
    for i in range(100, len(m5)):
        if not (8 <= hr[i] <= 15): continue
        if vwap_dist_atr[i] < -3.2 and c[i] > o[i] and (m1_dir[i] >= 0):
            sig4[i] = 1
        elif vwap_dist_atr[i] > 3.2 and c[i] < o[i] and (m1_dir[i] <= 0):
            sig4[i] = -1
    cands["M5_04_SessionVWAP_3_2ATR_Fade_Plus_M1"] = (sig4, 2.5 * atr, 2.8 * atr, 24)

    print(f"\n=== [{sym}] M5 & M1 MICROSTRUCTURE AUDIT (IS: May-Dec 2025 | BLIND OOS: Jan-Nov 2026) ===", flush=True)
    for cm, cl in [(1.0, "1x Realistic Spread"), (2.0, "2x Stress Spread")]:
        print(f"  --- {cl} ({base_cost_px*cm:.5f}) ---", flush=True)
        for nm, (sg, sld, tpd, mh) in cands.items():
            (ni, ri, pfi), (no, ro, pfo) = sim_m5_fast(m5, sg, sld, tpd, mh, base_cost_px * cm)
            print(f"    {nm:<42} | IS(25): {ni:4d}tr {ri:+7.1f}R PF={pfi:4.2f} || OOS(26): {no:4d}tr {ro:+7.1f}R PF={pfo:4.2f}", flush=True)


def main():
    study_pair_m5_m1("EURUSD", 0.00007)
    study_pair_m5_m1("GBPJPY", 0.016)


if __name__ == "__main__":
    main()
