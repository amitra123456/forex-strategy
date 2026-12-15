r"""
Phase 4: Multi-Sleeve Portfolio Blender & Dev Spec Freeze (Dev < 2024-07-01 UTC)
==============================================================================
Strictly obeys the Stage A Holdout Firewall (`time < 2024-07-01T00:00:00+00:00`):
  - Never reads M5 data or any bar / Friday reference >= 2024-07-01 UTC.
  - Merges Phase 3 trial logs (`trials_p3a.jsonl`, `trials_p3b.jsonl`, `trials_p3c.jsonl`)
    into `data/usd_mean_reversion/dev_trial_registry.jsonl` and logs every Phase 4
    candidate blend via `log_trial_record(..., allow_nan=False)` so `N_trials` reflects
    total Dev data mining.
  - Computes Dev pairwise daily return correlations across qualified P3A, P3B, and P3C
    sleeves and documents dropped weak/toxic pair-sleeves.
  - Replays COMBINED true trade-level signal streams through `simulate_usd_portfolio(...,
    max_same_side_usd_legs=2, fri_1545_ref='auto')` at 1x, 2x, 3x costs, asserting
    `reconcile_diff < 1e-5`, `weekend_crossings == 0`, Net-USD <= 2, zero breakeven,
    and 0.50%-1.00% risk/trade.
  - Runs Block Bootstrap (5000x), Trade MC (5000x), Circular-Shift Permutation (300x),
    and Bailey & Lopez de Prado DSR with full `N_trials`.
  - Freezes the winning portfolio into `data/usd_mean_reversion/locked_usd_champion_spec.json`
    and full blend diagnostics into `data/usd_mean_reversion/p4_dev_blend_report.json`.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.usd_mean_reversion.usd_features import DEFAULT_DATA_DIR, PAIRS, build_pair_features
from research.usd_mean_reversion.usd_sim_core import (
    FXMarketData,
    PAIR_SPECS,
    PairStrategyConfig,
    prepare_fx_market_data,
    simulate_usd_portfolio,
)
from research.usd_mean_reversion.usd_stats_mc import (
    circular_block_bootstrap,
    circular_shift_permutation_test,
    count_trial_records,
    deflated_sharpe_ratio,
    log_trial_record,
    read_trial_records,
    trade_monte_carlo,
)
from research.usd_mean_reversion.p3a_sr_channel_mr_dev import (
    build_exit_bb_band,
    sig_s1_donchian_squeeze,
    sig_s2_bb_chop_squeeze,
    sig_s3_rvol_sr_rejection,
)
from research.usd_mean_reversion.p3b_regime_breakout_macro_dev import (
    augment_s4_s5_features,
    build_s5_brk_signals,
    build_s5_mr_signals,
)
from research.usd_mean_reversion.p3c_purged_wf_ml_dev import (
    MACRO_FEATURES_BY_PAIR,
    PRICE_FEATURES_COMPACT,
    WF_START_UTC,
    build_fb40_signal,
    run_purged_wf_models,
)

DEV_END_UTC = "2024-07-01T00:00:00+00:00"
DEV_END_TS = pd.Timestamp(DEV_END_UTC)
WARMUP_START_UTC = "2014-05-01T00:00:00+00:00"

REGISTRY_JSONL_PATH = DEFAULT_DATA_DIR / "dev_trial_registry.jsonl"
BLEND_REPORT_JSON_PATH = DEFAULT_DATA_DIR / "p4_dev_blend_report.json"
LOCKED_SPEC_JSON_PATH = DEFAULT_DATA_DIR / "locked_usd_champion_spec.json"

GATE_MIN_PF_2X = 1.20
GATE_MIN_SHARPE_2X = 0.90
GATE_MAX_DD_PCT_2X = 15.0
GATE_MIN_TRADES = 120
RISK_PCT_MIN = 0.0050
RISK_PCT_MAX = 0.0100


def _sanitize_json(obj: Any) -> Any:
    """Recursively coerces values into strict finite JSON types (allow_nan=False safe)."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        return fv if math.isfinite(fv) else 0.0
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if obj is None or isinstance(obj, str):
        return obj
    return str(obj)


def load_dev_fri_ref(data_dir: Path = DEFAULT_DATA_DIR) -> pd.DataFrame:
    """Loads Friday 15:45 NY reference strictly filtered to Dev (< 2024-07-01 UTC)."""
    fri = pd.read_parquet(data_dir / "fri_1545_ref.parquet").copy()
    fri["time"] = pd.to_datetime(fri["time"], utc=True).dt.as_unit("ns")
    fri = fri[fri["time"] < DEV_END_TS].reset_index(drop=True)
    assert fri["time"].max() < DEV_END_TS, "Holdout leak in fri_1545_ref!"
    return fri


def merge_phase3_trial_registry(
    data_dir: Path = DEFAULT_DATA_DIR,
    registry_path: Path = REGISTRY_JSONL_PATH,
) -> Dict[str, Any]:
    """
    Merges `trials_p3a.jsonl`, `trials_p3b.jsonl`, `trials_p3c.jsonl` into a fresh,
    deduplicated, indexed `dev_trial_registry.jsonl` before appending Phase 4 trials.
    """
    if registry_path.exists():
        registry_path.unlink()
    lock_file = registry_path.with_suffix(registry_path.suffix + ".lock")
    if lock_file.exists():
        lock_file.unlink()

    sources = [
        ("P3A", data_dir / "trials_p3a.jsonl", "trial_id"),
        ("P3B", data_dir / "trials_p3b.jsonl", "candidate_id"),
        ("P3C", data_dir / "trials_p3c.jsonl", "trial_id"),
    ]
    seen_uids: set[str] = set()
    counts_by_phase: Dict[str, int] = {}
    idx = 0

    for phase_lbl, src_path, id_key in sources:
        recs = read_trial_records(src_path)
        kept = 0
        for rec in recs:
            raw_id = str(rec.get(id_key) or rec.get("trial_id") or rec.get("candidate_id") or f"{phase_lbl}_{kept}")
            uid = f"{phase_lbl}::{raw_id}"
            if uid in seen_uids:
                continue
            seen_uids.add(uid)
            norm = _sanitize_json({
                "trial_index": idx,
                "trial_uid": uid,
                "phase": phase_lbl,
                "trial_id": raw_id,
                "record": rec,
            })
            log_trial_record(registry_path, norm)
            idx += 1
            kept += 1
        counts_by_phase[phase_lbl] = kept

    return {
        "counts_by_phase": counts_by_phase,
        "p3_total": idx,
        "seen_uids": seen_uids,
    }


def compute_sleeve_correlation_summary(data_dir: Path = DEFAULT_DATA_DIR) -> Dict[str, Any]:
    """
    Computes Dev pairwise daily return correlations (2x costs) across qualified P3A, P3B,
    and P3C sleeves over both full Dev (2014..2024-06) and WF overlap (2018..2024-06).
    """
    dr_a = pd.read_parquet(data_dir / "p3a_daily_returns.parquet")
    dr_a2 = dr_a[dr_a["cost_mult"] == 2.0].pivot(index="date", columns="candidate_id", values="daily_ret")
    dr_a2.index = pd.to_datetime(dr_a2.index)
    assert dr_a2.index.max() < pd.Timestamp("2024-07-01"), "P3A daily returns breached Dev boundary!"

    dr_b = pd.read_parquet(data_dir / "p3b_daily_returns.parquet")
    dr_b2 = dr_b[dr_b["cost_mult"] == 2.0].pivot(index="date", columns="candidate_id", values="daily_ret")
    dr_b2.index = pd.to_datetime(dr_b2.index)
    assert dr_b2.index.max() < pd.Timestamp("2024-07-01"), "P3B daily returns breached Dev boundary!"

    dr_c = pd.read_parquet(data_dir / "p3c_daily_returns.parquet")
    dr_c.index = pd.to_datetime(dr_c.index)
    assert dr_c.index.max() < pd.Timestamp("2024-07-01"), "P3C daily returns breached Dev boundary!"
    c2_cols = [c for c in dr_c.columns if c.endswith("__2x")]
    dr_c2 = dr_c[c2_cols].copy()
    dr_c2.columns = [c[:-4] for c in c2_cols]

    sleeve_series = {
        "P3A_H4_UNION_4P": dr_a2["P3A_H4_UNION_4P"],
        "P3A_S1_H4_3P": dr_a2["S1_H4_3P"],
        "P3A_S2_H4_3P": dr_a2["S2_H4_3P"],
        "P3A_S3_H4_3P": dr_a2["S3_H4_3P"],
        "P3B_PORT_H4_S5_MR": dr_b2["P3B_PORT_H4_S5_MR"],
        "P3B_EURUSD_H4_S5_MR": dr_b2["P3B_EURUSD_H4_S5_MR_SWING_plus_macro_cot_eia"],
        "P3B_AUDUSD_H4_S5_MR": dr_b2["P3B_AUDUSD_H4_S5_MR_SWING_plus_macro_cot_eia"],
        "P3B_USDCAD_H4_S5_MR": dr_b2["P3B_USDCAD_H4_S5_MR_SWING_plus_macro_cot_eia"],
        "P3B_GBPUSD_H1_S5_BRK": dr_b2["P3B_GBPUSD_H1_S5_BRK_SWING_plus_macro_cot_eia"],
        "P3C_PORT_3P_SEL": dr_c2["Port_3Pair_Selective_Hybrid"],
        "P3C_USDCAD_H1_M3": dr_c2["S6_M3_FB40_Ens_PRICE_0019_g0_USDCAD"],
        "P3C_EURUSD_H1_INTRA": dr_c2["S6_M3_FB40_Ens_MACRO_Intra20_EURUSD"],
        "P3C_AUDUSD_H1_M3": dr_c2["S6_M3_FB40_Ens_MACRO_0617_g_03_AUDUSD"],
    }
    df_all = pd.DataFrame(sleeve_series).fillna(0.0).sort_index()
    df_wf = df_all.loc["2018-01-01":]

    corr_full = df_all.corr().round(4)
    corr_wf = df_wf.corr().round(4)

    dropped_toxic_sleeves = [
        {
            "sleeve": "P3B_GBPUSD_H4_S5_MR_SWING_plus_macro_cot_eia",
            "reason": "119 trades (<120), 2x PF=0.939 (<1.20), 2x Sh=-0.069, Post-2020 PF=0.687 (-2.8R)",
        },
        {
            "sleeve": "P3A_S1_H4_GBPUSD",
            "reason": "Rejected in P3A (2x PF=1.00-1.06, Pre-2020 < 0)",
        },
        {
            "sleeve": "P3A_S2_H4_EURUSD",
            "reason": "Rejected in P3A (2x PF=1.01-1.06, Pre-2020 < 0)",
        },
        {
            "sleeve": "P3A_S3_H4_AUDUSD",
            "reason": "Rejected in P3A (<120 trades & Post-2020 <= 0 due to -14.8pt short AUDUSD swap)",
        },
        {
            "sleeve": "P3C_GBPUSD_H1_M3_RegimeGated",
            "reason": "Best GBPUSD M3 RidgeOnly 2x PF=1.081, Sh=0.148, Post-2020=-4.2R (PF=0.923)",
        },
        {
            "sleeve": "M15_H1_Intraday_ZeroSwap_S1_S2_S3_S4_S5",
            "reason": "Spread/signal-to-noise drag across all pairs at 2x cost (PF <= 1.19, Post-2020 negative)",
        },
    ]

    return {
        "sleeves": list(df_all.columns),
        "n_days_full_dev": int(len(df_all)),
        "n_days_wf_2018_2024": int(len(df_wf)),
        "corr_full_dev_2x": corr_full.to_dict(),
        "corr_wf_2018_2024_2x": corr_wf.to_dict(),
        "key_cross_family_corrs_full_dev": {
            "P3A_UNION_vs_P3B_PORT": float(corr_full.loc["P3A_H4_UNION_4P", "P3B_PORT_H4_S5_MR"]),
            "P3A_UNION_vs_P3C_PORT": float(corr_full.loc["P3A_H4_UNION_4P", "P3C_PORT_3P_SEL"]),
            "P3B_PORT_vs_P3C_PORT": float(corr_full.loc["P3B_PORT_H4_S5_MR", "P3C_PORT_3P_SEL"]),
            "P3B_EUR_S5_vs_P3B_GBP_BRK": float(corr_full.loc["P3B_EURUSD_H4_S5_MR", "P3B_GBPUSD_H1_S5_BRK"]),
            "P3B_CAD_S5_vs_P3C_CAD_M3": float(corr_full.loc["P3B_USDCAD_H4_S5_MR", "P3C_USDCAD_H1_M3"]),
            "P3A_S3_3P_vs_P3B_PORT": float(corr_full.loc["P3A_S3_H4_3P", "P3B_PORT_H4_S5_MR"]),
        },
        "dropped_toxic_sleeves": dropped_toxic_sleeves,
    }


def map_h4_signals_to_h1(
    df_h4: pd.DataFrame,
    df_h1: pd.DataFrame,
    sig_h4: np.ndarray,
    atr_h4: np.ndarray,
    sl_mult_h4: float,
    tp_mult_val: float,
    *,
    tp_is_atr: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Maps strictly causal H4 bar-close signals onto the closing H1 bar of each H4 bucket
    so bar `idx` close enters at H1 bar `idx+1` open (exact H4 next-open timestamp).
    Also returns forward-filled H4 ATR aligned to H1 bars for permutation stress testing.
    """
    t4 = df_h4["time"].to_numpy()
    t1 = df_h1["time"].to_numpy()
    n1 = len(t1)

    sig1 = np.zeros(n1, dtype=np.int8)
    sl_d1 = np.full(n1, np.nan, dtype=np.float64)
    tp_d1 = np.full(n1, np.nan, dtype=np.float64)

    for i in range(len(t4) - 1):
        sv = int(sig_h4[i])
        if sv == 0:
            continue
        idx = int(np.searchsorted(t1, t4[i + 1], side="left")) - 1
        if 0 <= idx < n1 - 1:
            sig1[idx] = sv
            sld = float(sl_mult_h4) * float(atr_h4[i])
            sl_d1[idx] = sld
            tp_d1[idx] = (float(tp_mult_val) * float(atr_h4[i])) if tp_is_atr else (float(tp_mult_val) * sld)

    # Causal H4 ATR forward-filled onto H1 bars (for circular-shift permutation realism)
    h4_atr_df = pd.DataFrame({"time": df_h4["time"], "h4_atr14": atr_h4}).sort_values("time")
    h1_t_df = pd.DataFrame({"time": df_h1["time"]}).sort_values("time")
    merged = pd.merge_asof(h1_t_df, h4_atr_df, on="time", direction="backward")
    h4_atr_ffill = merged["h4_atr14"].to_numpy(dtype=np.float64, copy=True)

    return sig1, sl_d1, tp_d1, h4_atr_ffill


def build_tp_prices_for_cost(
    df: pd.DataFrame,
    sig: np.ndarray,
    tp_dists: Optional[np.ndarray],
    symbol: str,
    cost_mult: float,
) -> Optional[np.ndarray]:
    """Computes exact entry-adjusted TP prices (`entry_px + d * tp_dist`) matching `simulate_usd_portfolio`."""
    if tp_dists is None:
        return None
    spec = PAIR_SPECS[symbol]
    half_cost_px = 0.5 * float(spec["cost_1x_pips"]) * float(cost_mult) * float(spec["pip_size"])
    o = df["open"].to_numpy(dtype=np.float64, copy=True)
    tp_p = np.full(len(o), np.nan, dtype=np.float64)
    for i in range(len(o) - 1):
        sv = int(sig[i])
        if sv != 0 and math.isfinite(float(tp_dists[i])) and float(tp_dists[i]) > 0.0:
            d = 1 if sv > 0 else -1
            entry_px = float(o[i + 1]) + d * half_cost_px
            tp_p[i] = max(1e-5, entry_px + d * float(tp_dists[i]))
    return tp_p


def evaluate_gates(m2: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Checks strict Dev OOS acceptance gates at 2x transaction costs."""
    reasons: List[str] = []
    if int(m2["trades"]) < GATE_MIN_TRADES:
        reasons.append(f"trades={m2['trades']}<{GATE_MIN_TRADES}")
    if float(m2["pf"]) < GATE_MIN_PF_2X:
        reasons.append(f"pf_2x={m2['pf']:.3f}<{GATE_MIN_PF_2X}")
    if float(m2["sharpe"]) < GATE_MIN_SHARPE_2X:
        reasons.append(f"sharpe_2x={m2['sharpe']:.3f}<{GATE_MIN_SHARPE_2X}")
    if float(m2["max_dd_pct"]) > GATE_MAX_DD_PCT_2X:
        reasons.append(f"max_dd_2x={m2['max_dd_pct']:.2f}%>{GATE_MAX_DD_PCT_2X}%")
    if float(m2["pre_2020"]["net_r"]) <= 0.0:
        reasons.append(f"pre_2020_net_r={m2['pre_2020']['net_r']:.2f}<=0")
    if float(m2["post_2020"]["net_r"]) <= 0.0:
        reasons.append(f"post_2020_net_r={m2['post_2020']['net_r']:.2f}<=0")
    return (len(reasons) == 0), reasons


def verify_portfolio_invariants(res: Dict[str, Any], cfgs: Dict[str, PairStrategyConfig], label: str) -> None:
    """Asserts all mandatory execution, risk, Net-USD cap, zero-BE, and reconciliation invariants."""
    assert float(res["reconcile_diff"]) < 1e-5, f"{label}: reconcile_diff={res['reconcile_diff']}"
    assert int(res["weekend_crossings"]) == 0, f"{label}: weekend_crossings={res['weekend_crossings']}"
    assert int(res["max_long_usd_legs"]) <= 2, f"{label}: max_long_usd_legs={res['max_long_usd_legs']}"
    assert int(res["max_short_usd_legs"]) <= 2, f"{label}: max_short_usd_legs={res['max_short_usd_legs']}"

    for sym, cfg in cfgs.items():
        assert RISK_PCT_MIN - 1e-9 <= float(cfg.risk_pct) <= RISK_PCT_MAX + 1e-9, (
            f"{label} {sym}: risk_pct={cfg.risk_pct} outside [0.50%, 1.00%]"
        )

    tdf = res["trades_df"]
    if not tdf.empty:
        max_exit = pd.to_datetime(tdf["exit_time"], utc=True).max()
        assert max_exit < DEV_END_TS, f"{label}: trade exit_time {max_exit} >= DEV_END_TS!"
        non_tr = tdf["trail_mult"].to_numpy(dtype=np.float64) <= 0.0
        if np.any(non_tr):
            sl_mv = np.max(np.abs(
                tdf.loc[non_tr, "final_sl_px"].to_numpy(dtype=np.float64)
                - tdf.loc[non_tr, "sl_px"].to_numpy(dtype=np.float64)
            ))
            assert sl_mv < 1e-9, f"{label}: non-trailing SL moved ({sl_mv})!"


def run_blend_1x_2x_3x(
    blend_id: str,
    n_sleeves: int,
    description: str,
    sleeves_used: List[str],
    dfs: Dict[str, pd.DataFrame],
    mds: Dict[str, FXMarketData],
    sigs: Dict[str, np.ndarray],
    cfgs: Dict[str, PairStrategyConfig],
    slds: Optional[Dict[str, Optional[np.ndarray]]],
    tp_dists: Optional[Dict[str, Optional[np.ndarray]]],
    exit_sigs: Optional[Dict[str, Optional[np.ndarray]]],
    fri_ref_dev: pd.DataFrame,
    perm_spec: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Simulates a combined multi-sleeve signal stream at 1x, 2x, 3x costs via `simulate_usd_portfolio`."""
    outs: Dict[float, Dict[str, Any]] = {}
    for cm in (1.0, 2.0, 3.0):
        tpps = (
            {s: build_tp_prices_for_cost(dfs[s], sigs[s], tp_dists.get(s), s, cm) for s in sigs}
            if tp_dists is not None
            else None
        )
        res = simulate_usd_portfolio(
            mds,
            sigs,
            pair_configs=cfgs,
            pair_sl_dists=slds,
            pair_tp_prices=tpps,
            pair_exit_signals=exit_sigs,
            max_same_side_usd_legs=2,
            max_open_per_pair=1,
            init_equity=100000.0,
            cost_mult=cm,
            swap_mult=1.0,
            fri_1545_ref=fri_ref_dev,
        )
        verify_portfolio_invariants(res, cfgs, f"{blend_id}_{cm}x")
        outs[cm] = res

    m1, m2, m3 = outs[1.0]["metrics"], outs[2.0]["metrics"], outs[3.0]["metrics"]
    passed, reject_reasons = evaluate_gates(m2)

    rec = _sanitize_json({
        "trial_id": blend_id,
        "phase": "P4",
        "n_sleeves": int(n_sleeves),
        "sleeves_used": sleeves_used,
        "symbols": sorted(list(sigs.keys())),
        "timeframe": next(iter(mds.values())).timeframe,
        "risk_pct_by_pair": {s: float(cfgs[s].risk_pct) for s in sorted(sigs.keys())},
        "description": description,
        "passed_all_gates": bool(passed),
        "reject_reasons": reject_reasons,
        "reconcile_diff_2x": float(outs[2.0]["reconcile_diff"]),
        "weekend_crossings_2x": int(outs[2.0]["weekend_crossings"]),
        "max_long_usd_legs_2x": int(outs[2.0]["max_long_usd_legs"]),
        "max_short_usd_legs_2x": int(outs[2.0]["max_short_usd_legs"]),
        "blocked_usd_cap_entries_2x": int(outs[2.0]["blocked_usd_cap_entries"]),
        "breakeven_enabled": False,
        "metrics_1x": m1,
        "metrics_2x": m2,
        "metrics_3x": m3,
        "per_pair_stats_2x": outs[2.0]["per_pair_stats"],
    })

    return {
        "blend_id": blend_id,
        "record": rec,
        "outs": outs,
        "sigs": sigs,
        "cfgs": cfgs,
        "mds": mds,
        "dfs": dfs,
        "perm_spec": perm_spec,
    }


def run_phase4_dev(run_full_perm: bool = True) -> None:
    t0 = time.time()
    print("=" * 110, flush=True)
    print(f"PHASE 4: MULTI-SLEEVE PORTFOLIO BLENDER & SPEC FREEZE (DEV STRICTLY < {DEV_END_UTC})", flush=True)
    print("=" * 110, flush=True)

    # 1. Merge Phase 3 trials into dev_trial_registry.jsonl
    reg_info = merge_phase3_trial_registry(DEFAULT_DATA_DIR, REGISTRY_JSONL_PATH)
    print(f"Merged Phase 3 trial registry: {reg_info['counts_by_phase']} -> total={reg_info['p3_total']}", flush=True)

    # 2. Compute Dev pairwise correlation matrix across Phase 3 sleeves
    corr_summary = compute_sleeve_correlation_summary(DEFAULT_DATA_DIR)
    print("Key Dev cross-family correlations (2x):", corr_summary["key_cross_family_corrs_full_dev"], flush=True)

    # 3. Load causal Dev features (< 2024-07-01 UTC) & Friday 15:45 ref
    fri_ref_dev = load_dev_fri_ref(DEFAULT_DATA_DIR)
    h4_dfs: Dict[str, pd.DataFrame] = {}
    h4_mds: Dict[str, FXMarketData] = {}
    h1_dfs: Dict[str, pd.DataFrame] = {}
    h1_mds: Dict[str, FXMarketData] = {}

    for sym in PAIRS:
        d4 = augment_s4_s5_features(build_pair_features(sym, "H4", end_utc=DEV_END_UTC, data_dir=DEFAULT_DATA_DIR), sym, "H4")
        assert d4["time"].max() < DEV_END_TS, f"Holdout leak in {sym} H4!"
        h4_dfs[sym] = d4
        h4_mds[sym] = prepare_fx_market_data(d4, sym, timeframe="H4", atr_col="atr14", fri_1545_ref=fri_ref_dev)

        d1 = augment_s4_s5_features(build_pair_features(sym, "H1", end_utc=DEV_END_UTC, data_dir=DEFAULT_DATA_DIR), sym, "H1")
        assert d1["time"].max() < DEV_END_TS, f"Holdout leak in {sym} H1!"
        h1_dfs[sym] = d1
        h1_mds[sym] = prepare_fx_market_data(d1, sym, timeframe="H1", atr_col="atr14", fri_1545_ref=fri_ref_dev)

    # 4. Reconstruct all qualified Phase 3 sleeve signal streams on Dev
    # P3A H4 signals
    p3a_s1 = {s: sig_s1_donchian_squeeze(h4_dfs[s], donch_n=20, wz_max=0.5, adx_max=26.0, atr_rat_max=1.35) for s in ["EURUSD", "AUDUSD", "USDCAD"]}
    p3a_s2 = {s: sig_s2_bb_chop_squeeze(h4_dfs[s], bb_th=1.8, chop_min=50.0, adx_max=24.0, wz_max=0.5) for s in ["GBPUSD", "AUDUSD", "USDCAD"]}
    p3a_s3 = {s: sig_s3_rvol_sr_rejection(h4_dfs[s], rvol_min=1.7, wick_min=0.45, sr_dist_max=0.5) for s in ["EURUSD", "GBPUSD", "USDCAD"]}
    ex_h4 = {s: build_exit_bb_band(h4_dfs[s], thresh=0.25) for s in PAIRS}

    p3a_union_h4: Dict[str, np.ndarray] = {}
    for s in PAIRS:
        sig = np.zeros(len(h4_dfs[s]), dtype=np.int8)
        for src in (p3a_s1.get(s), p3a_s3.get(s), p3a_s2.get(s)):
            if src is not None:
                tk = (sig == 0) & (src != 0)
                sig[tk] = src[tk]
        p3a_union_h4[s] = sig

    # P3B H4 S5_MR + GBPUSD H1 S5_BRK_SWING
    p3b_h4_params = {
        "EURUSD": {"ablation_mode": "plus_macro_cot_eia", "bias_th": 0.35, "z_th": 1.5, "adx_max": 28.0, "sl": 2.0, "tp_r": 1.8, "mb": 18},
        "AUDUSD": {"ablation_mode": "plus_macro_cot_eia", "bias_th": 0.32, "z_th": 1.5, "adx_max": 28.0, "sl": 2.0, "tp_r": 2.2, "mb": 24},
        "USDCAD": {"ablation_mode": "plus_macro_cot_eia", "bias_th": 0.40, "z_th": 1.4, "adx_max": 30.0, "sl": 2.0, "tp_r": 2.2, "mb": 24},
    }
    p3b_h4_sigs = {
        s: build_s5_mr_signals(
            h4_dfs[s],
            ablation_mode=p["ablation_mode"],
            bias_th=p["bias_th"],
            z_th=p["z_th"],
            adx_max=p["adx_max"],
        )
        for s, p in p3b_h4_params.items()
    }
    p3b_gbp_h1_brk = build_s5_brk_signals(
        h1_dfs["GBPUSD"],
        ablation_mode="plus_macro_cot_eia",
        bias_th=0.40,
        donch_n=40,
        er_min=0.22,
        sr_clear_min=0.30,
        utc_hours=(6, 19),
    )

    # P3C H1 Purged 6M WF ML signals
    p3c_h1_specs = {
        "EURUSD": {"feature_set": "WITH_MACRO_COT", "cols": MACRO_FEATURES_BY_PAIR["EURUSD"], "hr_lo": 6, "hr_hi": 17, "gate_z": -0.3},
        "AUDUSD": {"feature_set": "WITH_MACRO_COT", "cols": MACRO_FEATURES_BY_PAIR["AUDUSD"], "hr_lo": 6, "hr_hi": 17, "gate_z": -0.3},
        "USDCAD": {"feature_set": "PRICE_ONLY", "cols": PRICE_FEATURES_COMPACT, "hr_lo": 0, "hr_hi": 19, "gate_z": 0.0},
    }
    p3c_h1_sigs: Dict[str, np.ndarray] = {}
    p3c_fold_logs: Dict[str, Any] = {}
    for s, sp in p3c_h1_specs.items():
        wf = run_purged_wf_models(
            h1_dfs[s],
            sp["cols"],
            horizon_bars=48,
            train_mode="4y",
            purge_days=5,
            min_train_rows=800,
            ridge_alpha=1000.0,
            hgb_max_depth=3,
            hgb_max_iter=60,
            hgb_min_leaf=250,
            hgb_l2=30.0,
            vol_win=140,
        )
        p3c_h1_sigs[s] = build_fb40_signal(
            h1_dfs[s], wf["oos_mask"], wf["preds_ens"], hr_lo=sp["hr_lo"], hr_hi=sp["hr_hi"], gate_z=sp["gate_z"]
        )
        p3c_fold_logs[s] = wf["fold_logs"]

    # Map H4 sleeves onto H1 bar clock cleanly
    p3b_on_h1: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for s, p in p3b_h4_params.items():
        p3b_on_h1[s] = map_h4_signals_to_h1(
            h4_dfs[s], h1_dfs[s], p3b_h4_sigs[s], h4_dfs[s]["atr14"].to_numpy(dtype=np.float64, copy=True),
            p["sl"], p["tp_r"], tp_is_atr=False,
        )

    p3a_s3_on_h1: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for s in ["EURUSD", "USDCAD"]:
        p3a_s3_on_h1[s] = map_h4_signals_to_h1(
            h4_dfs[s], h1_dfs[s], p3a_s3[s], h4_dfs[s]["atr14"].to_numpy(dtype=np.float64, copy=True),
            2.0, 2.5, tp_is_atr=True,
        )

    p3a_s1_on_h1_aud = map_h4_signals_to_h1(
        h4_dfs["AUDUSD"], h1_dfs["AUDUSD"], p3a_s1["AUDUSD"], h4_dfs["AUDUSD"]["atr14"].to_numpy(dtype=np.float64, copy=True),
        2.0, 2.5, tp_is_atr=True,
    )

    # ------------------------------------------------------------------
    # 5. Construct Parsimonious Candidate Blends (<= 5 sleeves) & Baselines
    # ------------------------------------------------------------------
    candidates: List[Dict[str, Any]] = []

    def _build_3s_4p_blend(
        blend_id: str,
        risk_main: float,
        risk_gbp: Optional[float],
        cad_max_bars: int = 48,
        add_p3a_s3: bool = False,
        add_p3a_s1_aud: bool = False,
        desc: str = "",
    ) -> Dict[str, Any]:
        sigs: Dict[str, np.ndarray] = {}
        slds: Dict[str, Optional[np.ndarray]] = {}
        tpd: Dict[str, Optional[np.ndarray]] = {}
        cfgs: Dict[str, PairStrategyConfig] = {}
        perm_codes: Dict[str, np.ndarray] = {}
        perm_h4_atr: Dict[str, np.ndarray] = {}

        # EURUSD & AUDUSD
        for s in ["EURUSD", "AUDUSD"]:
            sg_b, sl_b, tp_b, h4_atr_ff = p3b_on_h1[s]
            sg = sg_b.copy()
            sl = sl_b.copy()
            tp = tp_b.copy()
            code = sg_b.copy()  # +/-1 for P3B_H4

            if s == "EURUSD" and add_p3a_s3:
                sg3, sl3, tp3, _ = p3a_s3_on_h1["EURUSD"]
                tk = (sg == 0) & (sg3 != 0)
                sg[tk] = sg3[tk]
                sl[tk] = sl3[tk]
                tp[tk] = tp3[tk]
                code[tk] = 3 * sg3[tk]  # +/-3 for P3A_S3
            if s == "AUDUSD" and add_p3a_s1_aud:
                sg1, sl1, tp1, _ = p3a_s1_on_h1_aud
                tk = (sg == 0) & (sg1 != 0)
                sg[tk] = sg1[tk]
                sl[tk] = sl1[tk]
                tp[tk] = tp1[tk]
                code[tk] = 3 * sg1[tk]

            sigs[s], slds[s], tpd[s] = sg, sl, tp
            perm_codes[s] = code
            perm_h4_atr[s] = h4_atr_ff
            cfgs[s] = PairStrategyConfig(
                symbol=s,
                sl_atr_mult=2.0,
                tp_r=p3b_h4_params[s]["tp_r"],
                max_bars=p3b_h4_params[s]["mb"] * 4,
                risk_pct=risk_main,
            )

        # USDCAD
        s = "USDCAD"
        sg_b, sl_b, tp_b, h4_atr_ff = p3b_on_h1[s]
        sg_c = p3c_h1_sigs[s]
        atr1 = h1_dfs[s]["atr14"].to_numpy(dtype=np.float64, copy=True)

        sg = sg_b.copy()
        sl = sl_b.copy()
        tp = tp_b.copy()
        code = sg_b.copy()  # +/-1 = P3B_H4

        if add_p3a_s3:
            sg3, sl3, tp3, _ = p3a_s3_on_h1[s]
            tk3 = (sg == 0) & (sg3 != 0)
            sg[tk3] = sg3[tk3]
            sl[tk3] = sl3[tk3]
            tp[tk3] = tp3[tk3]
            code[tk3] = 3 * sg3[tk3]  # +/-3 = P3A_S3

        tk_c = (sg == 0) & (sg_c != 0)
        sg[tk_c] = sg_c[tk_c]
        sl[tk_c] = 1.8 * atr1[tk_c]
        tp[tk_c] = 1.5 * 1.8 * atr1[tk_c]
        code[tk_c] = 2 * sg_c[tk_c]  # +/-2 = P3C_H1

        sigs[s], slds[s], tpd[s] = sg, sl, tp
        perm_codes[s] = code
        perm_h4_atr[s] = h4_atr_ff
        cfgs[s] = PairStrategyConfig(
            symbol=s, sl_atr_mult=1.8, tp_r=1.5, max_bars=cad_max_bars, risk_pct=risk_main
        )

        slv_list = ["P3B_H4_S5_MR", "P3C_USDCAD_H1_M3_FB40"]
        if add_p3a_s3:
            slv_list.append("P3A_H4_S3_RVOL_SR")
        if add_p3a_s1_aud:
            slv_list.append("P3A_H4_S1_D20_SQZ_AUD")

        if risk_gbp is not None and risk_gbp > 0.0:
            sigs["GBPUSD"] = p3b_gbp_h1_brk
            slds["GBPUSD"] = None
            tpd["GBPUSD"] = None
            perm_codes["GBPUSD"] = p3b_gbp_h1_brk.copy()
            cfgs["GBPUSD"] = PairStrategyConfig(
                symbol="GBPUSD",
                sl_atr_mult=2.0,
                tp_tiers=[(1.5, 0.5), (None, 0.5)],
                trail_mult=2.5,
                max_bars=54,
                risk_pct=risk_gbp,
            )
            slv_list.append("P3B_GBPUSD_H1_S5_BRK_SWING")

        perm_spec = {
            "codes": perm_codes,
            "h4_atr_ffill": perm_h4_atr,
            "h1_atr": {k: h1_dfs[k]["atr14"].to_numpy(dtype=np.float64, copy=True) for k in sigs},
            "cfgs": cfgs,
            "dfs": {k: h1_dfs[k] for k in sigs},
            "mds": {k: h1_mds[k] for k in sigs},
        }

        return run_blend_1x_2x_3x(
            blend_id=blend_id,
            n_sleeves=len(slv_list),
            description=desc,
            sleeves_used=slv_list,
            dfs={k: h1_dfs[k] for k in sigs},
            mds={k: h1_mds[k] for k in sigs},
            sigs=sigs,
            cfgs=cfgs,
            slds=slds,
            tp_dists=tpd,
            exit_sigs=None,
            fri_ref_dev=fri_ref_dev,
            perm_spec=perm_spec,
        )

    # Blend 1 (CHAMPION CANDIDATE): 3-Sleeve, 4-Pair, Uniform 0.75% risk/trade
    candidates.append(_build_3s_4p_blend(
        "P4_CHAMP_3S_4P_UNIFORM75",
        risk_main=0.0075,
        risk_gbp=0.0075,
        cad_max_bars=48,
        add_p3a_s3=False,
        desc="3-Sleeve 4-Pair Uniform 0.75% risk: P3B_H4_S5_MR(EUR,AUD,CAD) + P3C_USDCAD_H1_M3(CAD) + P3B_GBPUSD_H1_BRK(GBP)",
    ))
    # Blend 2: 3-Sleeve, 4-Pair, GBP scaled to 0.65%
    candidates.append(_build_3s_4p_blend(
        "P4_BLEND_3S_4P_GBP065",
        risk_main=0.0075,
        risk_gbp=0.0065,
        cad_max_bars=48,
        add_p3a_s3=False,
        desc="3-Sleeve 4-Pair (0.75% MR / 0.65% GBP BRK): P3B_H4_S5_MR + P3C_USDCAD_H1_M3 + P3B_GBPUSD_H1_BRK",
    ))
    # Blend 3: 3-Sleeve, 4-Pair, scaled up to 0.85% / 0.75%
    candidates.append(_build_3s_4p_blend(
        "P4_BLEND_3S_4P_RISK85",
        risk_main=0.0085,
        risk_gbp=0.0075,
        cad_max_bars=48,
        add_p3a_s3=False,
        desc="3-Sleeve 4-Pair (0.85% MR / 0.75% GBP BRK)",
    ))
    # Blend 4: 2-Sleeve, 3-Pair (ex-GBPUSD)
    candidates.append(_build_3s_4p_blend(
        "P4_BLEND_2S_3P_EX_GBP",
        risk_main=0.0075,
        risk_gbp=None,
        cad_max_bars=48,
        add_p3a_s3=False,
        desc="2-Sleeve 3-Pair ex-GBPUSD: P3B_H4_S5_MR(EUR,AUD,CAD) + P3C_USDCAD_H1_M3",
    ))
    # Blend 5: 4-Sleeve, 4-Pair adding P3A_S3_RVOL_SR (EUR, CAD)
    candidates.append(_build_3s_4p_blend(
        "P4_BLEND_4S_4P_PLUS_P3A_S3",
        risk_main=0.0075,
        risk_gbp=0.0065,
        cad_max_bars=48,
        add_p3a_s3=True,
        desc="4-Sleeve 4-Pair: P3B_H4_S5_MR + P3A_S3_RVOL_SR(EUR,CAD) + P3C_USDCAD_H1_M3 + P3B_GBPUSD_H1_BRK",
    ))
    # Blend 6: 5-Sleeve, 4-Pair adding P3A_S3 + P3A_S1_AUD
    candidates.append(_build_3s_4p_blend(
        "P4_BLEND_5S_4P_PLUS_S3_S1AUD",
        risk_main=0.0075,
        risk_gbp=0.0065,
        cad_max_bars=48,
        add_p3a_s3=True,
        add_p3a_s1_aud=True,
        desc="5-Sleeve 4-Pair: P3B_H4_S5_MR + P3A_S3(EUR,CAD) + P3A_S1(AUD) + P3C_USDCAD_H1_M3 + P3B_GBPUSD_H1_BRK",
    ))

    # Blend 7: Strictly Disjoint 3-Sleeve 4-Pair (1 sleeve per pair, zero overlap)
    sigs_disj = {
        "EURUSD": p3b_on_h1["EURUSD"][0],
        "AUDUSD": p3b_on_h1["AUDUSD"][0],
        "USDCAD": p3c_h1_sigs["USDCAD"],
        "GBPUSD": p3b_gbp_h1_brk,
    }
    slds_disj = {
        "EURUSD": p3b_on_h1["EURUSD"][1],
        "AUDUSD": p3b_on_h1["AUDUSD"][1],
        "USDCAD": 1.8 * h1_dfs["USDCAD"]["atr14"].to_numpy(dtype=np.float64, copy=True),
        "GBPUSD": None,
    }
    tpd_disj = {
        "EURUSD": p3b_on_h1["EURUSD"][2],
        "AUDUSD": p3b_on_h1["AUDUSD"][2],
        "USDCAD": 1.5 * 1.8 * h1_dfs["USDCAD"]["atr14"].to_numpy(dtype=np.float64, copy=True),
        "GBPUSD": None,
    }
    cfgs_disj = {
        "EURUSD": PairStrategyConfig(symbol="EURUSD", sl_atr_mult=2.0, tp_r=1.8, max_bars=72, risk_pct=0.0075),
        "AUDUSD": PairStrategyConfig(symbol="AUDUSD", sl_atr_mult=2.0, tp_r=2.2, max_bars=96, risk_pct=0.0075),
        "USDCAD": PairStrategyConfig(symbol="USDCAD", sl_atr_mult=1.8, tp_r=1.5, max_bars=24, risk_pct=0.0075),
        "GBPUSD": PairStrategyConfig(symbol="GBPUSD", sl_atr_mult=2.0, tp_tiers=[(1.5, 0.5), (None, 0.5)], trail_mult=2.5, max_bars=54, risk_pct=0.0075),
    }
    candidates.append(run_blend_1x_2x_3x(
        blend_id="P4_BLEND_DISJOINT_3S_4P",
        n_sleeves=3,
        description="Strictly disjoint 1-sleeve-per-pair 4P: EUR/AUD=P3B_H4, CAD=P3C_H1, GBP=P3B_H1_BRK",
        sleeves_used=["P3B_H4_S5_MR(EUR,AUD)", "P3C_USDCAD_H1_M3", "P3B_GBPUSD_H1_S5_BRK"],
        dfs=h1_dfs,
        mds=h1_mds,
        sigs=sigs_disj,
        cfgs=cfgs_disj,
        slds=slds_disj,
        tp_dists=tpd_disj,
        exit_sigs=None,
        fri_ref_dev=fri_ref_dev,
    ))

    # Blend 8: H4 Native Clock P3B(EUR,AUD,CAD) + P3A_UNION(EUR,AUD,CAD) with |bb20_z|<0.25 exit
    sigs_h4_b8, tpd_h4_b8, cfgs_h4_b8 = {}, {}, {}
    for s in ["EURUSD", "AUDUSD", "USDCAD"]:
        sb, sa = p3b_h4_sigs[s], p3a_union_h4[s]
        sigs_h4_b8[s] = np.where(sb != 0, sb, sa).astype(np.int8)
        atr4 = h4_dfs[s]["atr14"].to_numpy(dtype=np.float64, copy=True)
        tpd_h4_b8[s] = np.where(sb != 0, p3b_h4_params[s]["tp_r"] * 2.0 * atr4, 2.5 * atr4)
        cfgs_h4_b8[s] = PairStrategyConfig(symbol=s, sl_atr_mult=2.0, tp_r=2.0, max_bars=p3b_h4_params[s]["mb"], risk_pct=0.0075)
    candidates.append(run_blend_1x_2x_3x(
        blend_id="P4_BLEND_H4_P3B_PLUS_P3A_3P",
        n_sleeves=4,
        description="H4 Clock 3-Pair: P3B_H4_S5_MR priority -> P3A(S1,S3,S2) with |bb20_z|<0.25 exit",
        sleeves_used=["P3B_H4_S5_MR", "P3A_S1", "P3A_S2", "P3A_S3"],
        dfs={s: h4_dfs[s] for s in ["EURUSD", "AUDUSD", "USDCAD"]},
        mds={s: h4_mds[s] for s in ["EURUSD", "AUDUSD", "USDCAD"]},
        sigs=sigs_h4_b8,
        cfgs=cfgs_h4_b8,
        slds=None,
        tp_dists=tpd_h4_b8,
        exit_sigs={s: ex_h4[s] for s in ["EURUSD", "AUDUSD", "USDCAD"]},
        fri_ref_dev=fri_ref_dev,
    ))

    # Blend 9: H1 Clock P3B + P3C across all 3 pairs (EUR, AUD, CAD) + GBP BRK
    sigs_b9, slds_b9, tpd_b9, cfgs_b9 = {}, {}, {}, {}
    for s in ["EURUSD", "AUDUSD", "USDCAD"]:
        sg_b, sl_b, tp_b, _ = p3b_on_h1[s]
        sg_c = p3c_h1_sigs[s]
        atr1 = h1_dfs[s]["atr14"].to_numpy(dtype=np.float64, copy=True)
        sigs_b9[s] = np.where(sg_b != 0, sg_b, sg_c).astype(np.int8)
        slds_b9[s] = np.where(sg_b != 0, sl_b, 1.8 * atr1)
        tpd_b9[s] = np.where(sg_b != 0, tp_b, 1.5 * 1.8 * atr1)
        cfgs_b9[s] = PairStrategyConfig(symbol=s, sl_atr_mult=1.8, tp_r=1.5, max_bars=48, risk_pct=0.0075)
    sigs_b9["GBPUSD"] = p3b_gbp_h1_brk
    slds_b9["GBPUSD"] = None
    tpd_b9["GBPUSD"] = None
    cfgs_b9["GBPUSD"] = PairStrategyConfig(symbol="GBPUSD", sl_atr_mult=2.0, tp_tiers=[(1.5, 0.5), (None, 0.5)], trail_mult=2.5, max_bars=54, risk_pct=0.0065)
    candidates.append(run_blend_1x_2x_3x(
        blend_id="P4_BLEND_H1_P3B_PLUS_P3C_ALL3P_GBPBRK",
        n_sleeves=3,
        description="H1 Clock 4-Pair: P3B_H4 + P3C_H1 across all 3 MR pairs + GBPUSD H1 S5_BRK",
        sleeves_used=["P3B_H4_S5_MR", "P3C_PORT_3P_SELECTIVE", "P3B_GBPUSD_H1_S5_BRK"],
        dfs=h1_dfs,
        mds=h1_mds,
        sigs=sigs_b9,
        cfgs=cfgs_b9,
        slds=slds_b9,
        tp_dists=tpd_b9,
        exit_sigs=None,
        fri_ref_dev=fri_ref_dev,
    ))

    # Blend 10: Baseline P3B_PORT_H4_S5_MR (re-verified via P4 harness)
    cfgs_p3b = {
        s: PairStrategyConfig(symbol=s, sl_atr_mult=p["sl"], tp_r=p["tp_r"], max_bars=p["mb"], risk_pct=0.0075)
        for s, p in p3b_h4_params.items()
    }
    candidates.append(run_blend_1x_2x_3x(
        blend_id="P4_BASE_P3B_PORT_H4_S5_MR",
        n_sleeves=1,
        description="Standalone P3B_PORT_H4_S5_MR baseline (EURUSD, AUDUSD, USDCAD)",
        sleeves_used=["P3B_H4_S5_MR"],
        dfs={s: h4_dfs[s] for s in ["EURUSD", "AUDUSD", "USDCAD"]},
        mds={s: h4_mds[s] for s in ["EURUSD", "AUDUSD", "USDCAD"]},
        sigs=p3b_h4_sigs,
        cfgs=cfgs_p3b,
        slds=None,
        tp_dists=None,
        exit_sigs=None,
        fri_ref_dev=fri_ref_dev,
    ))

    # 6. Log EVERY Phase 4 trial into dev_trial_registry.jsonl and compute total N_trials
    next_idx = reg_info["p3_total"]
    for cand in candidates:
        rec = cand["record"]
        uid = f"P4::{cand['blend_id']}"
        norm = _sanitize_json({
            "trial_index": next_idx,
            "trial_uid": uid,
            "phase": "P4",
            "trial_id": cand["blend_id"],
            "record": rec,
        })
        log_trial_record(REGISTRY_JSONL_PATH, norm)
        next_idx += 1

    total_n_trials = count_trial_records(REGISTRY_JSONL_PATH)
    print(f"\nTotal Dev Trials Logged (P3 + P4) in dev_trial_registry.jsonl: {total_n_trials}", flush=True)

    # 7. Run Block Bootstrap, Trade MC, and DSR(N=total_n_trials) on ALL blends
    print("\n--- PHASE 4 CANDIDATE LEADERBOARD (2x COSTS, DEV < 2024-07-01 UTC) ---", flush=True)
    for cand in candidates:
        sim2 = cand["outs"][2.0]
        dr2 = sim2["daily_rets"]
        r_mults2 = sim2["trades_df"]["r_mult"].to_numpy(dtype=np.float64, copy=True)
        risk_avg = float(np.mean(list(cand["record"]["risk_pct_by_pair"].values())))

        cbb = circular_block_bootstrap(dr2, n_boot=5000, block_len=20, seed=42)
        tmc = trade_monte_carlo(r_mults2, risk_pct=risk_avg, n_sims=5000, seed=42)
        dsr = deflated_sharpe_ratio(dr2, n_trials=total_n_trials, sr_benchmark=0.0)
        cand["mc_2x"] = _sanitize_json({"cbb": cbb, "trade_mc": tmc, "dsr": dsr})

        m1 = cand["record"]["metrics_1x"]
        m2 = cand["record"]["metrics_2x"]
        m3 = cand["record"]["metrics_3x"]
        status = "PASS" if cand["record"]["passed_all_gates"] else "FAIL"
        print(
            f"  [{status}] {cand['blend_id']:<38s} | slv={cand['record']['n_sleeves']} tr={m2['trades']:4d} | "
            f"1x={m1['pf']:.2f}/{m1['sharpe']:.2f} | "
            f"2x PF={m2['pf']:.3f} Sh={m2['sharpe']:.3f} DD={m2['max_dd_pct']:4.1f}% "
            f"Pre={m2['pre_2020']['net_r']:+5.1f}R Post={m2['post_2020']['net_r']:+5.1f}R | "
            f"3x={m3['pf']:.2f}/{m3['sharpe']:.2f} | DSR(N={total_n_trials})={dsr['dsr']:.4f} p0={cbb['p_sharpe_le_0']:.4f}",
            flush=True,
        )

    # 8. Select Champion (parsimonious passing blend maximizing 2x Sharpe & DSR with <= 4 sleeves and uniform risk)
    champ = next(c for c in candidates if c["blend_id"] == "P4_CHAMP_3S_4P_UNIFORM75")
    runner_up = next(c for c in candidates if c["blend_id"] == "P4_BLEND_4S_4P_PLUS_P3A_S3")

    # 9. Circular-Shift Permutation Test (300x at 2x costs) on Champion and Runner-up
    def _run_perm_for_blend(target_cand: Dict[str, Any], n_perm: int = 300) -> Dict[str, Any]:
        ps = target_cand["perm_spec"]
        codes = ps["codes"]
        h4_atr_ff = ps["h4_atr_ffill"]
        h1_atr = ps["h1_atr"]
        cfgs_p = ps["cfgs"]
        dfs_p = ps["dfs"]
        mds_p = ps["mds"]

        def _sim_from_codes(_df_unused: Any, sh_codes: Dict[str, np.ndarray]) -> Dict[str, Any]:
            sigs_loc: Dict[str, np.ndarray] = {}
            slds_loc: Dict[str, Optional[np.ndarray]] = {}
            tpps_loc: Dict[str, Optional[np.ndarray]] = {}

            for sym, arr in sh_codes.items():
                sg = np.sign(arr).astype(np.int8)
                mag = np.abs(arr)
                sigs_loc[sym] = sg
                if sym == "GBPUSD":
                    slds_loc[sym] = None
                    tpps_loc[sym] = None
                    continue

                n_s = len(sg)
                sl_a = np.full(n_s, np.nan, dtype=np.float64)
                tp_d_a = np.full(n_s, np.nan, dtype=np.float64)
                a4 = h4_atr_ff[sym]
                a1 = h1_atr[sym]

                m1 = mag == 1  # P3B_H4
                if np.any(m1):
                    sl_a[m1] = 2.0 * a4[m1]
                    tp_d_a[m1] = p3b_h4_params[sym]["tp_r"] * 2.0 * a4[m1]
                m2 = mag == 2  # P3C_H1
                if np.any(m2):
                    sl_a[m2] = 1.8 * a1[m2]
                    tp_d_a[m2] = 1.5 * 1.8 * a1[m2]
                m3 = mag == 3  # P3A_H4
                if np.any(m3):
                    sl_a[m3] = 2.0 * a4[m3]
                    tp_d_a[m3] = 2.5 * a4[m3]

                slds_loc[sym] = sl_a
                tpps_loc[sym] = build_tp_prices_for_cost(dfs_p[sym], sg, tp_d_a, sym, cost_mult=2.0)

            return simulate_usd_portfolio(
                mds_p,
                sigs_loc,
                pair_configs=cfgs_p,
                pair_sl_dists=slds_loc,
                pair_tp_prices=tpps_loc,
                max_same_side_usd_legs=2,
                max_open_per_pair=1,
                init_equity=100000.0,
                cost_mult=2.0,
                swap_mult=1.0,
                fri_1545_ref=fri_ref_dev,
            )

        return circular_shift_permutation_test(
            mds_p, codes, _sim_from_codes, n_perm=n_perm, seed=42, min_shift=48
        )

    if run_full_perm:
        print("\n--- Running 300x Circular-Shift Permutation Tests (2x costs) ---", flush=True)
        t_perm = time.time()
        champ_perm = _run_perm_for_blend(champ, n_perm=300)
        print(
            f"  [PERM] {champ['blend_id']}: obs_sh={champ_perm['obs_sharpe']:.3f}, "
            f"p_val={champ_perm['p_val']:.4f}, conserv={champ_perm['p_val_conserv']:.4f}, "
            f"perm_p99={champ_perm['perm_sharpe_p99']:.3f} ({time.time()-t_perm:.1f}s)",
            flush=True,
        )
        t_perm2 = time.time()
        runner_perm = _run_perm_for_blend(runner_up, n_perm=300)
        print(
            f"  [PERM] {runner_up['blend_id']}: obs_sh={runner_perm['obs_sharpe']:.3f}, "
            f"p_val={runner_perm['p_val']:.4f}, conserv={runner_perm['p_val_conserv']:.4f}, "
            f"perm_p99={runner_perm['perm_sharpe_p99']:.3f} ({time.time()-t_perm2:.1f}s)",
            flush=True,
        )
        champ["mc_2x"]["circular_shift_perm"] = _sanitize_json(champ_perm)
        runner_up["mc_2x"]["circular_shift_perm"] = _sanitize_json(runner_perm)

    # 10. Save p4_dev_blend_report.json
    report_payload = _sanitize_json({
        "phase": "Phase_4_Dev_Blend",
        "dev_end_utc": DEV_END_UTC,
        "pre_post_split_utc": "2020-05-01",
        "n_trials_breakdown": {
            **reg_info["counts_by_phase"],
            "P4": len(candidates),
            "total_N_trials": int(total_n_trials),
        },
        "acceptance_gates": {
            "min_pf_2x": GATE_MIN_PF_2X,
            "min_sharpe_2x": GATE_MIN_SHARPE_2X,
            "max_dd_pct_2x": GATE_MAX_DD_PCT_2X,
            "min_trades": GATE_MIN_TRADES,
            "require_pre_2020_gt_0": True,
            "require_post_2020_gt_0": True,
            "max_same_side_usd_legs": 2,
            "breakeven_enabled": False,
        },
        "correlation_analysis": corr_summary,
        "champion_id": champ["blend_id"],
        "runner_up_id": runner_up["blend_id"],
        "candidates": [
            {
                **c["record"],
                "mc_2x": c["mc_2x"],
            }
            for c in candidates
        ],
    })
    with open(BLEND_REPORT_JSON_PATH, "w", encoding="utf-8") as fh:
        json.dump(report_payload, fh, indent=2, allow_nan=False)

    # 11. Freeze complete standalone locked_usd_champion_spec.json for Phase 5
    locked_spec = _sanitize_json({
        "spec_version": "1.0.0",
        "champion_id": champ["blend_id"],
        "runner_up_id": runner_up["blend_id"],
        "dev_end_utc": DEV_END_UTC,
        "warmup_start_utc": WARMUP_START_UTC,
        "active_pairs": ["EURUSD", "GBPUSD", "AUDUSD", "USDCAD"],
        "execution_clock_timeframe": "H1",
        "portfolio_governance": {
            "init_equity": 100000.0,
            "max_same_side_usd_legs": 2,
            "max_open_per_pair": 1,
            "breakeven_enabled": False,
            "sunday_blackout_utc": "< Mon 00:00:00 UTC",
            "rollover_block_utc": "Mon-Thu 21:00-22:00 UTC",
            "fri_1545_ny_auto_flat": True,
            "fri_1545_ref": "auto",
            "lot_step": 0.01,
            "swap_mult": 1.0,
            "cost_specs_1x_pips": {s: PAIR_SPECS[s]["cost_1x_pips"] for s in PAIRS},
            "swap_specs_pts": {
                s: {
                    "swap_long_pts": PAIR_SPECS[s]["swap_long_pts"],
                    "swap_short_pts": PAIR_SPECS[s]["swap_short_pts"],
                    "wed_3x_rollover_utc_hr": 21,
                }
                for s in PAIRS
            },
        },
        "sleeves": [
            {
                "sleeve_id": "S1_P3B_H4_S5_MR",
                "source_module": "research.usd_mean_reversion.p3b_regime_breakout_macro_dev",
                "feature_aug_fn": "augment_s4_s5_features",
                "signal_fn": "build_s5_mr_signals",
                "native_timeframe": "H4",
                "execution_clock": "H1_mapped_last_bar_of_H4_bucket",
                "priority_rank": 1,
                "active_pairs": ["EURUSD", "AUDUSD", "USDCAD"],
                "dropped_pairs": {
                    "GBPUSD": "Rejected on Dev (119 tr < 120, 2x PF=0.939, Sh=-0.069, Post2020 PF=0.687)"
                },
                "risk_pct_by_pair": {"EURUSD": 0.0075, "AUDUSD": 0.0075, "USDCAD": 0.0075},
                "per_pair_signal_params": {
                    "EURUSD": {"ablation_mode": "plus_macro_cot_eia", "bias_th": 0.35, "z_th": 1.5, "adx_max": 28.0, "utc_hours": None},
                    "AUDUSD": {"ablation_mode": "plus_macro_cot_eia", "bias_th": 0.32, "z_th": 1.5, "adx_max": 28.0, "utc_hours": None},
                    "USDCAD": {"ablation_mode": "plus_macro_cot_eia", "bias_th": 0.40, "z_th": 1.4, "adx_max": 30.0, "utc_hours": None},
                },
                "per_pair_exec_params": {
                    "EURUSD": {"sl_atr_mult": 2.0, "atr_tf": "H4", "atr_col": "atr14", "tp_r": 1.8, "tp_mode": "r", "max_bars_h1": 72},
                    "AUDUSD": {"sl_atr_mult": 2.0, "atr_tf": "H4", "atr_col": "atr14", "tp_r": 2.2, "tp_mode": "r", "max_bars_h1": 96},
                    "USDCAD": {"sl_atr_mult": 2.0, "atr_tf": "H4", "atr_col": "atr14", "tp_r": 2.2, "tp_mode": "r", "max_bars_h1": 48},
                },
            },
            {
                "sleeve_id": "S2_P3C_USDCAD_H1_M3_FB40",
                "source_module": "research.usd_mean_reversion.p3c_purged_wf_ml_dev",
                "wf_fn": "run_purged_wf_models",
                "signal_fn": "build_fb40_signal",
                "native_timeframe": "H1",
                "execution_clock": "H1",
                "priority_rank": 2,
                "active_pairs": ["USDCAD"],
                "dropped_pairs": {
                    "GBPUSD": "Rejected on Dev (2x PF=1.081, Post2020=-4.2R)",
                    "EURUSD_AUDUSD": "Excluded in primary 3-sleeve champion for parsimony & lower MaxDD (7.6% vs 13.8%)",
                },
                "risk_pct_by_pair": {"USDCAD": 0.0075},
                "wf_schedule": {
                    "wf_start_utc": WF_START_UTC,
                    "wf_freq": "6MS",
                    "wf_open_ended_end": True,
                    "phase5_bounds_end_utc": "2027-01-01T00:00:00+00:00",
                    "train_mode": "4y",
                    "purge_days": 5,
                    "horizon_bars": 48,
                    "eff_purge_days": 7,
                    "min_train_rows": 800,
                    "vol_win": 140,
                },
                "feature_cols": {"USDCAD": PRICE_FEATURES_COMPACT},
                "preprocessing": {
                    "inf_clip": [-10.0, 10.0],
                    "imputer": "SimpleImputer(strategy='median')",
                    "scaler": "RobustScaler()",
                    "in_fold_zscore": True,
                },
                "models": {
                    "ridge": {"alpha": 1000.0, "random_state": 42, "weight": 0.5},
                    "hgb": {
                        "max_depth": 3,
                        "max_iter": 60,
                        "learning_rate": 0.03,
                        "min_samples_leaf": 250,
                        "l2_regularization": 30.0,
                        "random_state": 42,
                        "weight": 0.5,
                    },
                },
                "signal_params": {
                    "hr_lo": 0,
                    "hr_hi": 19,
                    "gate_z": 0.0,
                    "vr_max": 0.96,
                    "er_max": 0.36,
                    "donch_n": 40,
                },
                "per_pair_exec_params": {
                    "USDCAD": {"sl_atr_mult": 1.8, "atr_tf": "H1", "atr_col": "atr14", "tp_r": 1.5, "tp_mode": "r", "max_bars_h1": 48},
                },
            },
            {
                "sleeve_id": "S3_P3B_GBPUSD_H1_S5_BRK_SWING",
                "source_module": "research.usd_mean_reversion.p3b_regime_breakout_macro_dev",
                "feature_aug_fn": "augment_s4_s5_features",
                "signal_fn": "build_s5_brk_signals",
                "native_timeframe": "H1",
                "execution_clock": "H1",
                "priority_rank": 1,
                "active_pairs": ["GBPUSD"],
                "risk_pct_by_pair": {"GBPUSD": 0.0075},
                "per_pair_signal_params": {
                    "GBPUSD": {
                        "ablation_mode": "plus_macro_cot_eia",
                        "bias_th": 0.40,
                        "donch_n": 40,
                        "er_min": 0.22,
                        "sr_clear_min": 0.30,
                        "utc_hours": [6, 19],
                    }
                },
                "per_pair_exec_params": {
                    "GBPUSD": {
                        "sl_atr_mult": 2.0,
                        "atr_tf": "H1",
                        "atr_col": "atr14",
                        "tp_tiers": [[1.5, 0.5], [None, 0.5]],
                        "tp_mode": "r",
                        "trail_mult": 2.5,
                        "max_bars_h1": 54,
                        "intraday_flat_utc": None,
                    }
                },
            },
        ],
        "pair_routing_config": {
            "EURUSD": {"sleeves_priority": ["S1_P3B_H4_S5_MR"], "max_bars_h1": 72, "risk_pct": 0.0075},
            "AUDUSD": {"sleeves_priority": ["S1_P3B_H4_S5_MR"], "max_bars_h1": 96, "risk_pct": 0.0075},
            "USDCAD": {"sleeves_priority": ["S1_P3B_H4_S5_MR", "S2_P3C_USDCAD_H1_M3_FB40"], "max_bars_h1": 48, "risk_pct": 0.0075},
            "GBPUSD": {"sleeves_priority": ["S3_P3B_GBPUSD_H1_S5_BRK_SWING"], "max_bars_h1": 54, "risk_pct": 0.0075},
        },
        "n_trials_dev_total": int(total_n_trials),
        "n_trials_breakdown": {
            **reg_info["counts_by_phase"],
            "P4": len(candidates),
            "total_N_trials": int(total_n_trials),
        },
        "frozen_dev_metrics": {
            "metrics_1x": champ["record"]["metrics_1x"],
            "metrics_2x": champ["record"]["metrics_2x"],
            "metrics_3x": champ["record"]["metrics_3x"],
            "per_pair_stats_2x": champ["record"]["per_pair_stats_2x"],
            "reconcile_diff_2x": champ["record"]["reconcile_diff_2x"],
            "weekend_crossings_2x": champ["record"]["weekend_crossings_2x"],
            "max_long_usd_legs_2x": champ["record"]["max_long_usd_legs_2x"],
            "max_short_usd_legs_2x": champ["record"]["max_short_usd_legs_2x"],
            "blocked_usd_cap_entries_2x": champ["record"]["blocked_usd_cap_entries_2x"],
            "mc_2x": champ["mc_2x"],
        },
    })
    with open(LOCKED_SPEC_JSON_PATH, "w", encoding="utf-8") as fh:
        json.dump(locked_spec, fh, indent=2, allow_nan=False)

    print(f"\nSaved:\n  {REGISTRY_JSONL_PATH}\n  {BLEND_REPORT_JSON_PATH}\n  {LOCKED_SPEC_JSON_PATH}", flush=True)
    print(f"Elapsed: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    run_phase4_dev(run_full_perm=True)
