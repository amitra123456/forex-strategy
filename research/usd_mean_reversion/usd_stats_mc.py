r"""
Adversarial Statistical & Monte Carlo Verification Suite
======================================================
Implements rigorous out-of-sample, non-normality, multiple-testing, and
path-dependency diagnostics for the USD Mean-Reversion research pipeline:

  1. `circular_block_bootstrap(daily_rets, n_boot=5000, block_len=20, seed=42)`
     Politis & Romano (1992) circular block bootstrap yielding 5th/50th/95th
     percentile Sharpe & CAGR, MaxDD quantiles, and `p_sharpe_le_0`.
  2. `trade_monte_carlo(r_mults, risk_pct=0.0075, n_sims=5000, seed=42)`
     Compounded trade-level Monte Carlo running BOTH:
       - `bootstrap` (with replacement)
       - `permutation` (order-shuffling without replacement)
     Reporting 95th/99th pct MaxDD, `P(MaxDD > 20%)`, and 95% CI on NetR & PF.
  3. `deflated_sharpe_ratio(daily_rets, n_trials, ...)`
     Exact Bailey & López de Prado (2014) Deflated Sharpe Ratio (DSR)
     incorporating sample skewness, excess kurtosis, sample length `T`, and `n_trials`.
  4. `circular_shift_permutation_test(df, signals, sim_fn, n_perm=2000, seed=42)`
     Circularly shifts signal array(s) vs market bars (preserving exact signal
     autocorrelation and trade frequency) to compute `p_val = P(Sh_perm >= Sh_obs)`.
  5. `log_trial_record(jsonl_path, record)`
     Thread- and process-safe JSONL trial logger enforcing `allow_nan=False`.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
from scipy import stats

EULER_MASCHERONI = 0.5772156649015329
_THREAD_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS: Dict[str, threading.Lock] = {}


def _clean_1d_float_array(arr: Any, name: str = "array") -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64).ravel()
    a = a[np.isfinite(a)]
    if len(a) == 0:
        raise ValueError(f"{name} contains no finite observations.")
    return a


def _get_path_lock(path: Path) -> threading.Lock:
    key = str(path.resolve())
    with _THREAD_LOCKS_GUARD:
        lk = _THREAD_LOCKS.get(key)
        if lk is None:
            lk = threading.Lock()
            _THREAD_LOCKS[key] = lk
        return lk


# ---------------------------------------------------------------------------
# 1. Circular Block Bootstrap (Politis & Romano 1992)
# ---------------------------------------------------------------------------

def circular_block_bootstrap(
    daily_rets: Union[np.ndarray, pd.Series, Sequence[float]],
    n_boot: int = 5000,
    block_len: int = 20,
    seed: int = 42,
    ann_factor: float = 252.0,
) -> Dict[str, Any]:
    """
    Circular block bootstrap on daily simple returns.
    Returns 5th/50th/95th percentile annualized Sharpe & CAGR (%), MaxDD quantiles,
    and `p_sharpe_le_0 = P(Sharpe <= 0)`.
    """
    if n_boot <= 0 or block_len <= 0:
        raise ValueError("n_boot and block_len must be > 0.")

    r = _clean_1d_float_array(daily_rets, name="daily_rets")
    T = len(r)
    if T < 2:
        raise ValueError(f"Need at least 2 observations for bootstrap, got {T}.")

    eff_block = min(int(block_len), T)
    n_blocks = int(math.ceil(T / float(eff_block)))
    # Circularly wrap so every start index [0, T) yields a valid contiguous block
    r_circ = np.concatenate([r, r[: eff_block - 1]])
    offsets = np.arange(eff_block, dtype=np.int64)[None, None, :]

    rng = np.random.default_rng(int(seed))
    boot_sharpes = np.empty(int(n_boot), dtype=np.float64)
    boot_cagrs = np.empty(int(n_boot), dtype=np.float64)
    boot_maxdds = np.empty(int(n_boot), dtype=np.float64)

    batch_size = 500
    sqrt_ann = math.sqrt(float(ann_factor))
    done = 0
    while done < n_boot:
        b = min(batch_size, n_boot - done)
        starts = rng.integers(0, T, size=(b, n_blocks), dtype=np.int64)
        idx = (starts[:, :, None] + offsets).reshape(b, n_blocks * eff_block)[:, :T]
        paths = r_circ[idx]  # (b, T)

        means = np.mean(paths, axis=1)
        stds = np.std(paths, axis=1, ddof=1)
        sh = np.where(stds > 1e-12, (means / np.maximum(stds, 1e-12)) * sqrt_ann, 0.0)

        log_rets = np.log1p(np.clip(paths, -0.999999, None))
        ann_log = np.sum(log_rets, axis=1) * (float(ann_factor) / float(T))
        cagr = (np.exp(np.clip(ann_log, -20.0, 20.0)) - 1.0) * 100.0

        eq_paths = np.exp(np.cumsum(log_rets, axis=1))
        eq_with_init = np.concatenate([np.ones((b, 1), dtype=np.float64), eq_paths], axis=1)
        peaks = np.maximum.accumulate(eq_with_init, axis=1)
        dds = (peaks - eq_with_init) / np.maximum(peaks, 1e-12) * 100.0
        max_dd = np.max(dds, axis=1)

        boot_sharpes[done : done + b] = sh
        boot_cagrs[done : done + b] = cagr
        boot_maxdds[done : done + b] = max_dd
        done += b

    sh_p05, sh_p50, sh_p95 = [float(x) for x in np.percentile(boot_sharpes, [5.0, 50.0, 95.0])]
    cg_p05, cg_p50, cg_p95 = [float(x) for x in np.percentile(boot_cagrs, [5.0, 50.0, 95.0])]
    dd_p50, dd_p95, dd_p99 = [float(x) for x in np.percentile(boot_maxdds, [50.0, 95.0, 99.0])]

    obs_sd = float(np.std(r, ddof=1))
    obs_sharpe = float((np.mean(r) / obs_sd) * sqrt_ann) if obs_sd > 1e-12 else 0.0
    obs_log = float(np.sum(np.log1p(np.clip(r, -0.999999, None))) * (float(ann_factor) / float(T)))
    obs_cagr = float((math.exp(max(min(obs_log, 20.0), -20.0)) - 1.0) * 100.0)

    return {
        "n_obs": int(T),
        "n_boot": int(n_boot),
        "block_len": int(eff_block),
        "seed": int(seed),
        "obs_sharpe": obs_sharpe,
        "obs_cagr_pct": obs_cagr,
        "sharpe_p05": sh_p05,
        "sharpe_p50": sh_p50,
        "sharpe_p95": sh_p95,
        "sharpe_mean": float(np.mean(boot_sharpes)),
        "cagr_pct_p05": cg_p05,
        "cagr_pct_p50": cg_p50,
        "cagr_pct_p95": cg_p95,
        "cagr_pct_mean": float(np.mean(boot_cagrs)),
        "max_dd_pct_p50": dd_p50,
        "max_dd_pct_p95": dd_p95,
        "max_dd_pct_p99": dd_p99,
        "p_sharpe_le_0": float(np.mean(boot_sharpes <= 0.0)),
    }


# ---------------------------------------------------------------------------
# 2. Trade Monte Carlo (Bootstrap With Replacement + Order Permutation)
# ---------------------------------------------------------------------------

def _eval_trade_paths(r_mat: np.ndarray, risk_pct: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Computes (max_dd_pct, net_r, pf, total_ret_pct) per row of `r_mat` (n_paths x n_trades)."""
    b, n = r_mat.shape
    step_rets = np.clip(r_mat * float(risk_pct), -0.999999, None)
    eq = np.cumprod(1.0 + step_rets, axis=1)
    eq_full = np.concatenate([np.ones((b, 1), dtype=np.float64), eq], axis=1)
    peaks = np.maximum.accumulate(eq_full, axis=1)
    max_dd_pct = np.max((peaks - eq_full) / np.maximum(peaks, 1e-12), axis=1) * 100.0
    net_r = np.sum(r_mat, axis=1)
    gp = np.sum(np.where(r_mat > 0.0, r_mat, 0.0), axis=1)
    gl = np.sum(np.where(r_mat < 0.0, -r_mat, 0.0), axis=1)
    pf = np.where(gl <= 1e-12, np.where(gp > 1e-12, 999.0, 0.0), gp / np.maximum(gl, 1e-12))
    total_ret_pct = (eq[:, -1] - 1.0) * 100.0
    return max_dd_pct, net_r, pf, total_ret_pct


def trade_monte_carlo(
    r_mults: Union[np.ndarray, pd.Series, Sequence[float]],
    risk_pct: float = 0.0075,
    n_sims: int = 5000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Compounded trade-level Monte Carlo simulator running BOTH:
      1. `bootstrap`: sampling N trades WITH replacement.
      2. `permutation`: shuffling the realized N trades WITHOUT replacement.
    Reports 95th/99th pct MaxDD, `P(MaxDD > 20%)`, and 95% CI on NetR & PF.
    """
    if risk_pct <= 0.0 or n_sims <= 0:
        raise ValueError("risk_pct and n_sims must be > 0.")

    r = _clean_1d_float_array(r_mults, name="r_mults")
    n = len(r)
    rng = np.random.default_rng(int(seed))

    boot_dd = np.empty(int(n_sims), dtype=np.float64)
    boot_netr = np.empty(int(n_sims), dtype=np.float64)
    boot_pf = np.empty(int(n_sims), dtype=np.float64)
    boot_ret = np.empty(int(n_sims), dtype=np.float64)

    perm_dd = np.empty(int(n_sims), dtype=np.float64)
    perm_netr = np.empty(int(n_sims), dtype=np.float64)
    perm_pf = np.empty(int(n_sims), dtype=np.float64)
    perm_ret = np.empty(int(n_sims), dtype=np.float64)

    batch_size = 500
    done = 0
    while done < n_sims:
        b = min(batch_size, n_sims - done)
        # Bootstrap with replacement
        idx_b = rng.integers(0, n, size=(b, n), dtype=np.int64)
        dd_b, nr_b, pf_b, ret_b = _eval_trade_paths(r[idx_b], risk_pct)
        boot_dd[done : done + b] = dd_b
        boot_netr[done : done + b] = nr_b
        boot_pf[done : done + b] = pf_b
        boot_ret[done : done + b] = ret_b

        # Order permutation without replacement
        idx_p = np.argsort(rng.random((b, n)), axis=1)
        dd_p, nr_p, pf_p, ret_p = _eval_trade_paths(r[idx_p], risk_pct)
        perm_dd[done : done + b] = dd_p
        perm_netr[done : done + b] = nr_p
        perm_pf[done : done + b] = pf_p
        perm_ret[done : done + b] = ret_p
        done += b

    b_dd_50, b_dd_95, b_dd_99 = [float(x) for x in np.percentile(boot_dd, [50.0, 95.0, 99.0])]
    b_nr_lo, b_nr_50, b_nr_hi = [float(x) for x in np.percentile(boot_netr, [2.5, 50.0, 97.5])]
    b_pf_lo, b_pf_50, b_pf_hi = [float(x) for x in np.percentile(boot_pf, [2.5, 50.0, 97.5])]

    p_dd_50, p_dd_95, p_dd_99 = [float(x) for x in np.percentile(perm_dd, [50.0, 95.0, 99.0])]
    obs_dd, obs_nr, obs_pf, obs_ret = _eval_trade_paths(r[None, :], risk_pct)

    return {
        "n_trades": int(n),
        "risk_pct": float(risk_pct),
        "n_sims": int(n_sims),
        "seed": int(seed),
        "obs_net_r": float(obs_nr[0]),
        "obs_pf": float(obs_pf[0]),
        "obs_max_dd_pct": float(obs_dd[0]),
        "obs_total_ret_pct": float(obs_ret[0]),
        "bootstrap": {
            "max_dd_pct_p50": b_dd_50,
            "max_dd_pct_p95": b_dd_95,
            "max_dd_pct_p99": b_dd_99,
            "p_max_dd_gt_20": float(np.mean(boot_dd > 20.0)),
            "net_r_p025": b_nr_lo,
            "net_r_p50": b_nr_50,
            "net_r_p975": b_nr_hi,
            "net_r_ci95": [b_nr_lo, b_nr_hi],
            "pf_p025": b_pf_lo,
            "pf_p50": b_pf_50,
            "pf_p975": b_pf_hi,
            "pf_ci95": [b_pf_lo, b_pf_hi],
            "p_net_r_le_0": float(np.mean(boot_netr <= 0.0)),
            "ret_pct_p50": float(np.median(boot_ret)),
        },
        "permutation": {
            "max_dd_pct_p50": p_dd_50,
            "max_dd_pct_p95": p_dd_95,
            "max_dd_pct_p99": p_dd_99,
            "p_max_dd_gt_20": float(np.mean(perm_dd > 20.0)),
            "net_r": float(perm_netr[0]),
            "pf": float(perm_pf[0]),
            "ret_pct_p50": float(np.median(perm_ret)),
        },
    }


# ---------------------------------------------------------------------------
# 3. Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR)
# ---------------------------------------------------------------------------

def deflated_sharpe_ratio(
    daily_rets: Union[np.ndarray, pd.Series, Sequence[float]],
    n_trials: int,
    *,
    sr_benchmark: float = 0.0,
    var_trials_sr: Optional[float] = None,
    ann_factor: float = 252.0,
) -> Dict[str, Any]:
    """
    Exact Bailey & López de Prado (2014) Deflated Sharpe Ratio (DSR):
      - Adjusts non-annualized Sharpe ratio SR_hat for sample skewness `gamma_3`,
        raw Pearson kurtosis `gamma_4 = excess_kurtosis + 3`, sample length `T`,
        and selection bias across `n_trials` independent strategy trials.
      - Uses False Discovery / Extreme-Value bound:
          E[max_N Z] = (1 - gamma_EM) * Phi^-1(1 - 1/N) + gamma_EM * Phi^-1(1 - 1/(N*e))
          SR_0 = sr_benchmark + sigma_trial * E[max_N Z]
          Z_DSR = (SR_hat - SR_0) * sqrt(T - 1) / sqrt(1 - gamma_3 * SR_hat + ((gamma_4 - 1) / 4) * SR_hat^2)
          DSR = Phi(Z_DSR)
    """
    n_tr = int(n_trials)
    if n_tr < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}")

    r = _clean_1d_float_array(daily_rets, name="daily_rets")
    T = len(r)
    if T < 3:
        raise ValueError(f"Need at least 3 observations for DSR moments, got {T}.")

    mean_r = float(np.mean(r))
    sd_r = float(np.std(r, ddof=1))
    sqrt_ann = math.sqrt(float(ann_factor))

    if sd_r <= 1e-12:
        return {
            "dsr": 0.0,
            "psr": 0.0,
            "z_dsr": -10.0,
            "z_psr": -10.0,
            "sr_daily": 0.0,
            "sr_ann": 0.0,
            "sr0_daily": float(sr_benchmark),
            "sr0_ann": float(sr_benchmark) * sqrt_ann,
            "skewness": 0.0,
            "excess_kurtosis": 0.0,
            "kurtosis_total": 3.0,
            "n_obs": int(T),
            "n_trials": n_tr,
        }

    sr_daily = mean_r / sd_r
    sr_ann = sr_daily * sqrt_ann
    skew = float(stats.skew(r, bias=False))
    ex_kurt = float(stats.kurtosis(r, fisher=True, bias=False))
    if not math.isfinite(skew):
        skew = 0.0
    if not math.isfinite(ex_kurt):
        ex_kurt = 0.0
    kurt_total = ex_kurt + 3.0

    # Variance scaling factor: 1 - skew * SR + ((kurt_total - 1) / 4) * SR^2
    var_factor = 1.0 - skew * sr_daily + ((kurt_total - 1.0) / 4.0) * (sr_daily ** 2)
    denom = math.sqrt(max(var_factor, 1e-12))

    # Probabilistic Sharpe Ratio against sr_benchmark (N = 1)
    z_psr = ((sr_daily - float(sr_benchmark)) * math.sqrt(float(T - 1))) / denom
    psr = float(stats.norm.cdf(z_psr))

    # Expected maximum Z across N independent trials
    if n_tr == 1:
        e_max_z = 0.0
    else:
        p1 = 1.0 - 1.0 / float(n_tr)
        p2 = 1.0 - 1.0 / (float(n_tr) * math.e)
        z1 = float(stats.norm.ppf(min(max(p1, 1e-12), 1.0 - 1e-12)))
        z2 = float(stats.norm.ppf(min(max(p2, 1e-12), 1.0 - 1e-12)))
        e_max_z = (1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2

    if var_trials_sr is not None:
        sigma_trial = math.sqrt(max(float(var_trials_sr), 0.0))
    else:
        sigma_trial = 1.0 / math.sqrt(float(T - 1))

    sr0_daily = float(sr_benchmark) + sigma_trial * e_max_z
    z_dsr = ((sr_daily - sr0_daily) * math.sqrt(float(T - 1))) / denom
    dsr = float(stats.norm.cdf(z_dsr))

    return {
        "dsr": dsr,
        "psr": psr,
        "z_dsr": float(z_dsr),
        "z_psr": float(z_psr),
        "sr_daily": float(sr_daily),
        "sr_ann": float(sr_ann),
        "sr0_daily": float(sr0_daily),
        "sr0_ann": float(sr0_daily * sqrt_ann),
        "e_max_z": float(e_max_z),
        "skewness": float(skew),
        "excess_kurtosis": float(ex_kurt),
        "kurtosis_total": float(kurt_total),
        "n_obs": int(T),
        "n_trials": n_tr,
    }


# ---------------------------------------------------------------------------
# 4. Circular-Shift Permutation Test
# ---------------------------------------------------------------------------

def _extract_sharpe(sim_out: Any) -> float:
    if isinstance(sim_out, (int, float, np.floating, np.integer)):
        val = float(sim_out)
    elif isinstance(sim_out, dict):
        if "metrics" in sim_out and isinstance(sim_out["metrics"], dict) and "sharpe" in sim_out["metrics"]:
            val = float(sim_out["metrics"]["sharpe"])
        elif "sharpe" in sim_out:
            val = float(sim_out["sharpe"])
        else:
            raise ValueError(f"Cannot extract 'sharpe' from sim_fn dict keys: {list(sim_out.keys())}")
    else:
        raise TypeError(f"Unsupported sim_fn return type: {type(sim_out)}")
    return val if math.isfinite(val) else 0.0


def circular_shift_permutation_test(
    df: Any,
    signals: Union[np.ndarray, pd.Series, Sequence[int], Dict[str, Any]],
    sim_fn: Callable[[Any, Any], Any],
    n_perm: int = 2000,
    seed: int = 42,
    min_shift: int = 24,
) -> Dict[str, Any]:
    """
    Circularly shifts signal array(s) relative to market bars (`df`) while preserving
    exact signal autocorrelation, session periodicity, and trade counts, testing:
        `p_val = P(Sh_perm >= Sh_obs)`.
    Supports both single-pair (`signals` 1D array) and multi-pair (`signals` dict).
    """
    if n_perm <= 0:
        raise ValueError("n_perm must be > 0.")

    rng = np.random.default_rng(int(seed))
    obs_sharpe = _extract_sharpe(sim_fn(df, signals))

    is_dict = isinstance(signals, dict)
    if is_dict:
        sig_arrays: Dict[str, np.ndarray] = {k: np.asarray(v) for k, v in signals.items()}
    else:
        sig_arr = np.asarray(signals)

    perm_sharpes = np.empty(int(n_perm), dtype=np.float64)
    for i in range(int(n_perm)):
        if is_dict:
            shifted: Any = {}
            for k, arr in sig_arrays.items():
                nk = len(arr)
                lo_s = min(int(min_shift), max(1, nk // 4))
                hi_s = max(lo_s + 1, nk - lo_s)
                sh = int(rng.integers(lo_s, hi_s)) if nk > 2 else 1
                shifted[k] = np.roll(arr, sh)
        else:
            n = len(sig_arr)
            lo_s = min(int(min_shift), max(1, n // 4))
            hi_s = max(lo_s + 1, n - lo_s)
            sh = int(rng.integers(lo_s, hi_s)) if n > 2 else 1
            shifted = np.roll(sig_arr, sh)

        perm_sharpes[i] = _extract_sharpe(sim_fn(df, shifted))

    n_ge = int(np.sum(perm_sharpes >= obs_sharpe))
    p_val = float(n_ge / float(n_perm))
    p_val_conserv = float((n_ge + 1) / float(n_perm + 1))

    return {
        "obs_sharpe": float(obs_sharpe),
        "n_perm": int(n_perm),
        "seed": int(seed),
        "n_ge_obs": n_ge,
        "p_val": p_val,
        "p_val_conserv": p_val_conserv,
        "perm_sharpe_mean": float(np.mean(perm_sharpes)),
        "perm_sharpe_std": float(np.std(perm_sharpes, ddof=1)) if n_perm > 1 else 0.0,
        "perm_sharpe_p95": float(np.percentile(perm_sharpes, 95.0)),
        "perm_sharpe_p99": float(np.percentile(perm_sharpes, 99.0)),
        "perm_sharpe_max": float(np.max(perm_sharpes)),
    }


# ---------------------------------------------------------------------------
# 5. Thread/Process-Safe JSONL Trial Logger (`allow_nan=False`)
# ---------------------------------------------------------------------------

def _acquire_os_lock(lock_fh: Any, timeout_sec: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_sec
    if os.name == "nt":
        import msvcrt
        while True:
            try:
                lock_fh.seek(0)
                msvcrt.locking(lock_fh.fileno(), msvcrt.LK_NBLCK, 1)
                return
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Timed out acquiring Windows file lock for trial JSONL.")
                time.sleep(0.005)
    else:
        import fcntl
        while True:
            try:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Timed out acquiring POSIX flock for trial JSONL.")
                time.sleep(0.005)


def _release_os_lock(lock_fh: Any) -> None:
    if os.name == "nt":
        import msvcrt
        try:
            lock_fh.seek(0)
            msvcrt.locking(lock_fh.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
    else:
        import fcntl
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass


def log_trial_record(
    jsonl_path: Union[str, Path],
    record: Dict[str, Any],
    *,
    timeout_sec: float = 10.0,
) -> str:
    """
    Thread- and process-safe JSONL trial logger enforcing `allow_nan=False`.
    Validates strict finite JSON before acquiring lock, appends atomically, and fsyncs.
    """
    if not isinstance(record, dict):
        raise TypeError("record must be a dict.")
    # Strict finite validation BEFORE touching disk
    line = json.dumps(record, allow_nan=False, separators=(",", ":"))

    target = Path(jsonl_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lock_path = target.with_suffix(target.suffix + ".lock")
    t_lock = _get_path_lock(target)

    with t_lock:
        with open(lock_path, "a+b") as lock_fh:
            # Ensure at least 1 byte exists for Windows msvcrt byte-range locking
            lock_fh.seek(0, os.SEEK_END)
            if lock_fh.tell() == 0:
                lock_fh.write(b"\0")
                lock_fh.flush()
            _acquire_os_lock(lock_fh, timeout_sec=timeout_sec)
            try:
                with open(target, "a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())
            finally:
                _release_os_lock(lock_fh)
    return line


def read_trial_records(jsonl_path: Union[str, Path]) -> List[Dict[str, Any]]:
    """Reads all valid JSONL trial records from `jsonl_path`."""
    p = Path(jsonl_path)
    if not p.exists():
        return []
    out: List[Dict[str, Any]] = []
    with open(p, "r", encoding="utf-8") as fh:
        for raw in fh:
            s = raw.strip()
            if s:
                out.append(json.loads(s))
    return out


def count_trial_records(jsonl_path: Union[str, Path]) -> int:
    """Counts logged trial records in `jsonl_path`."""
    p = Path(jsonl_path)
    if not p.exists():
        return 0
    with open(p, "r", encoding="utf-8") as fh:
        return sum(1 for raw in fh if raw.strip())
