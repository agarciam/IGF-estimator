#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Minimal reproducible utilities for the Brown/empirical RMT factor-count experiment.

The code intentionally keeps the same core logic as the working notebooks/scripts:
column standardization, rolling windows, MP upper-edge count, Tracy-Widom count,
Onatski gap-ratio count, and the Global-auto sequential count.
"""

from __future__ import annotations

import hashlib
import json
import warnings
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# =============================================================================
# Configuration containers
# =============================================================================

@dataclass(frozen=True)
class BrownConfig:
    p: int = 417
    n: int = 4530
    K: int = 4
    b: float = 1.0
    var_b: float = 0.08
    var_f: float = 0.000158
    var_e: float = 0.0045
    seed: int = 123


@dataclass(frozen=True)
class WindowConfig:
    q: float = 0.5
    m: int = 185
    delta: int = 20
    p_i: Optional[int] = None
    k_max: int = 15
    onatski_kmax: int = 8
    pr_fraction_min: float = 0.30
    stop_tol: float = 0.00
    standardize: bool = True


# =============================================================================
# I/O and reproducibility helpers
# =============================================================================

def ensure_dirs(base_dir: str | Path) -> Dict[str, Path]:
    base = Path(base_dir)
    out = {
        "base": base,
        "tables": base / "tables",
        "figures": base / "figures",
        "logs": base / "logs",
    }
    for d in out.values():
        d.mkdir(parents=True, exist_ok=True)
    return out


def save_json(obj: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def sha256_file(path: str | Path) -> Optional[str]:
    path = Path(path)
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_table(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def critical_value_path(data_dir, name):
    local = Path(data_dir) / name
    return local if local.is_file() else Path(__file__).resolve().parent / "critical_values" / name


def load_critical_tables(data_dir: str | Path) -> Tuple[Optional[pd.DataFrame], Optional[np.ndarray]]:
    """Load data/tabla_onatski.csv and data/tabla_tracy_widom.csv."""
    data_dir = Path(data_dir)
    onatski_path = critical_value_path(data_dir, "tabla_onatski.csv")
    tw_path = critical_value_path(data_dir, "tabla_tracy_widom.csv")

    onatski_table = None
    tw_table = None

    if onatski_path.exists():
        onatski_table = pd.read_csv(onatski_path, sep=",", dtype=str, encoding="latin1", index_col=0)
    else:
        warnings.warn(f"Missing {onatski_path}. Onatski counts will be NaN.")

    if tw_path.exists():
        tw_table = pd.read_csv(tw_path, sep=r"\s+", header=None, dtype=float, encoding="latin1").values
    else:
        warnings.warn(f"Missing {tw_path}. Tracy-Widom counts will be NaN.")

    return onatski_table, tw_table


# =============================================================================
# Data generation and preprocessing
# =============================================================================

def preproceso(data: pd.DataFrame | np.ndarray, eps: float = 1e-12) -> pd.DataFrame | np.ndarray:
    """Column-wise demeaning and standardization, preserving DataFrame metadata."""
    if isinstance(data, pd.DataFrame):
        out = data.astype(float).copy()
        sd = out.std(axis=0, ddof=0).replace(0.0, np.nan)
        out = (out - out.mean(axis=0)) / sd
        return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    X = np.asarray(data, dtype=float)
    sd = X.std(axis=0, ddof=0, keepdims=True)
    sd = np.where(sd < eps, 1.0, sd)
    return (X - X.mean(axis=0, keepdims=True)) / sd


def imputation(
    close: pd.DataFrame | pd.Series,
    ratio: float = 5.0,
    max_price_filter: Optional[float] = 50000.0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Clean prices and compute log returns using the original missing-ratio rule."""
    if isinstance(close, pd.Series):
        close = close.to_frame(name=close.name or "price")
    if not isinstance(close, pd.DataFrame):
        raise TypeError("close must be a pandas DataFrame or Series.")

    df = close.copy().sort_index()
    n = len(df)
    keep_cols: List[str] = []

    for col in df.columns:
        x = pd.to_numeric(df[col], errors="coerce")
        missing_pct = 100.0 * x.isna().sum() / max(n, 1)
        max_ok = True if max_price_filter is None else np.nanmax(x.values.astype(float)) <= max_price_filter
        if missing_pct <= ratio and max_ok:
            keep_cols.append(col)

    prices = df[keep_cols].astype(float)
    prices = prices.interpolate(method="linear", limit_direction="both", axis=0)
    prices = prices.dropna(axis=1, how="any")

    returns = np.log(prices).diff().iloc[1:]
    returns = returns.replace([np.inf, -np.inf], np.nan)
    returns = returns.interpolate(method="linear", limit_direction="both", axis=0)
    returns = returns.dropna(axis=1, how="any")
    prices = prices[returns.columns]
    return prices, returns


def make_brown_returns(
    cfg: BrownConfig,
    index: Optional[pd.Index] = None,
    columns: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Brown-Harding K-factor synthetic returns: R = L F + E, returned as n x p."""
    rng = np.random.default_rng(cfg.seed)
    L = rng.normal(cfg.b, np.sqrt(cfg.var_b), size=(cfg.p, cfg.K))
    F = rng.normal(0.0, np.sqrt(cfg.var_f), size=(cfg.K, cfg.n))
    E = rng.normal(0.0, np.sqrt(cfg.var_e), size=(cfg.p, cfg.n))
    R = L @ F + E

    if index is None:
        index = pd.bdate_range("2005-01-03", periods=cfg.n)
    if columns is None:
        columns = [f"A{i + 1:04d}" for i in range(cfg.p)]

    return pd.DataFrame(R.T, index=index[: cfg.n], columns=list(columns)[: cfg.p])


SPIKE_CASES = ("extended", "localized", "noise")
PR_GRID = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40)
MODEL_CHOICES = ("all", "brown", "empirical", "spike")


def selected_modes(model, case="all"):
    spike = SPIKE_CASES if case == "all" else (case,)
    if model == "all":
        return ("brown", "empirical", *spike)
    return spike if model == "spike" else (model,)


def spike_support(case, p):
    return {"extended": p, "localized": max(2, round(0.1 * p)), "noise": 0}[case]


def spike_excess(cfg):
    # Match the Brown weak-spike excess measured in units of residual variance.
    return cfg.p * cfg.var_f * cfg.var_b / cfg.var_e


def make_spike_returns(cfg, case):
    support = spike_support(case, cfg.p)
    rng = np.random.default_rng(cfg.seed)
    noise = rng.standard_normal((cfg.p, cfg.n))
    factor = rng.standard_normal(cfg.n)
    if support:
        rho = spike_excess(cfg) / (support - 1)
        if not 0 < rho < 1:
            raise ValueError("The requested spike exceeds the admissible block correlation.")
        noise[:support] = np.sqrt(1 - rho) * noise[:support] + np.sqrt(rho) * factor
    return pd.DataFrame(noise.T, index=pd.bdate_range("2005-01-03", periods=cfg.n))


def load_empirical_returns(
    price_file: str | Path,
    start_date: str,
    end_date: str,
    missing_ratio_pct: float = 5.0,
) -> pd.DataFrame:
    price_file = Path(price_file)
    if not price_file.exists():
        raise FileNotFoundError(f"Empirical price file not found: {price_file}")
    close = pd.read_pickle(price_file)
    close_window = close.loc[start_date:end_date].copy()
    _, returns = imputation(close_window, ratio=missing_ratio_pct)
    return returns.loc[:end_date]


# =============================================================================
# Matrix and RMT helpers
# =============================================================================

def mp_edges(gamma: float, sigma2: float = 1.0) -> Tuple[float, float]:
    return sigma2 * (1.0 - np.sqrt(gamma)) ** 2, sigma2 * (1.0 + np.sqrt(gamma)) ** 2


def mp_positive_median(gamma: float, grid_size: int = 20000) -> float:
    a, b = mp_edges(gamma, sigma2=1.0)
    x = np.linspace(max(a, 1e-12), b, grid_size)
    pdf = np.sqrt(np.maximum((b - x) * (x - a), 0.0)) / (2.0 * np.pi * gamma * x)
    mass = np.trapezoid(pdf, x) if hasattr(np, "trapezoid") else np.trapz(pdf, x)
    cdf = np.cumsum((pdf[:-1] + pdf[1:]) * 0.5 * np.diff(x))
    cdf = np.concatenate([[0.0], cdf]) / max(mass, 1e-12)
    return float(x[min(np.searchsorted(cdf, 0.5), len(x) - 1)])


def estimate_sigma2_from_bulk(eigvals_desc: Sequence[float], gamma: float, discard_top: int = 0) -> float:
    eigvals = np.asarray(eigvals_desc, dtype=float)
    discard_top = min(max(int(discard_top), 0), max(len(eigvals) - 1, 0))
    bulk = eigvals[discard_top:]
    bulk = bulk[np.isfinite(bulk) & (bulk > 1e-12)]
    if bulk.size < 5:
        return float(max(np.nanmean(eigvals[discard_top:]), 1e-12))
    return float(max(np.median(bulk) / mp_positive_median(gamma), 1e-12))


def corr_from_data(X: np.ndarray, standardize: bool = True, eps: float = 1e-12) -> np.ndarray:
    """Correlation-like matrix from X with shape p x n."""
    X = np.asarray(X, dtype=float)
    X = X - X.mean(axis=1, keepdims=True)
    if standardize:
        sd = X.std(axis=1, ddof=0, keepdims=True)
        X = X / np.where(sd < eps, 1.0, sd)
    return (X @ X.T) / X.shape[1]


def prepare_window_matrix(
    data_window: pd.DataFrame | np.ndarray,
    standardize: bool = True,
    eps: float = 1e-12,
) -> Tuple[pd.DataFrame | np.ndarray, np.ndarray]:
    """Return the processed data and the matrix used by the detectors.

    This helper preserves the original behavior when ``standardize=True``:
    first call ``preproceso`` and then use ``DataFrame.corr()``.  Setting
    ``standardize=False`` is optional and produces the centered covariance
    matrix, but the default remains the correlation-based original pipeline.
    """
    if standardize:
        W = preproceso(data_window, eps=eps)
        if isinstance(W, pd.DataFrame):
            S = W.corr().values
        else:
            S = corr_from_data(np.asarray(W, dtype=float).T, standardize=True, eps=eps)
        return W, S

    if isinstance(data_window, pd.DataFrame):
        W = data_window.astype(float).copy()
        W = W - W.mean(axis=0)
        W = W.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        X = W.values
        S = (X.T @ X) / X.shape[0]
        return W, S

    X = np.asarray(data_window, dtype=float)
    X = X - X.mean(axis=0, keepdims=True)
    S = (X.T @ X) / X.shape[0]
    return X, S


def eigendecomp_desc(S: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    vals, vecs = np.linalg.eigh(np.asarray(S, dtype=float))
    idx = np.argsort(vals)[::-1]
    return vals[idx], vecs[:, idx]


def participation_ratio(v: Sequence[float], eps: float = 1e-12) -> float:
    v = np.asarray(v, dtype=float)
    ipr = float(np.sum(v ** 4))
    return 1.0 / max(ipr, eps)


# =============================================================================
# Classical detectors: MP edge, Tracy-Widom, Onatski
# =============================================================================

def clipping_upper_count(corr: np.ndarray, n_obs: int) -> int:
    p = corr.shape[0]
    _, lambda_plus = mp_edges(p / n_obs, sigma2=1.0)
    eigvals = np.linalg.eigvalsh(corr)
    return int(np.sum(eigvals > lambda_plus))


def clipping_upper_count_scaled(S: np.ndarray, n_obs: int, sigma2: float = 1.0) -> int:
    """MP upper-edge count with an explicit scale.

    For the original standardized pipeline, ``sigma2=1`` reproduces
    ``clipping_upper_count``.  The explicit argument is useful only when the
    optional covariance mode is used.
    """
    p = S.shape[0]
    _, lambda_plus = mp_edges(p / n_obs, sigma2=float(sigma2))
    eigvals = np.linalg.eigvalsh(S)
    return int(np.sum(eigvals > lambda_plus))


def normalize_tw_table(tw_table: np.ndarray | pd.DataFrame) -> np.ndarray:
    table = np.asarray(tw_table, dtype=float)
    if table.ndim != 2 or table.shape[1] < 2:
        raise ValueError("Tracy-Widom table must have at least two numeric columns.")
    table = table[:, :2]
    table = table[np.all(np.isfinite(table), axis=1)]
    return table[np.argsort(table[:, 0])]


def twprob(tw_table: np.ndarray, x: float) -> float:
    table = normalize_tw_table(tw_table)
    idx = np.searchsorted(table[:, 0], x, side="right")
    if idx >= len(table):
        return 0.0
    if idx == 0:
        return 1.0
    x0, y0 = table[idx - 1]
    x1, y1 = table[idx]
    if abs(x1 - x0) < 1e-14:
        return float(y0)
    return float(y0 + (y1 - y0) * (x - x0) / (x1 - x0))


def tw_wishart_order2_prob(p: int, n: int, tw_table: np.ndarray, lambda1: float) -> float:
    mu = (np.sqrt(n - 0.5) + np.sqrt(p - 0.5)) ** 2
    sigma = np.sqrt(mu) * (1.0 / np.sqrt(n - 0.5) + 1.0 / np.sqrt(p - 0.5)) ** (1.0 / 3.0)
    x_lambda = (n * lambda1 - mu) / sigma
    return twprob(tw_table, x_lambda)


def test_tw(eigvals_asc: Sequence[float], n_obs: int, tw_table: Optional[np.ndarray], alpha: float = 0.01) -> float:
    if tw_table is None:
        return np.nan
    eigvals = np.asarray(eigvals_asc, dtype=float)
    p = len(eigvals)
    k = 0
    for i in range(p):
        lam = eigvals[-(i + 1)]
        if tw_wishart_order2_prob(p, n_obs, tw_table, lam) < alpha:
            k += 1
        else:
            break
    return float(k)


def test_tw_scaled(
    eigvals_asc: Sequence[float],
    n_obs: int,
    tw_table: Optional[np.ndarray],
    alpha: float = 0.01,
    sigma2: float = 1.0,
) -> float:
    """Tracy--Widom count after rescaling eigenvalues by sigma2.

    With ``sigma2=1`` this is exactly the original standardized test.
    """
    eigvals = np.asarray(eigvals_asc, dtype=float) / max(float(sigma2), 1e-12)
    return test_tw(eigvals, n_obs, tw_table, alpha=alpha)


def onatski_statistic(data_window: pd.DataFrame, k0: int, k1: int = 7) -> float:
    """Original complex split-sample adjacent-gap statistic with safeguards."""
    data = np.asarray(data_window, dtype=float)
    n_total, _ = data.shape
    n_half = n_total // 2
    if n_half < 5:
        return np.nan

    data1 = data[:n_half, :]
    data2 = data[n_half:2 * n_half, :]
    X = data1 + 1j * data2
    WUE = (X.conjugate().T @ X) / n_half
    eigs = np.linalg.eigvalsh(WUE).real[::-1]

    needed = max(k1 + 3, k0 + 3)
    if len(eigs) <= needed:
        return np.nan

    eig_scaled = (eigs[: needed + 1] - 2.0) * n_half ** (-2.0 / 3.0)
    running = -np.inf
    vals: List[float] = []
    for i in range(k0, k1 + 1):
        den = eig_scaled[i + 1] - eig_scaled[i + 2]
        stat = np.inf if abs(den) < 1e-14 else (eig_scaled[i] - eig_scaled[i + 1]) / den
        running = max(running, stat)
        vals.append(running)
    return float(np.nanmax(vals))


def test_onatski(onatski_table: Optional[pd.DataFrame], statistics_by_k0: Sequence[float], level: int = 1) -> float:
    if onatski_table is None:
        return np.nan
    stats_arr = np.asarray(statistics_by_k0, dtype=float)
    try:
        crit = onatski_table.loc[level].astype(float).values
    except KeyError:
        crit = onatski_table.loc[str(level)].astype(float).values
    L = min(len(stats_arr), len(crit))
    for k, detected in enumerate(stats_arr[:L] > crit[:L]):
        if not bool(detected):
            return float(k)
    return float(L)


# =============================================================================
# Global-auto detector
# =============================================================================

def sequential_factor_count_global(
    X: np.ndarray,
    k_max: int = 15,
    stop_tol: float = 0.0,
    pr_fraction_min: float = 0.30,
    standardize: bool = True,
) -> Tuple[int, pd.DataFrame]:
    """Sequentially count global components using eigenvalue and PR/p filters."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must have shape p x n.")

    p, n = X.shape
    gamma = p / n
    S = corr_from_data(X, standardize=standardize)
    eigvals, eigvecs = eigendecomp_desc(S)

    return _sequential_from_spectrum(eigvals, eigvecs, gamma, k_max, stop_tol, pr_fraction_min)


def _sequential_from_spectrum(eigvals, eigvecs, gamma, k_max, stop_tol, pr_fraction_min):
    p = len(eigvals)
    history = []
    r_hat = 0
    for k in range(1, min(k_max, p) + 1):
        lam = float(eigvals[k - 1])
        sigma2_hat = estimate_sigma2_from_bulk(eigvals, gamma=gamma, discard_top=k - 1)
        _, lambda_plus = mp_edges(gamma, sigma2=sigma2_hat)
        pr = participation_ratio(eigvecs[:, k - 1])
        pr_over_p = pr / p
        spectral_detect = bool(lam > lambda_plus * (1.0 + stop_tol))
        global_detect = bool(pr_over_p >= pr_fraction_min)
        detect = spectral_detect and global_detect

        history.append({
            "component": k,
            "eigenvalue": lam,
            "sigma2_hat": float(sigma2_hat),
            "lambda_plus": float(lambda_plus),
            "pr": float(pr),
            "pr_over_p": float(pr_over_p),
            "spectral_detect": spectral_detect,
            "global_detect": global_detect,
            "detect": detect,
        })

        if not spectral_detect:
            break
        if detect:
            r_hat += 1

    return int(r_hat), pd.DataFrame(history)


# =============================================================================
# Rolling experiment
# =============================================================================

def make_windows(returns: pd.DataFrame, cfg: WindowConfig) -> List[Tuple[int, int, pd.DataFrame]]:
    T, N = returns.shape
    p_i = N if cfg.p_i is None else min(int(cfg.p_i), N)
    n_i = int(round(p_i / cfg.q))
    windows: List[Tuple[int, int, pd.DataFrame]] = []
    for i in range(cfg.m):
        start = i * cfg.delta
        end = start + n_i
        if end > T:
            break
        windows.append((start, end, returns.iloc[start:end, :p_i].copy()))
    if not windows:
        raise ValueError(f"No valid rolling windows: need n_i={n_i}, available T={T}.")
    return windows


def run_detection_pipeline(
    returns: pd.DataFrame,
    cfg: WindowConfig,
    onatski_table: Optional[pd.DataFrame],
    tw_table: Optional[np.ndarray],
    spike_case=None,
) -> Dict[str, pd.DataFrame]:
    windows = make_windows(returns, cfg)
    rows = []
    histories = []
    onatski_raw_rows = []

    for win_id, (start, end, Wraw) in enumerate(windows, start=1):
        W, S = prepare_window_matrix(Wraw, standardize=cfg.standardize)
        n_obs, p = W.shape
        eigvals_asc = np.linalg.eigvalsh(S)
        eigvals_desc = eigvals_asc[::-1]
        gamma = p / n_obs
        sigma2_bulk = estimate_sigma2_from_bulk(eigvals_desc, gamma=gamma, discard_top=0)
        _, lambda_plus_bulk = mp_edges(gamma, sigma2=sigma2_bulk)
        _, lambda_plus_unit = mp_edges(gamma, sigma2=1.0)
        sigma2_for_tests = 1.0 if cfg.standardize else sigma2_bulk

        R_stats = [onatski_statistic(W, k0=j, k1=max(7, cfg.onatski_kmax - 1)) for j in range(cfg.onatski_kmax)]

        igf, hist = _dimension_igf_counts(np.asarray(W).T, cfg, spike_case is not None,
                                          standardize=False, spike_case=spike_case)
        igf["global_auto"] = int(igf["global_auto"])
        hist.insert(0, "window", win_id)
        hist.insert(1, "date_end", W.index[-1])
        histories.append(hist)

        rows.append({
            "window": win_id,
            "date_start": str(pd.Timestamp(W.index[0]).date()) if hasattr(W.index[0], "date") else str(W.index[0]),
            "date_end": str(pd.Timestamp(W.index[-1]).date()) if hasattr(W.index[-1], "date") else str(W.index[-1]),
            "n_obs": int(n_obs),
            "p": int(p),
            "gamma": float(gamma),
            "lambda_1": float(eigvals_desc[0]),
            "lambda_2": float(eigvals_desc[1]) if len(eigvals_desc) > 1 else np.nan,
            "lambda_plus_unit": float(lambda_plus_unit),
            "sigma2_bulk": float(sigma2_bulk),
            "lambda_plus_bulk": float(lambda_plus_bulk),
            "clipping_upper": clipping_upper_count_scaled(S, n_obs, sigma2=sigma2_for_tests),
            "tw_1pct": test_tw_scaled(eigvals_asc, n_obs, tw_table, alpha=0.01, sigma2=sigma2_for_tests),
            "tw_5pct": test_tw_scaled(eigvals_asc, n_obs, tw_table, alpha=0.05, sigma2=sigma2_for_tests),
            "tw_10pct": test_tw_scaled(eigvals_asc, n_obs, tw_table, alpha=0.10, sigma2=sigma2_for_tests),
            "onatski_1pct": test_onatski(onatski_table, R_stats, level=1),
            "onatski_5pct": test_onatski(onatski_table, R_stats, level=5),
            "onatski_10pct": test_onatski(onatski_table, R_stats, level=10),
            **igf,
        })
        onatski_raw_rows.append({"window": win_id, "date_end": rows[-1]["date_end"], **{f"R_k0_{j}": R_stats[j] for j in range(len(R_stats))}})

    counts = pd.DataFrame(rows)
    history_all = pd.concat(histories, ignore_index=True) if histories else pd.DataFrame()
    method_cols = ["clipping_upper", "tw_1pct", "tw_5pct", "tw_10pct", "onatski_1pct", "onatski_5pct", "onatski_10pct", "global_auto"]
    if spike_case:
        method_cols.extend(["mp_fixed_no_pr", "mp_fixed_pr", "mp_iterative_no_pr"])
    summary = counts[method_cols].agg(["mean", "median", "std", "min", "max"]).T.reset_index(names="method")
    summary["n_windows"] = len(counts)

    return {
        "counts": counts,
        "summary": summary,
        "global_history": history_all,
        "onatski_raw": pd.DataFrame(onatski_raw_rows),
    }


def run_pr_sensitivity(
    returns: pd.DataFrame,
    base_cfg: WindowConfig,
    onatski_table: Optional[pd.DataFrame],
    tw_table: Optional[np.ndarray],
    pr_grid: Sequence[float],
    true_r: Optional[int] = None,
    spike_case=None,
    base=None,
) -> Dict[str, pd.DataFrame]:
    summaries = []
    counts_by_window = []
    histories = []

    if base is None:
        base = run_detection_pipeline(returns, base_cfg, onatski_table, tw_table, spike_case)
    methods = list(base["summary"]["method"])
    for tau in pr_grid:
        hist = base["global_history"].copy()
        hist["global_detect"] = hist.pr_over_p >= tau
        hist["detect"] = hist.spectral_detect & hist.global_detect
        counts = base["counts"].copy()
        counts["global_auto"] = counts.window.map(hist.groupby("window").detect.sum()).astype(int)
        if spike_case:
            counts["mp_fixed_pr"] = counts[f"fixed_pr_tau_{tau:.2f}"]
        summary = counts[methods].agg(["mean", "median", "std", "min", "max"]).T.reset_index(names="method")
        summary["n_windows"] = len(counts)
        summary.insert(0, "pr_fraction_min", float(tau))
        if true_r is not None:
            summary["true_r"] = int(true_r)
            summary["bias_vs_true_r"] = summary["mean"] - true_r
            summary["abs_bias_vs_true_r"] = np.abs(summary["bias_vs_true_r"])
        summaries.append(summary)
        counts.insert(0, "pr_fraction_min", float(tau))
        counts_by_window.append(counts)
        hist.insert(0, "pr_fraction_min", float(tau))
        histories.append(hist)

    all_methods = pd.concat(summaries, ignore_index=True)
    global_summary = all_methods[all_methods["method"] == "global_auto"].copy()
    return {
        "all_methods_summary": all_methods,
        "global_summary": global_summary,
        "counts_by_window": pd.concat(counts_by_window, ignore_index=True),
        "global_history": pd.concat(histories, ignore_index=True),
    }


# =============================================================================
# Figures required in the manuscript
# =============================================================================

def set_publication_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 140,
        "savefig.dpi": 600,
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "legend.fontsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.constrained_layout.use": True,
    })


def savefig_dual(fig: plt.Figure, out_path_no_ext: str | Path) -> None:
    out = Path(out_path_no_ext)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)



def plot_counts(
    counts: pd.DataFrame,
    out_path_no_ext: str | Path,
    true_r: Optional[int] = None,
    x_axis: str = "date",
) -> None:
    """Plot rolling-window factor counts.

    ``x_axis='window'`` is used for synthetic Brown windows, where calendar
    dates are artificial.  ``x_axis='date'`` is used for empirical windows.
    """
    set_publication_style()
    x = np.arange(len(counts))

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for col, lab, marker in [
        ("onatski_1pct", "Onatski 1%", "o"),
        ("tw_1pct", "Tracy-Widom 1%", "^"),
        ("clipping_upper", "MP upper edge", "s"),
        ("global_auto", "IGF", "D"),
        ("mp_iterative_no_pr", "Iter. MP without PR", "+"),
        ("mp_fixed_pr", "Fixed MP with PR", "x"),
        ("mp_fixed_no_pr", "Fixed MP without PR", "."),
    ]:
        if col in counts and not counts[col].isna().all():
            ax.plot(x, counts[col], marker=marker, linestyle="None", markersize=4, label=lab)

    if true_r is not None:
        ax.axhline(true_r, linestyle="--", color="black", linewidth=1.0, label=f"True r={true_r}")

    tick_step = max(1, len(x) // 8)
    ax.set_xticks(x[::tick_step])
    if x_axis == "window":
        ax.set_xticklabels([str(int(i + 1)) for i in x[::tick_step]])
        ax.set_xlabel("Window")
    else:
        labels = counts["date_end"].astype(str).tolist()
        ax.set_xticklabels(labels[::tick_step], rotation=45, ha="right")
        ax.set_xlabel("date")

    ax.set_ylabel("Number of factors")
    ax.legend(loc="best", frameon=True, fontsize=8, ncols=2)
    savefig_dual(fig, out_path_no_ext)


def plot_pr_sensitivity_mean(global_summary: pd.DataFrame, out_path_no_ext: str | Path, true_r: Optional[int] = None) -> None:
    set_publication_style()
    g = global_summary.sort_values("pr_fraction_min")
    x = g["pr_fraction_min"].to_numpy(dtype=float)
    mean = g["mean"].to_numpy(dtype=float)
    median = g["median"].to_numpy(dtype=float)
    std = g["std"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.plot(x, mean, marker="o", linewidth=1.8, label="IGF mean")
    ax.plot(x, median, marker="s", linewidth=1.3, label="IGF median")
    ax.fill_between(x, mean - std, mean + std, alpha=0.18)

    if true_r is not None:
        ax.axhline(true_r, linestyle="dashed", color="black", linewidth=1.2, label=f"True r={true_r}")

    ax.set_xlabel(r"$\tau$")
    ax.set_ylabel("Number of factors")
    ax.set_xticks(x)
    ax.legend(loc="upper center", bbox_to_anchor=(0.25, 0.20), frameon=True, fontsize=8, ncols=2)
    savefig_dual(fig, out_path_no_ext)


def plot_pr_sensitivity_boxplot(counts_by_window: pd.DataFrame, out_path_no_ext: str | Path, true_r: Optional[int] = None) -> None:
    set_publication_style()
    df = counts_by_window.copy()
    levels = sorted(df["pr_fraction_min"].dropna().unique())
    data = [df.loc[df["pr_fraction_min"] == tau, "global_auto"].dropna().to_numpy() for tau in levels]

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.boxplot(data, labels=[f"{tau:.2f}" for tau in levels], showmeans=True)

    if true_r is not None:
        ax.axhline(true_r, linestyle="dashed", color="black", linewidth=1.2, label=f"True r={true_r}")
        ax.legend(loc="upper center", bbox_to_anchor=(0.1, 0.20), frameon=True, fontsize=8, ncols=1)

    ax.set_xlabel(r"$\tau$")
    ax.set_ylabel("Number of factors")
    savefig_dual(fig, out_path_no_ext)


def plot_pr_sensitivity_overlay(
    brown_global_summary: pd.DataFrame,
    empirical_global_summary: pd.DataFrame,
    out_path_no_ext: str | Path,
    brown_true_r: Optional[int] = 4,
) -> None:
    set_publication_style()
    fig, ax = plt.subplots(figsize=(7.0, 4.2))

    for gdf, label, marker, ls in [
        (brown_global_summary, "Brown mean", "o", "-"),
        (empirical_global_summary, "Empirical mean", "^", "-"),
        (brown_global_summary, "Brown median", "s", "--"),
        (empirical_global_summary, "Empirical median", "d", "--"),
    ]:
        g = gdf.sort_values("pr_fraction_min")
        x = g["pr_fraction_min"].to_numpy(dtype=float)
        y = g["mean"].to_numpy(dtype=float) if "mean" in label else g["median"].to_numpy(dtype=float)
        ax.plot(x, y, marker=marker, linestyle=ls, linewidth=1.4, label=label)

    if brown_true_r is not None:
        ax.axhline(brown_true_r, linestyle="dashed", linewidth=1.0, color="black", label=f"Brown true r={brown_true_r}")

    ax.set_xlabel(r"$\tau$")
    ax.set_ylabel("Number of factors")
    ax.set_xticks(sorted(brown_global_summary["pr_fraction_min"].dropna().unique()))
    ax.legend(loc="upper center", bbox_to_anchor=(0.85, 0.95), frameon=True, fontsize=8, ncols=1)
    savefig_dual(fig, out_path_no_ext)





def plot_participation_ratio_dimension_scaling(
    group_summary: pd.DataFrame,
    bulk_quantiles: pd.DataFrame,
    out_path_no_ext: str | Path,
    factor_k_ref: int = 4,
    title: Optional[str] = None,
    pc: Optional[float] = None,
    n_components: int = 10,
    ymin: float = 0.2,
) -> None:
    """Plot fixed-q PR/p scaling for the first eigenvectors.

    The table must contain one row per p and per group named ``eig_1``,
    ``eig_2``, ... .  Bands are mean ± one standard deviation across Monte
    Carlo replications (Brown) or rolling windows (empirical).
    """
    required_group = {"p", "group", "mean", "sd_lo", "sd_hi"}
    missing_group = required_group.difference(group_summary.columns)
    if missing_group:
        raise ValueError(f"group_summary missing columns: {sorted(missing_group)}")

    required_bulk = {"p", "mean", "q05", "q25", "q50", "q75", "q95"}
    missing_bulk = required_bulk.difference(bulk_quantiles.columns)
    if missing_bulk:
        raise ValueError(f"bulk_quantiles missing columns: {sorted(missing_bulk)}")

    set_publication_style()
    fig, ax = plt.subplots(figsize=(7.2, 4.8))

    max_comp = min(int(n_components), int(group_summary["group"].astype(str).str.extract(r"eig_(\d+)")[0].dropna().astype(int).max()))
    for j in range(1, max_comp + 1):
        group = f"eig_{j}"
        sub = group_summary[group_summary["group"] == group].sort_values("p")
        if sub.empty:
            continue
        x = sub["p"].to_numpy(dtype=float)
        ax.fill_between(
            x,
            sub["sd_lo"].to_numpy(dtype=float),
            sub["sd_hi"].to_numpy(dtype=float),
            alpha=0.08 if j > factor_k_ref else 0.12,
        )
        ax.plot(
            x,
            sub["mean"].to_numpy(dtype=float),
            linewidth=1.8 if j == 1 else 1.1,
            label=rf"$\tilde{{u}}_{{{j}}}$",
        )

    # The bulk mean is kept as a descriptive reference; it is not used as a band.
    bulk = bulk_quantiles.sort_values("p")
    if not bulk.empty:
        x = bulk["p"].to_numpy(dtype=float)
        ax.plot(x, bulk["mean"].to_numpy(dtype=float), linewidth=1.2, linestyle="--", label="bulk mean")

    p_min = float(group_summary["p"].min())
    p_max = float(group_summary["p"].max())
    ax.axhline(1.0 / 3.0, linestyle="--", linewidth=1.0, color="black", alpha=0.8, label=r"$1/3$")

    ax.set_xlabel(r"$p$")
    ax.set_ylabel(r"$PR$ / $p$")
    ax.set_xlim(p_min, p_max)
    ax.set_ylim(ymin, 1.0)
    ax.legend(loc="best", frameon=True, fontsize=8, ncols=1)
    ax.set_yscale("log")
    savefig_dual(fig, out_path_no_ext)


def make_window_count_and_sensitivity_figures(
    brown_pack: Dict[str, pd.DataFrame],
    empirical_pack: Dict[str, pd.DataFrame],
    fig_dir: str | Path,
    brown_true_r: int = 4,
) -> None:
    """Rolling-window count and PR-threshold sensitivity figures.

    This intentionally excludes p-dimension PR figures, which are generated
    only by ``make_dimension_scaling_figures`` to avoid duplicated outputs.
    """
    fig_dir = Path(fig_dir)

    # Figure: Brown mean/median factor count as the PR threshold changes.
    plot_pr_sensitivity_mean(
        brown_pack["global_summary"],
        fig_dir / "brown_fig_pr_sensitivity_mean_median",
        true_r=brown_true_r,
    )
    # Figure: Brown window-by-window distribution of the IGF count.
    plot_pr_sensitivity_boxplot(
        brown_pack["counts_by_window"],
        fig_dir / "brown_fig_pr_sensitivity_boxplot",
        true_r=brown_true_r,
    )
    # Figure: Brown factor counts by synthetic window number.
    plot_counts(
        brown_pack["counts"],
        fig_dir / "brown_fig_counts_comparison",
        true_r=brown_true_r,
        x_axis="window",
    )

    # Figure: empirical factor counts by calendar window end date.
    plot_counts(
        empirical_pack["counts"],
        fig_dir / "empirical_fig_counts_comparison",
        true_r=None,
        x_axis="date",
    )
    # Figure: empirical mean/median factor count as the PR threshold changes.
    plot_pr_sensitivity_mean(
        empirical_pack["global_summary"],
        fig_dir / "empirical_fig_pr_sensitivity_mean_median",
        true_r=None,
    )
    # Figure: empirical window-by-window distribution of the IGF count.
    plot_pr_sensitivity_boxplot(
        empirical_pack["counts_by_window"],
        fig_dir / "empirical_fig_pr_sensitivity_boxplot",
        true_r=None,
    )

    # Figure: direct Brown-vs-empirical sensitivity comparison.
    plot_pr_sensitivity_overlay(
        brown_pack["global_summary"],
        empirical_pack["global_summary"],
        fig_dir / "brown_vs_empirical_fig_pr_sensitivity_overlay",
        brown_true_r=brown_true_r,
    )


def save_mode_tables(mode: str, pack: Dict[str, pd.DataFrame], table_dir: str | Path) -> None:
    table_dir = Path(table_dir)
    write_table(pack["counts"], table_dir / f"{mode}_counts.csv")
    write_table(pack["summary"], table_dir / f"{mode}_summary.csv")
    write_table(pack["global_history"], table_dir / f"{mode}_global_history.csv")
    write_table(pack["onatski_raw"], table_dir / f"{mode}_onatski_raw.csv")
    write_table(pack["all_methods_summary"], table_dir / f"{mode}_sensitivity_all_methods.csv")
    write_table(pack["global_summary"], table_dir / f"{mode}_sensitivity_global_auto.csv")
    write_table(pack["counts_by_window"], table_dir / f"{mode}_sensitivity_counts_by_window.csv")
    write_table(pack["sensitivity_global_history"], table_dir / f"{mode}_sensitivity_global_history.csv")


def load_mode_tables(mode: str, table_dir: str | Path) -> Dict[str, pd.DataFrame]:
    table_dir = Path(table_dir)
    pack = {
        "counts": pd.read_csv(table_dir / f"{mode}_counts.csv"),
        "summary": pd.read_csv(table_dir / f"{mode}_summary.csv"),
        "global_history": pd.read_csv(table_dir / f"{mode}_global_history.csv"),
        "onatski_raw": pd.read_csv(table_dir / f"{mode}_onatski_raw.csv"),
        "all_methods_summary": pd.read_csv(table_dir / f"{mode}_sensitivity_all_methods.csv"),
        "global_summary": pd.read_csv(table_dir / f"{mode}_sensitivity_global_auto.csv"),
        "counts_by_window": pd.read_csv(table_dir / f"{mode}_sensitivity_counts_by_window.csv"),
        "sensitivity_global_history": pd.read_csv(table_dir / f"{mode}_sensitivity_global_history.csv"),
    }
    return pack

# =============================================================================
# Additional dimension-scaling and window-level PR figures
# =============================================================================

def summarize_values(values: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"mean": np.nan, "std": np.nan, "sd_lo": np.nan, "sd_hi": np.nan, "ci95_lo": np.nan, "ci95_hi": np.nan, "n": 0}
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    half_width = 1.96 * std / np.sqrt(arr.size) if arr.size > 1 else 0.0
    return {
        "mean": mean,
        "std": std,
        "sd_lo": mean - std,
        "sd_hi": mean + std,
        "ci95_lo": mean - half_width,
        "ci95_hi": mean + half_width,
        "n": int(arr.size),
    }


def make_replication_seed(base_seed: int, p: int, rep: int, offset: int = 1_000_000) -> int:
    return int(base_seed + offset * int(p) + int(rep))


def participation_ratio_over_p_all(eigvecs: np.ndarray) -> np.ndarray:
    eigvecs = np.asarray(eigvecs, dtype=float)
    if eigvecs.ndim == 1:
        eigvecs = eigvecs.reshape(-1, 1)
    p = eigvecs.shape[0]
    denom = np.sum(eigvecs ** 4, axis=0)
    out = np.full(eigvecs.shape[1], np.nan, dtype=float)
    mask = denom > 0.0
    out[mask] = (1.0 / denom[mask]) / p
    return out


def brown_population_eig_formula(p: int, k: int, b: float, var_f: float, var_b: float, var_e: float) -> np.ndarray:
    eig = np.full(int(p), float(var_e), dtype=float)
    eig[0] = p * var_f * (var_b + k * b**2) + var_e
    if k >= 2:
        eig[1:k] = p * var_f * var_b + var_e
    return eig


def brown_harding_pc_fixed_q(q: float, var_f: float, var_b: float, var_e: float) -> float:
    """Critical dimension for the weak Brown spike when q=p/n is fixed.

    From the weak-spike equality p = (1/n)(var_e/(var_f var_b))^2 and
    n=p/q, the reference is p_c = sqrt(q) var_e/(var_f var_b).
    """
    if var_f <= 0.0 or var_b <= 0.0:
        return np.inf
    return float(np.sqrt(q) * var_e / (var_f * var_b))


def brown_harding_pc_fixed_n(n: int, var_f: float, var_b: float, var_e: float) -> float:
    """Critical dimension for the weak Brown spike when n is fixed."""
    if int(n) <= 0 or var_f <= 0.0 or var_b <= 0.0:
        return np.inf
    return float((var_e / (var_f * var_b)) ** 2 / float(n))


def brown_mp_upper_edge(p: int, n: int, var_e: float) -> float:
    """Marchenko--Pastur upper edge in the original Brown covariance scale."""
    q_eff = float(p) / float(n)
    return float(var_e * (1.0 + np.sqrt(q_eff)) ** 2)


def brown_harding_leading_eig(
    n: int,
    p: int,
    k: int,
    b: float,
    var_f: float,
    var_b: float,
    var_e: float,
) -> float:
    """Harding-style finite-sample location for the leading Brown spike."""
    strength = var_b + k * b**2
    return float(
        (p * var_f * strength + var_e)
        * (1.0 + var_e / (n * var_f * strength))
    )


def brown_harding_weak_spike_eig_or_nan(
    n: int,
    p: int,
    pc: float,
    var_f: float,
    var_b: float,
    var_e: float,
) -> float:
    """Harding-style location for weak Brown spikes after the chosen p_c."""
    if not np.isfinite(pc) or p < pc:
        return np.nan
    return float(
        (p * var_f * var_b + var_e)
        * (1.0 + var_e / (n * var_f * var_b))
    )


def brown_cov_eigendecomp_from_returns(
    returns: pd.DataFrame,
    demean: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Eigen-decomposition of S = R R' / n in the original Brown covariance scale."""
    X = returns.to_numpy(dtype=float).T
    if demean:
        X = X - X.mean(axis=1, keepdims=True)
    S = (X @ X.T) / X.shape[1]
    return eigendecomp_desc(S)

IGF_METHODS = {
    "global_auto": "IGF",
    "mp_iterative_no_pr": "Iterative MP without PR",
    "mp_fixed_pr": "Fixed MP with PR",
}
BROWN_COUNT_METHODS = ("mp_edge", "tw_1pct", "onatski_1pct", *IGF_METHODS)


def _dimension_igf_counts(X, cfg: WindowConfig, include_ablations: bool, standardize: bool, spike_case=None):
    p, n = X.shape
    vals, vecs = eigendecomp_desc(corr_from_data(X, standardize=standardize))
    count, history = _sequential_from_spectrum(
        vals, vecs, p / n, cfg.k_max, cfg.stop_tol, cfg.pr_fraction_min,
    )
    counts = {"global_auto": float(count)}
    if include_ablations:
        spectral_count = int(history.spectral_detect.sum()) if len(history) else 0
        fixed_pr = np.empty(0)
        if len(history):
            edge = history.lambda_plus.iat[0] * (1 + cfg.stop_tol)
            fixed_k = int(np.sum(vals[:cfg.k_max] > edge))
            fixed_pr = np.array([participation_ratio(vecs[:, k]) / p for k in range(fixed_k)])
        counts.update(mp_iterative_no_pr=float(spectral_count),
                      mp_fixed_pr=float(np.sum(fixed_pr >= cfg.pr_fraction_min)))
    if spike_case is not None:
        counts["mp_fixed_no_pr"] = len(fixed_pr)
        for tau in PR_GRID:
            counts[f"fixed_pr_tau_{tau:.2f}"] = int(np.sum(fixed_pr >= tau))
        lead = history.iloc[0]
        counts.update(lead_mp=int(lead.spectral_detect), lead_pr=float(lead.pr_over_p))
        support = spike_support(spike_case, p)
        counts["support"] = support
        counts["lead_overlap2"] = float(vecs[:support, 0].sum() ** 2 / support) if support else np.nan
    return counts, history


def _dimension_one_detection(
    Wraw: pd.DataFrame,
    cfg: WindowConfig,
    onatski_table: Optional[pd.DataFrame],
    tw_table: Optional[np.ndarray],
    include_ablations: bool = False,
    spike_case=None,
) -> Dict[str, float]:
    W, S = prepare_window_matrix(Wraw, standardize=cfg.standardize)
    n_obs, p = W.shape
    eigvals_asc = np.linalg.eigvalsh(S)
    eigvals_desc = eigvals_asc[::-1]
    gamma = p / n_obs
    sigma2_bulk = estimate_sigma2_from_bulk(eigvals_desc, gamma=gamma, discard_top=0)
    sigma2_for_tests = 1.0 if cfg.standardize else sigma2_bulk

    R_stats = [onatski_statistic(W, k0=j, k1=max(7, cfg.onatski_kmax - 1)) for j in range(cfg.onatski_kmax)]
    counts, _ = _dimension_igf_counts(np.asarray(W).T, cfg, include_ablations, standardize=False, spike_case=spike_case)
    return {
        **counts,
        "p": int(p),
        "n": int(n_obs),
        "gamma": float(gamma),
        "lambda_1": float(eigvals_desc[0]),
        "lambda_2": float(eigvals_desc[1]) if len(eigvals_desc) > 1 else np.nan,
        "sigma2_bulk": float(sigma2_bulk),
        "lambda_plus": float(mp_edges(gamma, sigma2=sigma2_for_tests)[1]),
        "mp_edge": float(clipping_upper_count_scaled(S, n_obs, sigma2=sigma2_for_tests)),
        "tw_1pct": float(test_tw_scaled(eigvals_asc, n_obs, tw_table, alpha=0.01, sigma2=sigma2_for_tests)),
        "onatski_1pct": float(test_onatski(onatski_table, R_stats, level=1)),
    }


def _summarize_dimension_replications(rows: List[Dict[str, float]], methods: Sequence[str]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["p", "n", "method", "mean", "std", "ci95_lo", "ci95_hi", "mc_reps", "min", "max"])
    out_rows: List[Dict[str, float]] = []
    for (p, n), g in df.groupby(["p", "n"]):
        for method in methods:
            stats = summarize_values(g[method].values)
            vals = g[method].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            out_rows.append({
                "p": int(p),
                "n": int(n),
                "method": method,
                "mean": stats["mean"],
                "std": stats["std"],
                "ci95_lo": stats["ci95_lo"] if len(g) > 1 else np.nan,
                "ci95_hi": stats["ci95_hi"] if len(g) > 1 else np.nan,
                "mc_reps": stats["n"],
                "min": float(np.min(vals)) if vals.size else np.nan,
                "max": float(np.max(vals)) if vals.size else np.nan,
            })
    return pd.DataFrame(out_rows)



def _brown_fixed_q_config(brown_cfg, q, p, rep):
    return replace(brown_cfg, p=p, n=int(round(p / q)),
                   seed=make_replication_seed(brown_cfg.seed, p, rep, offset=2_000_000))


def run_brown_dimension_factor_counts(
    brown_cfg: BrownConfig,
    cfg: WindowConfig,
    onatski_table: Optional[pd.DataFrame],
    tw_table: Optional[np.ndarray],
    p_grid: Sequence[int],
    mc_reps: int = 100,
) -> Dict[str, pd.DataFrame]:
    """Compute fixed-q Figure 3 replication and summary tables from fresh samples."""
    rows = []
    for p in map(int, p_grid):
        if p < max(5, brown_cfg.K + 2):
            continue
        for rep in range(int(mc_reps)):
            rep_cfg = _brown_fixed_q_config(brown_cfg, cfg.q, p, rep)
            returns = make_brown_returns(rep_cfg)
            one = _dimension_one_detection(returns, cfg, onatski_table, tw_table, include_ablations=True)
            one["rep"] = rep
            rows.append(one)
        print(f"[brown factor counts] p={p}, MC={mc_reps}", flush=True)
    return {
        "dimension_factor_count_replications": pd.DataFrame(rows),
        "dimension_factor_count_summary_long": _summarize_dimension_replications(rows, BROWN_COUNT_METHODS),
    }


def run_brown_dimension_scaling(
    brown_cfg: BrownConfig,
    cfg: WindowConfig,
    onatski_table: Optional[pd.DataFrame],
    tw_table: Optional[np.ndarray],
    p_grid: Sequence[int],
    mc_reps: int = 100,
    n_fixed_spectral: int = 400,
    n_eigs_to_save: int = 10,
    spike_case: Optional[str] = None,
) -> Dict[str, pd.DataFrame]:
    """Brown dimension-scaling experiment with separated sampling regimes.

    Spectral scaling uses fixed ``n_fixed_spectral``.  PR/IPR scaling and
    factor-count scaling use fixed q=p/n through ``n=round(p/cfg.q)``.  The PR
    tables store the first ``n_eigs_to_save`` eigenvectors individually.
    """
    generator = make_brown_returns if spike_case is None else lambda c: make_spike_returns(c, spike_case)
    rank = brown_cfg.K if spike_case is None else int(spike_case != "noise")
    spectral_rows: List[Dict[str, float]] = []
    count_rows: List[Dict[str, float]] = []
    pr_group_rows: List[Dict[str, float]] = []
    bulk_rows: List[Dict[str, float]] = []

    p_values = [int(p) for p in p_grid if int(p) >= max(5, brown_cfg.K + 2)]
    pc_fixed_n = brown_harding_pc_fixed_n(
        int(n_fixed_spectral),
        brown_cfg.var_f,
        brown_cfg.var_b,
        brown_cfg.var_e,
    )
    pc_fixed_q = brown_harding_pc_fixed_q(
        cfg.q,
        brown_cfg.var_f,
        brown_cfg.var_b,
        brown_cfg.var_e,
    )

    for p in p_values:
        n_q = int(round(p / cfg.q))
        q_eff = float(p) / float(n_q)

        eig_store: List[np.ndarray] = []
        pr_by_eig: Dict[int, List[float]] = {j: [] for j in range(1, int(n_eigs_to_save) + 1)}
        pr_bulk_all: List[float] = []

        for rep in range(int(mc_reps)):
            # Figure brown_fig_dimension_spectral_scaling: fixed n, covariance scale.
            spectral_cfg = BrownConfig(
                p=p,
                n=int(n_fixed_spectral),
                K=brown_cfg.K,
                b=brown_cfg.b,
                var_b=brown_cfg.var_b,
                var_f=brown_cfg.var_f,
                var_e=brown_cfg.var_e,
                seed=make_replication_seed(brown_cfg.seed, p, rep),
            )
            R_spectral = generator(spectral_cfg)
            eigvals_spectral, _ = brown_cov_eigendecomp_from_returns(R_spectral, demean=False)
            eig_store.append(eigvals_spectral[:n_eigs_to_save])

            # Figures brown_fig_dimension_pr_scaling and factor-count scaling: fixed q.
            q_cfg = _brown_fixed_q_config(brown_cfg, cfg.q, p, rep)
            R_q = generator(q_cfg)
            _eigvals_q, eigvecs_q = brown_cov_eigendecomp_from_returns(R_q, demean=False)
            pr = participation_ratio_over_p_all(eigvecs_q)

            for j in range(1, min(int(n_eigs_to_save), len(pr)) + 1):
                pr_by_eig[j].append(float(pr[j - 1]))

            if p > rank:
                pr_bulk_all.extend(pr[rank:].tolist())

            one = _dimension_one_detection(R_q, cfg, onatski_table, tw_table, include_ablations=True, spike_case=spike_case)
            one["rep"] = int(rep)
            count_rows.append(one)

        eig_mat = np.vstack(eig_store)
        if spike_case is not None:
            excess = spike_excess(spectral_cfg) if rank else 0.0
            row = {"p": p, "n": int(n_fixed_spectral), "mc_reps": mc_reps,
                   "pop_lam_1": 1 + excess, "mp_edge": mp_edges(p / n_fixed_spectral)[1],
                   "support": spike_support(spike_case, p), "population_excess": excess,
                   "reference_pc_fixed_q": pc_fixed_q if rank else np.nan,
                   "reference_pc_fixed_n": pc_fixed_n if rank else np.nan}
        else:
            pop = brown_population_eig_formula(
                p,
                brown_cfg.K,
                brown_cfg.b,
                brown_cfg.var_f,
                brown_cfg.var_b,
                brown_cfg.var_e,
            )
            mp_edge_fixed_n = brown_mp_upper_edge(p, int(n_fixed_spectral), brown_cfg.var_e)

            row: Dict[str, float] = {
                "p": int(p),
                "n": int(n_fixed_spectral),
                "q_eff": float(p) / float(n_fixed_spectral),
                "mc_reps": int(mc_reps),
                "standardize_for_counts": int(bool(cfg.standardize)),
                "mp_edge": mp_edge_fixed_n,
                "lambda_plus_mean": mp_edge_fixed_n,
                "harding_pc": pc_fixed_n,
                "harding_pc_fixed_n": pc_fixed_n,
                "harding_pc_fixed_q": pc_fixed_q,
                "harding_score": p / pc_fixed_n if np.isfinite(pc_fixed_n) and pc_fixed_n > 0 else np.nan,
                "harding_weak_spike_region": int(p >= pc_fixed_n),
                "pop_lam_1": float(pop[0]),
                "pop_lam_2": float(pop[1]) if p > 1 else np.nan,
                "pop_lam_p": float(pop[-1]),
                "hard_lam_1": brown_harding_leading_eig(
                    int(n_fixed_spectral),
                    p,
                    brown_cfg.K,
                    brown_cfg.b,
                    brown_cfg.var_f,
                    brown_cfg.var_b,
                    brown_cfg.var_e,
                ),
                "hard_lam_2_to_k": brown_harding_weak_spike_eig_or_nan(
                    int(n_fixed_spectral),
                    p,
                    pc_fixed_n,
                    brown_cfg.var_f,
                    brown_cfg.var_b,
                    brown_cfg.var_e,
                ),
            }

        for j in range(n_eigs_to_save):
            stats = summarize_values(eig_mat[:, j])
            jj = j + 1
            row[f"mean_eig_{jj}"] = stats["mean"]
            row[f"std_eig_{jj}"] = stats["std"]
            row[f"sd_lo_eig_{jj}"] = stats["sd_lo"]
            row[f"sd_hi_eig_{jj}"] = stats["sd_hi"]
            row[f"ci95_lo_eig_{jj}"] = stats["ci95_lo"]
            row[f"ci95_hi_eig_{jj}"] = stats["ci95_hi"]

        spectral_rows.append(row)

        for j, vals in pr_by_eig.items():
            if not vals:
                continue
            stats = summarize_values(vals)
            pr_group_rows.append(
                {
                    "p": int(p),
                    "n": int(n_q),
                    "q_eff": float(q_eff),
                    **({"harding_pc_fixed_q": pc_fixed_q} if spike_case is None else {}),
                    "group": f"eig_{j}",
                    "eig_index": int(j),
                    "mean": stats["mean"],
                    "std": stats["std"],
                    "sd_lo": max(0.0, stats["sd_lo"]) if np.isfinite(stats["sd_lo"]) else np.nan,
                    "sd_hi": min(1.0, stats["sd_hi"]) if np.isfinite(stats["sd_hi"]) else np.nan,
                    "n_values": stats["n"],
                }
            )

        if pr_bulk_all:
            arr = np.asarray(pr_bulk_all, dtype=float)
            bulk_rows.append(
                {
                    "p": int(p),
                    "n": int(n_q),
                    "q_eff": float(q_eff),
                    **({"harding_pc_fixed_q": pc_fixed_q} if spike_case is None else {}),
                    "mean": float(np.nanmean(arr)),
                    "q05": float(np.nanquantile(arr, 0.05)),
                    "q25": float(np.nanquantile(arr, 0.25)),
                    "q50": float(np.nanquantile(arr, 0.50)),
                    "q75": float(np.nanquantile(arr, 0.75)),
                    "q95": float(np.nanquantile(arr, 0.95)),
                    "n_values": int(np.isfinite(arr).sum()),
                }
            )

        print(
            f"[{spike_case or 'brown'} dimension] p={p}, n_spectral={n_fixed_spectral}, "
            f"n_q={n_q}, q={q_eff:.3f}, MC={mc_reps}"
        )

    count_summary = _summarize_dimension_replications(
        count_rows,
        (*BROWN_COUNT_METHODS, "mp_fixed_no_pr") if spike_case else BROWN_COUNT_METHODS,
    )
    return {
        "dimension_spectral_scaling": pd.DataFrame(spectral_rows),
        "dimension_factor_count_replications": pd.DataFrame(count_rows),
        "dimension_factor_count_summary_long": count_summary,
        "dimension_pr_group_summary": pd.DataFrame(pr_group_rows),
        "dimension_pr_bulk_quantiles": pd.DataFrame(bulk_rows),
    }



def run_empirical_dimension_scaling(
    returns: pd.DataFrame,
    cfg: WindowConfig,
    onatski_table: Optional[pd.DataFrame],
    tw_table: Optional[np.ndarray],
    p_grid: Sequence[int],
    max_windows: Optional[int] = 60,
    n_eigs_to_save: int = 10,
) -> Dict[str, pd.DataFrame]:
    """Empirical dimension scaling with fixed q=p/n rolling windows.

    The PR tables store the first ``n_eigs_to_save`` eigenvectors individually.
    """
    if not isinstance(returns, pd.DataFrame):
        raise TypeError("returns must be a pandas DataFrame")

    T, N = returns.shape
    p_values = [int(p) for p in p_grid if 5 <= int(p) <= N]
    spectral_rows: List[Dict[str, float]] = []
    count_rows: List[Dict[str, float]] = []
    pr_group_rows: List[Dict[str, float]] = []
    bulk_rows: List[Dict[str, float]] = []

    for p in p_values:
        n_i = int(round(p / cfg.q))
        q_eff = float(p) / float(n_i)
        starts = [i * cfg.delta for i in range(cfg.m) if i * cfg.delta + n_i <= T]
        if max_windows is not None and len(starts) > int(max_windows):
            idx = np.linspace(0, len(starts) - 1, int(max_windows)).round().astype(int)
            starts = [starts[i] for i in sorted(set(idx.tolist()))]
        if not starts:
            continue

        eig_store: List[np.ndarray] = []
        lambda_plus_store: List[float] = []
        pr_by_eig: Dict[int, List[float]] = {j: [] for j in range(1, int(n_eigs_to_save) + 1)}
        pr_bulk_all: List[float] = []

        for rep, start in enumerate(starts):
            end = start + n_i
            Wraw = returns.iloc[start:end, :p].copy()
            W, S = prepare_window_matrix(Wraw, standardize=cfg.standardize)
            eigvals, eigvecs = eigendecomp_desc(S)
            eig_store.append(eigvals[:n_eigs_to_save])
            gamma = p / n_i
            sigma2_bulk = estimate_sigma2_from_bulk(eigvals, gamma=gamma, discard_top=0)
            sigma2_for_tests = 1.0 if cfg.standardize else sigma2_bulk
            lambda_plus_store.append(mp_edges(gamma, sigma2=sigma2_for_tests)[1])

            pr = participation_ratio_over_p_all(eigvecs)
            for j in range(1, min(int(n_eigs_to_save), len(pr)) + 1):
                pr_by_eig[j].append(float(pr[j - 1]))
            if p > 4:
                pr_bulk_all.extend(pr[4:].tolist())

            one = _dimension_one_detection(Wraw, cfg, onatski_table, tw_table)
            one["rep"] = int(rep)
            one["date_start"] = str(pd.Timestamp(Wraw.index[0]).date()) if hasattr(Wraw.index[0], "date") else str(Wraw.index[0])
            one["date_end"] = str(pd.Timestamp(Wraw.index[-1]).date()) if hasattr(Wraw.index[-1], "date") else str(Wraw.index[-1])
            count_rows.append(one)

        eig_mat = np.vstack(eig_store)
        row: Dict[str, float] = {
            "p": int(p),
            "n": int(n_i),
            "q_eff": float(q_eff),
            "mc_reps": int(len(starts)),
            "lambda_plus_mean": summarize_values(lambda_plus_store)["mean"],
            "standardize": int(bool(cfg.standardize)),
        }
        for j in range(n_eigs_to_save):
            stats = summarize_values(eig_mat[:, j])
            jj = j + 1
            row[f"mean_eig_{jj}"] = stats["mean"]
            row[f"std_eig_{jj}"] = stats["std"]
            row[f"sd_lo_eig_{jj}"] = stats["sd_lo"]
            row[f"sd_hi_eig_{jj}"] = stats["sd_hi"]
            row[f"ci95_lo_eig_{jj}"] = stats["ci95_lo"]
            row[f"ci95_hi_eig_{jj}"] = stats["ci95_hi"]
        spectral_rows.append(row)

        for j, vals in pr_by_eig.items():
            if not vals:
                continue
            stats = summarize_values(vals)
            pr_group_rows.append({
                "p": int(p),
                "n": int(n_i),
                "q_eff": float(q_eff),
                "group": f"eig_{j}",
                "eig_index": int(j),
                "mean": stats["mean"],
                "std": stats["std"],
                "sd_lo": max(0.0, stats["sd_lo"]) if np.isfinite(stats["sd_lo"]) else np.nan,
                "sd_hi": min(1.0, stats["sd_hi"]) if np.isfinite(stats["sd_hi"]) else np.nan,
                "n_values": stats["n"],
            })

        if pr_bulk_all:
            arr = np.asarray(pr_bulk_all, dtype=float)
            bulk_rows.append({
                "p": int(p),
                "n": int(n_i),
                "q_eff": float(q_eff),
                "mean": float(np.nanmean(arr)),
                "q05": float(np.nanquantile(arr, 0.05)),
                "q25": float(np.nanquantile(arr, 0.25)),
                "q50": float(np.nanquantile(arr, 0.50)),
                "q75": float(np.nanquantile(arr, 0.75)),
                "q95": float(np.nanquantile(arr, 0.95)),
                "n_values": int(np.isfinite(arr).sum()),
            })
        print(f"[empirical dimension] p={p}, n={n_i}, q={q_eff:.3f}, windows={len(starts)}")

    count_summary = _summarize_dimension_replications(count_rows, ["mp_edge", "tw_1pct", "onatski_1pct", "global_auto"])
    return {
        "dimension_spectral_scaling": pd.DataFrame(spectral_rows),
        "dimension_factor_count_replications": pd.DataFrame(count_rows),
        "dimension_factor_count_summary_long": count_summary,
        "dimension_pr_group_summary": pd.DataFrame(pr_group_rows),
        "dimension_pr_bulk_quantiles": pd.DataFrame(bulk_rows),
    }



def run_window_pr_profiles(
    returns: pd.DataFrame,
    cfg: WindowConfig,
    n_components: int = 10,
) -> Dict[str, pd.DataFrame]:
    """Compute rolling-window PR/p profiles.

    ``window_pr_profile_long`` stores every eigenvector.  The compact summary
    stores the first ``n_components`` eigenvectors individually plus bulk mean
    and median after those components.
    """
    windows = make_windows(returns, cfg)
    rows: List[Dict[str, float]] = []
    summary_rows: List[Dict[str, float]] = []

    for win_id, (_start, _end, Wraw) in enumerate(windows, start=1):
        W, S = prepare_window_matrix(Wraw, standardize=cfg.standardize)
        eigvals, eigvecs = eigendecomp_desc(S)
        pr = participation_ratio_over_p_all(eigvecs)
        date_start = str(pd.Timestamp(W.index[0]).date()) if hasattr(W.index[0], "date") else str(W.index[0])
        date_end = str(pd.Timestamp(W.index[-1]).date()) if hasattr(W.index[-1], "date") else str(W.index[-1])
        p = S.shape[0]

        for j in range(p):
            rows.append({
                "window": int(win_id),
                "date_start": date_start,
                "date_end": date_end,
                "p": int(p),
                "n_obs": int(W.shape[0]),
                "q_eff": float(p) / float(W.shape[0]),
                "eig_index": int(j + 1),
                "eigenvalue": float(eigvals[j]),
                "pr_over_p": float(pr[j]),
            })

        top = min(int(n_components), p)
        row: Dict[str, float] = {
            "window": int(win_id),
            "date_start": date_start,
            "date_end": date_end,
            "p": int(p),
            "n_obs": int(W.shape[0]),
            "q_eff": float(p) / float(W.shape[0]),
        }
        for j in range(1, top + 1):
            row[f"u{j}"] = float(pr[j - 1])
        row["bulk_mean"] = float(np.nanmean(pr[top:])) if p > top else np.nan
        row["bulk_median"] = float(np.nanmedian(pr[top:])) if p > top else np.nan
        summary_rows.append(row)

    return {
        "window_pr_profile_long": pd.DataFrame(rows),
        "window_pr_profile_summary": pd.DataFrame(summary_rows),
    }


def plot_dimension_spectral_scaling(
    spectral: pd.DataFrame,
    out_path_no_ext: str | Path,
    title: Optional[str] = None,
    pc: Optional[float] = None,
    true_k: int = 4,
    n_eigs_to_plot: int = 10,
    semilog=None,
    unit_noise=False,
) -> None:
    if spectral.empty:
        return

    df = spectral.sort_values("p").copy()

    if "mp_edge" not in df.columns and "lambda_plus_mean" in df.columns:
        df["mp_edge"] = df["lambda_plus_mean"]

    available_eigs = [
        int(c.split("_")[-1])
        for c in df.columns
        if c.startswith("mean_eig_")
    ]
    n_eigs_to_plot = min(n_eigs_to_plot, max(available_eigs))

    set_publication_style()
    x = df["p"].to_numpy()

    fig, ax = plt.subplots(figsize=(6.8, 4.8))

    ax.fill_between(
        x,
        df["sd_lo_eig_1"].to_numpy(),
        df["sd_hi_eig_1"].to_numpy(),
        alpha=0.20,
    )


    if semilog==None or unit_noise:
        ax.plot(
            x,
            df["mean_eig_1"],
            linewidth=1,
            alpha=0.7,
            label=r"$\langle \tilde{\lambda}_1 \rangle$",
            )

    for j in range(2, n_eigs_to_plot + 1):
        col = f"mean_eig_{j}"
        if col not in df.columns:
            continue

        if 2 <= j <= true_k:
            label = (
                rf"$\langle \tilde{{\lambda}}_2\rangle,\ldots,"
                rf"\langle\tilde{{\lambda}}_{{{true_k}}}\rangle$"
                if j == 2 else None
            )
            ax.plot(
                x,
                df[col],
                linewidth=0.8,
                alpha=0.65,
                color="green",
                label=label,
            )
        else:
            label = (
                rf"$\langle \tilde{{\lambda}}_{{{true_k + 1}}}\rangle,\ldots,"
                rf"\langle\tilde{{\lambda}}_{{{n_eigs_to_plot}}}\rangle$"
                if j == true_k + 1 else None
            )
            ax.plot(
                x,
                df[col],
                linewidth=0.8,
                alpha=0.55,
                color="red",
                label=label,
            )

    if "hard_lam_1" in df.columns and semilog==None:
        ax.plot(
            x,
            df["hard_lam_1"],
            linewidth=1,
            linestyle="--",
            color="black",
            label=r"$\hat{\lambda}_1^{\mathrm{H}}$",
        )

    if "pop_lam_1" in df.columns and semilog==None:
        ax.plot(
            x,
            df["pop_lam_1"],
            linewidth=1,
            label=r"$\lambda_1$",
        )

    if "mp_edge" in df.columns:
        ax.plot(
            x,
            df["mp_edge"],
            color="red",
            label=r"$\lambda_+$",
            linestyle=":",
            linewidth=1.5,
        )

    if (
        "hard_lam_2_to_k" in df.columns
        and np.isfinite(df["hard_lam_2_to_k"].to_numpy()).any()
    ):
        ax.plot(
            x,
            df["hard_lam_2_to_k"],
            alpha=1,
            color="green",
            label=r"$\hat{\lambda}_{2:4}^{\mathrm{H}}$",
            linestyle="--",
            linewidth=1.5,
        )

    if pc is not None and np.isfinite(pc):
        ax.axvline(
            float(pc),
            linestyle=":",
            linewidth=1.0,
            alpha=0.7,
            color="gray",
            label=r"$p_c$",
        )

    ax.set_xlabel(r"$p$")
    ax.set_ylabel("Eigenvalue")


    ax.set_xlim([x.min(), x.max()])
    ax.set_ylim(bottom=0.01)
    ax.grid(False)
    
    if semilog=="yes":
        ax.set_yscale('log')
        if not unit_noise:
            ax.set_ylim(top=0.03)
        ax.legend(loc="best", frameon=True, fontsize=8)
    else:
        ax.legend(loc="upper left", frameon=True, fontsize=8)


    savefig_dual(fig, out_path_no_ext)



def plot_dimension_factor_count_scaling(
    summary_long: pd.DataFrame,
    out_path_no_ext: str | Path,
    true_r: Optional[int] = None,
    pc: Optional[float] = None,
    title: Optional[str] = None,
    png_only: bool = False,
) -> None:
    if summary_long.empty:
        return
    set_publication_style()
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    specs = [
        ("mp_edge", "MP upper edge", 1.3),
        ("tw_1pct", "Tracy-Widom 1%", 1.3),
        ("onatski_1pct", "Onatski 1%", 1.3),
        ("global_auto", "IGF", 1.3),
        ("mp_iterative_no_pr", "Iterative MP without PR", 1.3),
        ("mp_fixed_pr", "Fixed MP with PR", 1.3),
        ("mp_fixed_no_pr", "Fixed MP without PR", 1.3),
    ]
    for method, label, lw in specs:
        sub = summary_long[summary_long["method"] == method].sort_values("p")
        if sub.empty:
            continue
        x = sub["p"].to_numpy(dtype=float)
        ax.fill_between(x, sub["ci95_lo"].to_numpy(dtype=float), sub["ci95_hi"].to_numpy(dtype=float), alpha=0.12)
        ax.plot(x, sub["mean"].to_numpy(dtype=float), markevery=max(1, len(x)//10), markersize=4, linewidth=lw, label=label,
                linestyle={"mp_iterative_no_pr": "--", "mp_fixed_pr": ":"}.get(method, "-"))
    if true_r is not None:
        ax.axhline(float(true_r), linestyle="--", linewidth=1.1, color="black", label=f"True r={true_r}")
    if pc is not None and np.isfinite(pc):
        ax.axvline(float(pc), linestyle="--", color="gray", linewidth=1.0, alpha=0.75, label=r"$p_c$")
    ax.set_xlabel(r"$p$")
    ax.set_ylabel("Number of factors")

    ax.set_xlim(summary_long["p"].min(), summary_long["p"].max())
    ax.legend(loc="upper left", frameon=True, fontsize=8)
    if png_only:
        out = Path(out_path_no_ext).with_suffix(".png")
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
    else:
        savefig_dual(fig, out_path_no_ext)



def plot_window_pr_first_components(
    summary: pd.DataFrame,
    out_path_no_ext: str | Path,
    title: Optional[str] = None,
    pr_threshold: Optional[float] = None,
    n_components: int = 10,
    x_axis: str = "date",
) -> None:
    """Plot rolling-window PR/p for the first eigenvectors.

    Brown uses synthetic dates, so it is plotted against the window number.
    Empirical data keep the calendar-date labels.
    """
    if summary.empty:
        return
    set_publication_style()
    x = np.arange(len(summary))
    fig, ax = plt.subplots(figsize=(7.4, 4.2))

    for j in range(1, int(n_components) + 1):
        col = f"u{j}"
        if col not in summary.columns:
            continue
        ax.plot(
            x,
            summary[col].to_numpy(dtype=float),
            linewidth=1.8 if j == 1 else 1.0,
            label=rf"$\tilde{{u}}_{{{j}}}$",
        )

    if "bulk_mean" in summary.columns:
        ax.plot(x, summary["bulk_mean"], linewidth=1.0, linestyle="--", color="brown",label="bulk mean")

    ax.axhline(1.0 / 3.0, linestyle="--", linewidth=1.0, color="black", alpha=0.8, label=r"$1/3$")
    if pr_threshold is not None:
        ax.axhline(float(pr_threshold), linestyle="--", linewidth=0.9, alpha=0.7, label=r"$\tau$")

    tick_step = max(1, len(x) // 8)
    ax.set_xticks(x[::tick_step])
    if x_axis == "window":
        ax.set_xticklabels([str(int(i + 1)) for i in x[::tick_step]])
        ax.set_xlabel("Window")
    else:
        ax.set_xticklabels(summary["date_end"].astype(str).iloc[::tick_step], rotation=45, ha="right")
        ax.set_xlabel("date")

    ax.set_ylabel(r"$PR$ / $p$")
    ax.set_ylim(0.0, 1.0)
    ax.legend(loc="upper left", frameon=True, fontsize=8, ncols=1)
    savefig_dual(fig, out_path_no_ext)


def plot_window_pr_heatmap(
    long_df: pd.DataFrame,
    out_path_no_ext: str | Path,
    max_components: int = 30,
    title: Optional[str] = None,
) -> None:
    if long_df.empty:
        return
    set_publication_style()
    sub = long_df[long_df["eig_index"] <= int(max_components)].copy()
    if sub.empty:
        return
    mat = sub.pivot(index="eig_index", columns="window", values="pr_over_p").sort_index(axis=0).sort_index(axis=1)
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    im = ax.imshow(mat.to_numpy(), origin="lower", aspect="auto", vmin=0.0, vmax=1.0)
    ax.set_xlabel("Window")
    ax.set_ylabel("Eigenvector index")
    ax.set_yticks(np.arange(mat.shape[0]))
    ax.set_yticklabels([str(i) for i in mat.index])
    cbar = fig.colorbar(im, ax=ax, shrink=0.90)
    cbar.set_label(r"PR / $p$")
    savefig_dual(fig, out_path_no_ext)


def save_additional_mode_tables(mode: str, pack: Dict[str, pd.DataFrame], table_dir: str | Path) -> None:
    table_dir = Path(table_dir)
    for key in [
        "dimension_spectral_scaling",
        "dimension_factor_count_replications",
        "dimension_factor_count_summary_long",
        "dimension_pr_group_summary",
        "dimension_pr_bulk_quantiles",
        "window_pr_profile_long",
        "window_pr_profile_summary",
    ]:
        if key in pack and isinstance(pack[key], pd.DataFrame):
            write_table(pack[key], table_dir / f"{mode}_{key}.csv")


def load_additional_mode_tables(mode: str, table_dir: str | Path) -> Dict[str, pd.DataFrame]:
    table_dir = Path(table_dir)
    pack: Dict[str, pd.DataFrame] = {}
    for key in [
        "dimension_spectral_scaling",
        "dimension_factor_count_replications",
        "dimension_factor_count_summary_long",
        "dimension_pr_group_summary",
        "dimension_pr_bulk_quantiles",
        "window_pr_profile_long",
        "window_pr_profile_summary",
    ]:
        path = table_dir / f"{mode}_{key}.csv"
        if path.exists():
            pack[key] = pd.read_csv(path)
    return pack



# =============================================================================
# Split-pipeline figure helpers
# =============================================================================


def make_window_pr_profile_figures(
    brown_pack: Dict[str, pd.DataFrame],
    empirical_pack: Dict[str, pd.DataFrame],
    fig_dir: str | Path,
    pr_threshold: Optional[float] = 0.30,
) -> None:
    """Rolling-window PR figures.

    The output is intentionally limited to one line plot of the first ten
    eigenvectors and one heatmap per dataset.  Individual per-window profile
    figures are not generated.
    """
    fig_dir = Path(fig_dir)
    for mode, pack in [("brown", brown_pack), ("empirical", empirical_pack)]:
        x_axis = "window" if mode == "brown" else "date"
        if "window_pr_profile_summary" in pack:
            # Figure: PR/p for u_1,...,u_10 across rolling windows.
            plot_window_pr_first_components(
                pack["window_pr_profile_summary"],
                fig_dir / f"{mode}_fig_window_pr_first_components",
                pr_threshold=pr_threshold,
                n_components=5,
                x_axis=x_axis,
            )
        if "window_pr_profile_long" in pack:
            # Figure: PR/p heatmap for u_1,...,u_10 across rolling windows.
            plot_window_pr_heatmap(
                pack["window_pr_profile_long"],
                fig_dir / f"{mode}_fig_window_pr_heatmap",
                max_components=10,
            )


def make_window_analysis_figures(
    brown_pack: Dict[str, pd.DataFrame],
    empirical_pack: Dict[str, pd.DataFrame],
    fig_dir: str | Path,
    brown_true_r: int = 4,
    pr_threshold: Optional[float] = 0.30,
) -> None:
    """All rolling-window figures, excluding dimension-scaling outputs."""
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    make_window_count_and_sensitivity_figures(
        brown_pack=brown_pack,
        empirical_pack=empirical_pack,
        fig_dir=fig_dir,
        brown_true_r=brown_true_r,
    )
    make_window_pr_profile_figures(
        brown_pack=brown_pack,
        empirical_pack=empirical_pack,
        fig_dir=fig_dir,
        pr_threshold=pr_threshold,
    )

def _brown_pc_values_from_dimension_table(
    brown_pack: Dict[str, pd.DataFrame],
    fallback_fixed_q: Optional[float] = None,
) -> Tuple[Optional[float], Optional[float]]:
    """Return (fixed-n p_c, fixed-q p_c) from the Brown dimension table.

    The fixed-n value belongs to the Brown spectral figure.  The fixed-q value
    belongs to the factor-count transition and the PR/IPR diagnostic.
    """
    pc_fixed_n: Optional[float] = None
    pc_fixed_q: Optional[float] = fallback_fixed_q

    spec = brown_pack.get("dimension_spectral_scaling")
    if isinstance(spec, pd.DataFrame) and not spec.empty:
        if "harding_pc_fixed_n" in spec.columns:
            vals = pd.to_numeric(spec["harding_pc_fixed_n"], errors="coerce").dropna()
            if not vals.empty:
                pc_fixed_n = float(vals.iloc[0])
        elif "harding_pc" in spec.columns:
            vals = pd.to_numeric(spec["harding_pc"], errors="coerce").dropna()
            if not vals.empty:
                pc_fixed_n = float(vals.iloc[0])

        if "harding_pc_fixed_q" in spec.columns:
            vals = pd.to_numeric(spec["harding_pc_fixed_q"], errors="coerce").dropna()
            if not vals.empty:
                pc_fixed_q = float(vals.iloc[0])

    pr = brown_pack.get("dimension_pr_group_summary")
    if isinstance(pr, pd.DataFrame) and "harding_pc_fixed_q" in pr.columns:
        vals = pd.to_numeric(pr["harding_pc_fixed_q"], errors="coerce").dropna()
        if not vals.empty:
            pc_fixed_q = float(vals.iloc[0])

    return pc_fixed_n, pc_fixed_q

def make_dimension_scaling_figures(
    brown_pack: Dict[str, pd.DataFrame],
    empirical_pack: Dict[str, pd.DataFrame],
    fig_dir: str | Path,
    brown_true_r: int = 4,
    brown_pc: Optional[float] = None,
) -> None:
    """Only the Brown/empirical p-dimension scaling figures."""
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    brown_pc_fixed_n, brown_pc_fixed_q = _brown_pc_values_from_dimension_table(
        brown_pack,
        fallback_fixed_q=brown_pc,
    )

    if "dimension_spectral_scaling" in brown_pack:
        # Figure: Brown eigenvalue scaling at fixed n.
        plot_dimension_spectral_scaling(
            brown_pack["dimension_spectral_scaling"],
            fig_dir / "brown_fig_dimension_spectral_scaling",
            title=None,
            pc=brown_pc_fixed_n,
            true_k=brown_true_r,
            n_eigs_to_plot=10,
        )
        # Figure: same Brown spectral scaling with a log y-axis for weak spikes.
        plot_dimension_spectral_scaling(
            brown_pack["dimension_spectral_scaling"],
            fig_dir / "brown_fig_dimension_spectral_scaling_log",
            title=None,
            pc=brown_pc_fixed_n,
            true_k=brown_true_r,
            n_eigs_to_plot=10,
            semilog="yes"
        )
    if "dimension_factor_count_summary_long" in brown_pack:
        # Figure: factor-count transition with fixed q=p/n.
        plot_dimension_factor_count_scaling(
            brown_pack["dimension_factor_count_summary_long"],
            fig_dir / "brown_fig_dimension_factor_count_scaling",
            true_r=brown_true_r,
            pc=brown_pc_fixed_q,
        )
    if "dimension_pr_group_summary" in brown_pack and "dimension_pr_bulk_quantiles" in brown_pack:
        # Figure: PR/IPR dimension scaling with fixed q=p/n.
        plot_participation_ratio_dimension_scaling(
            brown_pack["dimension_pr_group_summary"],
            brown_pack["dimension_pr_bulk_quantiles"],
            fig_dir / "brown_fig_dimension_pr_scaling",
            factor_k_ref=brown_true_r,
            pc=brown_pc_fixed_q,
            n_components=5,
        )

    if "dimension_spectral_scaling" in empirical_pack:
        # Figure: empirical eigenvalue scaling using rolling-window replications.
        plot_dimension_spectral_scaling(
            empirical_pack["dimension_spectral_scaling"],
            fig_dir / "empirical_fig_dimension_spectral_scaling",
            pc=None,
            true_k=brown_true_r,
            n_eigs_to_plot=10,
            
        )
        # Figure: empirical eigenvalue scaling with a log y-axis.
        plot_dimension_spectral_scaling(
            empirical_pack["dimension_spectral_scaling"],
            fig_dir / "empirical_fig_dimension_spectral_scaling_log",
            title=None,
            pc=None,
            true_k=brown_true_r,
            n_eigs_to_plot=10,
            semilog="yes"
        )
    if "dimension_factor_count_summary_long" in empirical_pack:
        # Figure: empirical factor-count scaling under fixed q=p/n.
        plot_dimension_factor_count_scaling(
            empirical_pack["dimension_factor_count_summary_long"],
            fig_dir / "empirical_fig_dimension_factor_count_scaling",
            true_r=None,
            pc=None,
        )
    if "dimension_pr_group_summary" in empirical_pack and "dimension_pr_bulk_quantiles" in empirical_pack:
        # Figure: empirical PR/IPR dimension scaling under fixed q=p/n.
        plot_participation_ratio_dimension_scaling(
            empirical_pack["dimension_pr_group_summary"],
            empirical_pack["dimension_pr_bulk_quantiles"],
            fig_dir / "empirical_fig_dimension_pr_scaling",
            factor_k_ref=brown_true_r,
            pc=None,
            n_components=5,
        )


def calibration_table(reps, groups):
    rows = []
    for key, g in reps.groupby(groups):
        selected = g.lead_mp.astype(bool)
        for tau in PR_GRID:
            kept = selected & (g.lead_pr >= tau)
            rows.append({groups: key, "tau": tau, "samples": len(g),
                         "spectral": int(selected.sum()), "joint": int(kept.sum()),
                         "joint_rate": kept.mean(),
                         "retention": kept.sum() / selected.sum() if selected.any() else np.nan,
                         "mean_overlap2": g.loc[selected, "lead_overlap2"].mean()})
    return pd.DataFrame(rows)


def plot_window_model(mode, pack, fig, truth, tau):
    axis = "date" if mode == "empirical" else "window"
    plot_counts(pack["counts"], fig / f"{mode}_fig_counts_comparison", truth, axis)
    plot_pr_sensitivity_mean(pack["global_summary"], fig / f"{mode}_fig_pr_sensitivity_mean_median", truth)
    plot_pr_sensitivity_boxplot(pack["counts_by_window"], fig / f"{mode}_fig_pr_sensitivity_boxplot", truth)
    plot_window_pr_first_components(pack["window_pr_profile_summary"], fig / f"{mode}_fig_window_pr_first_components",
                                    pr_threshold=tau, n_components=5, x_axis=axis)
    plot_window_pr_heatmap(pack["window_pr_profile_long"], fig / f"{mode}_fig_window_pr_heatmap", max_components=10)


def plot_spike_dimension(mode, pack, fig):
    target = int(mode == "extended")
    spec = pack.get("dimension_spectral_scaling")
    if spec is not None:
        pc_n = spec.reference_pc_fixed_n.iloc[0]
        for suffix, log in [("", None), ("_log", "yes")]:
            plot_dimension_spectral_scaling(spec, fig / f"{mode}_fig_dimension_spectral_scaling{suffix}",
                                           pc=pc_n, true_k=1, semilog=log, unit_noise=True)
    pc_q = spec.reference_pc_fixed_q.iloc[0] if spec is not None else None
    plot_dimension_factor_count_scaling(pack["dimension_factor_count_summary_long"],
                                        fig / f"{mode}_fig_dimension_factor_count_scaling", target, pc_q)
    if "dimension_pr_group_summary" in pack:
        plot_participation_ratio_dimension_scaling(pack["dimension_pr_group_summary"],
            pack["dimension_pr_bulk_quantiles"], fig / f"{mode}_fig_dimension_pr_scaling",
            factor_k_ref=int(mode != "noise"), pc=pc_q, n_components=5, ymin=0.01)
    cal = pack["calibration"]
    set_publication_style()
    graph, axes = plt.subplots(1, 2, figsize=(9, 3.7), sharey=True)
    for tau, g in cal.groupby("tau"):
        for ax, col in zip(axes, ("joint_rate", "retention")):
            ax.plot(g.p, g[col], label=f"{tau:.2f}", linewidth=2 if tau == 0.3 else 1)
    for ax, title in zip(axes, ("Leading mode passes MP and PR", "PR retention given MP")):
        ax.set(title=title, xlabel="p", ylim=(-0.02, 1.02))
    axes[0].set_ylabel("Monte Carlo fraction")
    axes[1].legend(title="τ", fontsize=7, ncols=2)
    graph.tight_layout()
    savefig_dual(graph, fig / f"{mode}_fig_dimension_tau_calibration")


def paired_ablation_summary(replications, target):
    """Within-replication effects on absolute error relative to the global-count target."""
    rows = []
    for p, g in replications.groupby("p"):
        err_full = (g.global_auto - target).abs()
        for method in ("mp_iterative_no_pr", "mp_fixed_pr"):
            gain = (g[method] - target).abs() - err_full
            stats = summarize_values(gain)
            rows.append({"p": p, "target": target, "comparator": method, "replications": len(g),
                         "mean_error_reduction": stats["mean"],
                         "ci95_lo": stats["ci95_lo"] if len(g) > 1 else np.nan,
                         "ci95_hi": stats["ci95_hi"] if len(g) > 1 else np.nan,
                         "improved": (gain > 0).mean(), "worsened": (gain < 0).mean(),
                         "tied": (gain == 0).mean()})
    return pd.DataFrame(rows)
