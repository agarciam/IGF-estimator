"""Iterative global factor detection, benchmark estimators and sample preparation."""

from __future__ import annotations

import hashlib
import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# Preserve the original model imports for the manuscript scripts and notebooks.
from igf._core import (
    _sequential_from_spectrum, corr_from_data, eigendecomp_desc,
    estimate_sigma2_from_bulk, mp_edges, mp_positive_median,
    participation_ratio, prepare_window_matrix, preproceso,
)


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
    """Prefer local critical tables in data_dir, falling back to critical_values/."""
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

def imputation(
    close: pd.DataFrame | pd.Series,
    ratio: float = 5.0,
    max_price_filter: Optional[float] = 50000.0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Clean prices and compute log returns using the missing-ratio rule."""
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


def make_windows(returns: pd.DataFrame, cfg: WindowConfig) -> Iterator[Tuple[int, int, pd.DataFrame]]:
    """Yield one window at a time in chronological order."""
    total, assets = returns.shape
    p = assets if cfg.p_i is None else min(cfg.p_i, assets)
    n = round(p / cfg.q)
    if p < 1 or total < n:
        raise ValueError(f"No valid windows for {p} assets and {total} observations (need {n}).")
    for start in range(0, min(total - n + 1, cfg.m * cfg.delta), cfg.delta):
        yield start, start + n, returns.iloc[start:start + n, :p]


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

def onatski_statistics(data_window: pd.DataFrame, max_rank: int):
    """Original complex split-sample adjacent-gap statistic with safeguards."""
    data = np.asarray(data_window, dtype=float)
    n_total, _ = data.shape
    n_half = n_total // 2
    if n_half < 5:
        return np.full(max_rank, np.nan)

    data1 = data[:n_half, :]
    data2 = data[n_half:2 * n_half, :]
    X = data1 + 1j * data2
    WUE = (X.conjugate().T @ X) / n_half
    eigs = np.linalg.eigvalsh(WUE).real[::-1]


    k1 = max(7, max_rank - 1)
    if len(eigs) <= k1 + 3:
        return np.full(max_rank, np.nan)
    gaps = -np.diff((eigs[:k1 + 3] - 2) * n_half ** (-2 / 3))
    ratios = np.divide(gaps[:-1], gaps[1:], out=np.full(k1 + 1, np.inf),
                       where=np.abs(gaps[1:]) >= 1e-14)
    return np.maximum.accumulate(ratios[::-1])[::-1][:max_rank]


def detect(returns, cfg, onatski_table, tw_table, *, ablations=False):
    """Estimate factor counts for one n-by-p sample of returns.

    Pass a DataFrame or array and the two tables from load_critical_tables.
    The sample determines p/n. cfg.k_max caps the sequential search.

    Return (counts, history, vectors). counts["global_auto"] is the IGF
    estimate. Each history row records a tested rank and its two decisions.
    Columns of vectors follow descending eigenvalues. With ablations=True,
    counts includes alternative rules and history.attrs["pr_over_p_all"]
    contains the normalized participation ratios of the entire basis.
    """
    data, matrix = prepare_window_matrix(returns, standardize=cfg.standardize)
    n, p = data.shape
    q = p / n
    values, vectors = eigendecomp_desc(matrix)
    count, history = _sequential_from_spectrum(
        values, vectors, q, cfg.k_max, cfg.stop_tol, cfg.pr_fraction_min
    )
    scale = 1.0 if cfg.standardize else history.sigma2_hat.iat[0]
    counts = {
        "p": p, "n": n, "global_auto": count,
        "mp_edge": int(np.sum(values > mp_edges(q, scale)[1])),
        "tw_1pct": test_tw_scaled(values[::-1], n, tw_table, 0.01, scale),
        "onatski_1pct": test_onatski(onatski_table, onatski_statistics(data, cfg.onatski_kmax)),
    }
    if ablations:
        edge = history.lambda_plus.iat[0] * (1 + cfg.stop_tol)
        fixed_k = int(np.sum(values[:cfg.k_max] > edge))
        pr = participation_ratio_over_p_all(vectors)
        history.attrs["pr_over_p_all"] = pr
        counts["mp_fixed_no_pr"] = fixed_k
        counts.update(pr_counts(pr, fixed_k, counts["mp_edge"], cfg.pr_fraction_min))
        counts["mp_iterative_no_pr"] = int(history.spectral_detect.sum())
    return counts, history, vectors


def pr_counts(pr, fixed_k, edge_k, tau):
    """PR/p is ordered by descending eigenvalue. PR alone scans the full basis."""
    passed = pr >= tau
    return {"mp_fixed_pr": int(passed[:fixed_k].sum()),
            "mp_edge_pr": int(passed[:edge_k].sum()),
            "pr_only": int(passed.sum())}
