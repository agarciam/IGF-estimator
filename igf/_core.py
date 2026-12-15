"""Numerical routines shared by the standalone estimator and the paper."""

from __future__ import annotations

from functools import lru_cache
from typing import Sequence, Tuple

import numpy as np
import pandas as pd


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


def mp_edges(gamma: float, sigma2: float = 1.0) -> Tuple[float, float]:
    return sigma2 * (1.0 - np.sqrt(gamma)) ** 2, sigma2 * (1.0 + np.sqrt(gamma)) ** 2


@lru_cache(maxsize=128)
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

    Rows are observations. Standardized samples use a correlation matrix.
    Otherwise the matrix is the centered cross-product divided by n.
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


def _sequential_from_spectrum(eigvals, eigvecs, gamma, k_max, stop_tol, pr_fraction_min):
    """Refit the MP scale on each descending spectral tail, keeping p/n fixed.

    The first failed edge test ends the scan. A failed PR test skips only
    the current rank. History includes the stopping rank when one exists.
    """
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
