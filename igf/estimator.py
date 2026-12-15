"""Public interface for one sample of returns."""

from numbers import Integral, Real

import numpy as np

from ._core import _sequential_from_spectrum, eigendecomp_desc, prepare_window_matrix


class IGF:
    """Estimate the number of global factors in an observations-by-assets matrix.

    tau is the minimum participation ratio divided by the number of assets.
    k_max limits the number of ranks inspected (None uses all assets).
    standardize=True uses correlations, False uses centered covariance with
    divisor n. The search stops at the first failed spectral test.
    """

    def __init__(self, tau=0.30, k_max=None, standardize=True):
        self.tau = tau
        self.k_max = k_max
        self.standardize = standardize

    def fit(self, X):
        """Fit a real, finite matrix or DataFrame and return self.

        n_factors_ counts accepted ranks. history_ includes the stopping rank
        if reached. eigenvectors_ contains the full basis in descending
        eigenvalue order. components_ contains accepted one-based rank numbers.
        """
        if isinstance(self.tau, bool) or not isinstance(self.tau, Real) or not 0 <= self.tau <= 1:
            raise ValueError("tau must be a number in [0, 1].")
        if self.k_max is not None and (
            isinstance(self.k_max, bool) or not isinstance(self.k_max, Integral) or self.k_max < 1
        ):
            raise ValueError("k_max must be a positive integer or None.")
        if not isinstance(self.standardize, (bool, np.bool_)):
            raise ValueError("standardize must be a boolean.")
        if np.iscomplexobj(X):
            raise ValueError("X must be real.")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] < 1:
            raise ValueError("Expected at least two observations and one column.")
        if not np.isfinite(X).all():
            raise ValueError("Remove or impute missing and infinite values before fitting.")
        if self.standardize and np.any(np.ptp(X, axis=0) == 0):
            raise ValueError("Remove constant columns before estimating correlations.")

        n, p = X.shape
        limit = p if self.k_max is None else min(p, int(self.k_max))
        _, matrix = prepare_window_matrix(X, standardize=self.standardize)
        values, vectors = eigendecomp_desc(matrix)
        count, history = _sequential_from_spectrum(values, vectors, p / n, limit, 0.0, self.tau)

        self.n_samples_, self.n_features_in_ = n, p
        self.n_factors_ = count
        self.history_ = history
        self.components_ = history.loc[history["detect"], "component"].to_numpy(dtype=int)
        self.eigenvalues_, self.eigenvectors_ = values, vectors
        self.counts_ = {"n": n, "p": p, "global_auto": count}
        return self
