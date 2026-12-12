"""Brown–Harding Monte Carlo experiments at fixed n and fixed p/n."""
from dataclasses import replace
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from model import (BrownConfig, WindowConfig, make_brown_returns, eigendecomp_desc,
                   participation_ratio_over_p_all, detect)

COUNT_METHODS = ("mp_edge", "tw_1pct", "onatski_1pct", "global_auto", "mp_iterative_no_pr", "mp_fixed_pr")

def summarize_values(values: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"mean": np.nan, "std": np.nan, "sd_lo": np.nan, "sd_hi": np.nan, "ci95_lo": np.nan, "ci95_hi": np.nan, "n": 0}
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else np.nan
    half_width = 1.96 * std / np.sqrt(arr.size) if arr.size > 1 else np.nan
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


def run_brown_dimension_scaling(
    brown_cfg: BrownConfig,
    cfg: WindowConfig,
    onatski_table: Optional[pd.DataFrame],
    tw_table: Optional[np.ndarray],
    p_grid: Sequence[int],
    mc_reps: int = 100,
    n_fixed_spectral: int = 400,
    n_eigs_to_save: int = 10,
    tau_grid: Sequence[float] = (0.25, 0.30, 0.35),
) -> Dict[str, pd.DataFrame]:
    """Brown dimension-scaling experiment with separated sampling regimes.

    Spectral scaling uses fixed ``n_fixed_spectral``.  PR/IPR scaling and
    factor-count scaling use fixed q=p/n through ``n=round(p/cfg.q)``.  The PR
    tables store the first ``n_eigs_to_save`` eigenvectors individually.
    """
    calibration_rows = []
    rank = brown_cfg.K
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
            spectral_cfg = replace(brown_cfg, p=p, n=n_fixed_spectral,
                                   seed=make_replication_seed(brown_cfg.seed, p, rep))
            R_spectral = make_brown_returns(spectral_cfg)
            eigvals_spectral, _ = brown_cov_eigendecomp_from_returns(R_spectral, demean=False)
            eig_store.append(eigvals_spectral[:n_eigs_to_save])

            # Figures brown_fig_dimension_pr_scaling and factor-count scaling: fixed q.
            q_cfg = _brown_fixed_q_config(brown_cfg, cfg.q, p, rep)
            R_q = make_brown_returns(q_cfg)
            _eigvals_q, eigvecs_q = brown_cov_eigendecomp_from_returns(R_q, demean=False)
            pr = participation_ratio_over_p_all(eigvecs_q)

            for j in range(1, min(int(n_eigs_to_save), len(pr)) + 1):
                pr_by_eig[j].append(float(pr[j - 1]))

            if p > rank:
                pr_bulk_all.extend(pr[rank:].tolist())

            one, history, _ = detect(R_q, cfg, onatski_table, tw_table, ablations=True)
            candidates = history.loc[history.spectral_detect]
            for tau in tau_grid:
                kept = candidates.loc[candidates.pr_over_p >= tau]
                row = {"p": p, "rep": rep, "tau": tau, "count": len(kept),
                       "abs_error": abs(len(kept) - rank)}
                for label, lo, hi in (("leading", 1, 1), ("weak_ranks", 2, rank),
                                      ("later_ranks", rank + 1, cfg.k_max)):
                    row[label + "_candidates"] = int(candidates.component.between(lo, hi).sum())
                    row[label + "_retained"] = int(kept.component.between(lo, hi).sum())
                calibration_rows.append(row)
            one["rep"] = int(rep)
            count_rows.append(one)

        eig_mat = np.vstack(eig_store)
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
                    "harding_pc_fixed_q": pc_fixed_q,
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
                    "harding_pc_fixed_q": pc_fixed_q,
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
            f"[Brown dimension] p={p}, n_spectral={n_fixed_spectral}, "
            f"n_q={n_q}, q={q_eff:.3f}, MC={mc_reps}"
        )

    count_summary = _summarize_dimension_replications(
        count_rows,
        COUNT_METHODS,
    )
    return {
        "tau_replications": pd.DataFrame(calibration_rows),
        "paired_ablations": paired_ablation_summary(pd.DataFrame(count_rows), rank),
        "dimension_spectral_scaling": pd.DataFrame(spectral_rows),
        "dimension_factor_count_replications": pd.DataFrame(count_rows),
        "dimension_factor_count_summary_long": count_summary,
        "dimension_pr_group_summary": pd.DataFrame(pr_group_rows),
        "dimension_pr_bulk_quantiles": pd.DataFrame(bulk_rows),
    }
