"""Estimate factor counts and PR profiles in Brown–Harding and S&P 500 windows."""
import os
from time import perf_counter

# Set before importing NumPy or pandas. Respect explicit shell settings.
if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from pathlib import Path
from dataclasses import replace
import numpy as np
import pandas as pd
from experiment import configuration, parser, save_result
from figures import window_figures, plot_window_pr_comparison
from model import (detect, load_critical_tables, load_empirical_returns, make_brown_returns,
                   make_windows, pr_counts, sha256_file, save_json)
from settings import BROWN, WINDOW, WINDOW_MODEL


def analyze_windows(returns, mode, cfg, thresholds, critical):
    """Scan up to p ranks per window and reuse the spectral path across thresholds."""
    assets = returns.shape[1]
    cfg = replace(cfg, k_max=assets if cfg.p_i is None else min(cfg.p_i, assets))
    rows, sensitivity, profiles = [], [], []
    pr_by_window = []
    n = round(cfg.k_max / cfg.q)
    total = min(cfg.m, (len(returns) - n) // cfg.delta + 1)
    loop_start = perf_counter()
    for window, (_, _, sample) in enumerate(make_windows(returns, cfg), start=1):
        # Use the dense NumPy correlation path for complete observations.
        values = sample.to_numpy(dtype=float)
        data = values if cfg.standardize and np.isfinite(values).all() else sample
        counts, history, _ = detect(data, cfg, *critical, ablations=True)
        counts["clipping_upper"] = counts.pop("mp_edge")

        candidates = history.loc[history.spectral_detect, "pr_over_p"]
        pr = history.attrs["pr_over_p_all"]
        # detect returns descending eigenpairs. Store PR/p in ascending eigenvalue order for the joint plot.
        pr_by_window.append(pr[::-1].copy())
        counts["igf_k15"] = int(history.iloc[:15]["detect"].sum())
        rows.append(dict(counts, window=window, date_end=sample.index[-1]))
        for tau in thresholds:
            sensitivity.append({"window": window, "pr_fraction_min": tau,
                                "global_auto": int((candidates >= tau).sum()),
                                "mp_iterative_no_pr": counts["mp_iterative_no_pr"],
                                "mp_fixed_no_pr": counts["mp_fixed_no_pr"],
                                "mp_edge": counts["clipping_upper"],
                                **pr_counts(pr, counts["mp_fixed_no_pr"], counts["clipping_upper"], tau)})
        if mode == "brown":
            row = {f"u{j + 1}": value for j, value in enumerate(pr[:5])}
            # The bulk starts at rank 11.
            profiles.append(dict(row, window=window, bulk_mean=pr[10:].mean()))
        elapsed = perf_counter() - loop_start
        print(f"[{mode}] {window}/{total} | IGF={counts['global_auto']} | "
              f"{elapsed:.1f} s | ETA {elapsed * (total - window) / window:.1f} s", flush=True)
    by_window = pd.DataFrame(sensitivity)
    summary = by_window.groupby("pr_fraction_min").global_auto.agg(["mean", "median", "std"])
    for method in ("mp_iterative_no_pr", "mp_fixed_pr", "mp_fixed_no_pr", "mp_edge_pr", "mp_edge", "pr_only"):
        summary[method] = by_window.groupby("pr_fraction_min")[method].mean()
    pack = {"counts": pd.DataFrame(rows), "global_summary": summary.reset_index(),
            "counts_by_window": by_window}
    pr_matrix = pd.DataFrame(pr_by_window)
    pack["window_pr_by_rank"] = pd.DataFrame({
        "rank": np.arange(1, cfg.k_max + 1),
        "mean_pr_over_p": pr_matrix.mean(axis=0),
        "std_pr_over_p": pr_matrix.std(axis=0, ddof=1),
        "n_windows": len(pr_matrix),
    })
    if profiles:
        pack["window_pr_profile_summary"] = pd.DataFrame(profiles)
    return pack


def save_count_summary(counts, path, cfg):
    """Summarize the same windows and threshold used in the count plot."""
    p = int(counts.p.iat[0])
    labels = {
        "clipping_upper": (r"MP clásico ($\sigma^2=1$)" if cfg.standardize
                           else "MP con escala estimada (covarianza)"),
        "mp_fixed_no_pr": "MP con varianza estimada una vez",
        "mp_iterative_no_pr": "MP iterativo sin PR",
        "igf_k15": r"IGF con $k_{\max}=15$",
        "global_auto": rf"IGF con $k_{{\max}}={p}$",
    }
    table = counts[list(labels)].agg(["mean", "median", "min", "max"]).T
    table.index = list(labels.values())
    table.index.name = "Estimador"
    table.columns = ["Media", "Mediana", "Mínimo", "Máximo"]
    table["Media"] = table["Media"].map("{:.2f}".format)
    table["Mediana"] = table["Mediana"].map("{:g}".format)
    table[["Mínimo", "Máximo"]] = table[["Mínimo", "Máximo"]].astype(int)
    table.to_csv(path.with_suffix(".csv"))
    lines = [f"% tau={cfg.pr_fraction_min}, p={p}, windows={len(counts)}",
             r"\begin{tabular}{lrrrr}", r"\hline",
             " & ".join([table.index.name, *table.columns]) + r" \\", r"\hline"]
    for row in table.itertuples(name=None):
        lines.append(" & ".join(map(str, row)) + r" \\")
    lines.extend([r"\hline", r"\end{tabular}", ""])
    path.with_suffix(".tex").write_text("\n".join(lines), encoding="utf-8")


def main():
    cli = parser(__doc__)
    cli.add_argument("--model", choices=("both", "all", "brown", "empirical"), default=WINDOW_MODEL)
    cli.add_argument("--max-windows", type=int, default=WINDOW.m)
    cli.add_argument("--price-file", type=Path)
    cli.add_argument("--tau", type=float, default=WINDOW.pr_fraction_min,
                     help="PR/p threshold for window counts and tables (0 to 1)")
    args = cli.parse_args()
    if args.max_windows < 1:
        cli.error("--max-windows must be positive")
    cfg, grid, root, data, meta = configuration(args)
    critical = load_critical_tables(data)
    modes = ("empirical", "brown") if args.model in ("both", "all") else (args.model,)
    prices = args.price_file or data / "sp500_2022.pkl"
    rank_profiles = {}
    empirical = None
    for mode in modes:
        start = perf_counter()
        info = dict(meta, mode=mode)
        if mode == "empirical":
            empirical = load_empirical_returns(prices, "2005-01-03", "2022-12-30")
            returns = empirical
            info.update(price_file=str(prices.resolve()), price_sha256=sha256_file(prices))
        else:
            index = empirical.index if empirical is not None and len(empirical) >= BROWN.n else None
            cols = empirical.columns if empirical is not None and empirical.shape[1] >= BROWN.p else None
            returns = make_brown_returns(BROWN, index, cols)
        pack = analyze_windows(returns, mode, cfg, grid, critical)
        info["window"] = dict(meta["window"], k_max=int(pack["counts"].p.iat[0]))
        info.update(shape=list(returns.shape), n_windows=len(pack["counts"]))
        save_result(pack, root, "window_analysis", mode, info)
        save_count_summary(pack["counts"], root / "tables" / "window_analysis" /
                           f"{mode}_count_summary", cfg)
        if not args.skip_figures:
            fig_dir = root / "figures" / "window_analysis"
            window_figures(pack, fig_dir, info)
            rank_profiles[mode] = pack["window_pr_by_rank"]
            if len(rank_profiles) == 2:
                plot_window_pr_comparison(rank_profiles, fig_dir)

        elapsed = perf_counter() - start
        info.update(execution_time_seconds=round(elapsed, 6),
                    execution_time_minutes=round(elapsed / 60, 6),
                    execution_time_hours=round(elapsed / 3600, 6),
                    openblas_num_threads=os.getenv("OPENBLAS_NUM_THREADS", "default"))
        save_json(info, root / "logs" / f"window_analysis_{mode}.json")
        print(f"[{mode}] Total: {elapsed:.3f} s ({elapsed / 60:.2f} min)", flush=True)


if __name__ == "__main__":
    main()
