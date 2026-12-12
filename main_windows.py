"""Figures 4–8 for Brown–Harding and/or empirical moving windows."""
from pathlib import Path
from dataclasses import replace
import pandas as pd
from experiment import configuration, parser, save_result
from figures import window_figures
from model import (detect, load_critical_tables, load_empirical_returns, make_brown_returns,
                   make_windows, participation_ratio_over_p_all, sha256_file)
from settings import BROWN, WINDOW, WINDOW_MODEL


def analyze_windows(returns, mode, cfg, thresholds, critical):
    assets = returns.shape[1]
    cfg = replace(cfg, k_max=assets if cfg.p_i is None else min(cfg.p_i, assets))
    rows, sensitivity, profiles = [], [], []
    for window, (_, _, sample) in enumerate(make_windows(returns, cfg), start=1):
        counts, history, vectors = detect(sample, cfg, *critical, ablations=True)
        counts["clipping_upper"] = counts.pop("mp_edge")

        candidates = history.loc[history.spectral_detect, "pr_over_p"]
        fixed_pr = history.attrs["fixed_pr_over_p"]
        counts["mp_fixed_no_pr"] = len(fixed_pr)
        counts["igf_k15"] = int(history.iloc[:15]["detect"].sum())
        rows.append(dict(counts, window=window, date_end=sample.index[-1]))
        for tau in thresholds:
            sensitivity.append({"window": window, "pr_fraction_min": tau,
                                "global_auto": int((candidates >= tau).sum()),
                                "mp_iterative_no_pr": counts["mp_iterative_no_pr"],
                                "mp_fixed_pr": int((fixed_pr >= tau).sum())})
        if mode == "brown":
            pr = participation_ratio_over_p_all(vectors)
            row = {f"u{j + 1}": value for j, value in enumerate(pr[:5])}
            # The bulk starts at rank 11.
            profiles.append(dict(row, window=window, bulk_mean=pr[10:].mean()))
    by_window = pd.DataFrame(sensitivity)
    summary = by_window.groupby("pr_fraction_min").global_auto.agg(["mean", "median", "std"])
    for method in ("mp_iterative_no_pr", "mp_fixed_pr"):
        summary[method] = by_window.groupby("pr_fraction_min")[method].mean()
    pack = {"counts": pd.DataFrame(rows), "global_summary": summary.reset_index(),
            "counts_by_window": by_window}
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
    empirical = None
    for mode in modes:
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
            window_figures(pack, root / "figures" / "window_analysis", info)


if __name__ == "__main__":
    main()
