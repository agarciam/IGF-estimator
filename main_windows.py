"""Figures 4–8 for Brown–Harding and/or empirical moving windows."""
from pathlib import Path
import pandas as pd
from experiment import configuration, parser, save_result
from figures import window_figures
from model import (detect, load_critical_tables, load_empirical_returns, make_brown_returns,
                   make_windows, participation_ratio_over_p_all, sha256_file)
from settings import BROWN, WINDOW, WINDOW_MODEL


def analyze_windows(returns, mode, cfg, thresholds, critical):
    rows, sensitivity, profiles = [], [], []
    for window, (_, _, sample) in enumerate(make_windows(returns, cfg), start=1):
        counts, history, vectors = detect(sample, cfg, *critical)
        counts["clipping_upper"] = counts.pop("mp_edge")
        rows.append(dict(counts, window=window, date_end=sample.index[-1]))
        candidates = history.loc[history.spectral_detect, "pr_over_p"]
        for tau in thresholds:
            sensitivity.append({"window": window, "pr_fraction_min": tau,
                                "global_auto": int((candidates >= tau).sum())})
        if mode == "brown":
            pr = participation_ratio_over_p_all(vectors)
            row = {f"u{j + 1}": value for j, value in enumerate(pr[:5])}
            # Preserve the original profile's bulk convention (ranks 11 onward).
            profiles.append(dict(row, window=window, bulk_mean=pr[10:].mean()))
    by_window = pd.DataFrame(sensitivity)
    summary = by_window.groupby("pr_fraction_min").global_auto.agg(["mean", "median", "std"])
    pack = {"counts": pd.DataFrame(rows), "global_summary": summary.reset_index(),
            "counts_by_window": by_window}
    if profiles:
        pack["window_pr_profile_summary"] = pd.DataFrame(profiles)
    return pack


def main():
    cli = parser(__doc__)
    cli.add_argument("--model", choices=("both", "all", "brown", "empirical"), default=WINDOW_MODEL)
    cli.add_argument("--max-windows", type=int, default=WINDOW.m)
    cli.add_argument("--price-file", type=Path)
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
        info.update(shape=list(returns.shape), n_windows=len(pack["counts"]))
        save_result(pack, root, "window_analysis", mode, info)
        if not args.skip_figures:
            window_figures(pack, root / "figures" / "window_analysis", info)


if __name__ == "__main__":
    main()
