"""Rebuild figures from saved tables using the settings of the original run."""
import argparse
import json
from pathlib import Path
import pandas as pd
from figures import dimension_figures, window_figures, plot_window_pr_comparison


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output-dir", required=True, type=Path)
    cli.add_argument("--section", choices=("all", "dimension_scaling", "window_analysis"), default="all")
    cli.add_argument("--model", choices=("both", "all", "brown", "empirical"), default="both")
    args = cli.parse_args()
    root = args.output_dir
    rank_profiles = {}
    rendered = False
    for section, mode in (("dimension_scaling", "brown"), ("window_analysis", "brown"),
                          ("window_analysis", "empirical")):
        if args.section not in ("all", section) or args.model not in ("all", "both", mode):
            continue
        log = root / "logs" / f"{section}_{mode}.json"
        if not log.exists():
            continue
        meta = json.loads(log.read_text())
        if section == "dimension_scaling":
            keys = ("dimension_spectral_scaling", "dimension_pr_group_summary", "dimension_pr_bulk_quantiles",
                    "dimension_factor_count_summary_long")
            render = dimension_figures
        else:
            keys = ["counts", "global_summary"]
            path = root / "tables" / section / f"{mode}_window_pr_by_rank.csv"
            if path.exists():
                rank_profiles[mode] = pd.read_csv(path)
            if mode == "brown":
                keys.append("window_pr_profile_summary")
            render = window_figures
        pack = {key: pd.read_csv(root / "tables" / section / f"{mode}_{key}.csv") for key in keys}
        render(pack, root / "figures_replot" / section, meta)
        rendered = True
    if len(rank_profiles) == 2:
        plot_window_pr_comparison(rank_profiles, root / "figures_replot" / "window_analysis")
    if not rendered:
        cli.error("No completed run matches the selected section and model.")


if __name__ == "__main__":
    main()
