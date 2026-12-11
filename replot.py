#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Regenerate figures from separated CSV tables only.

Input tables:
  outputs_<run-id>/tables/window_analysis/
  outputs_<run-id>/tables/dimension_scaling/

Replot outputs:
  outputs_<run-id>/figures_replot/window_analysis/
  outputs_<run-id>/figures_replot/dimension_scaling/

Run:
  python replot.py --output-dir outputs_baseline
  python replot.py --output-dir outputs_baseline --section dimension_scaling
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from function import (
    plot_pr_localization,
    plot_dimension_factor_count_scaling,
    load_additional_mode_tables,
    load_mode_tables,
    make_dimension_scaling_figures,
    make_window_analysis_figures,
)


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def replot_window_analysis(
    out_dir: Path,
    brown_true_r: int,
    pr_threshold: Optional[float],
) -> None:
    table_dir = out_dir / "tables" / "window_analysis"
    fig_dir = out_dir / "figures_replot" / "window_analysis"
    fig_dir.mkdir(parents=True, exist_ok=True)

    meta = read_json(out_dir / "logs" / "window_analysis_metadata.json")
    if pr_threshold is None:
        pr_threshold = meta.get("window_config", {}).get("pr_fraction_min", 0.30)
    brown_pack = load_mode_tables("brown", table_dir)
    empirical_pack = load_mode_tables("empirical", table_dir)
    brown_pack.update(load_additional_mode_tables("brown", table_dir))
    empirical_pack.update(load_additional_mode_tables("empirical", table_dir))

    make_window_analysis_figures(
        brown_pack=brown_pack,
        empirical_pack=empirical_pack,
        fig_dir=fig_dir,
        brown_true_r=brown_true_r,
        pr_threshold=pr_threshold,
    )
    print(f"Replotted window-analysis figures in: {fig_dir}")


def replot_dimension_scaling(out_dir: Path, brown_true_r: int) -> None:
    table_dir = out_dir / "tables" / "dimension_scaling"
    fig_dir = out_dir / "figures_replot" / "dimension_scaling"
    fig_dir.mkdir(parents=True, exist_ok=True)

    meta = read_json(out_dir / "logs" / "dimension_scaling_metadata.json")
    brown_pc = meta.get("brown_pc_q_reference", None)

    brown_pack = load_additional_mode_tables("brown", table_dir)
    empirical_pack = load_additional_mode_tables("empirical", table_dir)

    make_dimension_scaling_figures(
        brown_pack=brown_pack,
        empirical_pack=empirical_pack,
        fig_dir=fig_dir,
        brown_true_r=brown_true_r,
        brown_pc=brown_pc,
    )
    print(f"Replotted dimension-scaling figures in: {fig_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--section",
        choices=["all", "window_analysis", "dimension_scaling", "pr_localization", "ablations"],
        default="all",
    )
    parser.add_argument("--brown-true-r", type=int, default=4)
    parser.add_argument("--pr-threshold", type=float, default=None)
    args = parser.parse_args()

    out_dir = Path(args.output_dir).resolve()

    if args.section in ["all", "window_analysis"]:
        replot_window_analysis(
            out_dir=out_dir,
            brown_true_r=args.brown_true_r,
            pr_threshold=args.pr_threshold,
        )

    if args.section in ["all", "dimension_scaling"]:
        replot_dimension_scaling(
            out_dir=out_dir,
            brown_true_r=args.brown_true_r,
        )

    if args.section == "ablations":
        table = out_dir / "tables/dimension_scaling/brown_dimension_factor_count_summary_long.csv"
        meta = read_json(out_dir / "logs/ablations_metadata.json")
        if not meta:
            meta = read_json(out_dir / "logs/dimension_scaling_metadata.json")
        plot_dimension_factor_count_scaling(
            pd.read_csv(table), out_dir / "figures_replot/dimension_scaling/brown_fig_dimension_factor_count_scaling",
            true_r=meta.get("brown_config", {}).get("K", args.brown_true_r), pc=meta.get("brown_pc_q_reference"),
        )
    tables = out_dir / "tables/pr_localization"
    if args.section in ("ablations", "pr_localization") or (args.section == "all" and tables.is_dir()):
        plot_pr_localization(pd.read_csv(tables / "summary.csv"),
                             pd.read_csv(tables / "factor_count_summary_long.csv"),
                             out_dir / "figures_replot/pr_localization")


if __name__ == "__main__":
    main()
