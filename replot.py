"""Render existing tables independently by section and model."""
import argparse
from pathlib import Path

import pandas as pd

from function import (MODEL_CHOICES, SPIKE_CASES, selected_modes, load_mode_tables,
                      load_additional_mode_tables, plot_window_model, plot_pr_sensitivity_overlay,
                      make_dimension_scaling_figures, plot_spike_dimension)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--section", choices=("all", "window_analysis", "dimension_scaling", "ablations"), default="all")
    parser.add_argument("--model", choices=MODEL_CHOICES, default="all")
    parser.add_argument("--spike-case", choices=("all", *SPIKE_CASES), default="all")
    parser.add_argument("--brown-true-r", type=int, default=4)
    parser.add_argument("--pr-threshold", type=float, default=0.30)
    args = parser.parse_args()
    sections = ("window_analysis", "dimension_scaling") if args.section == "all" else (
        "dimension_scaling" if args.section == "ablations" else args.section,)
    rendered = []
    for section in sections:
        tables = args.output_dir / "tables" / section
        fig = args.output_dir / "figures_replot" / section
        sensitivity = {}
        for mode in selected_modes(args.model, args.spike_case):
            if args.section == "ablations" and mode == "empirical":
                continue
            pack = load_additional_mode_tables(mode, tables)
            if section == "window_analysis":
                if not (tables / f"{mode}_counts.csv").exists():
                    continue
                pack.update(load_mode_tables(mode, tables))
                truth = args.brown_true_r if mode == "brown" else None if mode == "empirical" else int(mode == "extended")
                plot_window_model(mode, pack, fig, truth, args.pr_threshold)
                sensitivity[mode] = pack["global_summary"]
            elif not pack:
                continue
            elif mode in SPIKE_CASES:
                pack["calibration"] = pd.read_csv(tables / f"{mode}_calibration.csv")
                plot_spike_dimension(mode, pack, fig)
            else:
                make_dimension_scaling_figures(pack if mode == "brown" else {}, pack if mode == "empirical" else {},
                                              fig, args.brown_true_r)
            rendered.append((section, mode))
        if {"brown", "empirical"} <= sensitivity.keys():
            plot_pr_sensitivity_overlay(sensitivity["brown"], sensitivity["empirical"],
                                       fig / "brown_vs_empirical_fig_pr_sensitivity_overlay", args.brown_true_r)
    if not rendered:
        parser.error("No saved tables for the selected section and model.")


if __name__ == "__main__":
    main()
