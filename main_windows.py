#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Rolling-window Brown/empirical analysis without duplicated dimension-scaling figures.

Outputs are saved under:
  outputs_<run-id>/tables/window_analysis/
  outputs_<run-id>/figures/window_analysis/
  outputs_<run-id>/logs/window_analysis_metadata.json

Run:
  python main_windows.py --run-id baseline
"""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd

from function import (
    BROWN,
    END_DATE,
    MISSING_RATIO_PCT,
    PR_GRID,
    SPIKE_CASES,
    START_DATE,
    WINDOW,
    WindowConfig,
    add_simulation_options,
    calibration_table,
    critical_table_hashes,
    ensure_dirs,
    global_count_target,
    load_critical_tables,
    load_empirical_returns,
    make_brown_returns,
    make_spike_returns,
    plot_pr_sensitivity_overlay,
    plot_window_model,
    price_file_path,
    run_detection_pipeline,
    run_pr_sensitivity,
    run_window_pr_profiles,
    save_additional_mode_tables,
    save_json,
    save_mode_tables,
    selected_modes,
    sha256_file,
    write_table,
)


def run_window_mode(
    mode: str,
    returns: pd.DataFrame,
    true_r: int | None,
    onatski_table,
    tw_table,
    window_cfg: WindowConfig,
) -> dict:
    print("=" * 80)
    print(f"Window analysis: {mode}")
    print(f"returns shape: T={returns.shape[0]}, N={returns.shape[1]}")

    case = mode if mode in SPIKE_CASES else None
    base = run_detection_pipeline(returns, window_cfg, onatski_table, tw_table, case)

    sens = run_pr_sensitivity(
        returns=returns,
        base_cfg=window_cfg,
        onatski_table=onatski_table,
        tw_table=tw_table,
        pr_grid=PR_GRID,
        true_r=true_r,
        spike_case=case,
        base=base,
    )

    pr_windows = run_window_pr_profiles(returns=returns, cfg=window_cfg)

    return {
        **base,
        "all_methods_summary": sens["all_methods_summary"],
        "global_summary": sens["global_summary"],
        "counts_by_window": sens["counts_by_window"],
        "sensitivity_global_history": sens["global_history"],
        **pr_windows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    add_simulation_options(parser)
    parser.add_argument("--max-windows", type=int, default=WINDOW.m)
    args = parser.parse_args()
    if args.max_windows < 1:
        parser.error("--max-windows must be positive")

    start = time.time()
    project_dir = Path(args.project_dir).resolve()
    data_dir = project_dir / "data"
    price_file = price_file_path(project_dir, args.price_file)

    out_dirs = ensure_dirs(project_dir / f"outputs_{args.run_id}")
    table_dir = out_dirs["tables"] / "window_analysis"
    fig_dir = out_dirs["figures"] / "window_analysis"
    log_path = out_dirs["logs"] / "window_analysis_metadata.json"
    table_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    onatski_table, tw_table = load_critical_tables(data_dir)
    window_cfg = replace(WINDOW, standardize=not args.no_standardize, m=args.max_windows)
    modes = selected_modes(args.model, args.spike_case)
    empirical = (load_empirical_returns(price_file, START_DATE, END_DATE, MISSING_RATIO_PCT)
                 if "empirical" in modes else None)
    summaries = {}
    meta = {"section": "window_analysis", "models": modes, "brown_config": asdict(BROWN),
            "window_config": asdict(window_cfg), "pr_grid": PR_GRID, "start_date": START_DATE,
            "end_date": END_DATE, "missing_ratio_pct": MISSING_RATIO_PCT,
            "tables_dir": str(table_dir), "figures_dir": str(fig_dir)}
    meta.update(critical_table_hashes(data_dir))
    for mode in modes:
        if mode == "brown":
            index = empirical.index if empirical is not None and len(empirical) >= BROWN.n else None
            cols = empirical.columns if empirical is not None and empirical.shape[1] >= BROWN.p else None
            returns = make_brown_returns(BROWN, index, cols)
        elif mode == "empirical":
            returns = empirical
            meta.update(price_file=str(price_file), sha256_price_file=sha256_file(price_file))
        else:
            returns = make_spike_returns(BROWN, mode)
        truth = global_count_target(mode, BROWN.K)
        pack = run_window_mode(mode, returns, truth, onatski_table, tw_table, window_cfg)
        save_mode_tables(mode, pack, table_dir)
        save_additional_mode_tables(mode, pack, table_dir)
        if mode in SPIKE_CASES:
            write_table(calibration_table(pack["counts"], "p"), table_dir / f"{mode}_calibration.csv")
        if not args.skip_figures:
            plot_window_model(mode, pack, fig_dir, truth, window_cfg.pr_fraction_min)
        summaries[mode] = pack["global_summary"]
        meta[f"{mode}_shape"] = list(returns.shape)
        meta[f"{mode}_n_windows"] = len(pack["counts"])
    if not args.skip_figures and {"brown", "empirical"} <= summaries.keys():
        plot_pr_sensitivity_overlay(summaries["brown"], summaries["empirical"],
                                    fig_dir / "brown_vs_empirical_fig_pr_sensitivity_overlay", BROWN.K)
    meta["elapsed_seconds"] = time.time() - start
    save_json(meta, log_path)


if __name__ == "__main__":
    main()
