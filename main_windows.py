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
    BrownConfig,
    WindowConfig,
    ensure_dirs,
    load_critical_tables,
    load_empirical_returns,
    make_brown_returns,
    make_spike_returns, plot_window_model, plot_pr_sensitivity_overlay,
    selected_modes, MODEL_CHOICES, SPIKE_CASES, PR_GRID, calibration_table, write_table, critical_value_path,
    run_detection_pipeline,
    run_pr_sensitivity,
    run_window_pr_profiles,
    save_additional_mode_tables,
    save_json,
    save_mode_tables,
    sha256_file,
)


START_DATE = "2005-01-03"
END_DATE = "2022-12-30"
MISSING_RATIO_PCT = 5.0

BROWN = BrownConfig(
    p=417,
    n=4530,
    K=4,
    b=1.0,
    var_b=0.08,
    var_f=0.000158,
    var_e=0.0045,
    seed=123,
)

WINDOW = WindowConfig(
    q=0.5,
    m=185,
    delta=20,
    p_i=None,
    k_max=15,
    onatski_kmax=8,
    pr_fraction_min=0.30,
    stop_tol=0.00,
    standardize=True,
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
    parser.add_argument("--run-id", default="baseline")
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--price-file", default=None)
    parser.add_argument("--skip-figures", action="store_true")
    parser.add_argument("--no-standardize", action="store_true")
    parser.add_argument("--model", choices=MODEL_CHOICES, default="all")
    parser.add_argument("--spike-case", choices=("all", *SPIKE_CASES), default="all")
    parser.add_argument("--max-windows", type=int, default=WINDOW.m)
    args = parser.parse_args()
    if args.max_windows < 1:
        parser.error("--max-windows must be positive")

    start = time.time()
    project_dir = Path(args.project_dir).resolve()
    data_dir = project_dir / "data"
    price_file = Path(args.price_file).resolve() if args.price_file else data_dir / "sp500_2022.pkl"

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
    for filename in ("tabla_onatski.csv", "tabla_tracy_widom.csv"):
        meta[filename] = sha256_file(critical_value_path(data_dir, filename))
    for mode in modes:
        if mode == "brown":
            index = empirical.index if empirical is not None and len(empirical) >= BROWN.n else None
            cols = empirical.columns if empirical is not None and empirical.shape[1] >= BROWN.p else None
            returns = make_brown_returns(BROWN, index, cols)
            truth = BROWN.K
        elif mode == "empirical":
            returns, truth = empirical, None
            meta.update(price_file=str(price_file), sha256_price_file=sha256_file(price_file))
        else:
            returns, truth = make_spike_returns(BROWN, mode), int(mode == "extended")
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
