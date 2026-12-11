#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Brown/empirical p-dimension scaling analysis.

Brown spectral scaling is evaluated at fixed n. Brown PR/IPR and factor-count
scaling are evaluated at fixed q=p/n.

Outputs are saved under:
  outputs_<run-id>/tables/dimension_scaling/
  outputs_<run-id>/figures/dimension_scaling/
  outputs_<run-id>/logs/dimension_scaling_metadata.json

Run:
  python main_dimension_scaling.py --run-id baseline

Run both synthetic ablation experiments from scratch:
  python main_dimension_scaling.py --ablations-only --run-id ablations
"""

from __future__ import annotations

import argparse
import time

from dataclasses import asdict, replace
from pathlib import Path

from function import (
    BrownConfig,
    WindowConfig,
    ensure_dirs,
    load_critical_tables,
    load_empirical_returns,
    make_dimension_scaling_figures,
    run_brown_dimension_scaling,
    run_brown_dimension_factor_counts,
    plot_dimension_factor_count_scaling,
    run_empirical_dimension_scaling,
    save_additional_mode_tables,
    save_json,
    sha256_file,
    paired_ablation_summary, selected_modes, MODEL_CHOICES, SPIKE_CASES, plot_spike_dimension, calibration_table, critical_value_path,
    write_table,
    brown_harding_pc_fixed_q,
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

DIMENSION_Q_FIXED = 0.5

WINDOW = WindowConfig(
    q=DIMENSION_Q_FIXED,
    m=185,
    delta=20,
    p_i=None,
    k_max=15,
    onatski_kmax=8,
    pr_fraction_min=0.30,
    stop_tol=0.00,
    standardize=True,
)

DIMENSION_P_GRID = list(range(200, 801, 10))
DIMENSION_MC_REPS = 100
DIMENSION_N_FIXED_SPECTRAL = 400
DIMENSION_MAX_WINDOWS = 60


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="baseline")
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--price-file", default=None)
    parser.add_argument("--skip-figures", action="store_true")
    parser.add_argument("--model", choices=MODEL_CHOICES, default="all")
    parser.add_argument("--spike-case", choices=("all", *SPIKE_CASES), default="all")
    parser.add_argument("--p-grid", type=int, nargs="+", default=DIMENSION_P_GRID)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--ablations-only", action="store_true",
                       help="Compute both synthetic ablation experiments from scratch.")
    modes.add_argument("--brown-factor-count-only", action="store_true",
                       help="Recompute the Brown Figure 3 PNG only.")
    parser.add_argument("--dimension-mc-reps", type=int, default=DIMENSION_MC_REPS)
    parser.add_argument("--dimension-max-windows", type=int, default=DIMENSION_MAX_WINDOWS)
    parser.add_argument("--no-standardize", action="store_true")
    args = parser.parse_args()

    if args.dimension_mc_reps < 1 or min(args.p_grid) < 20 or len(set(args.p_grid)) != len(args.p_grid):
        parser.error("Use at least one replication and distinct dimensions p >= 20.")
    modes = selected_modes(args.model, args.spike_case)
    if args.brown_factor_count_only:
        modes = ("brown",)
    if args.ablations_only:
        modes = tuple(m for m in modes if m != "empirical")
        if not modes:
            parser.error("Ablations require a synthetic model.")
    project = Path(args.project_dir).resolve()
    root = project / f"outputs_{args.run_id}"
    dirs = ensure_dirs(root)
    data = project / "data"
    prices = Path(args.price_file).resolve() if args.price_file else data / "sp500_2022.pkl"
    tables = dirs["tables"] / "dimension_scaling"
    figures = dirs["figures"] / "dimension_scaling"
    cfg = replace(WINDOW, standardize=not args.no_standardize)
    onatski, tw = load_critical_tables(data)
    meta = {"section": "dimension_scaling", "window_config": asdict(cfg), "brown_config": asdict(BROWN),
            "dimension_p_grid": args.p_grid, "dimension_mc_reps": args.dimension_mc_reps,
            "dimension_n_fixed_spectral": DIMENSION_N_FIXED_SPECTRAL, "dimension_max_windows": args.dimension_max_windows,
            "brown_pc_q_reference": brown_harding_pc_fixed_q(cfg.q, BROWN.var_f, BROWN.var_b, BROWN.var_e),
            "models": modes, "dimension_q_fixed": cfg.q, "start_date": START_DATE, "end_date": END_DATE,
            "missing_ratio_pct": MISSING_RATIO_PCT, "tables_dir": str(tables), "figures_dir": str(figures)}
    for filename in ("tabla_onatski.csv", "tabla_tracy_widom.csv"):
        meta[filename] = sha256_file(critical_value_path(data, filename))
    start = time.time()
    for mode in modes:
        if mode == "empirical":
            returns = load_empirical_returns(prices, START_DATE, END_DATE, MISSING_RATIO_PCT)
            pack = run_empirical_dimension_scaling(returns, cfg, onatski, tw, args.p_grid, args.dimension_max_windows)
            meta.update(empirical_shape=list(returns.shape), price_file=str(prices), sha256_price_file=sha256_file(prices))
        elif mode == "brown" and (args.brown_factor_count_only or args.ablations_only):
            pack = run_brown_dimension_factor_counts(BROWN, cfg, onatski, tw, args.p_grid, args.dimension_mc_reps)
        else:
            pack = run_brown_dimension_scaling(BROWN, cfg, onatski, tw, args.p_grid, args.dimension_mc_reps,
                                              DIMENSION_N_FIXED_SPECTRAL, spike_case=mode if mode in SPIKE_CASES else None)
        if args.brown_factor_count_only:
            if not args.skip_figures:
                plot_dimension_factor_count_scaling(pack["dimension_factor_count_summary_long"],
                    figures / "brown_fig_dimension_factor_count_scaling", BROWN.K, meta["brown_pc_q_reference"], png_only=True)
            return
        save_additional_mode_tables(mode, pack, tables)
        if mode != "empirical":
            target = BROWN.K if mode == "brown" else int(mode == "extended")
            paired = paired_ablation_summary(pack["dimension_factor_count_replications"], target)
            write_table(paired, tables / f"{mode}_paired_ablations.csv")
        if mode in SPIKE_CASES:
            pack["calibration"] = calibration_table(pack["dimension_factor_count_replications"], "p")
            write_table(pack["calibration"], tables / f"{mode}_calibration.csv")
            if not args.skip_figures:
                plot_spike_dimension(mode, pack, figures)
        elif not args.skip_figures:
            make_dimension_scaling_figures(pack if mode == "brown" else {}, pack if mode == "empirical" else {},
                                          figures, BROWN.K, meta["brown_pc_q_reference"])
    meta["elapsed_seconds"] = time.time() - start
    save_json(meta, dirs["logs"] / "dimension_scaling_metadata.json")


if __name__ == "__main__":
    main()
