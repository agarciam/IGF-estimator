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
    run_pr_localization,
    plot_pr_localization,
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
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--ablations-only", action="store_true",
                       help="Compute both synthetic ablation experiments from scratch.")
    modes.add_argument("--brown-factor-count-only", action="store_true",
                       help="Recompute the Brown Figure 3 PNG only.")
    parser.add_argument("--dimension-mc-reps", type=int, default=DIMENSION_MC_REPS)
    parser.add_argument("--dimension-max-windows", type=int, default=DIMENSION_MAX_WINDOWS)
    parser.add_argument("--no-standardize", action="store_true")
    args = parser.parse_args()

    if args.dimension_mc_reps < 100:
        raise ValueError("dimension_mc_reps must be at least 100 for the Brown simulations.")

    start = time.time()
    project_dir = Path(args.project_dir).resolve()
    data_dir = project_dir / "data"
    price_file = Path(args.price_file).resolve() if args.price_file else data_dir / "sp500_2022.pkl"

    window_cfg = replace(WINDOW, standardize=not args.no_standardize)
    output_root = project_dir / f"outputs_{args.run_id}"
    if not args.brown_factor_count_only:
        reps, summary, methods = run_pr_localization(window_cfg, BROWN.seed, args.dimension_mc_reps)
        table_dir = output_root / "tables/pr_localization"
        write_table(reps, table_dir / "replications.csv")
        write_table(summary, table_dir / "summary.csv")
        write_table(methods, table_dir / "factor_count_summary_long.csv")
        if not args.skip_figures:
            plot_pr_localization(summary, methods, output_root / "figures/pr_localization")
        save_json({"window_config": asdict(window_cfg), "base_seed": BROWN.seed,
                   "mc_reps": args.dimension_mc_reps}, output_root / "logs/pr_localization_metadata.json")
        print(f"Saved PR localization results in {table_dir}")

    onatski_table, tw_table = load_critical_tables(data_dir)
    brown_pc_q = brown_harding_pc_fixed_q(window_cfg.q, BROWN.var_f, BROWN.var_b, BROWN.var_e)
    if args.brown_factor_count_only or args.ablations_only:
        pack = run_brown_dimension_factor_counts(
            BROWN, window_cfg, onatski_table, tw_table, DIMENSION_P_GRID, args.dimension_mc_reps,
        )
        if args.ablations_only:
            save_additional_mode_tables("brown", pack, output_root / "tables/dimension_scaling")
            save_json({"brown_config": asdict(BROWN), "window_config": asdict(window_cfg),
                       "dimension_p_grid": DIMENSION_P_GRID, "dimension_mc_reps": args.dimension_mc_reps,
                       "brown_pc_q_reference": brown_pc_q}, output_root / "logs/ablations_metadata.json")
        if not args.skip_figures:
            plot_dimension_factor_count_scaling(
                pack["dimension_factor_count_summary_long"],
                output_root / "figures/dimension_scaling/brown_fig_dimension_factor_count_scaling",
                true_r=BROWN.K, pc=brown_pc_q, png_only=args.brown_factor_count_only,
            )
        return

    out_dirs = ensure_dirs(output_root)
    table_dir = out_dirs["tables"] / "dimension_scaling"
    fig_dir = out_dirs["figures"] / "dimension_scaling"
    log_path = out_dirs["logs"] / "dimension_scaling_metadata.json"
    table_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    empirical_returns = load_empirical_returns(
        price_file=price_file,
        start_date=START_DATE,
        end_date=END_DATE,
        missing_ratio_pct=MISSING_RATIO_PCT,
    )

    print("=" * 80)
    print("Brown p-dimension scaling")
    print(f"  spectral figure: fixed n={DIMENSION_N_FIXED_SPECTRAL}")
    print(f"  PR/IPR and factor counts: fixed q={window_cfg.q}")
    brown_pack = run_brown_dimension_scaling(
        brown_cfg=BROWN,
        cfg=window_cfg,
        onatski_table=onatski_table,
        tw_table=tw_table,
        p_grid=DIMENSION_P_GRID,
        mc_reps=args.dimension_mc_reps,
        n_fixed_spectral=DIMENSION_N_FIXED_SPECTRAL,
    )

    print("=" * 80)
    print("Empirical p-dimension scaling")
    empirical_pack = run_empirical_dimension_scaling(
        returns=empirical_returns,
        cfg=window_cfg,
        onatski_table=onatski_table,
        tw_table=tw_table,
        p_grid=DIMENSION_P_GRID,
        max_windows=args.dimension_max_windows,
    )

    save_additional_mode_tables("brown", brown_pack, table_dir)
    save_additional_mode_tables("empirical", empirical_pack, table_dir)

    brown_pc_fixed_n = (BROWN.var_e / (BROWN.var_f * BROWN.var_b)) ** 2 / DIMENSION_N_FIXED_SPECTRAL
    print(f"Brown p_c fixed-q reference: {brown_pc_q:.3f}")
    print(f"Brown p_c fixed-n spectral reference: {brown_pc_fixed_n:.3f}")

    if not args.skip_figures:
        make_dimension_scaling_figures(
            brown_pack=brown_pack,
            empirical_pack=empirical_pack,
            fig_dir=fig_dir,
            brown_true_r=BROWN.K,
            brown_pc=brown_pc_q,
        )

    elapsed = time.time() - start
    save_json(
        {
            "section": "dimension_scaling",
            "elapsed_seconds": elapsed,
            "start_date": START_DATE,
            "end_date": END_DATE,
            "missing_ratio_pct": MISSING_RATIO_PCT,
            "brown_config": asdict(BROWN),
            "window_config": asdict(window_cfg),
            "dimension_p_grid": DIMENSION_P_GRID,
            "dimension_mc_reps": int(args.dimension_mc_reps),
            "dimension_q_fixed": DIMENSION_Q_FIXED,
            "dimension_n_fixed_spectral": DIMENSION_N_FIXED_SPECTRAL,
            "dimension_max_windows": args.dimension_max_windows,
            "brown_pc_q_reference": brown_pc_q,
            "brown_pc_fixed_n_reference": brown_pc_fixed_n,
            "price_file": str(price_file),
            "sha256_price_file": sha256_file(price_file),
            "sha256_onatski_table": sha256_file(data_dir / "tabla_onatski.csv"),
            "sha256_tracy_widom_table": sha256_file(data_dir / "tabla_tracy_widom.csv"),
            "empirical_shape": list(empirical_returns.shape),
            "tables_dir": str(table_dir),
            "figures_dir": str(fig_dir),
        },
        log_path,
    )

    print("\nSaved dimension-scaling outputs to:")
    print(f"  tables:  {table_dir}")
    print(f"  figures: {fig_dir}")
    print(f"Elapsed seconds: {elapsed:.2f}")


if __name__ == "__main__":
    main()
