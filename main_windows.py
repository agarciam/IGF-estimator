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
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from function import (
    BrownConfig,
    WindowConfig,
    ensure_dirs,
    load_critical_tables,
    load_empirical_returns,
    make_brown_returns,
    make_window_analysis_figures,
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

PR_GRID = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]


def load_brown_and_empirical_returns(price_file: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    empirical_returns = load_empirical_returns(
        price_file=price_file,
        start_date=START_DATE,
        end_date=END_DATE,
        missing_ratio_pct=MISSING_RATIO_PCT,
    )
    brown_index = empirical_returns.index[: BROWN.n] if len(empirical_returns.index) >= BROWN.n else None
    brown_columns = empirical_returns.columns[: BROWN.p] if empirical_returns.shape[1] >= BROWN.p else None
    brown_returns = make_brown_returns(BROWN, index=brown_index, columns=brown_columns)
    return brown_returns, empirical_returns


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

    base = run_detection_pipeline(returns, window_cfg, onatski_table, tw_table)

    sens = run_pr_sensitivity(
        returns=returns,
        base_cfg=window_cfg,
        onatski_table=onatski_table,
        tw_table=tw_table,
        pr_grid=PR_GRID,
        true_r=true_r,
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
    args = parser.parse_args()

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
    window_cfg = WindowConfig(**{**asdict(WINDOW), "standardize": not args.no_standardize})
    brown_returns, empirical_returns = load_brown_and_empirical_returns(price_file)

    brown_pack = run_window_mode(
        "brown",
        brown_returns,
        BROWN.K,
        onatski_table,
        tw_table,
        window_cfg=window_cfg,
    )
    empirical_pack = run_window_mode(
        "empirical",
        empirical_returns,
        None,
        onatski_table,
        tw_table,
        window_cfg=window_cfg,
    )

    save_mode_tables("brown", brown_pack, table_dir)
    save_mode_tables("empirical", empirical_pack, table_dir)
    save_additional_mode_tables("brown", brown_pack, table_dir)
    save_additional_mode_tables("empirical", empirical_pack, table_dir)

    brown_pc = (window_cfg.q ** 0.5) * BROWN.var_e / (BROWN.var_f * BROWN.var_b)

    if not args.skip_figures:
        make_window_analysis_figures(
            brown_pack=brown_pack,
            empirical_pack=empirical_pack,
            fig_dir=fig_dir,
            brown_true_r=BROWN.K,
            pr_threshold=window_cfg.pr_fraction_min,
        )

    elapsed = time.time() - start
    save_json(
        {
            "section": "window_analysis",
            "elapsed_seconds": elapsed,
            "start_date": START_DATE,
            "end_date": END_DATE,
            "missing_ratio_pct": MISSING_RATIO_PCT,
            "brown_config": asdict(BROWN),
            "window_config": asdict(window_cfg),
            "pr_grid": PR_GRID,
            "brown_window_pc": brown_pc,
            "price_file": str(price_file),
            "sha256_price_file": sha256_file(price_file),
            "sha256_onatski_table": sha256_file(data_dir / "tabla_onatski.csv"),
            "sha256_tracy_widom_table": sha256_file(data_dir / "tabla_tracy_widom.csv"),
            "brown_shape": list(brown_returns.shape),
            "empirical_shape": list(empirical_returns.shape),
            "brown_n_windows": int(len(brown_pack["counts"])),
            "empirical_n_windows": int(len(empirical_pack["counts"])),
            "tables_dir": str(table_dir),
            "figures_dir": str(fig_dir),
        },
        log_path,
    )

    print("\nSaved window-analysis outputs to:")
    print(f"  tables:  {table_dir}")
    print(f"  figures: {fig_dir}")
    print(f"Elapsed seconds: {elapsed:.2f}")


if __name__ == "__main__":
    main()
