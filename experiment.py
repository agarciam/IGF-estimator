"""Shared command-line options, reproducibility metadata and output layout."""
import argparse
from dataclasses import asdict, replace
from pathlib import Path
from model import critical_value_path, sha256_file, save_json, write_table
from settings import WINDOW, BROWN, TAU_GRID


def parser(description):
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("--project-dir", type=Path, default=Path("."))
    cli.add_argument("--run-id", default="baseline")
    cli.add_argument("--skip-figures", action="store_true")
    cli.add_argument("--no-standardize", action="store_true")
    return cli


def configuration(args):
    cfg = replace(WINDOW, pr_fraction_min=getattr(args, "tau", WINDOW.pr_fraction_min),
                  standardize=WINDOW.standardize and not args.no_standardize,
                  m=getattr(args, "max_windows", WINDOW.m))
    grid = sorted(set((*TAU_GRID, cfg.pr_fraction_min)))
    if not all(0 <= t <= 1 for t in grid):
        raise ValueError("Use participation thresholds between 0 and 1.")
    project = args.project_dir.resolve()
    data = project / "data"
    root = project / f"outputs_{args.run_id}"
    meta = {"brown": asdict(BROWN), "window": asdict(cfg), "tau_grid": grid,
            "critical_table_hashes": {f: sha256_file(critical_value_path(data, f))
                for f in ("tabla_onatski.csv", "tabla_tracy_widom.csv")}}
    return cfg, grid, root, data, meta


def save_result(pack, root, section, mode, meta):
    for name, table in pack.items():
        write_table(table, root / "tables" / section / f"{mode}_{name}.csv")
    save_json(meta, root / "logs" / f"{section}_{mode}.json")
