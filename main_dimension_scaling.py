"""Figures 1–3 and threshold calibration in Brown–Harding replications."""
import numpy as np
from dimension import run_brown_dimension_scaling
from experiment import configuration, parser, save_result
from figures import dimension_figures
from model import load_critical_tables
from settings import MC_REPS, P_GRID, N_SPECTRAL, CALIBRATION_P, BROWN


def summarize_calibration(raw):
    grouped = raw.groupby(["p", "tau"])
    result = grouped.abs_error.agg(mae="mean", sd="std", replications="count")
    radius = 1.96 * result.sd / np.sqrt(result.replications)
    result["ci95_lo"] = result.mae - radius
    result["ci95_hi"] = result.mae + radius
    for group in ("leading", "weak_ranks", "later_ranks"):
        total = grouped[group + "_candidates"].sum()
        kept = grouped[group + "_retained"].sum()
        result[group + "_candidates"] = total
        result[group + "_retained"] = kept
        result[group + "_retention"] = kept / total.where(total > 0)
    return result.reset_index()


def main():
    cli = parser(__doc__)
    cli.add_argument("--dimension-mc-reps", "--mc-reps", type=int, default=MC_REPS)
    cli.add_argument("--p-grid", type=int, nargs="+", default=P_GRID)
    cli.add_argument("--calibration-p", type=int, default=CALIBRATION_P)
    args = cli.parse_args()
    if args.dimension_mc_reps < 1 or min(args.p_grid) < 20 or len(set(args.p_grid)) != len(args.p_grid):
        cli.error("Use at least one replication and distinct dimensions p >= 20.")
    cfg, grid, root, data, meta = configuration(args)
    pack = run_brown_dimension_scaling(BROWN, cfg, *load_critical_tables(data),
        sorted(args.p_grid), args.dimension_mc_reps, N_SPECTRAL, tau_grid=grid)
    pack["tau_summary"] = summarize_calibration(pack["tau_replications"])
    meta.update(p_grid=sorted(args.p_grid), mc_reps=args.dimension_mc_reps, n_spectral=N_SPECTRAL,
                calibration_p=args.calibration_p)
    section = "dimension_scaling"
    save_result(pack, root, section, "brown", meta)
    if not args.skip_figures:
        dimension_figures(pack, root / "figures" / section, meta)


if __name__ == "__main__":
    main()
