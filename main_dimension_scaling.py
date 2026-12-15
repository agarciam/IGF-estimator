"""Run Brown–Harding spectral, participation and factor-count experiments."""
import os
from time import perf_counter

# Set before importing NumPy or pandas. Respect explicit shell settings.
if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from dimension import run_brown_dimension_scaling
from experiment import configuration, parser, save_result
from figures import dimension_figures
from model import load_critical_tables, save_json
from settings import MC_REPS, P_GRID, N_SPECTRAL, BROWN


def main():
    start = perf_counter()
    cli = parser(__doc__)
    cli.add_argument("--dimension-mc-reps", "--mc-reps", type=int, default=MC_REPS)
    cli.add_argument("--p-grid", type=int, nargs="+", default=P_GRID)
    args = cli.parse_args()
    if args.dimension_mc_reps < 1 or min(args.p_grid) < 20 or len(set(args.p_grid)) != len(args.p_grid):
        cli.error("Use at least one replication and distinct dimensions p >= 20.")
    cfg, _, root, data, meta = configuration(args)
    pack = run_brown_dimension_scaling(BROWN, cfg, *load_critical_tables(data),
        sorted(args.p_grid), args.dimension_mc_reps, N_SPECTRAL)
    meta.pop("tau_grid")
    meta.update(p_grid=sorted(args.p_grid), mc_reps=args.dimension_mc_reps, n_spectral=N_SPECTRAL)
    section = "dimension_scaling"
    save_result(pack, root, section, "brown", meta)
    if not args.skip_figures:
        dimension_figures(pack, root / "figures" / section, meta)

    elapsed = perf_counter() - start
    meta.update(execution_time_seconds=round(elapsed, 6),
                execution_time_minutes=round(elapsed / 60, 6),
                execution_time_hours=round(elapsed / 3600, 6),
                openblas_num_threads=os.getenv("OPENBLAS_NUM_THREADS", "default"))
    save_json(meta, root / "logs" / "dimension_scaling_brown.json")
    print(f"[dimension_scaling] Total: {elapsed:.3f} s ({elapsed / 60:.2f} min)", flush=True)


if __name__ == "__main__":
    main()
