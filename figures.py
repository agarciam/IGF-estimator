"""Manuscript figures, shared by analysis and replot."""
from pathlib import Path
from typing import Optional
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def set_publication_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 140,
        "savefig.dpi": 600,
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "legend.fontsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.constrained_layout.use": True,
    })


def savefig_dual(fig: plt.Figure, out_path_no_ext: str | Path) -> None:
    out = Path(out_path_no_ext)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_counts(
    counts: pd.DataFrame,
    out_path_no_ext: str | Path,
    true_r: Optional[int] = None,
    x_axis: str = "date",
) -> None:
    """Plot rolling-window factor counts.

    ``x_axis='window'`` is used for synthetic Brown windows, where calendar
    dates are artificial.  ``x_axis='date'`` is used for empirical windows.
    """
    set_publication_style()
    x = np.arange(len(counts))

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for col, lab, marker in [
        ("onatski_1pct", "Onatski 1%", "o"),
        ("tw_1pct", "Tracy-Widom 1%", "^"),
        ("clipping_upper", "MP upper edge", "s"),
        ("global_auto", "IGF", "D"),
    ]:
        if col in counts and not counts[col].isna().all():
            ax.plot(x, counts[col], marker=marker, linestyle="None", markersize=4, label=lab)

    if true_r is not None:
        ax.axhline(true_r, linestyle="--", color="black", linewidth=1.0, label=f"True r={true_r}")

    tick_step = max(1, len(x) // 8)
    ax.set_xticks(x[::tick_step])
    if x_axis == "window":
        ax.set_xticklabels([str(int(i + 1)) for i in x[::tick_step]])
        ax.set_xlabel("Window")
    else:
        labels = counts["date_end"].astype(str).tolist()
        ax.set_xticklabels(labels[::tick_step], rotation=45, ha="right")
        ax.set_xlabel("date")

    ax.set_ylabel("Number of factors")
    ax.legend(loc="best", frameon=True, fontsize=8, ncols=2)
    savefig_dual(fig, out_path_no_ext)


def plot_pr_sensitivity_mean(global_summary: pd.DataFrame, out_path_no_ext: str | Path, true_r: Optional[int] = None) -> None:
    set_publication_style()
    g = global_summary.sort_values("pr_fraction_min")
    x = g["pr_fraction_min"].to_numpy(dtype=float)
    mean = g["mean"].to_numpy(dtype=float)
    median = g["median"].to_numpy(dtype=float)
    std = g["std"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.plot(x, mean, marker="o", linewidth=1.8, label="IGF mean")
    ax.plot(x, median, marker="s", linewidth=1.3, label="IGF median")
    ax.fill_between(x, mean - std, mean + std, alpha=0.18)
    if "mp_iterative_no_pr" in g and "mp_fixed_pr" in g:
        ax.plot(x, g["mp_iterative_no_pr"], "--", color="C4", label="Iterative MP without PR (mean)")
        ax.plot(x, g["mp_fixed_pr"], ":", color="C5", linewidth=2,
                marker="o", markersize=10, markerfacecolor="none", label="Fixed MP with PR (mean)")

    if true_r is not None:
        ax.axhline(true_r, linestyle="dashed", color="black", linewidth=1.2, label=f"True r={true_r}")

    ax.set_xlabel(r"$\tau$")
    ax.set_ylabel("Number of factors")
    if len(x) < 2 or np.diff(x).min() > 0.07 * np.ptp(x):
        ax.set_xticks(x)
    ax.legend(loc="best", frameon=True, fontsize=8, ncols=2)
    savefig_dual(fig, out_path_no_ext)


def plot_participation_ratio_dimension_scaling(
    group_summary: pd.DataFrame,
    bulk_quantiles: pd.DataFrame,
    out_path_no_ext: str | Path,
    factor_k_ref: int = 4,
    title: Optional[str] = None,
    pc: Optional[float] = None,
    n_components: int = 10,
    ymin: float = 0.2,
) -> None:
    """Plot fixed-q PR/p scaling for the first eigenvectors.

    The table must contain one row per p and per group named ``eig_1``,
    ``eig_2``, ... .  Bands are mean ± one standard deviation across Monte
    Carlo replications (Brown) or rolling windows (empirical).
    """
    required_group = {"p", "group", "mean", "sd_lo", "sd_hi"}
    missing_group = required_group.difference(group_summary.columns)
    if missing_group:
        raise ValueError(f"group_summary missing columns: {sorted(missing_group)}")

    required_bulk = {"p", "mean", "q05", "q25", "q50", "q75", "q95"}
    missing_bulk = required_bulk.difference(bulk_quantiles.columns)
    if missing_bulk:
        raise ValueError(f"bulk_quantiles missing columns: {sorted(missing_bulk)}")

    set_publication_style()
    fig, ax = plt.subplots(figsize=(7.2, 4.8))

    max_comp = min(int(n_components), int(group_summary["group"].astype(str).str.extract(r"eig_(\d+)")[0].dropna().astype(int).max()))
    for j in range(1, max_comp + 1):
        group = f"eig_{j}"
        sub = group_summary[group_summary["group"] == group].sort_values("p")
        if sub.empty:
            continue
        x = sub["p"].to_numpy(dtype=float)
        ax.fill_between(
            x,
            sub["sd_lo"].to_numpy(dtype=float),
            sub["sd_hi"].to_numpy(dtype=float),
            alpha=0.08 if j > factor_k_ref else 0.12,
        )
        ax.plot(
            x,
            sub["mean"].to_numpy(dtype=float),
            linewidth=1.8 if j == 1 else 1.1,
            label=rf"$\tilde{{u}}_{{{j}}}$",
        )

    # The bulk mean is kept as a descriptive reference; it is not used as a band.
    bulk = bulk_quantiles.sort_values("p")
    if not bulk.empty:
        x = bulk["p"].to_numpy(dtype=float)
        ax.plot(x, bulk["mean"].to_numpy(dtype=float), linewidth=1.2, linestyle="--", label="bulk mean")

    p_min = float(group_summary["p"].min())
    p_max = float(group_summary["p"].max())
    ax.axhline(1.0 / 3.0, linestyle="--", linewidth=1.0, color="black", alpha=0.8, label=r"$1/3$")

    ax.set_xlabel(r"$p$")
    ax.set_ylabel(r"$PR$ / $p$")
    ax.set_xlim(p_min, p_max)
    ax.set_ylim(ymin, 1.0)
    ax.legend(loc="best", frameon=True, fontsize=8, ncols=1)
    ax.set_yscale("log")
    savefig_dual(fig, out_path_no_ext)


def plot_dimension_spectral_scaling(
    spectral: pd.DataFrame,
    out_path_no_ext: str | Path,
    title: Optional[str] = None,
    pc: Optional[float] = None,
    true_k: int = 4,
    n_eigs_to_plot: int = 10,
    semilog=None,
) -> None:
    if spectral.empty:
        return

    df = spectral.sort_values("p").copy()

    if "mp_edge" not in df.columns and "lambda_plus_mean" in df.columns:
        df["mp_edge"] = df["lambda_plus_mean"]

    available_eigs = [
        int(c.split("_")[-1])
        for c in df.columns
        if c.startswith("mean_eig_")
    ]
    n_eigs_to_plot = min(n_eigs_to_plot, max(available_eigs))

    set_publication_style()
    x = df["p"].to_numpy()

    fig, ax = plt.subplots(figsize=(6.8, 4.8))

    ax.fill_between(
        x,
        df["sd_lo_eig_1"].to_numpy(),
        df["sd_hi_eig_1"].to_numpy(),
        alpha=0.20,
    )


    if not semilog:
        ax.plot(
            x,
            df["mean_eig_1"],
            linewidth=1,
            alpha=0.7,
            label=r"$\langle \tilde{\lambda}_1 \rangle$",
            )

    for j in range(2, n_eigs_to_plot + 1):
        col = f"mean_eig_{j}"
        if col not in df.columns:
            continue

        if 2 <= j <= true_k:
            label = (
                rf"$\langle \tilde{{\lambda}}_2\rangle,\ldots,"
                rf"\langle\tilde{{\lambda}}_{{{true_k}}}\rangle$"
                if j == 2 else None
            )
            ax.plot(
                x,
                df[col],
                linewidth=0.8,
                alpha=0.65,
                color="green",
                label=label,
            )
        else:
            label = (
                rf"$\langle \tilde{{\lambda}}_{{{true_k + 1}}}\rangle,\ldots,"
                rf"\langle\tilde{{\lambda}}_{{{n_eigs_to_plot}}}\rangle$"
                if j == true_k + 1 else None
            )
            ax.plot(
                x,
                df[col],
                linewidth=0.8,
                alpha=0.55,
                color="red",
                label=label,
            )

    if "hard_lam_1" in df.columns and not semilog:
        ax.plot(
            x,
            df["hard_lam_1"],
            linewidth=1,
            linestyle="--",
            color="black",
            label=r"$\hat{\lambda}_1^{\mathrm{H}}$",
        )

    if "pop_lam_1" in df.columns and not semilog:
        ax.plot(
            x,
            df["pop_lam_1"],
            linewidth=1,
            label=r"$\lambda_1$",
        )

    if "mp_edge" in df.columns:
        ax.plot(
            x,
            df["mp_edge"],
            color="red",
            label=r"$\lambda_+$",
            linestyle=":",
            linewidth=1.5,
        )

    if (
        "hard_lam_2_to_k" in df.columns
        and np.isfinite(df["hard_lam_2_to_k"].to_numpy()).any()
    ):
        ax.plot(
            x,
            df["hard_lam_2_to_k"],
            alpha=1,
            color="green",
            label=r"$\hat{\lambda}_{2:4}^{\mathrm{H}}$",
            linestyle="--",
            linewidth=1.5,
        )

    if pc is not None and np.isfinite(pc):
        ax.axvline(
            float(pc),
            linestyle=":",
            linewidth=1.0,
            alpha=0.7,
            color="gray",
            label=r"$p_c$",
        )

    ax.set_xlabel(r"$p$")
    ax.set_ylabel("Eigenvalue")


    ax.set_xlim([x.min(), x.max()])
    ax.set_ylim(bottom=0.01)
    ax.grid(False)
    
    if semilog:
        ax.set_yscale('log')
        ax.set_ylim(top=0.03)
        ax.legend(loc="best", frameon=True, fontsize=8)
    else:
        ax.legend(loc="upper left", frameon=True, fontsize=8)


    savefig_dual(fig, out_path_no_ext)


def plot_window_pr_first_components(
    summary: pd.DataFrame,
    out_path_no_ext: str | Path,
    title: Optional[str] = None,
    pr_threshold: Optional[float] = None,
    n_components: int = 10,
    x_axis: str = "date",
) -> None:
    """Plot rolling-window PR/p for the first eigenvectors.

    Brown uses synthetic dates, so it is plotted against the window number.
    Empirical data keep the calendar-date labels.
    """
    if summary.empty:
        return
    set_publication_style()
    x = np.arange(len(summary))
    fig, ax = plt.subplots(figsize=(7.4, 4.2))

    for j in range(1, int(n_components) + 1):
        col = f"u{j}"
        if col not in summary.columns:
            continue
        ax.plot(
            x,
            summary[col].to_numpy(dtype=float),
            linewidth=1.8 if j == 1 else 1.0,
            label=rf"$\tilde{{u}}_{{{j}}}$",
        )

    if "bulk_mean" in summary.columns:
        ax.plot(x, summary["bulk_mean"], linewidth=1.0, linestyle="--", color="brown",label="bulk mean")

    ax.axhline(1.0 / 3.0, linestyle="--", linewidth=1.0, color="black", alpha=0.8, label=r"$1/3$")
    if pr_threshold is not None:
        ax.axhline(float(pr_threshold), linestyle="--", linewidth=0.9, alpha=0.7, label=r"$\tau$")

    tick_step = max(1, len(x) // 8)
    ax.set_xticks(x[::tick_step])
    if x_axis == "window":
        ax.set_xticklabels([str(int(i + 1)) for i in x[::tick_step]])
        ax.set_xlabel("Window")
    else:
        ax.set_xticklabels(summary["date_end"].astype(str).iloc[::tick_step], rotation=45, ha="right")
        ax.set_xlabel("date")

    ax.set_ylabel(r"$PR$ / $p$")
    ax.set_ylim(0.0, 1.0)
    ax.legend(loc="upper left", frameon=True, fontsize=8, ncols=1)
    savefig_dual(fig, out_path_no_ext)


def mean_band(ax, data, field, label, style="-"):
    data = data.sort_values("p")
    x = data.p.to_numpy()
    line, = ax.plot(x, data[field], style, label=label, marker="." if len(x) == 1 else None)
    ax.fill_between(x, data.ci95_lo.to_numpy(), data.ci95_hi.to_numpy(),
                    color=line.get_color(), alpha=0.13)


def plot_ablation(pack, out, target, pc):
    set_publication_style()
    fig_a, top = plt.subplots(figsize=(6.8, 4.8))
    fig_b, bottom = plt.subplots(figsize=(6.8, 4.8))
    counts = pack["dimension_factor_count_summary_long"]
    labels = {"mp_edge": "MP upper edge", "tw_1pct": "Tracy–Widom 1%",
              "onatski_1pct": "Onatski 1%", "global_auto": "IGF",
              "mp_iterative_no_pr": "Iterative MP without PR", "mp_fixed_pr": "Fixed MP with PR"}
    for method, label in labels.items():
        style = {"mp_iterative_no_pr": "--", "mp_fixed_pr": ":"}.get(method, "-")
        mean_band(top, counts[counts.method == method], "mean", label, style)
    top.axhline(target, color="black", ls="--", label=f"K = {target}")
    top.set_ylabel("Number of factors")
    paired = pack["paired_ablations"]
    for method, label in [("mp_iterative_no_pr", "Enable PR at iterative edge"),
                          ("mp_fixed_pr", "Update edge with PR enabled")]:
        mean_band(bottom, paired[paired.comparator == method], "mean_error_reduction", label)
    bottom.axhline(0, color="black", lw=1)
    bottom.set_ylabel("Mean absolute error reduction")
    for ax in (top, bottom):
        ax.set_xlabel("$p$")
        ax.axvline(pc, color="gray", ls=":", label=r"$p_c$")
        ax.legend(fontsize=8, ncols=2)
    savefig_dual(fig_a, f"{out}_a")
    savefig_dual(fig_b, f"{out}_b")


def plot_calibration(summary, out, target, reference_p, tau):
    set_publication_style()
    p = min(sorted(summary.p.unique()), key=lambda x: abs(x - reference_p))
    data = summary[summary.p == p].sort_values("tau")
    fig_a, left = plt.subplots(figsize=(6.8, 4.2))
    fig_b, right = plt.subplots(figsize=(6.8, 4.2))
    x = data.tau.to_numpy()
    left.plot(x, data.mae, marker="o")
    left.fill_between(x, data.ci95_lo.to_numpy(), data.ci95_hi.to_numpy(), alpha=0.16)
    left.set_ylabel("Mean absolute count error")
    for key, label in [("leading", "1"), ("weak_ranks", f"2–{target}"), ("later_ranks", f">{target}")]:
        total = int(data[key + "_candidates"].iloc[0])
        right.plot(x, data[key + "_retention"], marker=".", label=f"Rank {label} (N={total})")
    right.set(ylabel="Fraction retained given spectral selection", ylim=(-0.04, 1.06))
    right.legend(fontsize=8)
    for ax in (left, right):
        ax.axvline(tau, color="gray", ls=":")
        ax.set_xlabel(r"$\tau$")
        ax.set_xticks(x)
        ax.set_title(f"Brown–Harding, p = {p}, R = {int(data.replications.iloc[0])}")
    savefig_dual(fig_a, f"{out}_a")
    savefig_dual(fig_b, f"{out}_b")


def dimension_figures(pack, fig, meta):
    spectral = pack["dimension_spectral_scaling"]
    k = meta["brown"]["K"]
    pc = spectral.harding_pc_fixed_q.iloc[0]
    for suffix, log in [("", False), ("_log", True)]:
        plot_dimension_spectral_scaling(spectral, fig / ("brown_fig_dimension_spectral_scaling" + suffix),
                                       pc=spectral.harding_pc_fixed_n.iloc[0], true_k=k, semilog=log)
    plot_participation_ratio_dimension_scaling(pack["dimension_pr_group_summary"],
        pack["dimension_pr_bulk_quantiles"], fig / "brown_fig_dimension_pr_scaling", k, n_components=5)
    plot_ablation(pack, fig / "brown_fig_dimension_factor_count_scaling", k, pc)
    plot_calibration(pack["tau_summary"], fig / "brown_fig_dimension_tau_calibration", k,
                     meta["calibration_p"], meta["window"]["pr_fraction_min"])


def window_figures(pack, fig, meta):
    mode = meta["mode"]
    truth = meta["brown"]["K"] if mode == "brown" else None
    axis = "window" if mode == "brown" else "date"
    plot_counts(pack["counts"], fig / f"{mode}_fig_counts_comparison", truth, axis)
    plot_pr_sensitivity_mean(pack["global_summary"], fig / f"{mode}_fig_pr_sensitivity_mean_median", truth)
    if mode == "brown":
        plot_window_pr_first_components(pack["window_pr_profile_summary"],
            fig / "brown_fig_window_pr_first_components", pr_threshold=meta["window"]["pr_fraction_min"],
            n_components=5, x_axis=axis)
