"""Manuscript figures, shared by analysis and replot."""
from pathlib import Path
from typing import Optional
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

# Intended print sizes in inches. Use figure* for Figs. 3, 6 and 7.
FIG_SINGLE = (3.4, 2.6)
FIG_DOUBLE = (6.3, 3.5)

# Method key, legend text, color and marker for Figs. 3, 6 and 7.
METHODS = (
    ("onatski_1pct", "Onatski (1%)", "#0072B2", "o"),
    ("tw_1pct", "TW (1%)", "#E69F00", "^"),
    ("mp_edge", "MP edge", "#009E73", "s"),
    ("global_auto", "IGF", "#D62728", "D"),
)


def set_publication_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 140, "savefig.dpi": 600,
        "font.size": 9, "axes.labelsize": 10, "axes.titlesize": 10,
        "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "lines.linewidth": 1.4, "lines.markersize": 4.5,
        "axes.linewidth": 0.8, "axes.grid": True,
        "grid.alpha": 0.20, "grid.linewidth": 0.5,
        "legend.frameon": True, "legend.framealpha": 0.95,
        "legend.handlelength": 2.2, "legend.labelspacing": 0.35,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
        "figure.constrained_layout.use": True,
    })


def _legend(fig, columns, *, below=False, compact=False):
    """Reserve space outside the axes, including artists on a twin y-axis."""
    fig.legend(loc="outside lower center" if below else "outside upper center",
               ncols=columns, frameon=False, columnspacing=0.8 if compact else 1.2,
               handlelength=1.45 if compact else 2.2, handletextpad=0.4,
               borderaxespad=0.1, borderpad=0.1)


def _time_axis(ax, data, x_axis, ticks):
    if x_axis == "window":
        x = np.arange(1, len(data) + 1)
        ax.set_xticks(np.linspace(1, len(x), min(ticks, len(x)), dtype=int))
        ax.set_xlabel("Window")
        return x
    dates = pd.DatetimeIndex(pd.to_datetime(data["date_end"]))
    span = dates.max().year - dates.min().year
    if span >= 3:
        ax.xaxis.set_major_locator(mdates.YearLocator(max(1, int(np.ceil(span / ticks)))))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.set_xlabel("Year")
    else:
        locator = mdates.AutoDateLocator(minticks=2, maxticks=ticks)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        ax.set_xlabel("Date")
    return dates


def savefig_dual(fig: plt.Figure, out_path_no_ext: str | Path) -> None:
    out = Path(out_path_no_ext)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(out.with_suffix(".pdf"))
        fig.savefig(out.with_suffix(".png"), dpi=600)
    finally:
        plt.close(fig)


def igf_volatility(counts):
    """Mean squared daily S&P 500 log return at each window endpoint."""
    source = Path(__file__).resolve().parent / "data" / "sp500_index.csv"
    returns = pd.read_csv(source, parse_dates=["Date"]).set_index("Date")["LogReturn"].sort_index()
    dates = pd.DatetimeIndex(pd.to_datetime(counts["date_end"])).normalize()
    if not returns.index.is_unique or not dates.is_unique or counts["n"].nunique() != 1:
        raise ValueError("Expected unique dates and a common IGF window length.")
    n = int(counts["n"].iloc[0])
    m2 = returns.pow(2).rolling(n, min_periods=n).mean().reindex(dates).to_numpy()
    if not np.isfinite(m2).all():
        raise ValueError("Missing daily returns. Check data/sp500_index.csv.")
    return m2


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
    m2 = igf_volatility(counts) if x_axis == "date" else None
    fig, ax = plt.subplots(figsize=FIG_DOUBLE)
    x = _time_axis(ax, counts, x_axis, 9)
    for method, lab, color, marker in METHODS:
        col = "clipping_upper" if method == "mp_edge" else method
        if col in counts and not counts[col].isna().all():
            # Nested open symbols keep coincident discrete counts visible.
            size = {"o": 6, "^": 4.8, "s": 3.2, "D": 2.6}[marker]
            ax.plot(x, counts[col], marker=marker, linestyle="none", color=color,
                    ms=size, markeredgewidth=0.85, label=lab,
                    markerfacecolor=color if marker == "D" else "none")

            if m2 is not None:
                k = counts[col].to_numpy(dtype=float)
                mask = np.isfinite(k)
                a, b = k[mask], m2[mask]
                rho = np.corrcoef(a, b)[0, 1] if len(a) > 1 and np.ptp(a) and np.ptp(b) else np.nan
                value = f"{rho:.4f}" if np.isfinite(rho) else "N/A"
                print(f"[{lab}] Corr(K, mean squared log return) = {value} (N={len(a)})")

    if true_r is not None:
        ax.axhline(true_r, ls=":", color="black", lw=1.1, label=rf"$K={true_r}$", zorder=1)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel("Number of factors")
    if x_axis == "date":
        right = ax.twinx()
        right.grid(False)
        color = "#514279"
        right.plot(x, 1e4 * m2, color=color, lw=1.35, label="S&P 500 variance proxy")
        right.set_ylabel(r"S&P 500 variance proxy ($10^{-4}$)", color=color)
        right.tick_params(axis="y", colors=color)
        ax.set_zorder(right.get_zorder() + 1)
        ax.patch.set_visible(False)
    _legend(fig, 3)
    savefig_dual(fig, out_path_no_ext)


# Column, legend, line style, sensitivity marker and color.
IGF_ABLATIONS = (
    ("mp_iterative_no_pr", r"IGF ($\tau=0$)", "--", "+", "C4"),
    ("mp_fixed_pr", r"IGF ($k=1$)", "--", "o", "C5"),
    ("mp_fixed_no_pr", r"IGF ($k=1,\tau=0$)", "-.", "x", "C6"),
)


def _factor_count_axes(size=FIG_SINGLE):
    set_publication_style()
    fig, ax = plt.subplots(figsize=size)
    ax.set_ylabel("Number of factors")
    return fig, ax


def plot_pr_sensitivity_mean(
    global_summary: pd.DataFrame,
    out_path_no_ext: str | Path,
    true_r: Optional[int] = None,
) -> None:
    """Show IGF mean, median and mean ± SD alongside three ablation means."""
    g = global_summary.sort_values("pr_fraction_min")
    x = g["pr_fraction_min"].to_numpy(dtype=float)
    mean = g["mean"].to_numpy(dtype=float)
    median = g["median"].to_numpy(dtype=float)
    std = g["std"].to_numpy(dtype=float)

    fig, ax = _factor_count_axes()
    ax.plot(x, mean, color="#0072B2", marker="o", lw=1.4, ms=4, label="IGF (mean)")
    ax.plot(x, median, color="#E69F00", marker="s", lw=1.2, ms=4, label="IGF (median)")
    ax.fill_between(x, mean - std, mean + std, color="#0072B2", alpha=0.18)

    for method, label, style, marker, color in IGF_ABLATIONS:
        ax.plot(x, g[method], ls=style, marker=marker, color=color, lw=1.1,
                ms=4.5, markerfacecolor="none", label=label)

    if true_r is not None:
        ax.axhline(true_r, ls=":", color="black", lw=1.1, label=rf"$K={true_r}$")
    ax.set_xlabel(r"$\tau$")
    if len(x) < 2 or np.diff(x).min() > 0.13 * np.ptp(x):
        ax.set_xticks(x)
    _legend(fig, 2, below=True, compact=True)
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
    Carlo replications of the Brown–Harding model.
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
    fig, ax = plt.subplots(figsize=FIG_SINGLE)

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
            linewidth=1.4 if j == 1 else 1.0,
            linestyle=("-", "--", "-.", ":", "-")[(j - 1) % 5],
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
    ax.set_ylabel(r"$\mathrm{PR}/p$")
    ax.set_xlim(p_min, p_max)
    ax.set_ylim(ymin, 1.0)
    _legend(fig, 4, compact=True)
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

    fig, ax = plt.subplots(figsize=FIG_SINGLE)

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
            label=rf"$\hat{{\lambda}}_{{2:{true_k}}}^{{\mathrm{{H}}}}$",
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
    _legend(fig, 3, compact=True)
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

    The Brown–Harding profile uses window numbers and descending eigenvalue ranks.
    """
    if summary.empty:
        return
    set_publication_style()
    fig, ax = plt.subplots(figsize=FIG_SINGLE)
    x = _time_axis(ax, summary, x_axis, 5)

    for j in range(1, int(n_components) + 1):
        col = f"u{j}"
        if col not in summary.columns:
            continue
        ax.plot(
            x,
            summary[col].to_numpy(dtype=float),
            linewidth=1.4 if j == 1 else 1.0,
            linestyle=("-", "--", "-.", ":", "-")[(j - 1) % 5],
            label=rf"$\tilde{{u}}_{{{j}}}$",
        )

    if "bulk_mean" in summary.columns:
        ax.plot(x, summary["bulk_mean"], linewidth=1.0, linestyle="--", color="brown",label="bulk mean")

    ax.axhline(1.0 / 3.0, linestyle="--", linewidth=1.0, color="black", alpha=0.8, label=r"$1/3$")
    if pr_threshold is not None:
        ax.axhline(float(pr_threshold), linestyle="--", linewidth=0.9, alpha=0.7, label=rf"$\tau={pr_threshold:.2f}$")

    ax.set_ylabel(r"$\mathrm{PR}/p$")
    ax.set_ylim(0.0, 1.0)
    _legend(fig, 4, compact=True)
    savefig_dual(fig, out_path_no_ext)


def plot_dimension_counts(counts, out, target, pc):
    """Mean factor counts and pointwise Monte Carlo confidence intervals."""
    fig, ax = _factor_count_axes(FIG_DOUBLE)
    methods = [(key, label, "-", marker, color) for key, label, color, marker in METHODS]
    for i, (method, label, style, marker, color) in enumerate(methods + list(IGF_ABLATIONS)):
        data = counts[counts.method == method].sort_values("p")
        if data.empty:
            continue
        x = data.p.to_numpy()
        step = max(1, len(x) // 8)
        ax.plot(x, data["mean"], ls=style, color=color, lw=1.4, label=label,
                marker=marker, ms=4, markevery=(i % step, step),
                markerfacecolor="none" if method == "mp_fixed_pr" else color)
        ax.fill_between(x, data.ci95_lo.to_numpy(), data.ci95_hi.to_numpy(),
                        color=color, alpha=0.12, lw=0)

    ax.axhline(target, color="black", ls=":", lw=1.2, label=rf"$K={target}$")
    ax.axvline(pc, color="gray", ls=":", lw=1.2, label=r"$p_c$")
    ax.set_xlabel(r"$p$")
    if counts.p.nunique() > 1:
        ax.set_xlim(counts.p.min(), counts.p.max())
    _legend(fig, 3)
    savefig_dual(fig, out)


def dimension_figures(pack, fig, meta):
    spectral = pack["dimension_spectral_scaling"]
    k = meta["brown"]["K"]
    pc = spectral.harding_pc_fixed_q.iloc[0]
    for suffix, log in [("", False), ("_log", True)]:
        plot_dimension_spectral_scaling(spectral, fig / ("brown_fig_dimension_spectral_scaling" + suffix),
                                       pc=spectral.harding_pc_fixed_n.iloc[0], true_k=k, semilog=log)
    plot_participation_ratio_dimension_scaling(pack["dimension_pr_group_summary"],
        pack["dimension_pr_bulk_quantiles"], fig / "brown_fig_dimension_pr_scaling", k, n_components=5)
    plot_dimension_counts(pack["dimension_factor_count_summary_long"],
                          fig / "brown_fig_dimension_factor_count_scaling_a", k, pc)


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


def plot_window_pr_comparison(profiles, fig_dir, pr_threshold=0.30):
    """Mean PR/p and one sample SD across windows at each ascending rank."""
    set_publication_style()
    fig, ax = plt.subplots(figsize=FIG_SINGLE)
    for mode, label, color in (("brown", "Brown–Harding", "C0"),
                               ("empirical", "Empirical", "C1")):
        profile = profiles[mode].sort_values("rank")
        x = profile["rank"].to_numpy()
        mean = profile["mean_pr_over_p"].to_numpy(dtype=float)
        if "std_pr_over_p" in profile:
            sd = profile["std_pr_over_p"].to_numpy(dtype=float)
            ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.18, lw=0)
        ax.plot(x, mean, color=color, lw=1.5, label=label)
        ax.plot(x[-1], mean[-1], "o", color=color, ms=4)
    ax.axhline(1 / 3, color="black", ls="--", lw=1.1, label=r"$1/3$")
    ax.axhline(pr_threshold, color="C0", ls="--", lw=0.9, alpha=0.7,
               label=rf"$\tau={pr_threshold:.2f}$")
    ax.set_yscale("log")
    ax.set_xlabel("Eigenvalue rank")
    ax.set_ylabel(r"$\mathrm{PR}/p$")
    p = max(len(profile) for profile in profiles.values())
    ax.set_ylim(1 / p, 1)
    _legend(fig, 2, compact=True)
    savefig_dual(fig, Path(fig_dir) / "brown_vs_empirical_fig_window_pr_by_rank")
