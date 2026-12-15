# Iterative Global Factor detection (IGF)

IGF estimates how many factors are both spectrally distinguishable and broadly distributed across assets. This repository accompanies *Iterative detection of global factors near the BBP phase transition*. It includes the estimator, Brown–Harding simulations, an S&P 500 application and the [reference results](reference/).

- [Try the estimator](#try-the-estimator) on a single window without downloading data.
- [Follow the paper](#follow-the-paper) using the saved plots and tables.
- [Run the experiments](#run-the-experiments) or [redraw the plots](#redraw-the-plots) from saved results.

## Setup

Run commands from the repository root. The examples use Python 3.12 and a Bash shell.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1
```

Both analysis scripts default to one OpenBLAS thread unless the environment already sets a value. The two critical-value tables are included in [critical_values/](critical_values/). Files of the same name in the project's `data/` directory take precedence.

## Try the estimator

Run this Python example from the repository root. To analyze your own sample, replace `sample` with a finite matrix of returns with observations in rows and nonconstant assets in columns.

```python
from dataclasses import replace
from pathlib import Path

from model import detect, load_critical_tables, make_brown_returns
from settings import BROWN, WINDOW

returns = make_brown_returns(BROWN)
sample = returns.iloc[:834].to_numpy()
cfg = replace(WINDOW, k_max=sample.shape[1], pr_fraction_min=0.30)
critical = load_critical_tables(Path("data"))
counts, history, vectors = detect(sample, cfg, *critical)

print(counts["global_auto"])
print(history[["component", "eigenvalue", "lambda_plus", "pr_over_p", "detect"]])
```

With the supplied seed, the first window gives **4 factors**. Rank 5 illustrates why both tests matter. Its normalized participation ratio is about 0.330, above 0.30, but its eigenvalue is 2.432, below the estimated edge of 2.505. That row records the stopping decision.

### How IGF counts factors

For an $n \times p$ sample, [detect](model.py) uses the sample correlation matrix by default. Eigenvalues are sorted from largest to smallest. The matching unit eigenvectors are the columns of `vectors`.

1. At rank $k$, estimate the noise variance from the median of the remaining positive eigenvalues divided by the median of the unit-scale Marchenko–Pastur (MP) distribution. The ratio $q=p/n$ stays fixed. With fewer than five positive values, the implementation uses the remaining spectrum's mean with a positive floor.
2. Stop at the first eigenvalue at or below the updated edge $\widehat{\sigma}_k^2(1+\sqrt{q})^2$ under the default zero tolerance.
3. Above the edge, count the rank if $\mathrm{PR}(v_k)/p = 1/(p\sum_i v_{ik}^4) \geq \tau$. Continue to the next rank even when this participation test fails.

Accepted ranks can have gaps. Use `history.loc[history["detect"], "component"]` to identify them. The count is the sum of accepted decisions. The estimator uses the actual sample dimensions. The window generator uses `WINDOW.q` to choose the sample length.

## Follow the paper

The links open the reference PNGs. Each has a PDF with the same basename. The two spectral views and the joint rank comparison bring the total to **10 plots**.

| Paper | Reference plot | What to inspect |
| --- | --- | --- |
| 1a, 1b | [Linear spectrum](reference/figures_replot/dimension_scaling/brown_fig_dimension_spectral_scaling.png) · [Log scale](reference/figures_replot/dimension_scaling/brown_fig_dimension_spectral_scaling_log.png) | At fixed $n=400$, compare the weak eigenvalues with the MP edge as $p$ increases. |
| 2 | [Participation by dimension](reference/figures_replot/dimension_scaling/brown_fig_dimension_pr_scaling.png) | At fixed $q=1/2$, compare the first five eigenvectors with the bulk mean and $1/3$. |
| 3 | [Counts by dimension](reference/figures_replot/dimension_scaling/brown_fig_dimension_factor_count_scaling_a.png) | Compare mean counts with the known $K=4$ near the critical dimension. |
| 4 | [Brown–Harding participation](reference/figures_replot/window_analysis/brown_fig_window_pr_first_components.png) | Track the leading five ranks across windows. The bulk reference starts at rank 11. |
| 5 | [Brown–Harding sensitivity](reference/figures_replot/window_analysis/brown_fig_pr_sensitivity_mean_median.png) | Check how the estimated count changes with the participation threshold. |
| 6 | [Brown–Harding counts](reference/figures_replot/window_analysis/brown_fig_counts_comparison.png) | Compare each estimator with four factors in each window. |
| 7 | [S&P 500 counts](reference/figures_replot/window_analysis/empirical_fig_counts_comparison.png) | Read counts on the left and the rolling mean squared index log return on the right. |
| 8 | [S&P 500 sensitivity](reference/figures_replot/window_analysis/empirical_fig_pr_sensitivity_mean_median.png) | Compare the mean and median IGF counts across thresholds. |
| Joint comparison | [Participation by rank](reference/figures_replot/window_analysis/brown_vs_empirical_fig_window_pr_by_rank.png) | Eigenvalue rank runs from smallest to largest here. The leading mode is at the right. |

The dimension experiment uses uncentered second moments for the spectrum and participation plots. The participation plot pools ranks above $K$ for the bulk mean. The count estimators use standardized returns by default. The count bands in Figure 3 are pointwise Monte Carlo means ± 1.96 standard errors. The participation and sensitivity bands show one sample standard deviation. Overlapping windows share observations.

### Read the ablations

In the legends, $k=1$ means the edge is estimated once and held fixed for all candidate ranks. The setting $\tau=0$ admits every spectrally eligible rank.

| CSV field | MP edge | Participation filter |
| --- | --- | --- |
| `global_auto` | Reestimated at each rank | Yes |
| `mp_iterative_no_pr` | Reestimated at each rank | No |
| `mp_fixed_pr` | Initial estimated scale | Yes |
| `mp_fixed_no_pr` | Initial estimated scale | No |
| `mp_edge` (called `clipping_upper` in window counts) | Unit scale for correlations | No |
| `mp_edge_pr` | Same as `mp_edge` | Yes |
| `pr_only` | None | All eigenvectors tested |

The last two rules are available in the tables. The benchmark columns `tw_1pct` and `onatski_1pct` report Tracy–Widom and Onatski counts. Onatski uses its own complex split-sample spectrum. In covariance mode the MP benchmark uses the initial estimated scale.

## Run the experiments

### Short Brown–Harding check

```bash
python main_dimension_scaling.py --mc-reps 3 --p-grid 250 420 --run-id smoke
python main_windows.py --model brown --max-windows 2 --run-id smoke
```

This produces four dimension plots and three window plots under `outputs_smoke/figures/`, each in PNG and PDF. No market data are needed.

### Empirical inputs

The empirical analysis uses two separate inputs. Raw market data are excluded from version control.

1. Place a trusted pandas DataFrame pickle at `data/sp500_2022.pkl` or pass `--price-file /path/to/prices.pkl`. Use daily closing prices, an ascending DatetimeIndex and one column per company. Only load pickles from a trusted source.
2. For the empirical count plot, place `sp500_index.csv` in `data/` beside the scripts or generate it with the command below. It downloads the **index only** via yfinance and checks the trading calendar against the default panel when present.

```bash
python download_sp500.py
```

The reference panel contains 4,531 dates and 503 columns from 2005-01-03 through 2022-12-30 inclusive. [Preprocessing](model.py) retains columns with at most 5% missing prices and maximum price at most 50,000, interpolates prices, takes log differences and interpolates invalid returns. This gives 4,530 returns for 417 assets. A different constituent universe or revised prices can change the results. Compare the panel SHA-256 with [the empirical log](reference/logs/window_analysis_empirical.json).

The index CSV contains `Date`, `SPX` and `LogReturn`. The plot uses the mean of the last $n$ squared daily log returns at each window end, scaled by $10^4$ for display. Rendering prints the Pearson correlation of each count series with that rolling mean. The reference IGF correlation is 0.7368 across 185 windows.

### Full run

```bash
python main_dimension_scaling.py --run-id manuscrito
python main_windows.py --run-id manuscrito --model both --tau 0.30
```

The two scripts share an output root and write different sections. Use a fresh run ID for each configuration to avoid mixing old and new files.

| Setting | Dimension scaling | Moving windows |
| --- | --- | --- |
| Sample design | 100 replications per dimension, $p=200,210,\ldots,800$ | Up to 185 windows, step 20, length $\mathrm{round}(p/q)$ |
| Aspect ratio | Fixed $n$ for spectra, $q=1/2$ for participation and counts | $q=1/2$, hence 834 observations for 417 assets |
| IGF search limit | 15 by default | Effective asset count $p$ |
| Threshold | `WINDOW.pr_fraction_min` | `--tau` sets the count threshold and joins the sensitivity grid |

Edit [settings.py](settings.py) for defaults. The underlying parameter definitions are in [model.py](model.py). For a single window experiment, use `--model brown` or `--model empirical`. The joint plot needs both profiles. Its horizontal reference remains 0.30 even for a custom count threshold. The `igf_k15` column counts accepted ranks among the first 15 tested.

Both entry points accept `--no-standardize` for centered covariance, `--skip-figures` for tables and logs only, and `--project-dir` for the input and output root. The index CSV is always read relative to [figures.py](figures.py). Run either script with `--help` for the available options.

## Redraw the plots

```bash
python replot.py --output-dir outputs_manuscrito
```

[replot.py](replot.py) reads the saved CSVs and JSON settings and writes to `figures_replot/`. It leaves `figures/` intact. To use the included results, substitute `reference` for `outputs_manuscrito`. The empirical plot still needs the index CSV. To redraw just the seven synthetic plots without any market data, run

```bash
python replot.py --output-dir reference --model brown
```

Use `--section dimension_scaling` or `--section window_analysis` to select one experiment. If both window profiles were saved in separate invocations under the same run ID, replotting both together also creates the joint plot.

### Check the results

- [Dimension tables](reference/tables/dimension_scaling/) contain the spectrum, participation summaries, individual replication counts and means by method. The reference run has 6,100 replication rows.
- [Window tables](reference/tables/window_analysis/) contain one row per window in `*_counts.csv`, one per window and threshold in `*_counts_by_window.csv`, and across-window statistics in `*_global_summary.csv`. At 0.30, mean IGF counts are 3.52 for Brown–Harding and 19.71 for the empirical panel.
- Each `*_count_summary.tex` is a standalone `tabular` for inclusion inside a LaTeX table. The companion CSV uses the same Spanish labels.
- [Run logs](reference/logs/) record the model settings, critical-table hashes and timing. The reference paths are relative for portability.
