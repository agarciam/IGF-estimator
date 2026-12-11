# Brown/Empirical RMT Factor-Count Scripts

This folder contains the repository-ready scripts for the separated analyses.

## Main scripts

- `main_windows.py`: rolling-window factor-count analysis, PR-threshold sensitivity, and compact PR figures for the first ten eigenvectors.
- `main_dimension_scaling.py`: p-dimension scaling analysis.
- `replot.py`: regenerates figures only from saved CSV tables.
- `function.py`: shared utilities, simulation code, estimators, table writers, and figure functions.

## Dimension-scaling conventions

The Brown dimension-scaling section uses two regimes:

1. `brown_fig_dimension_spectral_scaling`: fixed sample size `n=400`.
2. `brown_fig_dimension_pr_scaling` and `brown_fig_dimension_factor_count_scaling`: fixed aspect ratio `q=p/n=0.5`. The PR figure stores and plots `PR/p` for `u_1,...,u_10` individually.

The fixed-q critical dimension is computed as

`p_c = sqrt(q) * var_e / (var_f * var_b)`.

For the default Brown parameters and `q=0.5`, this gives approximately `p_c = 251.739`.

The fixed-n spectral reference is computed separately as

`p_c = (var_e / (var_f * var_b))**2 / n_fixed_spectral`.

For `n_fixed_spectral=400`, this gives approximately `p_c = 316.863`.

## Run examples

```bash
python main_windows.py --run-id baseline
python main_dimension_scaling.py --run-id baseline
python replot.py --output-dir outputs_baseline --section all
```

## Rolling-window PR convention

The rolling-window PR summary stores `PR/p` for the first ten eigenvectors (`u_1,...,u_10`) individually. Brown window plots use window numbers on the x-axis because their dates are synthetic. Empirical window plots keep calendar window-end dates.

## Figure 3 ablations

The Brown fixed-q factor-count tables include the full IGF estimator, iterative MP without PR (`mp_iterative_no_pr`), and the initial MP edge with PR (`mp_fixed_pr`). All three use the same matrix in each replication. The iterative search stops at the first spectral failure. A PR failure excludes that mode and the search continues. The fixed-edge variant uses the initial noise estimate at every rank up to the same search limit.

## Run both synthetic ablations from scratch

```bash
python main_dimension_scaling.py --run-id ablations --ablations-only --dimension-mc-reps 100
```

Every invocation regenerates the matrices and estimates all three methods in both models. The fixed seeds reproduce the same samples on repeat runs. No saved simulation tables, previous Figure 3, or empirical prices are required. The optional classical Brown comparisons use the original critical-value files in `data/`. Use a new run ID to keep separate runs. The default full dimension-scaling analysis also includes both experiments and requires its usual empirical inputs. The narrower `--brown-factor-count-only` option still regenerates just the Figure 3 PNG from new Brown draws.

Brown uses the original grid p = 200, 210, ..., 800 at q = 0.5. Its raw counts and method summaries are in `tables/dimension_scaling/`, with the original Figure 3 output name. Each replication in both models records the same three method columns. Each method is applied to the same sample spectrum within that replication. The iterative and fixed edges coincide at the first rank, so the two PR-based variants can differ only at later ranks.

To regenerate just the synthetic figures from existing tables in a separate rendering step:

```bash
python replot.py --output-dir outputs_ablations --section ablations
```

## Controlled PR localization experiment

The new model uses 400 assets, 800 observations, at least 100 independent replications, and the existing IGF detector with its default PR threshold of 0.30. Use `--skip-figures` for tables only or `--no-standardize` for sample covariance. The default analyzes sample correlations.

Each replication shares the Gaussian noise matrix and factor series across both support sizes and all strengths. The extended factor loads equally on all 400 assets and the localized factor on 40. For support size s, supported assets have returns sqrt(1-rho) times independent standard noise plus sqrt(rho) times the shared standard factor. Other assets contain independent standard noise. Setting rho = d/(s-1) gives unit population variances and the same leading population eigenvalue 1+d for both supports, including after population standardization. The remaining eigenvalues are 1-rho on the s-1 block contrasts and 1 outside the block. The two models therefore match the leading spike while their finite-dimensional bulk spectra differ. Population PR/p of the spike is 1 or 0.1. Spike excess d ranges over 0.75, 1, 1.25, 2 and 4 times sqrt(p/n), the unit-noise BBP reference. Pure noise is evaluated once per replication and has no designated population spike direction.

Outputs are under `outputs_<run-id>/tables/pr_localization/`:

- `replications.csv` contains the seed, scenario, support, population spike parameters, sample leading eigenvalue, initial MP edge, leading PR/p, leading decisions and total counts.
- `summary.csv` gives the leading MP selection rate, joint MP-and-PR rate and conditional retention (leading modes passing both divided by leading modes passing MP). It also reports pooled retention across all spectral candidates and the fraction of replications with any joint detection. A zero conditional denominator is recorded as missing. Use the raw numerators and denominators when assessing the noise control or near-threshold estimates.
- `factor_count_summary_long.csv` reports mean counts, Monte Carlo 95% intervals for the mean, and the fraction of replications with any detection for each of the three methods. The figure `factor_count_ablations` plots counts for the extended, localized and noise scenarios. Both signal scenarios have one population spike. Only the extended spike meets the population participation requirement.
- The two-panel figure in `figures/pr_localization/` compares spectral selection with conditional PR retention of the leading sample mode. Horizontal dotted lines show the pure-noise rates; the vertical line marks the BBP reference. For the noise control, the fraction with any joint detection is a replication-level false-positive rate. For a weak spike, selection of the leading sample mode alone does not establish recovery of its population direction.
