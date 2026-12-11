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
