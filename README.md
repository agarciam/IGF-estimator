# IGF experiments

Run from the directory containing the scripts with Python, NumPy, pandas and Matplotlib. Both simulation entry points start from raw inputs or fresh random draws. Tables and figures are written to `outputs_<run-id>/{tables,figures}/<section>/`. Reusing a run ID overwrites matching artifacts. Use different IDs for previews and manuscript runs.

## Code layout

- `function.py` defines the shared configurations, detectors, table schemas and plotting functions. The two simulation scripts use the same Brown and window defaults. Classical tests reuse each sample’s split spectrum across Onatski ranks. The MP median is cached by aspect ratio and integration grid size.
- `main_dimension_scaling.py` and `main_windows.py` run the two experiments. The simulation scripts and `replot.py` share the figure routines.

## Quick local preview

```bash
python main_dimension_scaling.py --model spike --run-id quick --dimension-mc-reps 3 --p-grid 200 250 400
python main_windows.py --model spike --run-id quick --max-windows 5
```

Add `--spike-case extended` to either command for the extended factor alone. The other choices are `localized`, `noise`, and `all` (default). An integer replication count of 1 or more is accepted. A single draw has no estimable Monte Carlo standard error. Small runs are for inspecting files and plots. The window parameter controls overlapping windows in one synthetic trajectory, independently of the Monte Carlo replication count.

## Manuscript runs

```bash
python main_dimension_scaling.py --model all --run-id full
python main_windows.py --model all --run-id full
```

Both scripts accept `--model all|empirical|brown|spike`, `--project-dir`, `--price-file`, `--skip-figures`, and `--no-standardize`. The empirical analysis requires the project's raw `data/sp500_2022.pkl` or an explicit price file. Brown and spike can each run independently with only this package. In a combined run Brown uses the empirical calendar/column labels when available, as in the original. In standalone Brown runs dates are synthetic and the draws use the same seed. For the classical tests, existing files in `data/` take precedence over the two packaged critical-value tables in `critical_values/`. Keep the project's original tables for exact replication of its classical comparisons. The metadata records the table hashes used.

The dimension runner also accepts `--ablations-only` for synthetic models (Brown factor counts and the integrated spike study), and the original `--brown-factor-count-only` for the Figure 3 PNG. To redraw results without simulation:

```bash
python replot.py --output-dir outputs_full --model spike --section dimension_scaling
python replot.py --output-dir outputs_full --model all --section window_analysis
```

## Comparable designs

- **Dimension scaling.** Default p = 200, 210, ..., 800 with 100 independent Monte Carlo replications for each synthetic design. As in Brown, the spectral figures use n = 400 and the uncentered second moment. The component PR profiles use that same second-moment convention with n = round(p/q), q = 0.5. Factor counts and calibration use the centered, sample-standardized detector matrix by default. PR profiles save the first ten components individually. Both synthetic models receive the same classical comparisons (MP upper edge, Tracy–Widom and Onatski) and IGF ablations.
- **Windows.** Synthetic returns have 417 columns and 4,530 observations. Use up to 185 windows of length 834, advancing by 20 observations. Each scenario uses the Brown plotting conventions for count comparison, mean/median and boxplots across the seven PR thresholds, first-component profiles and heatmaps. Classical tests use the original 1%, 5%, and 10% levels. Window averages and dispersions describe overlapping windows; the independent dimension replications supply Monte Carlo uncertainty.
- **Common random numbers.** Within a spike replication and sampling regime the extended, localized and noise cases share Gaussian errors and the signal cases share a factor innovation. Within any case all ablations use the same sample spectrum. Window sensitivity reuses the eigenvector histories because the spectral stopping rule is independent of the PR threshold.

## Spike model and BBP reference

The extended case is the primary new signal. The localized and pure-noise controls assess specificity. At dimension p, choose support s=p or s=round(0.1p). Set d(p)=p var_f var_b / var_e using the Brown parameters. For supported assets use independent standard Gaussian errors with coefficient sqrt(1-rho) and one shared standard Gaussian factor with coefficient sqrt(rho), where rho=d(p)/(s-1). Outside the support use standard noise. Both signal cases have unit population variances, the same leading eigenvalue 1+d(p), and population PR/p=s/p. The remaining eigenvalues are 1-rho on the s-1 block contrasts and 1 elsewhere. Thus the finite-dimensional bulk spectra differ. The noise control has identity covariance and no population spike direction.

The dimension sweep changes spike strength as in the Brown weak-spike design. The unit-noise BBP benchmark d(p)=sqrt(p/n) gives p near 252 at fixed q and 317 at fixed n. These are reference lines, not exact finite-sample critical dimensions for the block spectra. The localized case has one latent factor and zero global factors at tau=0.30. Its count reference and error summaries use the latter target. Classical procedures count spectral signals regardless of their participation.

## Reading the reviewer diagnostics

1. **Contribution of each step.** In `tables/dimension_scaling/<mode>_paired_ablations.csv`, positive mean error reduction means full IGF is closer to the specified target. Comparisons against `mp_iterative_no_pr` isolate the participation filter. Comparisons against `mp_fixed_pr` isolate recalibration. The spike model additionally records `mp_fixed_no_pr` as the fourth cell of the two-by-two design. The fixed and iterative edges agree at rank one; their effect on counts can begin only at later ranks. Monte Carlo intervals for counts and paired differences are approximate 95% intervals for means.
2. **What PR measures.** In each spike case, `<mode>_calibration.csv` reports the number of spectral candidates at rank one, the number also passing PR, the joint rate, and the conditional retention at each threshold from 0.10 to 0.40. The conditional rate is missing when there are no candidates. The dimension figure plots these rates by p. The window section reports the analogous descriptive rates across windows. The raw tables include leading PR/p and squared overlap with the known population direction (undefined under pure noise). Near BBP, overlap helps distinguish a retained eigenvector from recovery of the planted direction.
3. **Interpretation of tau.** Compare retention of the extended mode with retention in both controls at the prespecified tau=0.30 and its neighboring values. When weak and noise modes both have PR/p tending to 1/3, the PR cutoff alone admits both asymptotically. The localized control asks whether participation can screen a spectrally selected, narrow factor. The noise control quantifies how frequently delocalized noise survives both filters. The sweep characterizes finite-sample tradeoffs; it does not select or validate a universal optimal threshold.
