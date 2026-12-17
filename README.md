# Iterative Global Factor Detection (IGF)

Estimate the number of global factors in a matrix of returns. The Python package and the paper's experiments share the same estimator.

## Install from GitHub

Use Python 3.10 or later with Git installed. In your Python environment, run

```bash
python -m pip install "git+https://github.com/agarciam/IGF-estimator.git"
```

For a reproducible installation, append `@<commit-sha>` to the URL, replacing the placeholder with the Git commit used in your analysis.

## Estimate factors

```python
import numpy as np
from igf import IGF

rng = np.random.default_rng(42)
factors = rng.normal(size=(600, 2))
loadings = rng.choice([-1.0, 1.0], size=(2, 100))
X = factors @ loadings + rng.normal(size=(600, 100))

model = IGF(tau=0.30).fit(X)
print(model.n_factors_)
print(model.components_)
print(model.history_[["component", "eigenvalue", "lambda_plus", "pr_over_p", "detect"]])
```

Replace `X` with a finite NumPy array or pandas DataFrame of returns. Rows are observations and columns are assets. Remove constant columns for correlations.

- `tau=0.30` sets the minimum normalized participation ratio.
- `k_max=None` allows up to one rank per asset. Use `k_max=15` for the dimension experiment.
- `standardize=True` uses correlations. Set it to `False` for centered covariance.

A failed spectral test stops the search. A failed participation test skips only that rank. Accepted ranks in `components_` start at 1. To select their eigenvectors, use `model.eigenvectors_[:, model.components_ - 1]`.

## Run the paper's experiments

The scripts and benchmark tables live in the repository. Clone it once and run the commands below from its root using Python 3.12 and Bash.

```bash
git clone https://github.com/agarciam/IGF-estimator.git
cd IGF-estimator
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
python -m unittest discover -s tests
```

## Quick test without market data

```bash
python main_dimension_scaling.py --mc-reps 3 --p-grid 250 420 --run-id smoke
python main_windows.py --model brown --max-windows 2 --run-id smoke
```

Check `outputs_smoke/figures/` for seven plots, each in PNG and PDF.

## Reproduce the paper

Place the constituent price panel in `data/sp500_2022.pkl`. Use a trusted pandas DataFrame pickle with trading dates as rows and one closing-price column per company, covering 2005-01-03 through 2022-12-30.

The first command downloads only the S&P 500 index used in the empirical plot. Skip it if you already have `data/sp500_index.csv`.

```bash
python download_sp500.py
python main_dimension_scaling.py --run-id manuscrito
python main_windows.py --model both --tau 0.30 --run-id manuscrito
```

For simulations only, skip the download and change `--model both` to `--model brown` in the last command. No market data are required.

## Results

The full run writes to `outputs_manuscrito/`. Open `figures/` for all 10 plots, `tables/` for results and `logs/` for run settings.

To redraw the plots from saved results, keep the index CSV in place and run

```bash
python replot.py --output-dir outputs_manuscrito
```

Redrawn plots are saved in `outputs_manuscrito/figures_replot/`.

## Author and citation

[Andrés García-Medina](https://github.com/agarciam) · Software author · Tijuana Institute of Technology, Tecnológico Nacional de México

If you use this software, please cite [IGF-estimator](CITATION.cff) and report the version or commit used in your analysis. For the method, please also cite the [preprint](https://arxiv.org/abs/2607.06908) by Andrés García-Medina and Juan E. Trinidad-Segovia, *Iterative detection of global factors near the BBP phase transition*.

## License

The original software and documentation are distributed under the [MIT License](LICENSE). This license excludes the article and third-party market data.
