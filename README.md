# Iterative Global Factor Detection (IGF)

Run the Brown–Harding simulations and S&P 500 analysis from the repository root.

## Setup

Use Python 3.12 and Bash.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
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
