"""Download daily ^GSPC Adj Close and compute daily log returns for IGF."""
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parent
START, END = "2005-01-03", "2022-12-30"


def make_series(raw):
    if raw is None or raw.empty or "Adj Close" not in raw:
        raise ValueError("No Adj Close data for ^GSPC. Existing CSV left unchanged.")
    price = raw["Adj Close"].astype(float).sort_index().rename("SPX")
    price.index = pd.DatetimeIndex(price.index).tz_localize(None).normalize()
    price = price.loc[START:END]
    if (price.empty or price.index.has_duplicates or not np.isfinite(price).all()
            or (price <= 0).any() or price.index[0] != pd.Timestamp(START)
            or price.index[-1] != pd.Timestamp(END)):
        raise ValueError("Invalid or incomplete SPX data. Existing CSV left unchanged.")
    out = price.to_frame()
    out.index.name = "Date"
    out["LogReturn"] = np.log(price).diff()
    return out


def main():
    raw = yf.download("^GSPC", start=START, end="2022-12-31", interval="1d",
                      auto_adjust=False, multi_level_index=False,
                      threads=False, progress=False, timeout=30)
    out = make_series(raw)
    path = ROOT / "data" / "sp500_index.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    # Require the same trading calendar as the empirical panel when available.
    panel = path.with_name("sp500_2022.pkl")
    if panel.exists():
        dates = pd.read_pickle(panel).loc[START:END].index.sort_values()
        if not out.index.equals(pd.DatetimeIndex(dates).tz_localize(None).normalize()):
            raise ValueError("Index and constituent calendars differ. Existing CSV left unchanged.")
    if path.exists():
        old = pd.read_csv(path, parse_dates=["Date"]).set_index("Date")
        if not old.loc[START:END].index.difference(out.index).empty:
            raise ValueError("Missing trading dates compared with existing CSV.")
    tmp = path.with_suffix(".csv.tmp")
    out.to_csv(tmp, date_format="%Y-%m-%d")
    tmp.replace(path)
    print(f"{path}: {len(out)} prices, {out.LogReturn.count()} daily log returns.")


if __name__ == "__main__":
    main()
