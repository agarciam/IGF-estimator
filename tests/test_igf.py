"""Run from the repository root with python -m unittest discover -s tests."""
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from igf import IGF
from model import BrownConfig, WindowConfig, detect, load_critical_tables, make_brown_returns


class TestIGF(unittest.TestCase):
    def test_first_brown_window(self):
        frame = make_brown_returns(BrownConfig()).iloc[:834]
        result = IGF().fit(frame)
        self.assertEqual(result.n_factors_, 4)
        np.testing.assert_array_equal(result.components_, [1, 2, 3, 4])
        self.assertFalse(result.history_.iloc[-1].spectral_detect)
        self.assertEqual(IGF(k_max=2).fit(frame).n_factors_, 2)

    def test_against_paper(self):
        tables = load_critical_tables(Path("critical_values"))
        for n, p in [(100, 50), (45, 60)]:
            sample = make_brown_returns(BrownConfig(n=n, p=p)).to_numpy()
            for standardize in (True, False):
                cfg = WindowConfig(k_max=15, pr_fraction_min=0.33, standardize=standardize)
                counts, history, _ = detect(sample, cfg, *tables)
                fit = IGF(tau=0.33, k_max=15, standardize=standardize).fit(sample)
                self.assertEqual(fit.n_factors_, counts["global_auto"])
                pd.testing.assert_frame_equal(fit.history_, history)

    def test_invalid_input(self):
        for x in ([1, 2], [[0], [np.nan]], [[1], [1]], [[1, 2]]):
            with self.assertRaises(ValueError):
                IGF().fit(x)
        for args in (dict(tau=-1), dict(tau=1.1), dict(k_max=0), dict(k_max=2.5)):
            with self.assertRaises(ValueError):
                IGF(**args).fit([[0], [1]])


if __name__ == "__main__":
    unittest.main()
