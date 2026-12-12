"""Edit these defaults before running either main script."""
from model import BrownConfig, WindowConfig

MC_REPS = 100
P_GRID = list(range(200, 801, 10))
N_SPECTRAL = 400
WINDOW_MODEL = "both"  # "brown", "empirical" or "both"
BROWN = BrownConfig()
WINDOW = WindowConfig(pr_fraction_min=0.30)
TAU_GRID = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40)
CALIBRATION_P = 417  # Display the nearest simulated dimension; the CSV retains all.
