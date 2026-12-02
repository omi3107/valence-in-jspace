"""Percentile bootstrap, one way everywhere (numpy `default_rng(seed)`; h1, h2, analysis)."""

from __future__ import annotations

import numpy as np


def resampled_means(x, n_bootstrap: int, rng: np.random.Generator) -> np.ndarray:
    """[n_bootstrap] means of `x` resampled with replacement."""
    x = np.asarray(x, dtype=float)
    return x[rng.integers(0, len(x), size=(n_bootstrap, len(x)))].mean(axis=1)


def percentile_ci(boot: np.ndarray, level: float) -> tuple[float, float]:
    """Central `level` percentile interval of the bootstrap draws."""
    lo, hi = np.percentile(boot, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return float(lo), float(hi)


def mean_ci(x, level: float, n_bootstrap: int, seed: int) -> tuple[float, float]:
    """CI of mean(x), resampling its units."""
    return percentile_ci(resampled_means(x, n_bootstrap, np.random.default_rng(seed)), level)


def diff_draws(a, b, n_bootstrap: int, seed: int) -> np.ndarray:
    """Draws of mean(a) − mean(b), each group resampled on its own (unpaired)."""
    rng = np.random.default_rng(seed)
    return resampled_means(a, n_bootstrap, rng) - resampled_means(b, n_bootstrap, rng)
