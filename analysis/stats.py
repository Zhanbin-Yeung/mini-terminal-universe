"""Confidence intervals shared by the data-side analyses."""
from __future__ import annotations

import random


def wilson(x, n, z=1.96):
    """Wilson score interval of x successes in n trials, [low, high] rounded to 3 places."""
    p = x / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** .5 / d
    return [round(c - h, 3), round(c + h, 3)]


def boot_ci(d, n=10000, seed=0):
    """95% percentile bootstrap interval of the mean of d (n resamples, random.Random(seed))."""
    rng = random.Random(seed)
    L = len(d)
    m = sorted(sum(rng.choices(d, k=L)) / L for _ in range(n))
    return [round(m[int(.025 * n)], 4), round(m[int(.975 * n)], 4)]
