"""Small, dependency-light statistics helpers for the workbench.

These functions only describe sampling uncertainty; they do not make causal
claims.  Percentages are returned on the same 0–100 scale as the workbench
metrics (e.g. a 17.11% cancellation rate is represented as 17.11).
"""

from __future__ import annotations

import math


def wilson_interval(successes: int, n: int, *, z: float = 1.96) -> tuple[float | None, float | None]:
    """95% Wilson score interval for a binomial proportion, in percent.

    Wilson is preferred to the normal approximation for the small segment
    counts in this project (e.g. 13 cancellations out of 76 orders).  The
    interval is a single-group interval; it is not adjusted for comparing many
    groups at once.
    """
    n = int(n)
    successes = int(successes)
    if n <= 0:
        return None, None
    if successes < 0 or successes > n:
        raise ValueError("successes must be between 0 and n")
    p = successes / n
    z2 = z * z
    denominator = 1.0 + z2 / n
    centre = (p + z2 / (2.0 * n)) / denominator
    half_width = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n) / denominator
    low = max(0.0, centre - half_width)
    high = min(1.0, centre + half_width)
    return round(low * 100.0, 2), round(high * 100.0, 2)
