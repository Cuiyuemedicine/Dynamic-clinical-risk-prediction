"""Map scores to validation ECDF percentiles and allocate review slots."""

import numpy as np

from ._checks import identifiers, numeric
from .cohort import MORTALITY, PRIORITY_ENDPOINTS

CAPACITIES = (10, 20, 30, 40, 50)
MORTALITY_WEIGHT = 0.9
TAIL_FLOOR = 1e-5


def empirical_percentile(scores, reference):
    """Fraction of validation scores less than or equal to each test score."""
    scores = numeric(scores, "scores")
    reference = numeric(reference, "validation scores")
    # The right insertion position counts all observations tied at the score.
    counts = np.searchsorted(np.sort(reference), scores, side="right")
    return counts / len(reference)


def priority(cohort, percentiles, rule="composite", *, mortality_weight=MORTALITY_WEIGHT):
    """Compute a priority score from the same eligible endpoints at every stage."""
    endpoints = PRIORITY_ENDPOINTS[cohort]
    if rule == "mortality":
        endpoints = (MORTALITY,)
    p = np.stack([numeric(percentiles[k], k) for k in endpoints])
    if (p < 0).any() or (p > 1).any():
        raise ValueError("Percentiles must lie in [0, 1]")
    if rule == "mortality":
        return p[0]
    if rule == "maximum":
        return p.max(axis=0)
    if rule == "mean":
        return p.mean(axis=0)
    if rule in ("composite", "mean_log"):
        p = -np.log(np.maximum(1.0 - p, TAIL_FLOOR))
        if rule == "mean_log":
            return p.mean(axis=0)
    elif rule != "weighted":
        raise ValueError(f"Unknown ranking rule {rule!r}")
    if not 0 <= mortality_weight <= 1:
        raise ValueError("Mortality weight must lie in [0, 1]")
    # Mortality comes first in each cohort's endpoint tuple.
    return mortality_weight * p[0] + (1 - mortality_weight) * p[1:].mean(axis=0)


def select(scores, ties, capacity_pct):
    """Return a Boolean mask in input order, with exactly floor(N * b / 100) slots."""
    s = numeric(scores, "priority scores")
    keys = identifiers(ties, "tie keys", len(s))
    if np.unique(keys).size != len(s):
        raise ValueError("Tie keys must be unique")
    if isinstance(capacity_pct, bool) or not isinstance(capacity_pct, (int, np.integer)):
        raise ValueError("Capacity must be an integer percentage")
    if not 0 <= capacity_pct <= 100:
        raise ValueError("Capacity must lie in [0, 100]")
    k = len(s) * int(capacity_pct) // 100
    order = np.lexsort((keys, -s))
    mask = np.zeros(len(s), dtype=bool)
    mask[order[:k]] = True
    return mask
