"""Discrimination, single-stage coverage and paired patient comparisons."""

from typing import NamedTuple

import numpy as np

from ._checks import binary, numeric
from .cohort import applicable_stages

BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEEDS = {"INSPIRE": 20261028, "MOVER": 20261015, "MIMIC-IV-ED": 20261015}


class Discrimination(NamedTuple):
    auroc: float
    average_precision: float


def discrimination(labels, scores):
    """Patient-level AUROC and average precision, grouping tied thresholds."""
    y = binary(labels, "labels")
    s = numeric(scores, "scores", len(y))
    if not y.any() or y.all():
        raise ValueError("Discrimination requires both positive and negative patients")
    thresholds, group = np.unique(-s, return_inverse=True)
    pos = np.bincount(group.ravel()[y], minlength=len(thresholds))
    neg = np.bincount(group.ravel()[~y], minlength=len(thresholds))

    # Each positive beats all lower-scoring negatives and half of the ties.
    lower = np.cumsum(neg[::-1])[::-1] - neg
    auroc = (pos @ (lower + 0.5 * neg)) / (pos.sum() * neg.sum())
    precision = pos.cumsum() / np.cumsum(pos + neg)
    ap = (pos @ precision) / pos.sum()
    return Discrimination(float(auroc), float(ap))


def coverage(labels, selected):
    """Percentage of outcome-positive patients selected at a single assessment."""
    y = binary(labels, "labels")
    mask = binary(selected, "selection", len(y))
    if not y.any():
        raise ValueError("Coverage is undefined without outcome-positive patients")
    return 100.0 * int((y & mask).sum()) / int(y.sum())


def mean_coverage_difference(cohort, outcome, labels, composite, mortality_only):
    """Table 6 mean of composite minus mortality-only coverage, in points.

    Each policy maps stage names to selection masks. Supply the observed
    labels for the outcome being evaluated, including for standalone ICU rows.
    """
    stages = applicable_stages(cohort, outcome)
    differences = [
        coverage(labels, composite[t]) - coverage(labels, mortality_only[t])
        for t in stages
    ]
    return float(np.mean(differences))


class Reallocation(NamedTuple):
    entered: int
    exited: int
    gained_events: int
    lost_events: int
    gain_pp: float


def reallocation(labels, earlier, later):
    """Describe membership changes at a fixed capacity in the original pool."""
    y = binary(labels, "labels")
    a = binary(earlier, "earlier selection", len(y))
    b = binary(later, "later selection", len(y))
    if a.sum() != b.sum():
        raise ValueError("The two lists must have equal capacity")
    if not y.any():
        raise ValueError("A coverage gain requires outcome-positive patients")
    entered, exited = b & ~a, a & ~b
    gained, lost = int((entered & y).sum()), int((exited & y).sum())
    return Reallocation(
        int(entered.sum()), int(exited.sum()), gained, lost,
        100.0 * (gained - lost) / int(y.sum()),
    )


class Interval(NamedTuple):
    estimate: np.ndarray
    low: np.ndarray
    high: np.ndarray


def paired_bootstrap(n, statistic, *, seed, draws=BOOTSTRAP_DRAWS):
    """Draw n patients with replacement from the full cohort in each replicate.

    The callback can return multiple contrasts. It should index frozen masks for
    coverage and recompute score-based metrics for discrimination.
    """
    if n < 1 or draws < 1:
        raise ValueError("Patient count and number of draws must be positive")
    rows = np.arange(n)
    point = np.asarray(statistic(rows), dtype=float)
    samples = np.empty((draws, *point.shape))
    rng = np.random.default_rng(seed)
    for i in range(draws):
        sample = rng.integers(0, n, size=n)
        samples[i] = statistic(sample)
    if not (np.isfinite(point).all() and np.isfinite(samples).all()):
        raise ValueError("The statistic must be defined in every paired draw")
    low, high = np.quantile(samples, [0.025, 0.975], axis=0)
    return Interval(point, low, high)
