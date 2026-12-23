"""Score extraction and within-stage information restriction."""

import numpy as np

from ._checks import numeric
from .evaluation import discrimination


def binary_token_score(logit_zero, logit_one):
    """Normalize the two binary response logits at the first answer position."""
    z0 = numeric(logit_zero, "zero logits")
    z1 = numeric(logit_one, "one logits", len(z0))
    return np.exp(-np.logaddexp(0.0, z0 - z1))


def restrict_group(current, earlier, field_map, *, missing=None):
    """Restore one patient's selected clinical fields, preserving current keys.

    Map current field names to earlier names. A None source explicitly marks
    a newly introduced field. A misspelled or absent source raises KeyError.
    """
    restricted = dict(current)
    for target, source in field_map.items():
        if target not in current:
            raise KeyError(target)
        restricted[target] = missing if source is None else earlier[source]
    return restricted


def relative_auroc_loss(labels, full_scores, restricted_scores):
    """Relative AUROC loss (%) on the same patients under both input conditions."""
    full = discrimination(labels, full_scores).auroc
    restricted = discrimination(labels, restricted_scores).auroc
    if full == 0:
        raise ValueError("Relative loss is undefined for a zero full AUROC")
    return 100.0 * (full - restricted) / full
