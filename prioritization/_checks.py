"""Checks shared across calculations on aligned arrays."""

import numpy as np


def vector(values, name, n=None):
    x = np.asarray(values)
    if x.ndim != 1 or not x.size or (n is not None and len(x) != n):
        raise ValueError(f"Expected a nonempty, aligned vector for {name}")
    return x


def numeric(values, name, n=None):
    x = vector(values, name, n).astype(float)
    if not np.isfinite(x).all():
        raise ValueError(f"Missing or nonfinite {name}")
    return x


def identifiers(values, name, n=None):
    ids = vector(values, name, n)
    if ids.dtype.kind not in "iuU":
        raise ValueError(f"Supply strings or integers for {name}")
    if ids.dtype.kind == "U" and (np.char.strip(ids) == "").any():
        raise ValueError(f"Empty identifier in {name}")
    return ids


def binary(values, name, n=None):
    x = vector(values, name, n)
    if not np.isin(x, [0, 1]).all():
        raise ValueError(f"{name} must contain only binary values")
    return x.astype(bool, copy=False)
