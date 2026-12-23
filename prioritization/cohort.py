"""Fix the patient index and the endpoints before ranking."""

from hashlib import sha256

import numpy as np

from ._checks import binary, identifiers, vector

STAGES = ("t1", "t2", "t3")
MORTALITY = "inhospital_mortality"
POSTOP = ("postop_los_gt_7d", "postop_los_gt_14d")
# These endpoints are available at every stage. Perioperative ICU admission
# is a separate prediction task at t1 and t2 only.
ENDPOINTS = {
    "INSPIRE": (MORTALITY, "icu_los_gt_3d", *POSTOP),
    "MOVER": (MORTALITY, *POSTOP),
    "MIMIC-IV-ED": (MORTALITY, "icu_within_24h", "prolonged_hospital_los_gt_7d"),
}
# Scoring uses predicted percentiles. The label uses observed binary events.
# The two definitions use the same endpoint sets in all three cohorts.
PRIORITY_ENDPOINTS = ENDPOINTS.copy()
COMPOSITE_ENDPOINTS = ENDPOINTS.copy()

# Fixed public sorting constants. Each prefix stays the same across stages.
_TIE_PREFIXES = {"INSPIRE": "sha256|20261015|", "MOVER": "sha256|20261013|t2|"}


def applicable_stages(cohort, outcome):
    """Return the assessments used to report coverage for one outcome."""
    if cohort not in ENDPOINTS:
        raise ValueError("Unknown cohort")
    if outcome == "icu_admission" and cohort in ("INSPIRE", "MOVER"):
        return STAGES[:2]
    if outcome == "composite" or outcome in ENDPOINTS[cohort]:
        return STAGES
    raise ValueError(f"Unknown outcome for {cohort}: {outcome}")


def _encounters(cohort, values):
    if cohort not in ENDPOINTS:
        raise ValueError("Unknown cohort")
    ids = identifiers(values, "encounters")
    keys = ids.astype(str if cohort == "MOVER" else np.int64)
    if np.unique(keys).size != len(keys):
        raise ValueError("Encounter IDs must be unique")
    return keys


def index_rows(cohort, patients, encounters, times, *, eligible=None, excluded=None):
    """Select the earliest eligible encounter and apply index exclusions.

    Both masks refer to the original rows. Omit eligible for a prefiltered pool.
    An excluded index removes the patient without selecting a later encounter.
    """
    ids = _encounters(cohort, encounters)
    people = identifiers(patients, "patients", len(ids))
    t = vector(times, "times", len(ids))
    rows = np.arange(len(ids))
    if eligible is not None:
        rows = rows[binary(eligible, "encounter eligibility", len(ids))]
    if excluded is not None:
        excluded = binary(excluded, "index exclusions", len(ids))
    if not rows.size:
        return rows
    if t.dtype.kind not in "iufM" or not np.isfinite(t[rows]).all():
        raise ValueError("Eligible encounters require numeric or datetime64 times")
    order = rows[np.lexsort((ids[rows], t[rows], people[rows]))]
    first = order[np.r_[True, people[order[1:]] != people[order[:-1]]]]
    if excluded is not None:
        first = first[~excluded[first]]
    return first


def tie_keys(cohort, encounters):
    """Use the same deterministic encounter order at every assessment."""
    ids = _encounters(cohort, encounters)
    if cohort == "MIMIC-IV-ED":
        return ids
    prefix = _TIE_PREFIXES[cohort]
    return np.array([sha256(f"{prefix}{key}".encode()).hexdigest() for key in ids])


def composite_labels(cohort, labels):
    """Count each patient once across the cohort's retained endpoints."""
    columns = [binary(labels[k], k) for k in COMPOSITE_ENDPOINTS[cohort]]
    return np.logical_or.reduce(np.stack(columns))
