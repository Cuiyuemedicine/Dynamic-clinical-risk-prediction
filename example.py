"""Synthetic demonstration only. No experimental results from the paper are included."""

import argparse

import numpy as np

from prioritization.cohort import (
    COMPOSITE_ENDPOINTS, MORTALITY, PRIORITY_ENDPOINTS, STAGES,
    composite_labels, index_rows, tie_keys,
)
from prioritization.evaluation import (
    BOOTSTRAP_SEEDS, coverage, discrimination, mean_coverage_difference,
    paired_bootstrap, reallocation,
)
from prioritization.information import relative_auroc_loss, restrict_group
from prioritization.ranking import empirical_percentile, priority, select


def synthetic_ablation(rng, n):
    """Score each synthetic patient twice with the same illustrative function."""
    def score(fields):
        return (fields["baseline"] + fields["measurement"]) / 2

    full, restricted = [], []
    for baseline, first, last in rng.random((n, 3)):
        current = {"baseline": baseline, "measurement": last}
        earlier = {"measurement": first}
        restored = restrict_group(current, earlier, {"measurement": "measurement"})
        full.append(score(current))
        restricted.append(score(restored))
    return np.array(full), np.array(restricted)


def run(cohort, capacity_pct=30, *, draws=100):
    rng = np.random.default_rng(42)
    patients = np.repeat(np.arange(80), 2)
    encounters = np.arange(patients.size)
    if cohort == "MOVER":
        encounters = encounters.astype(str)
    times = rng.permutation(patients.size)
    rows = index_rows(cohort, patients, encounters, times)
    ties = tie_keys(cohort, encounters[rows])

    # All assessments use the same index patients and observed labels.
    labels = {k: rng.integers(0, 2, len(rows)) for k in COMPOSITE_ENDPOINTS[cohort]}
    if "postop_los_gt_14d" in labels:
        labels["postop_los_gt_14d"] &= labels["postop_los_gt_7d"]
    y = composite_labels(cohort, labels)
    full, restricted = synthetic_ablation(rng, len(y))
    masks = {"composite": {}, "mortality": {}}
    for stage in STAGES:
        percentiles = {}
        for endpoint in PRIORITY_ENDPOINTS[cohort]:
            # In an analysis, supply aligned test scores and the complete,
            # independent validation vector for this predictor, stage and endpoint.
            if stage == "t3" and endpoint == MORTALITY:
                scores = full
                reference = rng.random((120, 2)).mean(axis=1)
            else:
                scores = rng.random(len(y))
                reference = rng.random(120)
            discrimination(labels[endpoint], scores)
            percentiles[endpoint] = empirical_percentile(scores, reference)
        for rule in masks:
            scores = priority(cohort, percentiles, rule)
            masks[rule][stage] = select(scores, ties, capacity_pct)

    first, last = masks["composite"]["t1"], masks["composite"]["t3"]
    changes = reallocation(y, first, last)
    assert np.isclose(changes.gain_pp, coverage(y, last) - coverage(y, first))

    def statistics(indices):
        # Resample the frozen lists and both sets of ablation scores together.
        events = y[indices]
        comp, mort = [
            {t: masks[rule][t][indices] for t in STAGES}
            for rule in ("composite", "mortality")
        ]
        comp_gain = coverage(events, comp["t3"]) - coverage(events, comp["t1"])
        mort_gain = coverage(events, mort["t3"]) - coverage(events, mort["t1"])
        mean_delta = mean_coverage_difference(cohort, "composite", events, comp, mort)
        loss = relative_auroc_loss(labels[MORTALITY][indices], full[indices], restricted[indices])
        return comp_gain, mort_gain, comp_gain - mort_gain, mean_delta, loss

    return paired_bootstrap(len(y), statistics, seed=BOOTSTRAP_SEEDS[cohort], draws=draws)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=100, help="Bootstrap replicates (default 100)")
    args = parser.parse_args()
    print(f"Synthetic demonstration only. {args.draws:,} paired bootstrap draws per cohort.")
    for name in PRIORITY_ENDPOINTS:
        run(name, draws=args.draws)
    print("Synthetic workflow completed.")
