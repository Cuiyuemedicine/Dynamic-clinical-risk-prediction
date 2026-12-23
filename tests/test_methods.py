"""Small constructed inputs for checking method invariants."""

import unittest

import numpy as np

from prioritization.cohort import (
    COMPOSITE_ENDPOINTS, ENDPOINTS, MORTALITY, PRIORITY_ENDPOINTS, STAGES,
    applicable_stages, composite_labels, index_rows, tie_keys,
)
from prioritization.evaluation import (
    coverage, discrimination, mean_coverage_difference, paired_bootstrap, reallocation,
)
from prioritization.information import binary_token_score, relative_auroc_loss, restrict_group
from prioritization.ranking import CAPACITIES, empirical_percentile, priority, select


class CohortTests(unittest.TestCase):
    def test_encounter_eligibility_precedes_index_selection(self):
        # Patient 1 has an ineligible visit followed by an eligible visit.
        # Patient 2's eligible index is excluded and cannot be replaced.
        rows = index_rows(
            "MIMIC-IV-ED", [1, 2, 1, 2], [11, 21, 12, 22], [1, 1, 3, 3],
            eligible=[0, 1, 1, 1], excluded=[0, 1, 0, 0],
        )
        np.testing.assert_array_equal(rows, [2])
        empty = index_rows("INSPIRE", [1], [1], [1], eligible=[0])
        self.assertEqual(empty.size, 0)

    def test_first_eligible_then_exclude_without_replacement(self):
        rows = index_rows(
            "INSPIRE", [1, 2, 1, 2], [11, 10, 12, 2], [4, 5, 3, 5],
            excluded=[0, 0, 1, 0],
        )
        np.testing.assert_array_equal(rows, [3])

    def test_time_tie_uses_cohort_id_type(self):
        rows = index_rows("MOVER", [1, 1], ["2", "10"], [2, 2])
        np.testing.assert_array_equal(rows, [1])
        rows = index_rows("INSPIRE", [1, 1], [2, 10], [2, 2])
        np.testing.assert_array_equal(rows, [0])

    def test_missing_time_and_duplicate_encounter(self):
        with self.assertRaises(ValueError):
            index_rows("MOVER", [1], ["a"], [np.nan])
        with self.assertRaises(ValueError):
            tie_keys("MIMIC-IV-ED", [1, 1])

    def test_perioperative_admission_never_enters_score_or_label(self):
        for cohort in ("INSPIRE", "MOVER"):
            self.assertNotIn("icu_admission", PRIORITY_ENDPOINTS[cohort])
            self.assertNotIn("icu_admission", COMPOSITE_ENDPOINTS[cohort])
            data = {k: [0, 1] for k in ENDPOINTS[cohort]}
            extra = dict(data, icu_admission=[1, 0])
            np.testing.assert_array_equal(composite_labels(cohort, extra), [0, 1])
            for rule in ("composite", "mortality", "maximum", "mean", "weighted", "mean_log"):
                np.testing.assert_array_equal(priority(cohort, extra, rule), priority(cohort, data, rule))

    def test_icu_duration_and_ed_admission_are_retained(self):
        inspire = {k: [0, 0] for k in ENDPOINTS["INSPIRE"]}
        inspire["icu_los_gt_3d"] = [1, 0]
        np.testing.assert_array_equal(composite_labels("INSPIRE", inspire), [1, 0])
        self.assertGreater(priority("INSPIRE", inspire)[0], 0)
        ed = {k: [0, 0] for k in ENDPOINTS["MIMIC-IV-ED"]}
        ed["icu_within_24h"] = [1, 0]
        np.testing.assert_array_equal(composite_labels("MIMIC-IV-ED", ed), [1, 0])
        self.assertGreater(priority("MIMIC-IV-ED", ed)[0], 0)
        self.assertEqual(applicable_stages("MIMIC-IV-ED", "icu_within_24h"), STAGES)
        with self.assertRaises(ValueError):
            applicable_stages("MIMIC-IV-ED", "icu_admission")


class RankingTests(unittest.TestCase):
    def test_ecdf_counts_each_observation_including_ties(self):
        p = empirical_percentile([0, 1, 1.5, 2, 3], [2, 1, 1])
        np.testing.assert_allclose(p, [0, 2 / 3, 2 / 3, 1, 1])
        with self.assertRaises(TypeError):
            empirical_percentile([1], [2, 1, 1], [1, 1, 2])

    def test_ecdf_matches_direct_indicator_mean(self):
        rng = np.random.default_rng(73)
        ref = rng.integers(-5, 6, size=121)
        scores = rng.integers(-7, 8, size=50)
        expected = np.mean(ref[None, :] <= scores[:, None], axis=1)
        np.testing.assert_array_equal(empirical_percentile(scores, ref), expected)

    def test_named_endpoints_and_sensitivity_rules(self):
        p = {k: np.array([0.1, 1.0]) for k in reversed(ENDPOINTS["MOVER"])}
        p[MORTALITY] = np.array([0.2, 0.0])
        np.testing.assert_allclose(priority("MOVER", p, "mortality"), p[MORTALITY])
        np.testing.assert_allclose(priority("MOVER", p, "maximum"), [0.2, 1])
        np.testing.assert_allclose(priority("MOVER", p, "mean"), [0.4 / 3, 2 / 3])
        np.testing.assert_allclose(priority("MOVER", p, "weighted"), [0.19, 0.10])
        expected = [-0.9 * np.log(0.8) - 0.1 * np.log(0.9), -0.1 * np.log(1e-5)]
        np.testing.assert_allclose(priority("MOVER", p), expected)
        np.testing.assert_allclose(
            priority("MOVER", p, mortality_weight=1 / 3),
            priority("MOVER", p, "mean_log"),
        )

    def test_mortality_only_needs_only_the_mortality_percentile(self):
        p = {MORTALITY: [0.5, 0.999999, 1.0]}
        np.testing.assert_array_equal(priority("MOVER", p, "mortality"), p[MORTALITY])

    def test_ties_and_floor_capacity_survive_permutation(self):
        ids = np.arange(17)
        reverse = ids[::-1]
        for cohort in ENDPOINTS:
            for b in CAPACITIES:
                mask = select(np.ones(len(ids)), tie_keys(cohort, ids), b)
                permuted = select(np.ones(len(ids)), tie_keys(cohort, reverse), b)
                self.assertEqual(mask.sum(), len(ids) * b // 100)
                np.testing.assert_array_equal(mask, permuted[::-1])

    def test_invalid_inputs_fail_before_selection(self):
        for reference in ([], [np.inf], [np.nan, 1]):
            with self.assertRaises(ValueError):
                empirical_percentile([0.2], reference)
        with self.assertRaises(ValueError):
            empirical_percentile([np.nan], [0, 1])
        with self.assertRaises(ValueError):
            select([0, 1], [0, 0], 20)
        with self.assertRaises(ValueError):
            select([np.nan, 1], [1, 2], 20)
        with self.assertRaises(ValueError):
            select([0, 1], [1, 2], 0.3)


class EvaluationTests(unittest.TestCase):
    def test_membership_identity(self):
        y = [1, 0, 1, 1, 0]
        a, b = [1, 1, 0, 0, 0], [0, 0, 1, 1, 0]
        move = reallocation(y, a, b)
        self.assertEqual((move.entered, move.exited), (2, 2))
        self.assertEqual((move.gained_events, move.lost_events), (2, 1))
        self.assertAlmostEqual(move.gain_pp, coverage(y, b) - coverage(y, a))
        self.assertEqual(reallocation(y, a, a).gain_pp, 0)
        with self.assertRaises(ValueError):
            reallocation(y, a, y)
        with self.assertRaises(ValueError):
            coverage([0, 0], [0, 1])

    def test_tied_discrimination(self):
        y, s = np.array([0, 1, 1]), np.array([0.3, 0.3, 0.9])
        m = discrimination(y, s)
        self.assertAlmostEqual(m.auroc, 0.75)
        self.assertAlmostEqual(m.average_precision, (1 + 2 / 3) / 2)
        with self.assertRaises(ValueError):
            discrimination([1, 1], [0, 1])

    def test_table_6_uses_two_or_three_stage_differences(self):
        # Differences at t1, t2, t3 are +100, 0 and -100 percentage points.
        y = [1, 0]
        hit, miss = [1, 0], [0, 1]
        comp = dict(t1=hit, t2=miss, t3=miss)
        mort = dict(t1=miss, t2=miss, t3=hit)
        for cohort in ("INSPIRE", "MOVER"):
            self.assertEqual(applicable_stages(cohort, "icu_admission"), ("t1", "t2"))
            self.assertEqual(mean_coverage_difference(cohort, "icu_admission", y, comp, mort), 50)
            self.assertEqual(mean_coverage_difference(cohort, "composite", y, comp, mort), 0)
        self.assertEqual(mean_coverage_difference("MIMIC-IV-ED", "icu_within_24h", y, comp, mort), 0)
        del comp["t3"]
        self.assertEqual(mean_coverage_difference("MOVER", "icu_admission", y, comp, mort), 50)
        with self.assertRaises(KeyError):
            mean_coverage_difference("MOVER", "composite", y, comp, mort)

    def test_ordinary_paired_draws_from_full_cohort(self):
        seen = []

        def paired(i):
            seen.append(i.copy())
            return i.mean(), -i.mean()

        ci = paired_bootstrap(5, paired, draws=50, seed=7)
        np.testing.assert_array_equal(seen[0], np.arange(5))
        np.testing.assert_array_equal(seen[1:], np.random.default_rng(7).integers(0, 5, (50, 5)))
        self.assertAlmostEqual(ci.low[0], -ci.high[1])
        again = paired_bootstrap(5, paired, draws=50, seed=7)
        np.testing.assert_array_equal(ci, again)

    def test_ordinary_bootstrap_uses_fixed_lists(self):
        mask = np.array([1, 0, 1, 0])
        y = np.ones(4)
        ci = paired_bootstrap(4, lambda i: coverage(y[i], mask[i]), draws=50, seed=1)
        self.assertLess(ci.low, ci.estimate)
        self.assertGreater(ci.high, ci.estimate)


class InformationTests(unittest.TestCase):
    def test_paired_loss_recomputes_both_aurocs_on_the_same_patients(self):
        rng = np.random.default_rng(20)
        y = np.tile([0, 1], 40)
        full, restricted = rng.random((2, len(y)))

        def loss(i):
            return relative_auroc_loss(y[i], full[i], restricted[i])

        ci = paired_bootstrap(len(y), loss, seed=22, draws=50)
        self.assertAlmostEqual(ci.estimate, relative_auroc_loss(y, full, restricted))
        samples = np.random.default_rng(22).integers(0, len(y), (50, len(y)))
        expected = np.quantile([loss(i) for i in samples], [0.025, 0.975])
        np.testing.assert_allclose([ci.low, ci.high], expected)

    def test_restoration_keeps_current_slots_and_other_fields(self):
        current = {"hr_4h": 2, "count_4h": 3, "other": 4}
        earlier = {"hr_triage": 1}
        restricted = restrict_group(current, earlier, {"hr_4h": "hr_triage", "count_4h": None})
        self.assertEqual(restricted, {"hr_4h": 1, "count_4h": None, "other": 4})
        self.assertEqual(current["hr_4h"], 2)
        with self.assertRaises(KeyError):
            restrict_group(current, earlier, {"hr_4h": "wrong_field"})

    def test_loss_and_stable_token_readout(self):
        prob = binary_token_score([0, 1000, -1000], [0, -1000, 1000])
        np.testing.assert_allclose(prob, [0.5, 0, 1])
        self.assertAlmostEqual(relative_auroc_loss([0, 1], [0, 1], [1, 1]), 50)
        self.assertLess(relative_auroc_loss([0, 1], [1, 1], [0, 1]), 0)


if __name__ == "__main__":
    unittest.main()
