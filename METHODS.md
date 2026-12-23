# Evaluation methods

This guide specifies the inputs and calculations for *Dynamic Clinical Risk
Prediction: A Multicohort Comparison of Conventional Models and Large Language
Models*. The unit of analysis is one retained index encounter per patient.

## 1. Fix the evaluation population

Use patient-disjoint development, validation and test partitions within each
cohort. Give `index_rows` aligned vectors of patient IDs, unique encounter IDs
and numeric or NumPy datetime timestamps. Use integer encounter IDs for
INSPIRE and MIMIC-IV-ED and string IDs for MOVER.

1. **Encounter eligibility.** Supply an already eligible held-out pool or
   pass `eligible`, a Boolean vector over the original rows. An ineligible
   earlier encounter does not prevent a later eligible one from being chosen.
   In MIMIC-IV-ED, use the same four-hour-eligible pool at all assessments.
2. **Index selection.** Choose the earliest eligible encounter for each
   patient. Resolve equal timestamps by ascending encounter ID. Use no
   predictions or outcome labels to choose between visits.
3. **Index exclusions.** Apply `excluded` only to those index encounters.
   This second Boolean vector also refers to the original rows. For the
   mortality timing check, flag recorded deaths or expired-discharge upper
   bounds at or before the final assessment. Remove affected patients without
   substituting a later encounter.

The caller defines both masks from the source data. Apply the returned row
indices to all test labels and scores. Keep the retained patients and their
order fixed across assessments, predictors and policies. Later encounters
contribute no outcomes to the index encounter.

| Cohort | $t_1$ | $t_2$ | $t_3$ |
| --- | --- | --- | --- |
| INSPIRE | Preoperative | Through surgery | First 6 postoperative hours |
| MOVER | Preoperative | Through surgery | First 6 postoperative hours |
| MIMIC-IV-ED | Triage | 2 hours after arrival | 4 hours after arrival |

Each assessment includes earlier information. The postoperative physiology
window starts at anesthesia end. If that time is unavailable, INSPIRE uses
operation end and then operating-room exit as fallbacks. MOVER uses
operating-room exit as its fallback.

## 2. Distinguish ranking, labels and individual outcomes

`PRIORITY_ENDPOINTS` specifies the predicted endpoints used in the composite
priority score. `COMPOSITE_ENDPOINTS` specifies the observed events used in
the composite outcome. The two sets coincide within each cohort and remain
fixed through all three assessments.

| Cohort | Included in both the priority score and the composite outcome |
| --- | --- |
| INSPIRE | In-hospital death, ICU stay over 3 days, postoperative stay over 7 days and over 14 days |
| MOVER | In-hospital death, postoperative stay over 7 days and over 14 days |
| MIMIC-IV-ED | In-hospital death, ICU admission within 24 hours of arrival, hospital stay over 7 days |

**Perioperative ICU admission** is predicted and evaluated separately at $t_1$
and $t_2$ in INSPIRE and MOVER. It is excluded from **both** the priority
score and the composite outcome at **every** stage. The INSPIRE ICU duration
endpoint and the ED 24-hour ICU admission endpoint remain in both definitions
at all three stages. The ED horizon is anchored to arrival.

For patient $i$, `composite_labels` sets $y_i=1$ if any included event
occurred and $y_i=0$ otherwise. Overlapping events count once per patient.
Both postoperative length-of-stay thresholds can contribute to a score even
when the observed events overlap.

## 3. Evaluate scores and compute validation percentiles

Provide one finite score per patient for each endpoint and assessment.
Higher scores indicate greater predicted risk. Keep identifiers, outcomes,
final disposition and future observations out of predictor inputs. Fit
preprocessing on the development partition and freeze it for evaluation.

For a numeric response, supply the parsed score. For a binary response,
`binary_token_score` normalizes the two logits at the first answer position
as $\exp(z_1)/(\exp(z_0)+\exp(z_1))$.

Call `discrimination` on the original endpoint scores. AUROC gives half
credit to tied positive-negative pairs. Average precision sums precision
times the increase in recall at each distinct score threshold.

For each cohort, predictor, assessment and endpoint, let $v_1,\ldots,v_M$
be the complete validation score vector. `empirical_percentile(scores, reference)`
evaluates the ordinary empirical cumulative distribution function (ECDF)
at each held-out score $s$.

$$
p(s)=\widehat F(s)=\frac{1}{M}\sum_{j=1}^M \mathbf{1}\{v_j\leq s\}.
$$

Each validation observation contributes exactly $1/M$. Include all scores
equal to $s$. For a reference of $[2,1,1]$, a score of $1$ maps to $2/3$.
Use the same reference for all policies and capacities at that assessment.
Do not substitute a table of distinct values or precomputed percentiles for
the original validation observations.

## 4. Rank patients at fixed capacity

Let $m$ index mortality and $K$ be the number of priority endpoints. The
**composite priority score** combines transformed validation percentiles.

$$
g(p)=-\ln\!\left(\max(1-p,10^{-5})\right),\qquad
q_\lambda=\lambda g(p_m)+\frac{1-\lambda}{K-1}\sum_{k\ne m}g(p_k).
$$

The primary strategy uses $\lambda=0.9$ for mortality and divides the remaining
0.1 equally among the other included outcomes. `priority` returns the formula
on its original scale. The score determines rank. It does not estimate the
probability of the composite outcome.

| `rule` | Sorting criterion |
| --- | --- |
| `composite` | Composite priority score $q_\lambda$ |
| `mortality` | Mortality-only prioritization using $p_m$ |
| `maximum` | Largest included percentile |
| `mean` | Mean of included percentiles |
| `weighted` | Same endpoint coefficients as the composite rule, applied to the original percentiles |
| `mean_log` | Mean of the transformed percentiles |

For a sensitivity analysis, vary `mortality_weight` while keeping the reference,
population, stage and capacity fixed. The mortality-only comparator uses
$p_m$ directly. The capped transformation can introduce additional ties near
one, even at $\lambda=1$.

`select` sorts by descending priority and then ascending `tie_keys`. The
perioperative tie keys use SHA-256 of a fixed public prefix followed by
the encounter ID. The ED tie keys use numeric visit IDs. The prefixes are
constant across all assessments. Keep identifiers and derived tie keys
private.

For an integer capacity $b$ in percent, select $\lfloor Nb/100\rfloor$
patients out of $N$ at each assessment. The analysis grid is 10%, 20%, 30%,
40% and 50%. The static policy retains the $t_1$ list. The dynamic policy
ranks the same patients again at each assessment.

## 5. Coverage, list changes and Table 6

For the observed binary outcome of interest $y_i$ and a selection indicator
$S_{it}$, coverage at assessment $t$ is

$$
C_t=100\,\frac{\sum_i y_i S_{it}}{\sum_i y_i}.
$$

Use the single-outcome labels for each individual endpoint and the logical
OR label for composite coverage. The denominator counts all positive patients
in the retained population. Evaluate each assessment separately.

`reallocation` compares two equal-size lists in the original population.
The number entering equals the number leaving. The increase in captured
positive patients equals positive entrants minus positive exits.

**Dynamic gain** is final minus initial coverage in percentage points for a
given policy. Use the last applicable assessment for each outcome. The
contrast of gains subtracts the mortality-only gain from the composite gain.

**Table 6** compares the two policies at 30% capacity. For outcome $k$,
`mean_coverage_difference` averages the within-stage differences in percentage
points over the assessments returned by `applicable_stages`.

$$
D_k=\frac{1}{|T_k|}\sum_{t\in T_k}
\left(C_{t,k}^{\mathrm{composite}}-C_{t,k}^{\mathrm{mortality\ only}}\right).
$$

- For perioperative ICU admission, $T_k=\{t_1,t_2\}$. Each stage contributes half.
- For every other reported outcome, including composite coverage and ED ICU
  admission within 24 hours, $T_k=\{t_1,t_2,t_3\}$. Each stage contributes one third.

The two-stage mean has no $t_3$ term. Compute this same mean inside each
paired bootstrap replicate before taking the interval limits.

## 6. Clinical information ablation

Use **all retained test patients** for each full-versus-restricted comparison.
For each patient, call `restrict_group` with their current clinical fields,
earlier fields and a mapping from current to earlier field names. A `None`
source marks information unavailable at the earlier assessment. Restore the
selected group's measurements, counts and summaries together. Recompute
missingness indicators using the frozen preprocessor.

Keep the current task, stage, other fields, fitted predictor and score
extraction fixed. Adjacent-stage ablations restore the preceding assessment.
A $t_3$-to-$t_1$ ablation restores the initial values directly. The caller
runs the predictor on both sets of inputs.

For full AUROC $A$ and restricted AUROC $A_r$, `relative_auroc_loss` computes

$$
L=100\,\frac{A-A_r}{A}.
$$

Positive values indicate lower AUROC under restriction. Effects may overlap
across groups and can reflect distribution shifts.

## 7. Paired patient bootstrap

`paired_bootstrap` computes the point estimate on all $N$ patients. Each of
10,000 replicates draws $N$ patient indices uniformly with replacement from
that same cohort. Apply one index vector to every quantity in a paired
comparison. The reference seeds in `BOOTSTRAP_SEEDS` are 20261028 for INSPIRE
and 20261015 for both MOVER and MIMIC-IV-ED. Keep the same row order and
seed across comparisons within a cohort.

- For coverage, freeze predictions, references, rankings and selection masks
  before resampling. Recompute numerators, denominators and contrasts on the
  drawn rows. List membership counts refer to the original patient pool.
- For discrimination and ablation, recompute the metrics on each draw.
  Evaluate both AUROCs on the same indices before forming the relative loss.

Pointwise 95% percentile intervals use the 2.5th and 97.5th percentiles of
the paired estimates. Undefined statistics, such as coverage without positive
events, raise an error. Intervals condition on the supplied inputs and do
not adjust for multiple comparisons or exploratory rule selection.

The [synthetic example](example.py) uses 100 draws by default. It demonstrates
the computation with generated data. Retrospective coverage alone cannot
establish clinical benefit or whether an alert preceded an event.
