# Dynamic Clinical Risk Prediction

## A Multicohort Comparison of Conventional Models and Large Language Models

This repository provides the **research methods and evaluation code** for
*Dynamic Clinical Risk Prediction: A Multicohort Comparison of Conventional
Models and Large Language Models*. It evaluates patient-level risk predictions,
builds review lists at fixed capacity, measures outcome coverage and list
changes, and supports paired statistical comparisons and clinical information
ablation.

The inputs are model scores, validation scores and observed outcomes. The
[methods guide](METHODS.md) defines the three cohorts, endpoint sets, evaluation
settings and formulas. The same functions apply to each predictor.

## Run the synthetic demonstration

Use Python 3.10 or later with NumPy 1.24 or later. From the directory containing
this README, run the following commands on a CPU.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python example.py
```

**All example data are synthetic.** The example uses 80 simulated patients per
cohort, a 30% review capacity and 100 paired bootstrap draws for speed. It prints
a completion message and writes no files. To exercise the analysis setting of
10,000 draws on the same synthetic inputs, run `python example.py --draws 10000`.
Neither run produces the study's reported estimates.

## Evaluate your own scores

1. Select each patient's first eligible encounter. Apply index-level time
   exclusions without substituting later visits. Keep the retained patient
   order identical for every stage and predictor.
2. For each cohort, predictor, stage and endpoint, evaluate discrimination on
   test scores and call `empirical_percentile(scores, reference)` with the
   complete validation score vector. Each validation observation counts once.
3. Compute the composite priority score or mortality-only priority and select
   10%, 20%, 30%, 40% or 50% of patients at each stage. The default mortality
   weight is 0.9. It applies to the combination of endpoints.
4. Compare the updated list with the initial list, or compare policies within
   stages. For Table 6, average the differences over two stages for perioperative
   ICU admission and three stages for all other outcomes.
5. For information ablation, supply full and restricted predictions for
   **every retained test patient**. Apply the same patient draws to both
   conditions.

## Code guide

| File | Main functions |
| --- | --- |
| [cohort.py](prioritization/cohort.py) | `index_rows`, `tie_keys`, `composite_labels` and `applicable_stages` |
| [ranking.py](prioritization/ranking.py) | Ordinary validation ECDF in `empirical_percentile`, endpoint aggregation in `priority` and fixed-capacity selection in `select` |
| [evaluation.py](prioritization/evaluation.py) | `discrimination`, `coverage`, `reallocation`, `mean_coverage_difference` and `paired_bootstrap` |
| [information.py](prioritization/information.py) | `binary_token_score`, `restrict_group` and `relative_auroc_loss` |
| [example.py](example.py) | Three synthetic cohorts, paired policy comparisons and a synthetic ablation |
| [test_methods.py](tests/test_methods.py) | Checks of the formulas, eligible stages, ranking, list membership and resampling |

## Data access and scope

Restricted clinical records, patient identifiers, validation and test predictions,
fitted models and study results are excluded from this release. Keep those
inputs and any derived patient lists or tie keys outside the repository. Use
only data you are authorized to access.

Cohort extraction, model training and inference require separate pipelines.
Reproducing a numerical result requires the corresponding eligible population,
complete validation scores and aligned test predictions. For information
ablation, it also requires predictions from the same model with restricted
inputs. The tests verify the calculations on constructed inputs.
