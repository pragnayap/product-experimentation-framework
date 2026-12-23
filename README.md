# Product Experimentation Framework

A focused analysis of **one simulated product experiment** (A/B test): simulate data, test the hypothesis, and report the result.

**Stack:** Python 3.9+, pandas, NumPy, SciPy, statsmodels, matplotlib, seaborn, Pytest.

## Project structure

```
src/         Reusable Python modules (simulation, analysis, plots)
data/        Simulated experiment data (generated, not committed)
notebooks/   Exploratory analysis notebooks
reports/     Final figures and written results
tests/       Pytest tests
requirements.txt
```

## Setup

```bash
# 1. Create the virtual environment (from the project root)
python3 -m venv .venv

# 2. Activate it
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

## Basic project check

```bash
python -c "import pandas, numpy, scipy, statsmodels, matplotlib, seaborn, pytest; print('OK')"
pytest
```

The dataset generator has eight passing tests.

## Data Generation

Generate the synthetic experiment dataset (run from the project root):

```bash
python -m src.generate_data
```

- **Output:** `data/experiment_data.csv`, 20,000 users (one row per user), split evenly between control and treatment.
- **Fixed random seed:** `SEED = 42` in `src/generate_data.py`, so every run produces the same data.
- **Columns:**
  - `user_id`: unique user identifier
  - `experiment_group`: `control` or `treatment`
  - `pre_experiment_metric`: measured before treatment; used only as the CUPED covariate
  - `post_experiment_metric`: the experiment outcome
  - `guardrail_metric`: a metric that should not degrade (latency in ms)
  - `assignment_time`: when the user was assigned to a group
- **Experiment window:** 14 days. Users are assigned from 2024-01-15 onward.
- **Pre-experiment window:** 28 days before the experiment starts, so the pre-experiment metric is measured before any treatment.
- **Git:** `experiment_data.csv` is generated locally and excluded from Git via `.gitignore`.
- **Tests:** the tests generate data in memory, so they do not need the CSV to exist.

## Power Analysis

Power analysis calculates how many users an experiment needs *before* the results are analyzed. It checks that the test can reliably detect the effect you care about, so a "no significant difference" result is meaningful rather than the product of too little data.

The module is `src/power_analysis.py`:

```python
from src.power_analysis import calculate_sample_size

calculate_sample_size(baseline=50.0, mde=0.4, std=12.0, metric_type="continuous")
```

You can also run `python -m src.power_analysis` for the simulated experiment example below.

**Metric types**

- **Proportion** (e.g. conversion rate): the baseline is a rate between 0 and 1. The variance follows from the rate itself, so no standard deviation is needed. Uses Cohen's h with a two-sample normal approximation.
- **Continuous** (e.g. revenue or time per user): the baseline is a mean, and you must also provide the metric's standard deviation (`std`). Uses a two-sample t-test on the standardized effect (MDE divided by `std`).

**Inputs**

| Input | Meaning | Default |
|---|---|---|
| `baseline` | Baseline conversion rate (proportion) or baseline mean (continuous) | required |
| `mde` | Minimum detectable effect, as an absolute difference in the metric's units | required |
| `alpha` | Significance level (two-sided) | 0.05 |
| `power` | Desired statistical power | 0.8 |
| `metric_type` | `"proportion"` or `"continuous"` | `"continuous"` |
| `std` | Standard deviation of the metric (continuous only) | none |

Invalid inputs (for example `alpha` or `power` outside 0 to 1, a non-positive `mde`, or a missing `std` for a continuous metric) raise a `ValueError`.

**Output**

A dictionary with:
- `sample_size_per_group`: required users in each group (rounded up)
- `total_sample_size`: required users across both groups
- `assumptions`: the inputs and method used, including the standardized effect size

**Simulated experiment example**

For the simulated experiment (baseline mean 50, standard deviation 12, MDE 0.4, alpha 0.05, power 0.8), the required sample size is **14,129 users per group**, or **28,258 in total**.

The current dataset has 10,000 users per group (20,000 in total), so it is **underpowered for the raw 0.4 effect**. A plain comparison of the post-experiment metric may miss an effect of this size or give a borderline result. CUPED will be evaluated later as a variance-reduction method that can help close this gap.

## Randomization Checks

Before analyzing outcomes, check that randomization worked. If control and treatment differ before the experiment starts (in size, in who they are, or in when they were assigned), a difference in the outcome may come from that imbalance rather than from the treatment.

The module is `src/randomization_checks.py`. It uses **only pre-experiment information**: the group labels, `pre_experiment_metric` and `assignment_time`. Post-experiment metrics are never read.

**The three checks**

| Check | Test | Warns when |
|---|---|---|
| Group sizes | Chi-square against an even 50/50 split (sample ratio mismatch) | p < 0.001 |
| `pre_experiment_metric` mean | Welch t-test | p < 0.05 |
| Assignment timing (hours since first assignment) | Welch t-test | p < 0.05 |

The group size threshold is much stricter because a real size mismatch usually points to a bug in assignment or logging, and small p-values in large samples are rarely noise. Both thresholds can be changed with the `alpha` and `srm_alpha` arguments.

**Result**

`check_randomization(df)` returns the overall `status`, the `group_sizes`, and a table with one row per check: control and treatment values, absolute difference, relative difference (%), the test used, the p-value and a pass or warning status.

- **Pass:** no check found evidence of imbalance. Randomization looks reasonable and the outcome analysis can go ahead.
- **Warning:** at least one check found a difference larger than chance would usually explain. Investigate the assignment process and data pipeline before trusting the outcome analysis. Even with correct randomization, a check gives a false warning about 5% of the time (0.1% for group sizes), so a warning is a prompt to investigate, not proof of a problem.

**Result on the simulated data: pass**

| Check | Control | Treatment | Abs diff | Rel diff | p-value |
|---|---|---|---|---|---|
| Users | 10,000 | 10,000 | 0 | 0.00% | 1.00 |
| Pre-experiment metric (mean) | 50.17 | 50.01 | -0.16 | -0.33% | 0.34 |
| Assignment time (mean hours) | 168.53 | 168.43 | -0.10 | -0.06% | 0.94 |

**Run it**

```bash
python -m src.randomization_checks
```

This prints the table and overall status, and saves a plot of group sizes, the pre-experiment metric distribution and assignment timing by group to `reports/randomization_check.png`. The plot is generated locally and excluded from Git.

## Status

The reproducible experiment dataset generator is complete. The analysis steps are next.
