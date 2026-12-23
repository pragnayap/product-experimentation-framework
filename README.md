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

## Status

The reproducible experiment dataset generator is complete. The analysis steps are next.
