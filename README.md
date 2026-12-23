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

## Status

The reproducible experiment dataset generator is complete. The analysis steps are next.
