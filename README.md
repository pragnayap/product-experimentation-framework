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

`pytest` reports "no tests ran" until tests are added.

## Status

Initial structure only. Analysis has not been written yet.
