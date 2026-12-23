# Product Experimentation Framework

A focused analysis of **one simulated product experiment** (A/B test): simulate data, test the hypothesis, and report the result.

**Stack:** Python 3.9+, pandas, NumPy, SciPy, statsmodels, matplotlib, seaborn, Pytest.

> **Everything here uses simulated data.** The experiment is synthetic, so no result or recommendation in this project is a real production decision.

## Quick start

```bash
git clone <repository-url>
cd product-experimentation-framework
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.workflow             # run the whole project (data -> analysis -> decision -> memo -> figures)
pytest                             # run the 172 tests
```

Run every command from the project root. The workflow prints a summary with the final recommendation and writes the memo and figures to `reports/`.

## Results at a glance (simulated data)

The simulated experiment returns **launch**:

- The primary metric rose by +0.43 (+0.86%) in the plain comparison and +0.53 (+1.05%) after CUPED, with the p-value improving from 0.011 to 0.0001. CUPED removed 34.9% of the outcome variance.
- Randomization checks passed, and no guardrail was harmed. The latency guardrail drifted up by 0.48%, which is below its 1% harm threshold and is flagged for review.
- 10,000 users per group is below the raw requirement (14,050) but above the CUPED requirement (9,154).

Read the full one-page memo: [reports/experiment_decision_memo.md](reports/experiment_decision_memo.md). The figures are linked in [Visualizations](#visualizations).

**This is a demonstration of the decision process on synthetic data, not a real production launch decision.**

## Project structure

```
src/
  generate_data.py          Simulated experiment data (fixed seed)
  power_analysis.py         Required sample size
  randomization_checks.py   Pre-experiment balance checks
  analysis.py               Basic two-group analysis, primary and guardrail metrics
  cuped.py                  CUPED variance reduction
  decision.py               Launch / hold / run longer
  memo.py                   One-page decision memo
  visualizations.py         The four figures
  workflow.py               End-to-end entry point
data/        Generated experiment data (generated locally, not committed)
notebooks/   Placeholder, currently empty
reports/     Decision memo and final figures
tests/       Pytest tests (one file per module)
conftest.py  Lets tests import from src/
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

`requirements.txt` is not pinned, so pip installs the newest compatible releases. The project was last tested on **Python 3.13.5** with pandas 3.1.2, NumPy 2.5.5, SciPy 1.18.1, statsmodels 0.15.0, matplotlib 3.11.2, seaborn 0.13.2 and pytest 9.2.0. The code avoids syntax newer than Python 3.9, but it has not been run on Python 3.9 itself.

## Basic project check

```bash
python -c "import pandas, numpy, scipy, statsmodels, matplotlib, seaborn, pytest; print('OK')"
pytest
```

The test suite has 172 passing tests covering the data generator, power analysis, randomization checks, experiment analysis, CUPED, decision logic, decision memo, visualizations and the end-to-end workflow.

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

The current dataset has 10,000 users per group (20,000 in total), so it is **underpowered for the raw 0.4 effect**. A plain comparison of the post-experiment metric may miss an effect of this size or give a borderline result. The CUPED section below shows how variance reduction helps close this gap, and the decision logic accounts for it.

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

## Experiment Analysis

The module is `src/analysis.py`. It compares control and treatment on the primary metric and on guardrail metrics, and returns clean results for later modules.

```python
from src.analysis import analyze_experiment

results = analyze_experiment(df)   # df has experiment_group plus the metric columns
results["table"]                   # one row per metric
```

You can also run `python -m src.analysis` to print the results for the simulated experiment.

**Method**

Every metric uses **Welch's two-sample t-test**, which does not assume the two groups have equal variances. The method is recorded in the `method` field of each result. The confidence interval is for the absolute difference (treatment minus control), using the Welch-Satterthwaite degrees of freedom, at a confidence level of `1 - alpha` (95% by default). The relative difference and its interval are the absolute values divided by the control mean, so the relative interval is approximate.

**Metrics**

Each metric is described by a `MetricSpec`: its column, its role, its direction and its practical threshold.

| Metric | Role | Direction | Practical threshold |
|---|---|---|---|
| `post_experiment_metric` | Primary: the experiment outcome | Higher is better | 0.5% relative change |
| `guardrail_metric` (latency in ms) | Guardrail: should not get worse | Lower is better | 1% relative change |

The default primary threshold of 0.5% sits below the 0.8% effect the data was built with. Thresholds, metrics and `alpha` are all configurable.

**Statistical versus practical significance**

- **Statistical significance** asks whether the difference is larger than chance would usually produce: p-value < `alpha`. With enough users, even a tiny difference becomes statistically significant.
- **Practical significance** asks whether the difference is big enough to matter: the absolute relative difference is at least the metric's practical threshold. A difference can matter in practice and still be statistically uncertain, especially with a small sample.

Each metric gets one of four categories, in `significance_category`:

| Category | Statistically significant | Practically significant |
|---|---|---|
| `both` | yes | yes |
| `statistical_only` | yes | no |
| `practical_only` | no | yes |
| `neither` | no | no |

**Direction and harm**

`effect_direction` says whether the change helped, using the metric's direction setting: `improved`, `worsened` or `none`. For a higher-is-better metric an increase is an improvement; for a lower-is-better metric such as latency a decrease is. A metric is flagged `harmed` only when the effect `worsened` it and the category is `both`. A worsening that is only statistical or only practical is reported through its category and direction but not flagged as harm, so later steps can weigh it.

**Result on the simulated data**

| Metric | Control | Treatment | Abs diff | Rel diff | 95% CI (abs diff) | p-value | Category | Direction |
|---|---|---|---|---|---|---|---|---|
| `post_experiment_metric` | 50.15 | 50.59 | +0.43 | +0.86% | [0.10, 0.76] | 0.011 | `both` | improved |
| `guardrail_metric` | 399.03 | 400.93 | +1.90 | +0.48% | [0.23, 3.57] | 0.025 | `statistical_only` | worsened |

The primary metric improved, and the change is both statistically and practically significant. The guardrail got slightly worse by a statistically detectable but small amount (below its 1% threshold), so it is not flagged as harm.

**Point estimate versus confidence interval**

The point estimate is the single observed difference (for example +0.43 on the primary metric). It is the best single guess, but a different sample would give a different number. The confidence interval gives a range of plausible values for the true difference. Here the primary metric's interval is [0.10, 0.76]: the true effect is probably positive, but could be as small as 0.10 or as large as 0.76. The interval is wide relative to the estimate because the sample is smaller than the power analysis recommends (see Power Analysis). Practical significance in this module is judged on the point estimate, so a noisy small sample can look practically significant by chance; read it together with the interval.

**Limitation**

This module only reports results. It does **not** make a launch recommendation. Weighing the primary result against the guardrails, and deciding whether to ship, is handled by the Decision Logic module.

## CUPED

CUPED (Controlled-experiment Using Pre-Experiment Data) reduces the noise in an experiment's outcome by using what each user did *before* the experiment. Users who were already high on the metric tend to stay high, and CUPED removes that predictable part of the variation. The result is a more precise estimate of the treatment effect from the same users.

The module is `src/cuped.py`:

```python
from src.cuped import analyze_with_cuped

results = analyze_with_cuped(df)   # uses pre_experiment_metric as the covariate
results["table"]                   # unadjusted and CUPED results side by side
```

You can also run `python -m src.cuped` to print the comparison for the simulated experiment.

**Covariate requirement**

The covariate (here `pre_experiment_metric`) must be measured **before treatment**, so that treatment cannot have affected it. If it were influenced by treatment, the adjustment would remove part of the real effect. The module checks that the covariate is present, numeric, finite, non-missing and not constant, and records a balance check (a Welch t-test of the covariate between groups) so you can confirm it looks the same in both groups.

**Adjustment formula**

```
theta = cov(X, Y) / var(X)
Y_adj = Y - theta * (X - mean(X))
```

`Y` is the post-experiment outcome and `X` is the pre-experiment covariate. `theta` is the adjustment coefficient, estimated on both groups pooled. `mean(X)` is the **pooled covariate mean** across control and treatment together. Centering on the pooled mean keeps the overall mean of the outcome unchanged and means the adjustment does not bias the treatment effect. The adjusted outcome is then compared between groups with the same Welch t-test, metric definitions and thresholds as the basic analysis. The original outcome column is never modified.

Variance falls by roughly the squared correlation between `X` and `Y`, so the stronger the link between pre and post, the bigger the gain.

**Result on the simulated data**

| Metric | Method | Abs diff | Rel diff | 95% CI | CI width | p-value |
|---|---|---|---|---|---|---|
| `post_experiment_metric` | unadjusted | +0.433 | +0.86% | [0.101, 0.764] | 0.663 | 0.0106 |
| `post_experiment_metric` | **CUPED** | **+0.528** | **+1.05%** | [0.261, 0.796] | **0.535** | **0.0001** |
| `guardrail_metric` | unadjusted | +1.902 | +0.48% | [0.235, 3.570] | 3.336 | 0.0254 |
| `guardrail_metric` | CUPED | +1.900 | +0.48% | [0.232, 3.568] | 3.336 | 0.0256 |

- **Variance reduction:** for the primary metric, `theta` is 0.586 and the variance falls by about **34.9%**, close to the 36% expected from a correlation of 0.6.
- **Narrower interval, better p-value:** the confidence interval is about 19% narrower (width 0.535 against 0.663) and the p-value improves from 0.011 to 0.0001. This helps close the gap noted in Power Analysis, where 10,000 users per group is fewer than the raw test needs.
- **Latency guardrail:** CUPED does not help here. The pre-experiment metric is a measure of the primary metric, not of latency, so it is almost uncorrelated with the guardrail. `theta` is about 0 and the variance reduction is 0.001%, so the adjusted and unadjusted results are essentially identical.

**Why the adjusted effect can be larger than the raw effect**

The adjusted primary effect (+0.53) is larger than the raw one (+0.43). CUPED did not find extra effect. By chance, the treatment group started slightly lower on the pre-experiment metric (50.01 against 50.17 for control), which made the raw difference look smaller. CUPED corrects for that head start:

```
adjusted effect = raw effect - theta * (treatment covariate mean - control covariate mean)
```

Here that is 0.433 - 0.586 x (-0.163) = 0.528. Because randomization is sound, this correction is expected to be small on average, but in any single experiment the adjusted estimate is the more reliable one.

**Limitation**

CUPED is only valid when the covariate is a meaningful pre-period measure of the outcome: measured before treatment, unaffected by it, and correlated with the outcome. A covariate that is unrelated to the metric gives no benefit (as with the latency guardrail), and one measured after treatment can bias the result. Apply it only to metrics the covariate genuinely predicts. As in the basic analysis, this module reports results and does not make a launch recommendation.

## Decision Logic

The module is `src/decision.py`. It combines the randomization checks, the unadjusted and CUPED-adjusted results, the guardrails and the power-analysis sample size into **exactly one** recommendation.

```python
from src.decision import evaluate_experiment

decision = evaluate_experiment(df, mde=0.4)   # mde: the effect the experiment was planned to detect
decision["recommendation"]                    # "launch", "hold" or "run longer"
```

You can also run `python -m src.decision`. If you already have the results from the earlier modules, call `make_decision(randomization, cuped_results, required_sample_size_per_group)` directly.

**Recommendations**

- **Launch:** the evidence is strong, the experiment is valid and nothing is harmed.
- **Hold:** do not launch. The experiment is invalid, something is harmed, or a meaningful benefit has been ruled out.
- **Run longer:** a meaningful benefit is still plausible, but the sample size or evidence is not yet enough.

**Rule order**

The first rule that matches wins.

1. **Hold:** a randomization check warns, or the CUPED covariate differs between groups. The experiment may be invalid.
2. **Hold:** a guardrail is harmed (it got worse by a statistically *and* practically significant amount, in either the unadjusted or the CUPED-adjusted result).
3. **Hold:** the primary metric got significantly worse.
4. **Launch:** the CUPED-adjusted primary effect is statistically *and* practically significant and improved, the unadjusted result also shows an improvement, and the sample size is sufficient.
5. **Hold:** the whole confidence interval of the adjusted relative effect lies below the practical threshold, so a meaningful benefit is ruled out.
6. **Run longer:** anything else.

The CUPED-adjusted result drives the decision because it is the more precise estimate. The unadjusted result is a cross-check: if it does not also show an improvement, the module will not launch.

**Why a p-value alone cannot cause a launch**

A small p-value only says an effect is unlikely to be zero. It says nothing about whether the effect is big enough to matter, whether the guardrails are safe, whether the groups were comparable, or whether the experiment had enough users. With enough users even a trivial change becomes statistically significant. Launch therefore requires practical significance, safe guardrails, passing randomization checks and a sufficient sample size as well.

**How CUPED affects the sample-size requirement**

The power analysis gives the required users per group for the raw metric. The required sample size scales with the variance of the outcome, and CUPED reduces that variance. The module therefore lowers the requirement by the variance reduction CUPED achieved:

```
required with CUPED = required (raw) x (1 - variance reduction)
```

Both numbers are reported in `sample_size`. The variance reduction is estimated from the same data being analyzed, as is usual with CUPED.

**Confidence intervals and practically small effects**

An effect can be statistically significant but smaller than the practical threshold. The module then checks the confidence interval of the adjusted relative effect:

- If the *upper end* of the interval is still below the practical threshold, a meaningful benefit is ruled out. More data would only shrink the interval around a small effect, so the recommendation is **hold**.
- If the interval still reaches the practical threshold, a meaningful benefit remains plausible, so the recommendation is **run longer**.

**Result on the simulated data: launch (with `mde=0.4`)**

| Item | Value |
|---|---|
| Recommendation | **launch** |
| Randomization checks | pass; covariate balanced |
| Primary metric (unadjusted and CUPED) | statistically and practically significant, improved |
| Guardrails harmed | none |
| Required users per group, raw | 14,050 |
| Required users per group, with CUPED (34.9% variance reduction) | 9,154 |
| Actual users per group | 10,000 |

The sample is sufficient only because of CUPED: it is smaller than the raw requirement but larger than the CUPED requirement. The raw figure is 14,050 here rather than the 14,129 in the Power Analysis example because this module estimates the standard deviation from the data instead of assuming 12.

**Latency caution**

The decision carries a note that the latency guardrail moved in the wrong direction: it rose by about 1.9 ms (+0.48%), which is statistically significant (p = 0.025) but below the 1% practical threshold. It does not block the launch because the harm rule requires a worsening that is both statistically and practically significant, and this one is not. It is still reported in `notes` so that a person reviews it before shipping, since a small statistically detectable slowdown may matter to the product even if it is under the threshold.

**This is simulated data**

Every result in this README comes from a synthetic dataset generated for this project. The "launch" recommendation is a demonstration of the decision logic, **not a real production launch decision**. A real launch would also need domain judgment, a planned analysis, and review of costs, risks and other metrics that this module does not see.

## Decision Memo

The module is `src/memo.py`. It turns the results of the whole workflow into a one-page Markdown memo written in product and business language, for readers who need the answer and the reasons without the statistics.

**Generate the memo**

```bash
python -m src.memo
```

This runs the workflow on the simulated experiment (with `mde=0.4`) and writes the memo to [`reports/experiment_decision_memo.md`](reports/experiment_decision_memo.md). The end-to-end workflow (`python -m src.workflow`) writes the same memo. To use your own data, call `generate_memo(df, mde=..., objective=..., data_note=...)` from `src.memo`. If you already have the earlier results, `build_memo(randomization, cuped_results, decision)` formats them directly.

**What the memo contains**

- **Recommendation:** launch, hold or run longer, with a plain-language reason. For run longer it also says roughly how many more users per group are needed.
- **Objective:** what the experiment was meant to decide.
- **Primary metric result:** control and treatment means, estimated effect (absolute and relative), confidence interval and p-value, shown unadjusted and CUPED-adjusted, plus whether the effect is statistically and practically significant and how much noise CUPED removed.
- **Guardrail metrics:** control and treatment values, change, p-value and a status (OK, worse but below the harm threshold, or harmed).
- **Experiment validity:** the randomization check result, and the required and actual sample sizes.
- **Cautions:** things a reader should weigh before acting, such as a guardrail that drifted the wrong way or a sample that is large enough only because of CUPED.
- **Limitations:** what the analysis does not cover.

**Where the values come from**

Every number in the memo comes from the earlier analysis modules: the randomization checks, the unadjusted and CUPED-adjusted analysis, the power analysis and the decision logic. The memo only formats them (plus simple arithmetic such as an interval's width or the number of users still needed). It does not run its own statistics, and it does not fill in results that are missing.

**This is simulated data**

The memo generated by `python -m src.memo` describes a synthetic experiment. Its **launch** recommendation demonstrates the decision process and is **not a real production decision**. The memo says so in its Cautions section.

## Visualizations

The module is `src/visualizations.py`. It draws four figures from the experiment data. The figures use results from the analysis and CUPED modules (`src/analysis.py` and `src/cuped.py`), so the numbers shown are calculated from the data and not typed in. The module validates its input the same way, so bad data raises a `ValueError` and no figure is saved.

**Regenerate all figures**

```bash
python -m src.visualizations
```

The figures are saved under `reports/`:

| File | What it shows |
|---|---|
| [`reports/experiment_outcome_distributions.png`](reports/experiment_outcome_distributions.png) | The primary outcome for control and treatment, raw (left) and CUPED-adjusted (right), with group means and the spread before and after adjustment. |
| [`reports/experiment_confidence_intervals.png`](reports/experiment_confidence_intervals.png) | The estimated relative effect with its confidence interval for the primary metric and each guardrail, unadjusted against CUPED-adjusted, over a band marking the practical threshold. |
| [`reports/experiment_pre_experiment_comparison.png`](reports/experiment_pre_experiment_comparison.png) | The pre-experiment metric (the CUPED covariate) by group: its distribution, the group means with intervals, and the balance check result. |
| [`reports/experiment_guardrail_comparison.png`](reports/experiment_guardrail_comparison.png) | Control and treatment means with confidence intervals for each guardrail metric, with the change, p-value and status. |

Control is blue and treatment is orange in every figure. To plot one figure, or to save it elsewhere, call `plot_outcome_distributions`, `plot_confidence_intervals`, `plot_pre_experiment_comparison` or `plot_guardrail_comparison` with `path=...`.

These four figures are the only report images tracked by Git. Any other image in `reports/` (for example the randomization check plot) is generated locally and stays ignored.

## End-to-End Workflow

One command runs the whole project, in order:

```bash
python -m src.workflow
```

After `pip install -r requirements.txt`, this works from a clean checkout. The entry point is `src/workflow.py`, which calls the existing modules rather than repeating their logic.

**Optional flags**

| Flag | Meaning | Default |
|---|---|---|
| `--seed` | Random seed for the simulated data | `42` |
| `--n-users` | Number of users to simulate | `20000` |
| `--mde` | Planned minimum detectable effect, in primary metric units | `0.4` |
| `--output-dir` | Where the memo and figures are saved | `reports/` |
| `--data-path` | Where the generated CSV is saved | `data/experiment_data.csv` |

For example: `python -m src.workflow --seed 7 --n-users 5000`.

**The eight steps**

1. Generate the experiment data (fixed random seed)
2. Run power analysis
3. Run randomization checks
4. Run the basic experiment analysis
5. Run CUPED analysis
6. Make the final decision
7. Generate the decision memo
8. Generate all visualizations

**Generated outputs**

- `data/experiment_data.csv`: the simulated dataset (generated locally, excluded from Git)
- `reports/experiment_decision_memo.md`: the one-page decision memo
- `reports/experiment_outcome_distributions.png`, `reports/experiment_confidence_intervals.png`, `reports/experiment_pre_experiment_comparison.png` and `reports/experiment_guardrail_comparison.png`: the four figures

**Terminal summary**

The workflow prints a short summary: one line per step with the values it produced, then the final recommendation and the reasons behind it. For the simulated experiment (synthetic data, not a real decision) it ends with:

```
RECOMMENDATION: LAUNCH
  - The CUPED-adjusted primary effect is statistically and practically significant and improved.
  - The unadjusted result agrees on direction.
  - Randomization checks passed and no guardrail was harmed.
  - Sample size is sufficient.
```

Because the summary is built from the actual results, it changes if the data or flags change. For example, `--n-users 2000` gives **run longer**, since too few users were simulated for the planned effect.

**Exit behavior**

- **Success:** the summary is printed and the exit code is `0`. This is true for every recommendation (launch, hold or run longer), because all three are valid results.
- **Failure:** if a step fails (for example invalid configuration or invalid data), the workflow stops, later steps do not run, and it prints an error that names the step to stderr, such as `ERROR: Step 1 (generate data) failed: n_users must be at least 4 (2 users per group)`. The exit code is `1`. In Python, `run_workflow(...)` raises a `WorkflowError` with the same message.

**Randomization warnings**

A randomization warning is a result, not an error. The workflow continues through every step, the decision logic recommends **hold** because the experiment may be invalid, and the memo explains why. Nothing is skipped.

**Tests**

The full suite has 172 passing tests (`pytest`). The workflow tests cover a complete run, the expected launch result on the simulated data, the output files, reproducibility, and failures from invalid input or configuration.

## Generated Files and Git

| File | In Git? | Notes |
|---|---|---|
| `data/experiment_data.csv` | No (ignored) | Generated locally by the workflow or `python -m src.generate_data`. |
| `reports/randomization_check.png` | No (ignored) | Generated by `python -m src.randomization_checks`. |
| `reports/experiment_decision_memo.md` | Yes | Final memo, regenerated by the workflow. |
| The four `reports/experiment_*.png` figures | Yes | Final figures, regenerated by the workflow. |

`.gitignore` ignores `.venv/`, caches, `data/*.csv`, and every `reports/*.png` except the four final figures. In a fresh clone, running the workflow reproduced the committed memo and figures exactly. With different library versions the image bytes can differ slightly, so `git status` may then show them as modified.

## Limitations and Future Improvements

**Limitations**

- **Simulated data only.** One synthetic experiment. The command-line workflow always simulates data; analyzing real data means calling `run_workflow(df=...)` from Python.
- **Narrow scope.** One primary metric and one guardrail, both treated as continuous in the workflow and decision logic. The power analysis module also supports proportions, but the other modules were exercised only on continuous metrics.
- **Fixed-horizon test.** There is one planned look at the data. There is no sequential testing or correction for peeking, and no correction for testing several metrics.
- **CUPED assumptions.** It uses a single covariate and one pooled coefficient. Its interval and p-value treat that coefficient as known, and the variance reduction used for the sample-size requirement is estimated from the same data.
- **Practical significance** is judged on the point estimate against hand-set thresholds (0.5% primary, 1% guardrail). The thresholds are judgment calls.
- **Narrow validity checks.** The randomization checks cover group sizes, one pre-experiment metric and assignment timing. Segments, novelty effects and long-term effects are not examined.
- **Decision rules** are a documented aid, not a substitute for human review and domain judgment.
- **Environment.** Dependencies are unpinned, and testing was done on Python 3.13.5 only. `notebooks/` is empty.

**Possible future improvements**

- Pin dependencies (or add a lock file) and run the tests on several Python versions in CI.
- Add a command-line option to load a real experiment CSV.
- Support proportion (conversion) metrics and ratio metrics end to end.
- Add sequential testing, multiple-metric corrections, and bootstrap intervals.
- Use several covariates for variance reduction, and look at effects by user segment.
- Add exploratory notebooks.

## Status

The data generator, power analysis, randomization checks, basic experiment analysis, CUPED variance reduction, decision logic, decision memo, visualizations and the end-to-end workflow are complete.

The simulated experiment currently returns **launch** with `mde=0.4`.

The final portfolio review is also complete. No further steps remain.

This result is based on simulated data and is not a real production decision.
