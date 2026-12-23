"""Basic two-group analysis of the primary metric and guardrail metrics.

Method (every metric): Welch's two-sample t-test (does not assume equal
variances). The confidence interval is for the absolute difference
(treatment - control), using the Welch-Satterthwaite degrees of freedom.
The relative difference and its interval are the absolute values divided by
the control mean (the interval treats the control mean as fixed, so it is
approximate).

Two separate questions are answered for each metric:
- Statistical significance: is p-value < alpha?
- Practical significance: is |relative difference| >= the metric's
  configurable practical threshold?

This module only reports results. It makes no launch recommendation.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

CONTROL = "control"
TREATMENT = "treatment"
METHOD = "Welch two-sample t-test (unequal variances)"
DIRECTIONS = ("higher_is_better", "lower_is_better")
ROLES = ("primary", "guardrail")


@dataclass
class MetricSpec:
    """Describes one metric to analyze.

    practical_threshold is the smallest relative change that matters,
    as a fraction (0.01 = 1%).
    """

    name: str
    column: str
    role: str = "primary"
    direction: str = "higher_is_better"
    practical_threshold: float = 0.01


DEFAULT_METRICS = [
    MetricSpec("post_experiment_metric", "post_experiment_metric", "primary", "higher_is_better", 0.005),
    MetricSpec("guardrail_metric", "guardrail_metric", "guardrail", "lower_is_better", 0.01),
]


def _validate(df, metrics, alpha):
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1 (exclusive)")
    if not metrics:
        raise ValueError("At least one metric is required")
    if "experiment_group" not in df.columns:
        raise ValueError("Missing required columns: ['experiment_group']")
    if df["experiment_group"].isnull().any():
        raise ValueError("experiment_group contains missing values")
    invalid = set(df["experiment_group"].unique()) - {CONTROL, TREATMENT}
    if invalid:
        raise ValueError("Invalid experiment_group values: {}".format(sorted(map(str, invalid))))
    counts = df["experiment_group"].value_counts()
    if counts.get(CONTROL, 0) < 2 or counts.get(TREATMENT, 0) < 2:
        raise ValueError("Each group needs at least 2 users")

    for m in metrics:
        if m.role not in ROLES:
            raise ValueError("role must be one of {}".format(ROLES))
        if m.direction not in DIRECTIONS:
            raise ValueError("direction must be one of {}".format(DIRECTIONS))
        if m.practical_threshold < 0:
            raise ValueError("practical_threshold must be >= 0")
        if m.column not in df.columns:
            raise ValueError("Missing required columns: ['{}']".format(m.column))
        if not pd.api.types.is_numeric_dtype(df[m.column]) or pd.api.types.is_bool_dtype(df[m.column]):
            raise ValueError("Column '{}' must be numeric".format(m.column))
        if df[m.column].isnull().any():
            raise ValueError("Column '{}' contains missing values".format(m.column))
        if not np.isfinite(df[m.column]).all():
            raise ValueError("Column '{}' contains infinite values".format(m.column))


def _category(statistical, practical):
    if statistical and practical:
        return "both"
    if statistical:
        return "statistical_only"
    if practical:
        return "practical_only"
    return "neither"


def _analyze_metric(df, spec, alpha):
    control = df.loc[df["experiment_group"] == CONTROL, spec.column].to_numpy(dtype=float)
    treatment = df.loc[df["experiment_group"] == TREATMENT, spec.column].to_numpy(dtype=float)
    n_c, n_t = len(control), len(treatment)
    mean_c, mean_t = control.mean(), treatment.mean()
    diff = mean_t - mean_c

    var_c, var_t = control.var(ddof=1), treatment.var(ddof=1)
    se = float(np.sqrt(var_c / n_c + var_t / n_t))
    if se > 0:
        dof = (var_c / n_c + var_t / n_t) ** 2 / (
            (var_c / n_c) ** 2 / (n_c - 1) + (var_t / n_t) ** 2 / (n_t - 1)
        )
        t_crit = stats.t.ppf(1 - alpha / 2, dof)
        ci_low, ci_high = diff - t_crit * se, diff + t_crit * se
        test = stats.ttest_ind(treatment, control, equal_var=False)
        t_stat, p_value = float(test.statistic), float(test.pvalue)
    else:  # both groups constant: no variability to test against
        dof, ci_low, ci_high = float("nan"), diff, diff
        t_stat, p_value = float("nan"), (1.0 if diff == 0 else 0.0)

    if mean_c != 0:
        rel = diff / mean_c
        rel_low, rel_high = sorted([ci_low / mean_c, ci_high / mean_c])
    else:
        rel = rel_low = rel_high = float("nan")

    statistical = bool(p_value < alpha)
    practical = bool(np.isfinite(rel) and abs(rel) >= spec.practical_threshold)

    if diff == 0:
        effect_direction = "none"
    else:
        good = (diff > 0) == (spec.direction == "higher_is_better")
        effect_direction = "improved" if good else "worsened"

    category = _category(statistical, practical)
    return {
        "metric": spec.name,
        "column": spec.column,
        "role": spec.role,
        "direction": spec.direction,
        "n_control": n_c,
        "n_treatment": n_t,
        "control_mean": float(mean_c),
        "treatment_mean": float(mean_t),
        "abs_diff": float(diff),
        "rel_diff": float(rel),
        "ci_lower": float(ci_low),
        "ci_upper": float(ci_high),
        "rel_ci_lower": float(rel_low),
        "rel_ci_upper": float(rel_high),
        "confidence_level": 1 - alpha,
        "p_value": p_value,
        "test_statistic": t_stat,
        "degrees_of_freedom": float(dof),
        "method": METHOD,
        "alpha": alpha,
        "practical_threshold": spec.practical_threshold,
        "statistically_significant": statistical,
        "practically_significant": practical,
        "significance_category": category,
        "effect_direction": effect_direction,
        "harmed": bool(effect_direction == "worsened" and category == "both"),
    }


def analyze_experiment(df, metrics=None, alpha=0.05):
    """Analyze each metric and return clean results for later modules.

    Returns {"alpha", "metrics", "table"}: "metrics" is a list of result dicts
    (one per metric, keys as in _analyze_metric) and "table" is the same data
    as a DataFrame.
    """
    metrics = list(DEFAULT_METRICS if metrics is None else metrics)
    _validate(df, metrics, alpha)
    results = [_analyze_metric(df, spec, alpha) for spec in metrics]
    return {"alpha": alpha, "metrics": results, "table": pd.DataFrame(results)}


if __name__ == "__main__":
    from src.generate_data import generate_experiment_data

    out = analyze_experiment(generate_experiment_data())
    cols = ["metric", "role", "control_mean", "treatment_mean", "abs_diff", "rel_diff",
            "ci_lower", "ci_upper", "p_value", "significance_category", "effect_direction"]
    with pd.option_context("display.width", 220, "display.max_columns", None):
        print(out["table"][cols].round(4).to_string(index=False))
    print("Method: {}".format(METHOD))
