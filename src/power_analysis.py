"""Sample-size (power) calculation for a two-group A/B test.

Two metric types are supported:
- "proportion": a conversion rate, using Cohen's h and a normal approximation
  for two independent proportions.
- "continuous": a mean, using a two-sample t-test on the standardized effect
  (minimum detectable effect divided by the standard deviation).

The minimum detectable effect (MDE) is an absolute difference in the metric's
own units (e.g. 0.02 = two percentage points; 0.4 = 0.4 units of a mean).
Groups are assumed to be equal in size.
"""
import math

from statsmodels.stats.power import NormalIndPower, TTestIndPower
from statsmodels.stats.proportion import proportion_effectsize

METRIC_TYPES = ("proportion", "continuous")


def _validate(baseline, mde, alpha, power, metric_type, std):
    if metric_type not in METRIC_TYPES:
        raise ValueError("metric_type must be one of {}".format(METRIC_TYPES))
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1 (exclusive)")
    if not 0 < power < 1:
        raise ValueError("power must be between 0 and 1 (exclusive)")
    if mde <= 0:
        raise ValueError("mde must be greater than 0")
    if metric_type == "proportion":
        if not 0 < baseline < 1:
            raise ValueError("baseline must be between 0 and 1 for a proportion")
        if baseline + mde >= 1:
            raise ValueError("baseline + mde must be less than 1 for a proportion")
    else:
        if std is None or std <= 0:
            raise ValueError("std must be provided and greater than 0 for a continuous metric")


def calculate_sample_size(
    baseline,
    mde,
    alpha=0.05,
    power=0.8,
    metric_type="continuous",
    std=None,
):
    """Return the required sample size per group and in total.

    baseline:    baseline conversion rate (proportion) or baseline mean (continuous)
    mde:         minimum detectable effect, absolute difference vs. baseline
    alpha:       significance level (two-sided)
    power:       desired statistical power
    metric_type: "proportion" or "continuous"
    std:         standard deviation of the metric (required for "continuous")
    """
    _validate(baseline, mde, alpha, power, metric_type, std)

    if metric_type == "proportion":
        effect_size = abs(proportion_effectsize(baseline + mde, baseline))
        solver = NormalIndPower()
        method = "Cohen's h, two-sample normal approximation"
    else:
        effect_size = mde / std
        solver = TTestIndPower()
        method = "two-sample t-test on standardized effect (Cohen's d)"

    n_per_group = solver.solve_power(
        effect_size=effect_size,
        alpha=alpha,
        power=power,
        ratio=1.0,
        alternative="two-sided",
    )
    n_per_group = int(math.ceil(n_per_group))

    return {
        "sample_size_per_group": n_per_group,
        "total_sample_size": 2 * n_per_group,
        "assumptions": {
            "metric_type": metric_type,
            "baseline": baseline,
            "mde": mde,
            "std": std,
            "alpha": alpha,
            "power": power,
            "alternative": "two-sided",
            "group_ratio": 1.0,
            "effect_size": float(effect_size),
            "method": method,
        },
    }


if __name__ == "__main__":
    # Example using the simulated experiment's settings.
    result = calculate_sample_size(baseline=50.0, mde=0.4, std=12.0, metric_type="continuous")
    print("Per group: {}".format(result["sample_size_per_group"]))
    print("Total:     {}".format(result["total_sample_size"]))
    print("Assumptions: {}".format(result["assumptions"]))
