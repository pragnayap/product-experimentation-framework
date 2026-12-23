"""Experiment decision logic: launch, hold, or run longer.

Combines the outputs of the earlier modules:
- randomization checks (src/randomization_checks.py)
- unadjusted and CUPED-adjusted analysis (src/cuped.py, src/analysis.py)
- the required sample size from the power analysis (src/power_analysis.py)

Rules, applied in this order (the first that matches wins):
1. HOLD  - the experiment is invalid: a randomization check warns, or the
           CUPED covariate is imbalanced between groups.
2. HOLD  - a guardrail is harmed (it got worse by a statistically AND
           practically significant amount, in either the unadjusted or the
           CUPED-adjusted result).
3. HOLD  - the primary metric is harmed (it got significantly worse).
4. LAUNCH - the CUPED-adjusted primary effect is statistically AND practically
           significant and improved, the unadjusted effect points the same
           (improved) way, and the sample size is sufficient.
5. HOLD  - the whole confidence interval of the CUPED-adjusted relative effect
           lies below the practical threshold: a meaningful benefit is ruled
           out, so more data would not change the answer.
6. RUN LONGER - otherwise: a meaningful benefit is still plausible but the
           evidence or sample size is not yet enough.

A p-value alone never produces "launch". The CUPED-adjusted result drives the
decision because it is the more precise estimate; the unadjusted result is a
cross-check that must not disagree on direction.

Sample size: the power analysis gives the required users per group for the
raw metric. With CUPED the outcome variance shrinks, and required sample size
scales with variance, so the requirement is reduced by the observed variance
reduction. Both numbers are reported.
"""
import math

from src.analysis import DEFAULT_METRICS
from src.cuped import analyze_with_cuped
from src.power_analysis import calculate_sample_size
from src.randomization_checks import check_randomization

LAUNCH = "launch"
HOLD = "hold"
RUN_LONGER = "run longer"
RECOMMENDATIONS = (LAUNCH, HOLD, RUN_LONGER)


def _validate_inputs(randomization, cuped_results, required_n):
    if not isinstance(randomization, dict) or randomization.get("status") not in ("pass", "warning"):
        raise ValueError("randomization must be a result from check_randomization (status 'pass' or 'warning')")
    if (
        not isinstance(cuped_results, dict)
        or not cuped_results.get("metrics")
        or "covariate" not in cuped_results
        or "balanced" not in cuped_results["covariate"]
    ):
        raise ValueError("cuped_results must be a result from analyze_with_cuped")
    for m in cuped_results["metrics"]:
        for key in ("metric", "role", "unadjusted", "cuped", "variance_reduction_pct"):
            if key not in m:
                raise ValueError("cuped_results metric entry is missing '{}'".format(key))
    primaries = [m for m in cuped_results["metrics"] if m["role"] == "primary"]
    if len(primaries) != 1:
        raise ValueError("Exactly one primary metric is required, found {}".format(len(primaries)))
    if isinstance(required_n, bool) or not isinstance(required_n, (int, float)) or not required_n > 0:
        raise ValueError("required_sample_size_per_group must be a positive number")
    return primaries[0]


def make_decision(randomization, cuped_results, required_sample_size_per_group):
    """Return exactly one recommendation ("launch", "hold" or "run longer").

    randomization: result of check_randomization
    cuped_results: result of analyze_with_cuped
    required_sample_size_per_group: from calculate_sample_size (unadjusted)

    Returns a dict with "recommendation", "reasons" (the facts behind it),
    "notes" (cautions that did not change the decision), and the "checks"
    that were evaluated.
    """
    primary = _validate_inputs(randomization, cuped_results, required_sample_size_per_group)
    guardrails = [m for m in cuped_results["metrics"] if m["role"] == "guardrail"]
    un, ad = primary["unadjusted"], primary["cuped"]

    # Validity
    randomization_passed = randomization["status"] == "pass"
    covariate_balanced = bool(cuped_results["covariate"]["balanced"])

    # Guardrails
    harmed = [g["metric"] for g in guardrails if g["unadjusted"]["harmed"] or g["cuped"]["harmed"]]
    worsened = [
        g["metric"] for g in guardrails
        if g["metric"] not in harmed
        and "worsened" in (g["unadjusted"]["effect_direction"], g["cuped"]["effect_direction"])
        and (g["cuped"]["statistically_significant"] or g["cuped"]["practically_significant"])
    ]

    # Primary metric
    primary_harmful = any(
        r["effect_direction"] == "worsened" and r["statistically_significant"] for r in (un, ad)
    )
    launch_evidence = (
        ad["significance_category"] == "both"
        and ad["effect_direction"] == "improved"
        and un["effect_direction"] == "improved"
    )
    benefit_ruled_out = ad["rel_ci_upper"] < ad["practical_threshold"]

    # Sample size
    actual_n = min(ad["n_control"], ad["n_treatment"])
    reduction = max(0.0, float(primary["variance_reduction_pct"]))
    required_cuped = int(math.ceil(required_sample_size_per_group * (1 - reduction / 100.0)))
    sample_sufficient = actual_n >= required_cuped

    reasons = []
    if not randomization_passed or not covariate_balanced:
        recommendation = HOLD
        if not randomization_passed:
            reasons.append("Randomization checks raised a warning: the experiment may be invalid.")
        if not covariate_balanced:
            reasons.append("The CUPED covariate differs between groups: the experiment may be invalid.")
    elif harmed:
        recommendation = HOLD
        reasons.append("Guardrail harmed: {}.".format(", ".join(harmed)))
    elif primary_harmful:
        recommendation = HOLD
        reasons.append("The primary metric got significantly worse.")
    elif launch_evidence and sample_sufficient:
        recommendation = LAUNCH
        reasons.append("The CUPED-adjusted primary effect is statistically and practically significant and improved.")
        reasons.append("The unadjusted result agrees on direction.")
        reasons.append("Randomization checks passed and no guardrail was harmed.")
        reasons.append("Sample size is sufficient.")
    elif benefit_ruled_out:
        recommendation = HOLD
        reasons.append(
            "A meaningful benefit is ruled out: the upper end of the confidence interval ({:.2%}) "
            "is below the practical threshold ({:.2%}).".format(ad["rel_ci_upper"], ad["practical_threshold"])
        )
    else:
        recommendation = RUN_LONGER
        reasons.append("A meaningful benefit is still plausible, but the evidence is not yet enough to launch.")
        if not sample_sufficient:
            reasons.append(
                "Sample size is insufficient: {} per group, {} required with CUPED.".format(actual_n, required_cuped)
            )
        if ad["significance_category"] != "both":
            reasons.append("CUPED-adjusted primary result is '{}', not 'both'.".format(ad["significance_category"]))
        elif ad["effect_direction"] != "improved" or un["effect_direction"] != "improved":
            reasons.append("The unadjusted and CUPED-adjusted results do not agree on an improvement.")

    notes = []
    if worsened:
        notes.append("Guardrail moved in the wrong direction without meeting the harm rule: {}.".format(", ".join(worsened)))

    return {
        "recommendation": recommendation,
        "reasons": reasons,
        "notes": notes,
        "checks": {
            "randomization_passed": randomization_passed,
            "covariate_balanced": covariate_balanced,
            "guardrails_harmed": harmed,
            "primary_harmful": primary_harmful,
            "primary_category_cuped": ad["significance_category"],
            "primary_category_unadjusted": un["significance_category"],
            "launch_evidence": launch_evidence,
            "benefit_ruled_out": benefit_ruled_out,
            "sample_sufficient": sample_sufficient,
        },
        "sample_size": {
            "actual_per_group": actual_n,
            "required_per_group_unadjusted": int(math.ceil(required_sample_size_per_group)),
            "required_per_group_cuped": required_cuped,
            "variance_reduction_pct": reduction,
        },
    }


def evaluate_experiment(df, mde, metrics=None, alpha=0.05, power=0.8):
    """Run every check on a dataset and return the decision.

    mde is the minimum detectable effect the experiment was planned for, as an
    absolute difference in the primary metric. The required sample size is
    computed for the primary metric (treated as continuous), using the control
    mean as the baseline and the pooled standard deviation of the raw outcome.
    """
    metrics = list(DEFAULT_METRICS if metrics is None else metrics)
    randomization = check_randomization(df)
    cuped = analyze_with_cuped(df, metrics, alpha=alpha)
    primary_specs = [m for m in metrics if m.role == "primary"]
    if len(primary_specs) != 1:
        raise ValueError("Exactly one primary metric is required, found {}".format(len(primary_specs)))
    primary = [m for m in cuped["metrics"] if m["role"] == "primary"][0]
    baseline = primary["unadjusted"]["control_mean"]
    std = float(df[primary_specs[0].column].std(ddof=1))
    required = calculate_sample_size(
        baseline=baseline, mde=mde, alpha=alpha, power=power, metric_type="continuous", std=std
    )
    decision = make_decision(randomization, cuped, required["sample_size_per_group"])
    decision["power_analysis"] = required
    return decision


if __name__ == "__main__":
    from src.generate_data import generate_experiment_data

    d = evaluate_experiment(generate_experiment_data(), mde=0.4)
    print("Recommendation: {}".format(d["recommendation"].upper()))
    for line in d["reasons"] + d["notes"]:
        print(" - {}".format(line))
    print("Sample size: {}".format(d["sample_size"]))
    print("Checks: {}".format(d["checks"]))
