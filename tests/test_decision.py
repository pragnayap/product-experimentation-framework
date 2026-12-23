import copy

import numpy as np
import pandas as pd
import pytest

from src.analysis import MetricSpec
from src.cuped import analyze_with_cuped
from src.decision import HOLD, LAUNCH, RECOMMENDATIONS, RUN_LONGER, evaluate_experiment, make_decision
from src.generate_data import generate_experiment_data
from src.randomization_checks import check_randomization


def make_df(n=3000, effect=0.0, guardrail_effect=0.0, rho=0.6, seed=7):
    """Primary mean 50 (sd 12) correlated with pre-period at rho; guardrail mean 400 (sd 60)."""
    rng = np.random.default_rng(seed)
    total = 2 * n
    group = np.array(["control"] * n + ["treatment"] * n)
    treated = group == "treatment"
    level = rng.standard_normal(total)
    pre = 50 + 12 * (np.sqrt(rho) * level + np.sqrt(1 - rho) * rng.standard_normal(total))
    post = 50 + 12 * (np.sqrt(rho) * level + np.sqrt(1 - rho) * rng.standard_normal(total)) + effect * treated
    guardrail = 400 + 60 * rng.standard_normal(total) + guardrail_effect * treated
    times = pd.Timestamp("2024-01-15") + pd.to_timedelta(rng.integers(0, 14 * 86400, total), unit="s")
    return pd.DataFrame(
        {
            "user_id": np.arange(total),
            "experiment_group": group,
            "pre_experiment_metric": pre,
            "post_experiment_metric": post,
            "guardrail_metric": guardrail,
            "assignment_time": times,
        }
    )


def decide(df, mde=2.0, **kwargs):
    d = evaluate_experiment(df, mde=mde, **kwargs)
    assert d["recommendation"] in RECOMMENDATIONS  # always exactly one valid answer
    return d


def test_successful_launch():
    d = decide(make_df(effect=3.0))
    assert d["recommendation"] == LAUNCH
    assert d["checks"]["launch_evidence"] and d["checks"]["sample_sufficient"]
    assert d["checks"]["randomization_passed"] and d["checks"]["guardrails_harmed"] == []


def test_harmful_guardrail_holds_despite_great_primary():
    d = decide(make_df(effect=3.0, guardrail_effect=30.0))  # +7.5% latency
    assert d["recommendation"] == HOLD
    assert d["checks"]["guardrails_harmed"] == ["guardrail_metric"]
    assert d["checks"]["launch_evidence"]  # the primary alone would have been enough


def test_harmful_primary_holds():
    d = decide(make_df(effect=-3.0))
    assert d["recommendation"] == HOLD
    assert d["checks"]["primary_harmful"]


def test_practically_small_effect_is_not_launched():
    # +0.3 (0.6%) is detectable with 50k per group but far below a 2% threshold.
    spec = [
        MetricSpec("post_experiment_metric", "post_experiment_metric", "primary", "higher_is_better", 0.02),
        MetricSpec("guardrail_metric", "guardrail_metric", "guardrail", "lower_is_better", 0.01),
    ]
    d = decide(make_df(n=50000, effect=0.3), mde=1.0, metrics=spec)
    assert d["checks"]["primary_category_cuped"] == "statistical_only"
    assert d["recommendation"] == HOLD
    assert d["checks"]["benefit_ruled_out"]


def test_insufficient_sample_size_runs_longer():
    d = decide(make_df(n=300, effect=3.0), mde=1.0)
    assert d["checks"]["launch_evidence"]  # effect looks real
    assert not d["checks"]["sample_sufficient"]
    assert d["recommendation"] == RUN_LONGER
    assert d["sample_size"]["actual_per_group"] < d["sample_size"]["required_per_group_cuped"]


def test_failed_randomization_holds():
    df = make_df(effect=3.0)
    df.loc[df["experiment_group"] == "treatment", "pre_experiment_metric"] += 5
    d = decide(df)
    assert d["recommendation"] == HOLD
    assert not d["checks"]["randomization_passed"]
    assert not d["checks"]["covariate_balanced"]


def test_inconclusive_small_experiment_runs_longer():
    d = decide(make_df(n=500, effect=0.5), mde=1.0)
    assert d["checks"]["primary_category_cuped"] != "both"
    assert d["recommendation"] == RUN_LONGER


def test_adequately_powered_null_result_holds():
    d = decide(make_df(n=20000, effect=0.0), mde=1.0)
    assert d["checks"]["sample_sufficient"]
    assert d["checks"]["benefit_ruled_out"]
    assert d["recommendation"] == HOLD


def test_p_value_alone_never_launches():
    df = make_df(effect=3.0)
    rand, cuped = check_randomization(df), analyze_with_cuped(df)
    # Force the primary to be statistically significant but practically small.
    cuped = copy.deepcopy(cuped)
    for arm in ("unadjusted", "cuped"):
        r = cuped["metrics"][0][arm]
        r["practically_significant"] = False
        r["significance_category"] = "statistical_only"
    assert make_decision(rand, cuped, 100)["recommendation"] != LAUNCH


def test_disagreeing_unadjusted_result_blocks_launch():
    df = make_df(effect=3.0)
    rand, cuped = check_randomization(df), copy.deepcopy(analyze_with_cuped(df))
    assert make_decision(rand, cuped, 100)["recommendation"] == LAUNCH
    cuped["metrics"][0]["unadjusted"]["effect_direction"] = "worsened"  # not significant
    cuped["metrics"][0]["unadjusted"]["statistically_significant"] = False
    assert make_decision(rand, cuped, 100)["recommendation"] == RUN_LONGER


def test_unadjusted_harmed_guardrail_also_holds():
    df = make_df(effect=3.0)
    rand, cuped = check_randomization(df), copy.deepcopy(analyze_with_cuped(df))
    cuped["metrics"][1]["unadjusted"]["harmed"] = True
    assert make_decision(rand, cuped, 100)["recommendation"] == HOLD


def test_simulated_experiment_decision():
    d = evaluate_experiment(generate_experiment_data(), mde=0.4)
    assert d["recommendation"] == LAUNCH
    assert d["power_analysis"]["sample_size_per_group"] > 10000  # raw sample is too small...
    assert d["sample_size"]["required_per_group_cuped"] <= 10000  # ...but enough with CUPED
    assert d["checks"]["guardrails_harmed"] == []
    assert any("guardrail" in n.lower() for n in d["notes"])  # latency drift is surfaced


def test_decision_structure():
    d = decide(make_df(effect=3.0))
    for key in ("recommendation", "reasons", "notes", "checks", "sample_size", "power_analysis"):
        assert key in d
    assert d["reasons"]


def test_invalid_inputs_raise():
    df = make_df(n=200, effect=1.0)
    rand, cuped = check_randomization(df), analyze_with_cuped(df)
    with pytest.raises(ValueError):
        make_decision({}, cuped, 100)
    with pytest.raises(ValueError):
        make_decision(rand, {}, 100)
    with pytest.raises(ValueError):
        make_decision(rand, cuped, 0)
    with pytest.raises(ValueError):
        make_decision(rand, cuped, -5)
    with pytest.raises(ValueError):
        make_decision(rand, cuped, "many")
    no_primary = copy.deepcopy(cuped)
    no_primary["metrics"] = [m for m in no_primary["metrics"] if m["role"] != "primary"]
    with pytest.raises(ValueError):
        make_decision(rand, no_primary, 100)
    with pytest.raises(ValueError):
        evaluate_experiment(df, mde=0)
    with pytest.raises(ValueError):
        evaluate_experiment(df.drop(columns=["assignment_time"]), mde=1.0)
    with pytest.raises(ValueError):
        evaluate_experiment(df, mde=1.0, alpha=1.5)
    bad = df.copy()
    bad.loc[0, "experiment_group"] = "holdout"
    with pytest.raises(ValueError):
        evaluate_experiment(bad, mde=1.0)


def test_reproducible_results():
    a = evaluate_experiment(generate_experiment_data(), mde=0.4)
    b = evaluate_experiment(generate_experiment_data(), mde=0.4)
    assert a == b
