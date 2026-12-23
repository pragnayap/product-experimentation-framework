import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.analysis import MetricSpec, analyze_experiment
from src.generate_data import generate_experiment_data


def make_df(n=5000, effect=0.0, guardrail_effect=0.0, seed=0):
    """Synthetic two-group data: primary mean 50 (sd 12), guardrail mean 400 (sd 60)."""
    rng = np.random.default_rng(seed)
    group = np.array(["control"] * n + ["treatment"] * n)
    treated = group == "treatment"
    return pd.DataFrame(
        {
            "experiment_group": group,
            "post_experiment_metric": 50 + 12 * rng.standard_normal(2 * n) + effect * treated,
            "guardrail_metric": 400 + 60 * rng.standard_normal(2 * n) + guardrail_effect * treated,
        }
    )


def by_name(result, name):
    return [m for m in result["metrics"] if m["metric"] == name][0]


def test_detectable_effect_is_both_significant():
    r = by_name(analyze_experiment(make_df(effect=3.0)), "post_experiment_metric")
    assert r["statistically_significant"] and r["practically_significant"]
    assert r["significance_category"] == "both"
    assert r["effect_direction"] == "improved"
    assert r["ci_lower"] > 0  # interval excludes zero
    assert r["method"].startswith("Welch")


def test_no_effect_is_neither():
    # Large n keeps sampling noise well below the practical thresholds.
    result = analyze_experiment(make_df(n=50000, effect=0.0, guardrail_effect=0.0))
    for r in result["metrics"]:
        assert r["significance_category"] == "neither"
        assert r["p_value"] > 0.05
        assert r["ci_lower"] < 0 < r["ci_upper"]
        assert not r["harmed"]


def test_practically_small_effect_is_statistical_only():
    # +0.3 on a mean of 50 is 0.6%: detectable with 50k per group, below a 2% threshold.
    df = make_df(n=50000, effect=0.3)
    spec = MetricSpec("post_experiment_metric", "post_experiment_metric", "primary", "higher_is_better", 0.02)
    r = analyze_experiment(df, [spec])["metrics"][0]
    assert r["statistically_significant"]
    assert not r["practically_significant"]
    assert r["significance_category"] == "statistical_only"


def test_large_but_noisy_effect_is_practical_only():
    df = pd.DataFrame(
        {
            "experiment_group": ["control"] * 5 + ["treatment"] * 5,
            "post_experiment_metric": [70, 130, 100, 140, 60, 80, 150, 120, 160, 140],
        }
    )
    spec = MetricSpec("post_experiment_metric", "post_experiment_metric", "primary", "higher_is_better", 0.05)
    r = analyze_experiment(df, [spec])["metrics"][0]
    assert r["rel_diff"] > 0.05
    assert not r["statistically_significant"]
    assert r["significance_category"] == "practical_only"


def test_harmed_guardrail_is_flagged():
    result = analyze_experiment(make_df(effect=0.0, guardrail_effect=30.0))  # +7.5% latency
    g = by_name(result, "guardrail_metric")
    assert g["role"] == "guardrail"
    assert g["significance_category"] == "both"
    assert g["effect_direction"] == "worsened"
    assert g["harmed"]


def test_guardrail_improvement_is_not_harm():
    g = by_name(analyze_experiment(make_df(guardrail_effect=-30.0)), "guardrail_metric")
    assert g["significance_category"] == "both"
    assert g["effect_direction"] == "improved"
    assert not g["harmed"]


def test_numbers_match_scipy():
    df = make_df(effect=1.0)
    r = by_name(analyze_experiment(df), "post_experiment_metric")
    c = df.loc[df.experiment_group == "control", "post_experiment_metric"]
    t = df.loc[df.experiment_group == "treatment", "post_experiment_metric"]
    ref = stats.ttest_ind(t, c, equal_var=False)
    ci = ref.confidence_interval(0.95)
    assert r["control_mean"] == pytest.approx(c.mean())
    assert r["treatment_mean"] == pytest.approx(t.mean())
    assert r["abs_diff"] == pytest.approx(t.mean() - c.mean())
    assert r["rel_diff"] == pytest.approx((t.mean() - c.mean()) / c.mean())
    assert r["p_value"] == pytest.approx(ref.pvalue)
    assert r["ci_lower"] == pytest.approx(ci.low)
    assert r["ci_upper"] == pytest.approx(ci.high)


def test_result_structure_and_defaults_on_simulated_data():
    result = analyze_experiment(generate_experiment_data())
    assert [m["metric"] for m in result["metrics"]] == ["post_experiment_metric", "guardrail_metric"]
    assert len(result["table"]) == 2
    for key in ("control_mean", "treatment_mean", "abs_diff", "rel_diff", "ci_lower",
                "ci_upper", "p_value", "method", "significance_category"):
        assert key in result["table"].columns


@pytest.mark.parametrize("mutate", ["drop_group", "drop_metric", "bad_group", "missing_value", "non_numeric", "one_group", "inf"])
def test_invalid_data_raises(mutate):
    df = make_df(n=50)
    if mutate == "drop_group":
        df = df.drop(columns=["experiment_group"])
    elif mutate == "drop_metric":
        df = df.drop(columns=["guardrail_metric"])
    elif mutate == "bad_group":
        df.loc[0, "experiment_group"] = "holdout"
    elif mutate == "missing_value":
        df.loc[0, "post_experiment_metric"] = None
    elif mutate == "non_numeric":
        df["post_experiment_metric"] = df["post_experiment_metric"].astype(str)
    elif mutate == "one_group":
        df = df[df.experiment_group == "control"]
    elif mutate == "inf":
        df.loc[0, "guardrail_metric"] = np.inf
    with pytest.raises(ValueError):
        analyze_experiment(df)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(alpha=0),
        dict(alpha=1),
        dict(metrics=[]),
        dict(metrics=[MetricSpec("m", "post_experiment_metric", practical_threshold=-0.1)]),
        dict(metrics=[MetricSpec("m", "post_experiment_metric", direction="up")]),
        dict(metrics=[MetricSpec("m", "post_experiment_metric", role="secondary")]),
    ],
)
def test_invalid_settings_raise(kwargs):
    with pytest.raises(ValueError):
        analyze_experiment(make_df(n=50), **kwargs)


def test_reproducible_results():
    df = make_df(effect=1.0)
    pd.testing.assert_frame_equal(analyze_experiment(df)["table"], analyze_experiment(df)["table"])
    a = analyze_experiment(generate_experiment_data())["table"]
    b = analyze_experiment(generate_experiment_data())["table"]
    pd.testing.assert_frame_equal(a, b)
