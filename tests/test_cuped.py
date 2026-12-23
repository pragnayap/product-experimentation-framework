import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.analysis import MetricSpec, analyze_experiment
from src.cuped import analyze_with_cuped, cuped_adjust
from src.generate_data import generate_experiment_data


@pytest.fixture(scope="module")
def df():
    return generate_experiment_data()


def make_df(n=10000, effect=1.0, rho=0.7, seed=1):
    """Outcome Y correlated with pre-period X at level rho; effect added to treated Y."""
    rng = np.random.default_rng(seed)
    x = 50 + 10 * rng.standard_normal(2 * n)
    y = 50 + 10 * (rho * (x - 50) / 10 + np.sqrt(1 - rho ** 2) * rng.standard_normal(2 * n))
    group = np.array(["control"] * n + ["treatment"] * n)
    y = y + effect * (group == "treatment")
    return pd.DataFrame({"experiment_group": group, "pre_experiment_metric": x, "post_experiment_metric": y})


PRIMARY = [MetricSpec("post_experiment_metric", "post_experiment_metric", "primary", "higher_is_better", 0.005)]


def primary(result):
    return result["metrics"][0]


def test_variance_reduction_with_correlated_covariate(df):
    r = primary(analyze_with_cuped(df))
    # Reduction is about corr^2 (0.6^2 = 36% in the simulated data).
    assert r["correlation"] == pytest.approx(0.6, abs=0.03)
    assert r["variance_reduction_pct"] == pytest.approx(100 * r["correlation"] ** 2, abs=1.0)
    assert 30 < r["variance_reduction_pct"] < 42
    assert r["cuped"]["ci_upper"] - r["cuped"]["ci_lower"] < r["unadjusted"]["ci_upper"] - r["unadjusted"]["ci_lower"]


def test_no_adjustment_when_covariate_is_uncorrelated():
    d = make_df(rho=0.0, effect=0.0)
    r = primary(analyze_with_cuped(d, PRIMARY))
    assert abs(r["theta"]) < 0.05
    assert abs(r["variance_reduction_pct"]) < 0.5
    assert r["cuped"]["abs_diff"] == pytest.approx(r["unadjusted"]["abs_diff"], abs=0.05)
    assert r["cuped"]["p_value"] == pytest.approx(r["unadjusted"]["p_value"], abs=0.05)


def test_guardrail_is_barely_adjusted(df):
    g = analyze_with_cuped(df)["metrics"][1]
    assert g["metric"] == "guardrail_metric"
    assert abs(g["variance_reduction_pct"]) < 0.5


@pytest.mark.parametrize("effect", [2.0, -2.0])
def test_effect_direction_is_correct(effect):
    r = primary(analyze_with_cuped(make_df(effect=effect), PRIMARY))
    assert np.sign(r["cuped"]["abs_diff"]) == np.sign(effect)
    assert np.sign(r["unadjusted"]["abs_diff"]) == np.sign(effect)
    assert r["cuped"]["effect_direction"] == ("improved" if effect > 0 else "worsened")
    assert r["cuped"]["abs_diff"] == pytest.approx(effect, abs=0.3)


def test_simulated_effect_direction_and_sensible_estimate(df):
    r = primary(analyze_with_cuped(df))
    assert r["cuped"]["abs_diff"] > 0
    assert r["cuped"]["effect_direction"] == "improved"
    assert r["cuped"]["ci_lower"] < r["cuped"]["abs_diff"] < r["cuped"]["ci_upper"]


def test_calculations_match_manual_computation(df):
    out = analyze_with_cuped(df)
    r = primary(out)
    x = df["pre_experiment_metric"].to_numpy()
    y = df["post_experiment_metric"].to_numpy()
    theta = np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1)
    y_adj = y - theta * (x - x.mean())
    treated = (df["experiment_group"] == "treatment").to_numpy()
    ref = stats.ttest_ind(y_adj[treated], y_adj[~treated], equal_var=False)
    ci = ref.confidence_interval(0.95)

    assert r["theta"] == pytest.approx(theta)
    assert r["cuped"]["control_mean"] == pytest.approx(y_adj[~treated].mean())
    assert r["cuped"]["treatment_mean"] == pytest.approx(y_adj[treated].mean())
    assert r["cuped"]["abs_diff"] == pytest.approx(y_adj[treated].mean() - y_adj[~treated].mean())
    assert r["cuped"]["rel_diff"] == pytest.approx(r["cuped"]["abs_diff"] / y_adj[~treated].mean())
    assert r["cuped"]["p_value"] == pytest.approx(ref.pvalue)
    assert r["cuped"]["ci_lower"] == pytest.approx(ci.low)
    assert r["cuped"]["ci_upper"] == pytest.approx(ci.high)
    assert r["variance_reduction_pct"] == pytest.approx(100 * (1 - y_adj.var(ddof=1) / y.var(ddof=1)))
    # Identity: adjusted effect = raw effect - theta * (covariate difference).
    raw = y[treated].mean() - y[~treated].mean()
    assert r["cuped"]["abs_diff"] == pytest.approx(raw - theta * (x[treated].mean() - x[~treated].mean()))
    # Centering on the pooled covariate mean keeps the overall mean unchanged.
    assert y_adj.mean() == pytest.approx(y.mean())


def test_cuped_adjust_helper_reduces_variance():
    d = make_df(effect=0.0)
    y_adj, theta, corr, reduction = cuped_adjust(d["post_experiment_metric"], d["pre_experiment_metric"])
    assert y_adj.var(ddof=1) < d["post_experiment_metric"].var(ddof=1)
    assert theta > 0 and corr > 0.6 and reduction > 40


def test_comparison_table_layout(df):
    t = analyze_with_cuped(df)["table"]
    assert len(t) == 4
    assert list(t["method"]) == ["unadjusted", "cuped", "unadjusted", "cuped"]
    assert list(t["metric"]) == ["post_experiment_metric"] * 2 + ["guardrail_metric"] * 2
    for col in ("control_mean", "treatment_mean", "abs_diff", "rel_diff", "ci_lower", "ci_upper",
                "p_value", "variance_reduction_pct"):
        assert col in t.columns
    assert t.loc[t["method"] == "unadjusted", "variance_reduction_pct"].isna().all()


def test_original_data_is_not_modified(df):
    before = df.copy()
    out = analyze_with_cuped(df)
    pd.testing.assert_frame_equal(df, before)
    assert list(out["adjusted_outcomes"].columns) == ["post_experiment_metric_cuped", "guardrail_metric_cuped"]
    assert not out["adjusted_outcomes"]["post_experiment_metric_cuped"].equals(df["post_experiment_metric"])
    # The unadjusted arm of the comparison equals the plain analysis.
    plain = analyze_experiment(df)["metrics"][0]
    assert primary(analyze_with_cuped(df))["unadjusted"] == plain


def test_covariate_balance_check(df):
    c = analyze_with_cuped(df)["covariate"]
    assert c["name"] == "pre_experiment_metric"
    assert c["balanced"] and c["balance_p_value"] > 0.05
    shifted = df.copy()
    shifted.loc[shifted["experiment_group"] == "treatment", "pre_experiment_metric"] += 3
    assert not analyze_with_cuped(shifted)["covariate"]["balanced"]


@pytest.mark.parametrize("mutate", ["missing_column", "nan", "inf", "non_numeric", "constant"])
def test_invalid_covariate_raises(mutate):
    d = make_df(n=100)
    if mutate == "missing_column":
        d = d.drop(columns=["pre_experiment_metric"])
    elif mutate == "nan":
        d.loc[0, "pre_experiment_metric"] = np.nan
    elif mutate == "inf":
        d.loc[0, "pre_experiment_metric"] = np.inf
    elif mutate == "non_numeric":
        d["pre_experiment_metric"] = d["pre_experiment_metric"].astype(str)
    elif mutate == "constant":
        d["pre_experiment_metric"] = 5.0
    with pytest.raises(ValueError):
        analyze_with_cuped(d, PRIMARY)


def test_invalid_outcome_or_group_still_raises():
    d = make_df(n=100)
    d.loc[0, "post_experiment_metric"] = np.nan
    with pytest.raises(ValueError):
        analyze_with_cuped(d, PRIMARY)
    d = make_df(n=100)
    d.loc[0, "experiment_group"] = "holdout"
    with pytest.raises(ValueError):
        analyze_with_cuped(d, PRIMARY)


def test_reproducible_results(df):
    a = analyze_with_cuped(df)
    b = analyze_with_cuped(generate_experiment_data())
    pd.testing.assert_frame_equal(a["table"], b["table"])
    pd.testing.assert_frame_equal(a["adjusted_outcomes"], b["adjusted_outcomes"])
