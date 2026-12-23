import pandas as pd
import pytest

from src import generate_data as gd


@pytest.fixture(scope="module")
def df():
    return gd.generate_experiment_data()


def test_columns_and_row_count(df):
    assert list(df.columns) == gd.COLUMNS
    assert len(df) == gd.N_USERS


def test_user_id_unique(df):
    assert df["user_id"].is_unique


def test_valid_experiment_groups(df):
    assert set(df["experiment_group"].unique()) == set(gd.GROUPS)
    counts = df["experiment_group"].value_counts()
    assert counts["control"] == counts["treatment"]


def test_no_missing_required_values(df):
    assert not df[gd.COLUMNS].isnull().any().any()


def test_reproducible_with_fixed_seed(df):
    pd.testing.assert_frame_equal(df, gd.generate_experiment_data())
    other = gd.generate_experiment_data(seed=gd.SEED + 1)
    assert not df["post_experiment_metric"].equals(other["post_experiment_metric"])


def test_genuine_before_and_after_split(df):
    # The pre-metric window closes at or before the experiment start, and
    # every user is assigned after that point.
    assert gd.PRE_PERIOD_END <= gd.EXPERIMENT_START
    assert (df["assignment_time"] >= gd.PRE_PERIOD_END).all()
    assert (df["assignment_time"] < gd.EXPERIMENT_START + pd.Timedelta(days=gd.ASSIGNMENT_DAYS)).all()
    assert pd.api.types.is_datetime64_any_dtype(df["assignment_time"])


def test_pre_metric_available_before_treatment(df):
    # Pre-metric is independent of assignment: groups are balanced on it,
    # while the treatment effect appears only in the post metric.
    pre = df.groupby("experiment_group")["pre_experiment_metric"].mean()
    post = df.groupby("experiment_group")["post_experiment_metric"].mean()
    assert abs(pre["treatment"] - pre["control"]) < 0.5
    assert post["treatment"] - post["control"] > 0
    # Pre carries information about post (the CUPED requirement).
    corr = df["pre_experiment_metric"].corr(df["post_experiment_metric"])
    assert 0.5 < corr < 0.7


def test_treatment_effect_is_small(df):
    means = df.groupby("experiment_group")["post_experiment_metric"].mean()
    effect = means["treatment"] - means["control"]
    assert 0 < effect < 0.1 * df["post_experiment_metric"].std() + 0.5
