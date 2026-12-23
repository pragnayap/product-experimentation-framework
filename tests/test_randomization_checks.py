import matplotlib

matplotlib.use("Agg")

import pandas as pd
import pytest

from src.generate_data import generate_experiment_data
from src.randomization_checks import check_randomization, plot_randomization_checks


@pytest.fixture()
def df():
    return generate_experiment_data()


def _row(result, prefix):
    table = result["table"]
    return table[table["check"].str.startswith(prefix)].iloc[0]


def test_balanced_groups_pass(df):
    result = check_randomization(df)
    assert result["status"] == "pass"
    assert (result["table"]["status"] == "pass").all()
    assert result["group_sizes"] == {"control": 10000, "treatment": 10000}


def test_result_table_contents(df):
    table = check_randomization(df)["table"]
    assert list(table.columns) == [
        "check", "control", "treatment", "abs_diff", "rel_diff_pct", "test", "p_value", "status",
    ]
    assert len(table) == 3
    pre = _row(check_randomization(df), "pre_experiment_metric")
    assert pre["abs_diff"] == pytest.approx(pre["treatment"] - pre["control"])
    assert pre["rel_diff_pct"] == pytest.approx(100 * pre["abs_diff"] / pre["control"])


def test_imbalanced_group_sizes_warn(df):
    # Keep only 70% of treatment users: a sample ratio mismatch.
    treat = df[df["experiment_group"] == "treatment"].iloc[:7000]
    skewed = pd.concat([df[df["experiment_group"] == "control"], treat])
    result = check_randomization(skewed)
    assert result["status"] == "warning"
    assert _row(result, "group size")["status"] == "warning"


def test_imbalanced_pre_metric_warns(df):
    df.loc[df["experiment_group"] == "treatment", "pre_experiment_metric"] += 3.0
    result = check_randomization(df)
    assert result["status"] == "warning"
    assert _row(result, "pre_experiment_metric")["status"] == "warning"


def test_imbalanced_assignment_timing_warns(df):
    treated = df["experiment_group"] == "treatment"
    df.loc[treated, "assignment_time"] += pd.Timedelta(days=2)
    result = check_randomization(df)
    assert result["status"] == "warning"
    assert _row(result, "assignment time")["status"] == "warning"


@pytest.mark.parametrize("column", ["experiment_group", "pre_experiment_metric", "assignment_time"])
def test_missing_required_column_raises(df, column):
    with pytest.raises(ValueError, match="Missing required columns"):
        check_randomization(df.drop(columns=[column]))


def test_missing_values_raise(df):
    df.loc[0, "pre_experiment_metric"] = None
    with pytest.raises(ValueError, match="missing values"):
        check_randomization(df)


def test_invalid_group_values_raise(df):
    df.loc[0, "experiment_group"] = "holdout"
    with pytest.raises(ValueError, match="Invalid experiment_group"):
        check_randomization(df)


def test_missing_group_raises(df):
    with pytest.raises(ValueError, match="at least 2 users"):
        check_randomization(df[df["experiment_group"] == "control"])


def test_reproducible_results(df):
    pd.testing.assert_frame_equal(check_randomization(df)["table"], check_randomization(df)["table"])


def test_post_experiment_columns_are_not_used(df):
    baseline = check_randomization(df)["table"]
    changed = df.copy()
    changed["post_experiment_metric"] = 0.0
    changed["guardrail_metric"] = -1.0
    pd.testing.assert_frame_equal(baseline, check_randomization(changed)["table"])
    pd.testing.assert_frame_equal(baseline, check_randomization(df.drop(columns=["post_experiment_metric", "guardrail_metric"]))["table"])


def test_plot_is_created_and_saved(df, tmp_path):
    out = tmp_path / "check.png"
    fig = plot_randomization_checks(df, out)
    assert len(fig.axes) == 3
    assert out.exists() and out.stat().st_size > 0
