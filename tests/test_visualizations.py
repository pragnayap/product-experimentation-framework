import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src.analysis import DEFAULT_METRICS, MetricSpec
from src.cuped import analyze_with_cuped
from src.generate_data import generate_experiment_data
from src import visualizations as viz


@pytest.fixture(scope="module")
def df():
    return generate_experiment_data()


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def texts(ax):
    legend = ax.get_legend()
    return [t.get_text() for t in legend.get_texts()] if legend else []


def markers(ax):
    """x-values of single-point marker lines (the plotted estimates)."""
    return [float(l.get_xdata()[0]) for l in ax.lines if len(l.get_xdata()) == 1 and l.get_marker() == "o"]


def two_guardrail_setup(df):
    d = df.copy()
    d["guardrail_two"] = 100 + 0.5 * (d["guardrail_metric"] - 400) + np.random.default_rng(3).normal(0, 5, len(d))
    specs = [
        MetricSpec("post_experiment_metric", "post_experiment_metric", "primary", "higher_is_better", 0.005),
        MetricSpec("guardrail_metric", "guardrail_metric", "guardrail", "lower_is_better", 0.01),
        MetricSpec("guardrail_two", "guardrail_two", "guardrail", "lower_is_better", 0.01),
    ]
    return d, specs


# ---- each figure is created and saved -------------------------------------

@pytest.mark.parametrize(
    "name, func",
    [
        ("outcome_distributions", viz.plot_outcome_distributions),
        ("confidence_intervals", viz.plot_confidence_intervals),
        ("pre_experiment_comparison", viz.plot_pre_experiment_comparison),
        ("guardrail_comparison", viz.plot_guardrail_comparison),
    ],
)
def test_each_figure_is_created_and_saved(df, tmp_path, name, func):
    out = tmp_path / viz.FILENAMES[name]
    fig = func(df, path=out)
    assert isinstance(fig, plt.Figure)
    assert out.exists() and out.stat().st_size > 5000
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_create_all_figures_writes_four_named_files(df, tmp_path):
    before = plt.get_fignums()
    paths = viz.create_all_figures(df, output_dir=tmp_path)
    assert set(paths) == set(viz.FILENAMES)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(viz.FILENAMES.values())
    assert all(p.name.startswith("experiment_") for p in paths.values())
    assert plt.get_fignums() == before  # figures are closed after saving


# ---- axes, titles, labels --------------------------------------------------

def test_outcome_distribution_panels_and_labels(df):
    fig = viz.plot_outcome_distributions(df)
    raw, adj = fig.axes
    assert len(fig.axes) == 2
    assert "control vs treatment" in fig._suptitle.get_text()
    assert raw.get_title(loc="left").startswith("Raw outcome")
    assert adj.get_title(loc="left").startswith("CUPED-adjusted outcome")
    assert raw.get_xlabel() == "post experiment metric"
    assert raw.get_ylabel() == "Share of users (density)"
    for ax in fig.axes:
        assert [t.split(" (")[0] for t in texts(ax)] == ["Control", "Treatment"]


def test_confidence_interval_panels_and_labels(df):
    fig = viz.plot_confidence_intervals(df)
    assert len(fig.axes) == 2  # primary + one guardrail
    titles = [ax.get_title(loc="left") for ax in fig.axes]
    assert titles[0] == "post experiment metric (higher is better)"
    assert titles[1] == "guardrail metric (lower is better)"
    assert "95% confidence interval" in fig._suptitle.get_text()
    for ax in fig.axes:
        assert ax.get_xlabel() == "Relative effect of treatment vs control (%)"
        assert [t.get_text() for t in ax.get_yticklabels()] == ["Unadjusted", "CUPED-adjusted"]
    assert [t.get_text() for t in fig.legends[0].get_texts()] == [
        "Unadjusted", "CUPED-adjusted", "Below practical threshold"]


def test_pre_experiment_panels_and_labels(df):
    fig = viz.plot_pre_experiment_comparison(df)
    left, right = fig.axes
    assert len(fig.axes) == 2
    assert left.get_title(loc="left") == "Distribution before the experiment"
    assert left.get_xlabel() == "pre experiment metric"
    assert right.get_xlabel() == "Mean pre experiment metric (95% CI)"
    assert [t.get_text() for t in right.get_yticklabels()] == ["Control", "Treatment"]
    assert "p = " in right.get_title(loc="left")
    assert fig._suptitle.get_text() == "Pre-experiment metric: control vs treatment"


def test_guardrail_panel_and_labels(df):
    fig = viz.plot_guardrail_comparison(df)
    assert len(fig.axes) == 1
    ax = fig.axes[0]
    assert ax.get_title(loc="left").startswith("guardrail metric (lower is better)")
    assert "Worse, below harm threshold" in ax.get_title(loc="left")
    assert ax.get_xlabel() == "Mean (95% CI)"
    assert [t.get_text() for t in ax.get_yticklabels()] == ["Control", "Treatment"]
    assert fig._suptitle.get_text() == "Guardrail metrics: control vs treatment"


def test_panel_count_follows_the_metrics(df):
    d, specs = two_guardrail_setup(df)
    assert len(viz.plot_confidence_intervals(d, metrics=specs).axes) == 3
    assert len(viz.plot_guardrail_comparison(d, metrics=specs).axes) == 2


# ---- values come from the analysis, not hardcoded --------------------------

def test_displayed_values_match_analysis_results(df):
    res = analyze_with_cuped(df)
    primary, guardrail = res["metrics"]

    ci = viz.plot_confidence_intervals(df)
    assert markers(ci.axes[0]) == pytest.approx(
        [primary["unadjusted"]["rel_diff"] * 100, primary["cuped"]["rel_diff"] * 100])
    assert markers(ci.axes[1]) == pytest.approx(
        [guardrail["unadjusted"]["rel_diff"] * 100, guardrail["cuped"]["rel_diff"] * 100])

    dist = viz.plot_outcome_distributions(df)
    assert "mean {:.2f}".format(primary["unadjusted"]["control_mean"]) in texts(dist.axes[0])[0]
    assert "mean {:.2f}".format(primary["cuped"]["treatment_mean"]) in texts(dist.axes[1])[1]
    assert "{:+.1f}%".format(-primary["variance_reduction_pct"]) in dist.axes[1].get_title(loc="left")

    gr = viz.plot_guardrail_comparison(df)
    assert markers(gr.axes[0]) == pytest.approx(
        [guardrail["unadjusted"]["control_mean"], guardrail["unadjusted"]["treatment_mean"]])

    pre = viz.plot_pre_experiment_comparison(df)
    c = df.loc[df.experiment_group == "control", "pre_experiment_metric"].mean()
    t = df.loc[df.experiment_group == "treatment", "pre_experiment_metric"].mean()
    assert markers(pre.axes[1]) == pytest.approx([c, t])


def test_figures_change_when_the_data_changes(df):
    shifted = df.copy()
    shifted.loc[shifted.experiment_group == "treatment", "guardrail_metric"] += 40  # harmful latency
    fig = viz.plot_guardrail_comparison(shifted)
    assert "Harmed" in fig.axes[0].get_title(loc="left")
    shifted.loc[shifted.experiment_group == "treatment", "pre_experiment_metric"] += 5
    pre = viz.plot_pre_experiment_comparison(shifted)
    assert "possible imbalance" in pre.axes[1].get_title(loc="left")


# ---- missing or invalid data -----------------------------------------------

ALL_PLOTS = [
    viz.plot_outcome_distributions,
    viz.plot_confidence_intervals,
    viz.plot_pre_experiment_comparison,
    viz.plot_guardrail_comparison,
]


@pytest.mark.parametrize("func", ALL_PLOTS)
@pytest.mark.parametrize("mutate", ["drop_group", "drop_outcome", "drop_covariate", "bad_group", "nan", "one_group"])
def test_invalid_data_raises(df, func, mutate):
    d = df.head(400).copy()
    if mutate == "drop_group":
        d = d.drop(columns=["experiment_group"])
    elif mutate == "drop_outcome":
        d = d.drop(columns=["post_experiment_metric"])
    elif mutate == "drop_covariate":
        d = d.drop(columns=["pre_experiment_metric"])
    elif mutate == "bad_group":
        d.loc[d.index[0], "experiment_group"] = "holdout"
    elif mutate == "nan":
        d.loc[d.index[0], "guardrail_metric"] = np.nan
    elif mutate == "one_group":
        d = d[d.experiment_group == "control"]
    with pytest.raises(ValueError):
        func(d)


def test_invalid_data_saves_no_file(df, tmp_path):
    out = tmp_path / "never.png"
    with pytest.raises(ValueError):
        viz.plot_outcome_distributions(df.drop(columns=["post_experiment_metric"]), path=out)
    assert not out.exists()


def test_guardrail_plot_requires_a_guardrail(df):
    only_primary = [m for m in DEFAULT_METRICS if m.role == "primary"]
    with pytest.raises(ValueError, match="No guardrail"):
        viz.plot_guardrail_comparison(df, metrics=only_primary)


# ---- reproducibility -------------------------------------------------------

def test_reproducible_output(df, tmp_path):
    first = viz.create_all_figures(generate_experiment_data(), output_dir=tmp_path / "a")
    second = viz.create_all_figures(generate_experiment_data(), output_dir=tmp_path / "b")
    for key in first:
        assert first[key].read_bytes() == second[key].read_bytes()


def test_figure_data_is_reproducible(df):
    a = viz.plot_confidence_intervals(df)
    b = viz.plot_confidence_intervals(df)
    for ax_a, ax_b in zip(a.axes, b.axes):
        assert [list(l.get_xdata()) for l in ax_a.lines] == [list(l.get_xdata()) for l in ax_b.lines]
