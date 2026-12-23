"""Pre-experiment randomization (balance) checks for a two-group A/B test.

Only pre-experiment information is used: group labels, the pre-experiment
metric, and assignment timing. Post-experiment metrics are never read.

Checks
- Group sizes: chi-square goodness-of-fit against an even split (a sample
  ratio mismatch check). Uses a strict threshold (SRM_ALPHA) because a real
  mismatch usually signals a bug in assignment or logging.
- Pre-experiment metric: Welch t-test on the group means.
- Assignment timing: Welch t-test on assignment time (hours since the first
  assignment), to catch groups that were assigned at different times.

A check gets status "warning" when its p-value is below the threshold,
otherwise "pass". The overall status is "warning" if any check warns. With
properly randomized data, a warning is occasionally a false alarm (about 5%
per check at alpha=0.05), so treat it as a prompt to investigate.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

CONTROL = "control"
TREATMENT = "treatment"
REQUIRED_COLUMNS = ["experiment_group", "pre_experiment_metric", "assignment_time"]
SRM_ALPHA = 0.001
DEFAULT_ALPHA = 0.05
DEFAULT_PLOT_PATH = Path(__file__).resolve().parents[1] / "reports" / "randomization_check.png"


def _validate(df):
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("Missing required columns: {}".format(missing))
    if df[REQUIRED_COLUMNS].isnull().any().any():
        raise ValueError("Required columns contain missing values")
    invalid = set(df["experiment_group"].unique()) - {CONTROL, TREATMENT}
    if invalid:
        raise ValueError("Invalid experiment_group values: {}".format(sorted(map(str, invalid))))
    counts = df["experiment_group"].value_counts()
    if counts.get(CONTROL, 0) < 2 or counts.get(TREATMENT, 0) < 2:
        raise ValueError("Each group needs at least 2 users")


def _hours_since_first_assignment(df):
    times = pd.to_datetime(df["assignment_time"])
    return (times - times.min()).dt.total_seconds() / 3600.0


def _compare_row(name, control, treatment, alpha):
    """Row comparing a numeric variable between groups with a Welch t-test."""
    c_mean, t_mean = control.mean(), treatment.mean()
    test = stats.ttest_ind(treatment, control, equal_var=False)
    diff = t_mean - c_mean
    return {
        "check": name,
        "control": c_mean,
        "treatment": t_mean,
        "abs_diff": diff,
        "rel_diff_pct": 100.0 * diff / c_mean if c_mean != 0 else float("nan"),
        "test": "Welch t-test",
        "p_value": float(test.pvalue),
        "status": "pass" if test.pvalue >= alpha else "warning",
    }


def check_randomization(df, alpha=DEFAULT_ALPHA, srm_alpha=SRM_ALPHA):
    """Run the balance checks and return a result dict.

    Returns {"status", "group_sizes", "table", "alpha", "srm_alpha"} where
    table is a DataFrame with one row per check.
    """
    _validate(df)
    group = df["experiment_group"]
    ctrl = df[group == CONTROL]
    trt = df[group == TREATMENT]

    n_c, n_t = len(ctrl), len(trt)
    srm = stats.chisquare([n_c, n_t])  # H0: even split
    size_row = {
        "check": "group size (users)",
        "control": float(n_c),
        "treatment": float(n_t),
        "abs_diff": float(n_t - n_c),
        "rel_diff_pct": 100.0 * (n_t - n_c) / n_c,
        "test": "Chi-square (50/50 split)",
        "p_value": float(srm.pvalue),
        "status": "pass" if srm.pvalue >= srm_alpha else "warning",
    }
    pre_row = _compare_row(
        "pre_experiment_metric (mean)",
        ctrl["pre_experiment_metric"],
        trt["pre_experiment_metric"],
        alpha,
    )
    hours = _hours_since_first_assignment(df)
    time_row = _compare_row(
        "assignment time (mean hours since first assignment)",
        hours[ctrl.index],
        hours[trt.index],
        alpha,
    )

    table = pd.DataFrame([size_row, pre_row, time_row])
    status = "warning" if (table["status"] == "warning").any() else "pass"
    return {
        "status": status,
        "group_sizes": {CONTROL: n_c, TREATMENT: n_t},
        "table": table,
        "alpha": alpha,
        "srm_alpha": srm_alpha,
    }


def plot_randomization_checks(df, path=None):
    """Plot group sizes, pre-metric distribution and assignment timing.

    Saves the figure to `path` if given, and returns the matplotlib Figure.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    _validate(df)
    data = df[REQUIRED_COLUMNS].copy()
    data["assignment_day"] = _hours_since_first_assignment(data) / 24.0
    order = [CONTROL, TREATMENT]
    palette = {CONTROL: "#4C78A8", TREATMENT: "#F58518"}

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    sns.countplot(
        data=data, x="experiment_group", hue="experiment_group", order=order,
        hue_order=order, palette=palette, legend=False, ax=axes[0],
    )
    axes[0].set_title("Users per group")
    axes[0].set_xlabel("")
    sns.histplot(
        data=data, x="pre_experiment_metric", hue="experiment_group", hue_order=order,
        palette=palette, stat="density", common_norm=False, element="step", fill=False, ax=axes[1],
    )
    axes[1].set_title("Pre-experiment metric by group")
    sns.histplot(
        data=data, x="assignment_day", hue="experiment_group", hue_order=order,
        palette=palette, stat="density", common_norm=False, element="step", fill=False, bins=14, ax=axes[2],
    )
    axes[2].set_title("Assignment timing by group")
    axes[2].set_xlabel("Days since first assignment")
    axes[2].set_ylim(bottom=0)  # avoid exaggerating small random bin-to-bin noise
    fig.tight_layout()

    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=120)
    return fig


if __name__ == "__main__":
    from src.generate_data import generate_experiment_data

    data = generate_experiment_data()
    result = check_randomization(data)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(result["table"].round(4).to_string(index=False))
    print("Overall status: {}".format(result["status"]))
    plot_randomization_checks(data, DEFAULT_PLOT_PATH)
    print("Saved plot to {}".format(DEFAULT_PLOT_PATH))
