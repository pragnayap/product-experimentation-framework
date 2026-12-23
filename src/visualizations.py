"""Figures for the experiment, built from the data and the analysis results.

Nothing displayed is hardcoded: every number comes from the data or from
src.analysis / src.cuped (which validate the data and raise ValueError on bad
input). Each plot function returns a matplotlib Figure and, if `path` is
given, also saves it as a PNG. `create_all_figures` saves all four into reports/.

Figures
1. Outcome distributions: control vs treatment, raw and CUPED-adjusted.
2. Confidence intervals: relative effect with its interval, unadjusted vs
   CUPED, for the primary metric and each guardrail.
3. Pre-experiment comparison: the CUPED covariate by group (balance check).
4. Guardrail comparison: control vs treatment means with intervals.

Colors: control = blue, treatment = orange (categorical slots 1 and 2 of a
validated palette). Orange is below 3:1 contrast on white, so every figure
also carries a legend and direct text labels.
"""
from pathlib import Path

import numpy as np
from scipy import stats

from src.analysis import CONTROL, DEFAULT_METRICS, TREATMENT
from src.cuped import analyze_with_cuped

DEFAULT_DIR = Path(__file__).resolve().parents[1] / "reports"
FILENAMES = {
    "outcome_distributions": "experiment_outcome_distributions.png",
    "confidence_intervals": "experiment_confidence_intervals.png",
    "pre_experiment_comparison": "experiment_pre_experiment_comparison.png",
    "guardrail_comparison": "experiment_guardrail_comparison.png",
}

CONTROL_COLOR = "#257de0"
TREATMENT_COLOR = "#f47230"
INK = "#191919"
INK_MUTED = "#666666"
GRID = "#e6e6e6"
BAND = "#eeeeee"


def _plt():
    import matplotlib.pyplot as plt

    return plt


def _label(name):
    return name.replace("_", " ")


def _style(ax, grid_axis="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_MUTED)
    ax.tick_params(colors=INK_MUTED, labelsize=9)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.title.set_color(INK)
    ax.xaxis.label.set_color(INK_MUTED)
    ax.yaxis.label.set_color(INK_MUTED)


def _save(fig, path):
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, facecolor="white")


def _analysis(df, metrics, alpha):
    metrics = list(DEFAULT_METRICS if metrics is None else metrics)
    return metrics, analyze_with_cuped(df, metrics, alpha=alpha)  # validates df and metrics


def _split(df, column):
    is_ctrl = (df["experiment_group"] == CONTROL).to_numpy()
    values = df[column].to_numpy(dtype=float)
    return values[is_ctrl], values[~is_ctrl]


def _mean_ci(values, alpha):
    mean = float(np.mean(values))
    se = float(np.std(values, ddof=1) / np.sqrt(len(values)))
    t = stats.t.ppf(1 - alpha / 2, len(values) - 1)
    return mean, mean - t * se, mean + t * se


def _density_step(ax, ctrl, trt, bins, label_fmt):
    """Overlaid step histograms (density) with a dashed line at each group mean."""
    for values, color, name in ((ctrl, CONTROL_COLOR, "Control"), (trt, TREATMENT_COLOR, "Treatment")):
        ax.hist(values, bins=bins, density=True, histtype="step", color=color, linewidth=2,
                label=label_fmt.format(name=name, mean=values.mean()))
        ax.axvline(values.mean(), color=color, linewidth=1, linestyle="--")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)


def _status(g):
    """Plain-language guardrail status from the analysis result."""
    r = g["unadjusted"]
    if r["harmed"] or g["cuped"]["harmed"]:
        return "Harmed"
    if r["effect_direction"] == "worsened" and (r["statistically_significant"] or r["practically_significant"]):
        return "Worse, below harm threshold"
    return "OK"


def plot_outcome_distributions(df, metrics=None, alpha=0.05, path=None):
    """Primary outcome by group: raw (left) and CUPED-adjusted (right)."""
    plt = _plt()
    metrics, results = _analysis(df, metrics, alpha)
    primary = [m for m in results["metrics"] if m["role"] == "primary"][0]
    column = [s for s in metrics if s.role == "primary"][0].column
    name = _label(primary["metric"])

    raw_c, raw_t = _split(df, column)
    adj = results["adjusted_outcomes"]
    adj_c, adj_t = _split(adj.join(df[["experiment_group"]]), primary["adjusted_column"])
    bins = np.histogram_bin_edges(np.concatenate([raw_c, raw_t, adj_c, adj_t]), bins=50)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True, sharey=True, constrained_layout=True)
    _density_step(axes[0], raw_c, raw_t, bins, "{name} (mean {mean:.2f})")
    axes[0].set_title("Raw outcome (SD {:.1f})".format(np.std(np.concatenate([raw_c, raw_t]), ddof=1)),
                      loc="left", fontsize=11)
    _density_step(axes[1], adj_c, adj_t, bins, "{name} (mean {mean:.2f})")
    axes[1].set_title("CUPED-adjusted outcome (SD {:.1f}, variance {:+.1f}%)".format(
        np.std(np.concatenate([adj_c, adj_t]), ddof=1), -primary["variance_reduction_pct"]),
        loc="left", fontsize=11)
    for ax in axes:
        ax.set_xlabel(name)
        _style(ax)
    axes[0].set_ylabel("Share of users (density)")
    fig.suptitle("{}: control vs treatment".format(name.capitalize()), x=0.01, ha="left",
                 fontsize=13, color=INK)
    _save(fig, path)
    return fig


def plot_confidence_intervals(df, metrics=None, alpha=0.05, path=None):
    """Relative effect with confidence interval, unadjusted vs CUPED, one panel per metric."""
    plt = _plt()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    metrics, results = _analysis(df, metrics, alpha)
    entries = results["metrics"]
    fig, axes = plt.subplots(1, len(entries), figsize=(5.2 * len(entries), 3.8), squeeze=False,
                             constrained_layout=True)
    axes = axes[0]
    conf = "{:.0%}".format(1 - alpha)
    for ax, entry in zip(axes, entries):
        thr = entry["cuped"]["practical_threshold"] * 100
        rows = (("Unadjusted", entry["unadjusted"], 1, False), ("CUPED-adjusted", entry["cuped"], 0, True))
        ax.axvspan(-thr, thr, color=BAND, zorder=0)
        ax.axvline(0, color=INK_MUTED, linewidth=1, zorder=1)
        lows, highs = [-thr], [thr]
        for _, r, y, filled in rows:
            est, lo, hi = r["rel_diff"] * 100, r["rel_ci_lower"] * 100, r["rel_ci_upper"] * 100
            lows.append(lo)
            highs.append(hi)
            ax.plot([lo, hi], [y, y], color=TREATMENT_COLOR, linewidth=2, solid_capstyle="round", zorder=2)
            ax.plot([est], [y], marker="o", markersize=9, markeredgewidth=2, markeredgecolor=TREATMENT_COLOR,
                    markerfacecolor=TREATMENT_COLOR if filled else "white", linestyle="none", zorder=3)
            ax.annotate("{:+.2f}%  [{:+.2f}%, {:+.2f}%]".format(est, lo, hi), (est, y), xytext=(0, 12),
                        textcoords="offset points", ha="center", fontsize=9, color=INK,
                        bbox=dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.85), zorder=4)
        span = max(highs) - min(lows)
        ax.set_xlim(min(lows) - 0.2 * span, max(highs) + 0.2 * span)
        ax.set_ylim(-0.7, 1.8)
        ax.set_yticks([1, 0])
        ax.set_yticklabels(["Unadjusted", "CUPED-adjusted"])
        direction = "lower is better" if entry["cuped"]["direction"] == "lower_is_better" else "higher is better"
        ax.set_title("{} ({})".format(_label(entry["metric"]), direction), loc="left", fontsize=11)
        ax.set_xlabel("Relative effect of treatment vs control (%)")
        _style(ax, grid_axis="x")
    handles = [
        Line2D([], [], color=TREATMENT_COLOR, marker="o", markerfacecolor="white", markeredgewidth=2,
               markersize=9, linewidth=2, label="Unadjusted"),
        Line2D([], [], color=TREATMENT_COLOR, marker="o", markersize=9, linewidth=2, label="CUPED-adjusted"),
        Patch(color=BAND, label="Below practical threshold"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=9, labelcolor=INK)
    fig.suptitle("Estimated effect with {} confidence interval".format(conf), x=0.01, ha="left",
                 fontsize=13, color=INK)
    _save(fig, path)
    return fig


def plot_pre_experiment_comparison(df, metrics=None, alpha=0.05, path=None):
    """The pre-experiment (CUPED covariate) metric by group: distribution and means."""
    plt = _plt()
    metrics, results = _analysis(df, metrics, alpha)
    cov = results["covariate"]["name"]
    ctrl, trt = _split(df, cov)
    p_value = results["covariate"]["balance_p_value"]
    diff = trt.mean() - ctrl.mean()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), constrained_layout=True,
                             gridspec_kw={"width_ratios": [3, 2]})
    bins = np.histogram_bin_edges(np.concatenate([ctrl, trt]), bins=50)
    _density_step(axes[0], ctrl, trt, bins, "{name} (mean {mean:.2f})")
    axes[0].set_title("Distribution before the experiment", loc="left", fontsize=11)
    axes[0].set_xlabel(_label(cov))
    axes[0].set_ylabel("Share of users (density)")
    _style(axes[0])

    ax = axes[1]
    for y, values, color, name in ((1, ctrl, CONTROL_COLOR, "Control"), (0, trt, TREATMENT_COLOR, "Treatment")):
        mean, lo, hi = _mean_ci(values, alpha)
        ax.plot([lo, hi], [y, y], color=color, linewidth=2, solid_capstyle="round")
        ax.plot([mean], [y], marker="o", markersize=9, color=color, linestyle="none")
        ax.annotate("{:.2f}".format(mean), (mean, y), xytext=(0, 12), textcoords="offset points",
                    ha="center", fontsize=9, color=INK)
    ax.set_yticks([1, 0])
    ax.set_yticklabels(["Control", "Treatment"])
    ax.set_ylim(-0.7, 1.7)
    ax.set_xlabel("Mean {} ({:.0%} CI)".format(_label(cov), 1 - alpha))
    verdict = "no evidence of imbalance" if p_value >= alpha else "possible imbalance - investigate"
    ax.set_title("Difference {:+.2f} ({:+.2%}), p = {:.3f}\n{}".format(
        diff, diff / ctrl.mean() if ctrl.mean() else float("nan"), p_value, verdict), loc="left", fontsize=11)
    _style(ax, grid_axis="x")
    fig.suptitle("Pre-experiment metric: control vs treatment", x=0.01, ha="left", fontsize=13, color=INK)
    _save(fig, path)
    return fig


def plot_guardrail_comparison(df, metrics=None, alpha=0.05, path=None):
    """Control vs treatment mean (with confidence interval) for each guardrail metric."""
    plt = _plt()
    metrics, results = _analysis(df, metrics, alpha)
    guardrails = [m for m in results["metrics"] if m["role"] == "guardrail"]
    if not guardrails:
        raise ValueError("No guardrail metrics to plot")
    columns = {s.name: s.column for s in metrics}

    fig, axes = plt.subplots(1, len(guardrails), figsize=(5.4 * len(guardrails), 3.6), squeeze=False,
                             constrained_layout=True)
    for ax, g in zip(axes[0], guardrails):
        ctrl, trt = _split(df, columns[g["metric"]])
        r = g["unadjusted"]
        for y, values, color in ((1, ctrl, CONTROL_COLOR), (0, trt, TREATMENT_COLOR)):
            mean, lo, hi = _mean_ci(values, alpha)
            ax.plot([lo, hi], [y, y], color=color, linewidth=2, solid_capstyle="round")
            ax.plot([mean], [y], marker="o", markersize=9, color=color, linestyle="none")
            ax.annotate("{:.2f}".format(mean), (mean, y), xytext=(0, 12), textcoords="offset points",
                        ha="center", fontsize=9, color=INK)
        ax.set_yticks([1, 0])
        ax.set_yticklabels(["Control", "Treatment"])
        ax.set_ylim(-0.7, 1.7)
        direction = "lower is better" if r["direction"] == "lower_is_better" else "higher is better"
        ax.set_title("{} ({})\nChange {:+.2%}, p = {:.3f}: {}".format(
            _label(g["metric"]), direction, r["rel_diff"], r["p_value"], _status(g)), loc="left", fontsize=11)
        ax.set_xlabel("Mean ({:.0%} CI)".format(1 - alpha))
        _style(ax, grid_axis="x")
    fig.suptitle("Guardrail metrics: control vs treatment", x=0.01, ha="left", fontsize=13, color=INK)
    _save(fig, path)
    return fig


def create_all_figures(df, metrics=None, alpha=0.05, output_dir=DEFAULT_DIR):
    """Save all four figures into output_dir; return {name: path}."""
    plt = _plt()
    makers = {
        "outcome_distributions": plot_outcome_distributions,
        "confidence_intervals": plot_confidence_intervals,
        "pre_experiment_comparison": plot_pre_experiment_comparison,
        "guardrail_comparison": plot_guardrail_comparison,
    }
    output_dir = Path(output_dir)
    paths = {}
    for key, maker in makers.items():
        path = output_dir / FILENAMES[key]
        fig = maker(df, metrics=metrics, alpha=alpha, path=path)
        plt.close(fig)
        paths[key] = path
    return paths


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")
    from src.generate_data import generate_experiment_data

    for figure_path in create_all_figures(generate_experiment_data()).values():
        print("Saved {}".format(figure_path))
